import re,shutil
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI,File,UploadFile,HTTPException,BackgroundTasks
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool
from backend.config import UPLOAD_DIR,EXTRACTED_DIR,MAX_UPLOAD_MB
from backend.logger import log_stage
from backend.storage import initialize_database,reserve_paper,complete_paper,save_chunks,list_papers,get_paper,get_chunks,delete_paper,create_session,list_sessions,get_messages,get_vector_segments,create_analysis_run,update_analysis_run,get_analysis_run,mark_interrupted_analysis_runs
from backend.workflow import run_analysis
from backend.vectorstore.qdrant_store import index_chunks,delete_paper_vectors,close
from backend.config import EMBEDDING_MODEL
from backend.chat.service import answer
from backend.comparison.service import compare
@asynccontextmanager
async def lifespan(app):
    initialize_database(); mark_interrupted_analysis_runs(); log_stage('application','STARTUP','SUCCESS','V5 SQLite initialized')
    yield
    close()
app=FastAPI(title='Research Paper Analyser V5 API',version='5.0.1',lifespan=lifespan)
def safe_filename(name):
    base=str(name).replace('\\','/').split('/')[-1]; base=re.sub(r'[^A-Za-z0-9._-]+','_',base).strip('._') or 'paper.pdf'
    return (base if base.lower().endswith('.pdf') else base+'.pdf')[:160]
@app.get('/')
def root(): return {'message':'Research Paper Analyser V5','docs':'/docs'}
@app.get('/health')
def health():
    from backend.config import EMBEDDING_PROVIDER, EMBEDDING_MODEL, EMBEDDING_DIMENSIONS, QDRANT_COLLECTION
    return {'status':'ok','version':'5.0.1','database':'sqlite','vector_store':'qdrant-local','embedding_provider':EMBEDDING_PROVIDER,'embedding_model':EMBEDDING_MODEL,'embedding_dimensions':EMBEDDING_DIMENSIONS,'qdrant_collection':QDRANT_COLLECTION}
@app.get('/papers')
def papers(): return list_papers()
@app.get('/papers/{paper_id}')
def paper_detail(paper_id:int):
    p=get_paper(paper_id)
    if not p: raise HTTPException(404,'Paper not found')
    return p
@app.get('/papers/{paper_id}/chunks')
def paper_chunks(paper_id:int):
    if not get_paper(paper_id): raise HTTPException(404,'Paper not found')
    return get_chunks(paper_id)
def process_analysis_job(run_id: int, paper_id: int, filename: str, destination: Path):
    """Run long PDF/LLM/embedding work after the upload response has returned."""
    try:
        update_analysis_run(run_id, "RUNNING", "PDF_AND_LLM_ANALYSIS", "Extracting and analysing the paper")
        result = run_analysis(str(destination), f"run-{run_id}", str(paper_id))
        complete_paper(paper_id, result["metadata"], result["report"], destination, result["assets"])
        chunks = save_chunks(paper_id, result.get("chunks", []), result.get("chunk_notes", []))
        update_analysis_run(run_id, "RUNNING", "VECTOR_INDEXING", f"Saved {len(chunks)} chunks; creating embeddings")
        indexed = 0
        indexing_warning = ""
        try:
            vector_segments = get_vector_segments(paper_id)
            indexed = index_chunks(paper_id, vector_segments, EMBEDDING_MODEL)
            from backend.storage import set_indexed
            set_indexed(paper_id, EMBEDDING_MODEL)
        except Exception as exc:
            indexing_warning = str(exc)
            try:
                delete_paper_vectors(paper_id)
            except Exception as cleanup_exc:
                log_stage(f"run-{run_id}", "PARTIAL_VECTOR_CLEANUP", "WARNING", repr(cleanup_exc))
            log_stage(f"run-{run_id}", "EMBEDDING_INDEX", "FAILED", repr(exc))
        message = f"Analysis completed. chunks={len(chunks)}, indexed_segments={indexed}"
        if indexing_warning:
            message += f". Vector indexing warning: {indexing_warning}. Keyword search remains available."
        update_analysis_run(run_id, "COMPLETED", "COMPLETED", message, completed=True)
    except Exception as exc:
        try:
            delete_paper_vectors(paper_id)
        except Exception as vector_exc:
            log_stage(f"run-{run_id}", "VECTOR_CLEANUP", "WARNING", repr(vector_exc))
        try:
            delete_paper(paper_id)
        except Exception as cleanup_exc:
            log_stage(f"run-{run_id}", "FILE_CLEANUP", "WARNING", repr(cleanup_exc))
        update_analysis_run(run_id, "FAILED", "ANALYSIS_FAILED", str(exc), completed=True)
        log_stage(f"run-{run_id}", "ANALYSIS", "FAILED", repr(exc))


@app.post('/papers/analyse', status_code=202)
async def analyse(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith('.pdf'):
        raise HTTPException(400, 'Please upload a PDF.')
    content = await file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f'PDF exceeds {MAX_UPLOAD_MB} MB.')
    if b'%PDF-' not in content[:1024]:
        raise HTTPException(400, 'Invalid PDF header.')
    filename = safe_filename(file.filename)
    paper_id = reserve_paper(filename)
    destination = UPLOAD_DIR / f'paper_{paper_id}.pdf'
    destination.write_bytes(content)
    run_id = create_analysis_run(paper_id)
    log_stage(f'run-{run_id}', 'UPLOAD', 'SUCCESS', f'paper_id={paper_id}, filename={filename}, bytes={len(content)}')
    background_tasks.add_task(process_analysis_job, run_id, paper_id, filename, destination)
    await file.close()
    return {'run_id': run_id, 'paper_id': paper_id, 'filename': filename, 'status': 'QUEUED', 'status_url': f'/analysis-runs/{run_id}'}


@app.get('/analysis-runs/{run_id}')
def analysis_run_status(run_id: int):
    run = get_analysis_run(run_id)
    if not run:
        raise HTTPException(404, 'Analysis run not found.')
    return run

@app.delete('/papers/{paper_id}')
def remove_paper(paper_id:int):
    if not get_paper(paper_id): raise HTTPException(404,'Paper not found')
    try: delete_paper_vectors(paper_id)
    except Exception as exc:
        log_stage(str(paper_id),'VECTOR_DELETE','FAILED',repr(exc))
        raise HTTPException(503, f'Could not remove the paper vectors; database and files were kept. Retry deletion. Error: {exc}') from exc
    if not delete_paper(paper_id): raise HTTPException(404,'Paper not found')
    return {'deleted':True,'id':paper_id}
@app.get('/papers/{paper_id}/assets/{asset_path:path}')
def paper_asset(paper_id:int,asset_path:str):
    p=get_paper(paper_id)
    if not p: raise HTTPException(404,'Paper not found')
    allowed={x.get('file','') for x in p.get('assets',{}).get('figures',[]) if isinstance(x,dict)}
    if asset_path not in allowed: raise HTTPException(404,'Asset not found')
    base=(EXTRACTED_DIR/str(paper_id)).resolve(); target=(base/asset_path).resolve()
    if not target.is_relative_to(base) or not target.is_file(): raise HTTPException(404,'Asset not found')
    return FileResponse(target)
@app.post('/papers/{paper_id}/reindex')
async def reindex_paper(paper_id:int):
    if not get_paper(paper_id): raise HTTPException(404,'Paper not found')
    chunks=get_chunks(paper_id)
    if not chunks: raise HTTPException(400,'No chunks are stored for this paper.')
    try:
        from backend.vectorstore.qdrant_store import delete_paper_vectors
        from backend.storage import set_indexed
        delete_paper_vectors(paper_id)
        payload=get_vector_segments(paper_id)
        count=await run_in_threadpool(index_chunks,paper_id,payload,EMBEDDING_MODEL)
        set_indexed(paper_id,EMBEDDING_MODEL)
        return {'paper_id':paper_id,'indexed_chunks':count,'embedding_model':EMBEDDING_MODEL}
    except Exception as exc: raise HTTPException(500,f'Reindex failed: {exc}') from exc
@app.post('/chat/sessions')
def new_session(payload:dict): return {'id':create_session(str(payload.get('title') or 'Research conversation'))}
@app.get('/chat/sessions')
def sessions(): return list_sessions()
@app.get('/chat/sessions/{session_id}/messages')
def messages(session_id:int): return get_messages(session_id)
@app.post('/chat/sessions/{session_id}/messages')
def chat_message(session_id:int,payload:dict):
    question=str(payload.get('message') or '').strip()
    if not question: raise HTTPException(400,'Message cannot be empty.')
    try: return answer(session_id,question)
    except Exception as exc: log_stage(str(session_id),'CHAT','FAILED',repr(exc)); raise HTTPException(500,str(exc)) from exc
@app.post('/compare')
def compare_papers(payload:dict):
    question=str(payload.get('question') or '').strip()
    if not question: raise HTTPException(400,'Comparison question is required.')
    try: return compare(question,payload.get('paper_ids'))
    except Exception as exc: raise HTTPException(500,str(exc)) from exc
@app.get('/chunks/search')
def search_chunks(q:str):
    from backend.retrieval.hybrid_search import hybrid_search
    try: return hybrid_search(q)
    except Exception as exc: raise HTTPException(500,str(exc)) from exc
