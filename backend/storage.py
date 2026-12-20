"""SQLite persistence for V5. Internal IDs are integer autoincrement keys."""
import json, sqlite3, shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from backend.config import DB_PATH, EXTRACTED_DIR, UPLOAD_DIR
from backend.logger import log_stage

def connect():
    c=sqlite3.connect(DB_PATH,timeout=30); c.row_factory=sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON"); c.execute("PRAGMA busy_timeout=30000"); return c
_connect=connect
def decode(v, fallback):
    if v in (None,""): return fallback
    if isinstance(v,(dict,list,int,float,bool)): return v
    try: return json.loads(v)
    except Exception: return fallback
def encode(v): return json.dumps(v if v is not None else {},ensure_ascii=False,default=str)
def initialize_database():
    with connect() as c:
        c.execute("PRAGMA journal_mode=WAL")
        # Existing V4 papers table is renamed and retained. V5 uses numeric IDs.
        info=c.execute("PRAGMA table_info(papers)").fetchall()
        cols={r["name"] for r in info}
        id_info=next((r for r in info if r["name"]=="id"),None)
        id_is_integer_pk=bool(id_info and "INT" in str(id_info["type"]).upper() and id_info["pk"])
        required={"filename","title","author","page_count","created_at","report_json","metadata_json","assets_json","file_path"}
        newly_renamed_legacy=None
        if cols and (not required.issubset(cols) or not id_is_integer_pk):
            stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
            newly_renamed_legacy=f"papers_legacy_{stamp}"
            c.execute(f"ALTER TABLE papers RENAME TO {newly_renamed_legacy}")
            cols=set()
        c.executescript("""
        CREATE TABLE IF NOT EXISTS papers(
          id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT NOT NULL, title TEXT NOT NULL,
          author TEXT NOT NULL DEFAULT '', page_count INTEGER NOT NULL DEFAULT 0,
          created_at TEXT NOT NULL, report_json TEXT NOT NULL DEFAULT '',
          metadata_json TEXT NOT NULL DEFAULT '{}', assets_json TEXT NOT NULL DEFAULT '{}',
          file_path TEXT NOT NULL DEFAULT '', status TEXT NOT NULL DEFAULT 'COMPLETED',
          embedding_model TEXT NOT NULL DEFAULT '', indexed INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE IF NOT EXISTS paper_chunks(
          id INTEGER PRIMARY KEY AUTOINCREMENT, paper_id INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
          chunk_number INTEGER NOT NULL, chunk_text TEXT NOT NULL, page_start INTEGER, page_end INTEGER,
          section_name TEXT DEFAULT '', UNIQUE(paper_id,chunk_number));
        CREATE TABLE IF NOT EXISTS chunk_analyses(
          id INTEGER PRIMARY KEY AUTOINCREMENT, chunk_id INTEGER NOT NULL REFERENCES paper_chunks(id) ON DELETE CASCADE,
          llm_note TEXT NOT NULL, model_name TEXT DEFAULT '', created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS vector_segments(
          id INTEGER PRIMARY KEY AUTOINCREMENT, chunk_id INTEGER NOT NULL REFERENCES paper_chunks(id) ON DELETE CASCADE,
          segment_number INTEGER NOT NULL, segment_text TEXT NOT NULL, UNIQUE(chunk_id,segment_number));
        CREATE TABLE IF NOT EXISTS embedding_models(
          id INTEGER PRIMARY KEY AUTOINCREMENT, provider TEXT NOT NULL, model_name TEXT NOT NULL,
          dimensions INTEGER NOT NULL, active INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL,
          UNIQUE(provider,model_name,dimensions));
        CREATE TABLE IF NOT EXISTS chat_sessions(
          id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL DEFAULT 'Research conversation',
          created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS chat_messages(
          id INTEGER PRIMARY KEY AUTOINCREMENT, session_id INTEGER NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
          role TEXT NOT NULL CHECK(role IN ('user','assistant')), content TEXT NOT NULL, created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS message_sources(
          id INTEGER PRIMARY KEY AUTOINCREMENT, message_id INTEGER NOT NULL REFERENCES chat_messages(id) ON DELETE CASCADE,
          chunk_id INTEGER NOT NULL REFERENCES paper_chunks(id) ON DELETE CASCADE, score REAL DEFAULT 0);
        CREATE TABLE IF NOT EXISTS analysis_runs(
          id INTEGER PRIMARY KEY AUTOINCREMENT, paper_id INTEGER REFERENCES papers(id) ON DELETE SET NULL,
          status TEXT NOT NULL, stage TEXT DEFAULT '', message TEXT DEFAULT '', started_at TEXT NOT NULL, completed_at TEXT);
        CREATE TABLE IF NOT EXISTS analysis_logs(
          id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER REFERENCES analysis_runs(id) ON DELETE CASCADE,
          stage TEXT NOT NULL, status TEXT NOT NULL, message TEXT DEFAULT '', created_at TEXT NOT NULL);
        CREATE VIRTUAL TABLE IF NOT EXISTS paper_chunks_fts USING fts5(chunk_text, content='paper_chunks', content_rowid='id');
        CREATE TRIGGER IF NOT EXISTS paper_chunks_ai AFTER INSERT ON paper_chunks BEGIN
          INSERT INTO paper_chunks_fts(rowid,chunk_text) VALUES(new.id,new.chunk_text); END;
        CREATE TRIGGER IF NOT EXISTS paper_chunks_ad AFTER DELETE ON paper_chunks BEGIN
          INSERT INTO paper_chunks_fts(paper_chunks_fts,rowid,chunk_text) VALUES('delete',old.id,old.chunk_text); END;
        CREATE TRIGGER IF NOT EXISTS paper_chunks_au AFTER UPDATE ON paper_chunks BEGIN
          INSERT INTO paper_chunks_fts(paper_chunks_fts,rowid,chunk_text) VALUES('delete',old.id,old.chunk_text);
          INSERT INTO paper_chunks_fts(rowid,chunk_text) VALUES(new.id,new.chunk_text); END;
        CREATE INDEX IF NOT EXISTS idx_chunks_paper ON paper_chunks(paper_id);
        CREATE INDEX IF NOT EXISTS idx_messages_session ON chat_messages(session_id, id);
        """)
        # Import only the table just renamed from the active V4 papers table.
        # Older papers_legacy_* archives are left untouched to avoid duplicate imports.
        legacy=[newly_renamed_legacy] if newly_renamed_legacy else []
        for table in legacy:
            safe=table.replace('"','""')
            try:
                old=c.execute(f'SELECT * FROM "{safe}"').fetchall()
                for r in old:
                    d=dict(r); filename=d.get('filename') or 'legacy-paper.pdf'
                    metadata=decode(d.get('metadata_json') or '{}',{})
                    old_file=Path(d.get('file_path') or '').expanduser() if d.get('file_path') else None
                    cur=c.execute("""INSERT INTO papers(filename,title,author,page_count,created_at,report_json,metadata_json,assets_json,file_path,status)
                    VALUES(?,?,?,?,?,?,?,?,?,'COMPLETED')""",(filename,d.get('title') or Path(filename).stem,d.get('author') or '',int(d.get('page_count') or 0),d.get('created_at') or datetime.now(timezone.utc).isoformat(),str(d.get('report_json') or ''),d.get('metadata_json') or '{}',d.get('assets_json') or '{}',d.get('file_path') or ''))
                    new_id=int(cur.lastrowid)
                    # V4 stored managed files under folders named uploads/extracted.
                    # Move only from those known managed-folder locations.
                    if old_file and old_file.exists() and old_file.parent.name=='uploads':
                        new_file=UPLOAD_DIR/f'paper_{new_id}.pdf'; new_file.parent.mkdir(parents=True,exist_ok=True)
                        if not new_file.exists(): shutil.move(str(old_file),str(new_file))
                        c.execute('UPDATE papers SET file_path=? WHERE id=?',(str(new_file.resolve()),new_id))
                    old_dir=metadata.get('extracted_dir') if isinstance(metadata,dict) else None
                    if old_dir:
                        old_path=Path(old_dir).expanduser().resolve()
                        new_path=(EXTRACTED_DIR/str(new_id)).resolve()
                        if old_path.exists() and old_path.is_dir() and old_path.parent.name=='extracted' and not new_path.exists():
                            new_path.parent.mkdir(parents=True,exist_ok=True)
                            shutil.move(str(old_path),str(new_path)); metadata['extracted_dir']=str(new_path)
                            c.execute('UPDATE papers SET metadata_json=? WHERE id=?',(encode(metadata),new_id))
                c.execute(f'DROP TABLE "{safe}"')
                log_stage('database','V4_IMPORT','SUCCESS',f'imported {len(old)} records from {table}')
            except Exception as exc:
                log_stage('database','V4_IMPORT','WARNING',f'{table}: {exc}; legacy table retained')


def reserve_paper(filename):
    """Allocate an integer paper ID before extraction so paths never collide."""
    now=datetime.now(timezone.utc).isoformat()
    with connect() as c:
        cur=c.execute("INSERT INTO papers(filename,title,created_at,status) VALUES(?,?,?,'PROCESSING')",(filename,Path(filename).stem,now))
        return int(cur.lastrowid)
def complete_paper(paper_id,metadata,report,file_path,assets):
    metadata=metadata if isinstance(metadata,dict) else {}; assets=assets if isinstance(assets,dict) else {}
    title=str(metadata.get('title') or 'Untitled paper')
    with connect() as c:
        c.execute("UPDATE papers SET title=?,author=?,page_count=?,report_json=?,metadata_json=?,assets_json=?,file_path=?,status='COMPLETED' WHERE id=?",
          (title,str(metadata.get('author') or ''),int(metadata.get('page_count') or 0),report,encode(metadata),encode(assets),str(Path(file_path).resolve()),int(paper_id)))

def create_paper(filename,metadata,report,file_path,assets):
    now=datetime.now(timezone.utc).isoformat(); title=str(metadata.get('title') or Path(filename).stem)
    with connect() as c:
        cur=c.execute("""INSERT INTO papers(filename,title,author,page_count,created_at,report_json,metadata_json,assets_json,file_path)
          VALUES(?,?,?,?,?,?,?,?,?)""",(filename,title,str(metadata.get('author') or ''),int(metadata.get('page_count') or 0),now,report,encode(metadata),encode(assets),str(Path(file_path).resolve())))
        return int(cur.lastrowid)
def save_chunks(paper_id,chunks,notes):
    now=datetime.now(timezone.utc).isoformat(); saved=[]
    with connect() as c:
        for i,chunk in enumerate(chunks,1):
            import re
            pages=[int(x) for x in re.findall(r'\[PAGE\s+(\d+)\]',chunk)]
            cur=c.execute('INSERT INTO paper_chunks(paper_id,chunk_number,chunk_text,page_start,page_end) VALUES(?,?,?,?,?)',(paper_id,i,chunk,min(pages) if pages else None,max(pages) if pages else None))
            cid=int(cur.lastrowid); saved.append({'chunk_id':cid,'chunk_number':i,'text':chunk,'page_start':min(pages) if pages else None,'page_end':max(pages) if pages else None})
            note=notes[i-1] if i-1<len(notes) else 'Not analysed'
            c.execute('INSERT INTO chunk_analyses(chunk_id,llm_note,created_at) VALUES(?,?,?)',(cid,note,now))
            # BGE-small has a 512-token input window. Store smaller vector-only
            # segments while retaining the larger original analysis chunk.
            from backend.config import EMBEDDING_SEGMENT_CHARS,EMBEDDING_SEGMENT_OVERLAP
            start=0; segment_no=1
            while start<len(chunk):
                end=min(start+EMBEDDING_SEGMENT_CHARS,len(chunk))
                if end<len(chunk):
                    boundary=chunk.rfind(' ',start,end)
                    if boundary>start+int(EMBEDDING_SEGMENT_CHARS*0.65): end=boundary
                segment=chunk[start:end].strip()
                if segment:
                    c.execute('INSERT INTO vector_segments(chunk_id,segment_number,segment_text) VALUES(?,?,?)',(cid,segment_no,segment)); segment_no+=1
                if end>=len(chunk): break
                start=max(end-EMBEDDING_SEGMENT_OVERLAP,start+1)
    return saved
def set_indexed(paper_id,model):
    with connect() as c: c.execute('UPDATE papers SET indexed=1,embedding_model=? WHERE id=?',(model,paper_id))
def list_papers():
    with connect() as c: rows=c.execute('SELECT id,filename,title,author,page_count,created_at,status,indexed FROM papers ORDER BY id DESC').fetchall()
    return [dict(r) for r in rows]
def get_paper(pid):
    try: pid=int(pid)
    except: return None
    with connect() as c: row=c.execute('SELECT * FROM papers WHERE id=?',(pid,)).fetchone()
    if not row:return None
    d=dict(row); d['report']=d.pop('report_json'); d['metadata']=decode(d.pop('metadata_json'),{}); d['assets']=decode(d.pop('assets_json'),{}); d.pop('file_path',None)
    d['metadata'].pop('extracted_dir',None); d['assets'].pop('extracted_dir',None)
    return d
def get_chunks(pid):
    with connect() as c: rows=c.execute('SELECT c.*,a.llm_note FROM paper_chunks c LEFT JOIN chunk_analyses a ON a.chunk_id=c.id WHERE c.paper_id=? ORDER BY c.chunk_number',(int(pid),)).fetchall()
    return [dict(r) for r in rows]
def get_vector_segments(paper_id):
    with connect() as c:
        rows=c.execute('''SELECT v.id AS segment_id,v.chunk_id,v.segment_number,v.segment_text AS text,
          c.paper_id,c.chunk_number FROM vector_segments v JOIN paper_chunks c ON c.id=v.chunk_id
          WHERE c.paper_id=? ORDER BY c.chunk_number,v.segment_number''', (int(paper_id),)).fetchall()
    return [dict(r) for r in rows]
def get_chunk(cid):
    with connect() as c: r=c.execute('SELECT c.*,p.title,p.filename,a.llm_note FROM paper_chunks c JOIN papers p ON p.id=c.paper_id LEFT JOIN chunk_analyses a ON a.chunk_id=c.id WHERE c.id=?',(int(cid),)).fetchone()
    return dict(r) if r else None
def search_keyword(query,limit=15,paper_ids=None):
    # FTS5 query is tokenized conservatively; invalid operator syntax falls back to LIKE.
    words=[w for w in query.replace('"',' ').split() if w]
    if not words:return []
    match=' OR '.join('"'+w.replace('"','')+'"' for w in words[:12])
    paper_clause = ""
    paper_values = []
    if paper_ids:
        paper_values = [int(x) for x in paper_ids]
        paper_clause = " AND c.paper_id IN (" + ",".join("?" for _ in paper_values) + ")"
    with connect() as c:
        try:
            rows=c.execute("""SELECT c.id,c.paper_id,c.chunk_number,c.chunk_text,c.page_start,c.page_end,p.title,p.filename,bm25(paper_chunks_fts) score
              FROM paper_chunks_fts f JOIN paper_chunks c ON c.id=f.rowid JOIN papers p ON p.id=c.paper_id
              WHERE paper_chunks_fts MATCH ?""" + paper_clause + " ORDER BY score LIMIT ?",(match,*paper_values,limit)).fetchall()
        except sqlite3.OperationalError:
            rows=c.execute("""SELECT c.id,c.paper_id,c.chunk_number,c.chunk_text,c.page_start,c.page_end,p.title,p.filename,0 score
              FROM paper_chunks c JOIN papers p ON p.id=c.paper_id WHERE c.chunk_text LIKE ?""" + paper_clause + " LIMIT ?",(f'%{words[0]}%',*paper_values,limit)).fetchall()
    return [dict(r) for r in rows]
def create_session(title='Research conversation'):
    now=datetime.now(timezone.utc).isoformat()
    with connect() as c: cur=c.execute('INSERT INTO chat_sessions(title,created_at,updated_at) VALUES(?,?,?)',(title,now,now)); return int(cur.lastrowid)
def list_sessions():
    with connect() as c: rows=c.execute('SELECT * FROM chat_sessions ORDER BY updated_at DESC').fetchall()
    return [dict(r) for r in rows]
def add_message(session_id,role,content,sources=None):
    now=datetime.now(timezone.utc).isoformat()
    with connect() as c:
        cur=c.execute('INSERT INTO chat_messages(session_id,role,content,created_at) VALUES(?,?,?,?)',(int(session_id),role,content,now)); mid=int(cur.lastrowid)
        for s in (sources or []): c.execute('INSERT INTO message_sources(message_id,chunk_id,score) VALUES(?,?,?)',(mid,int(s['id']),float(s.get('score',0) or 0)))
        c.execute('UPDATE chat_sessions SET updated_at=? WHERE id=?',(now,int(session_id)))
        return mid
def get_messages(session_id):
    with connect() as c:
        rows=c.execute('SELECT * FROM chat_messages WHERE session_id=? ORDER BY id',(int(session_id),)).fetchall()
        out=[]
        for r in rows:
            d=dict(r); src=c.execute("""SELECT s.chunk_id,s.score,c.paper_id,c.chunk_number,c.page_start,c.page_end,p.title
              FROM message_sources s JOIN paper_chunks c ON c.id=s.chunk_id JOIN papers p ON p.id=c.paper_id WHERE s.message_id=?""",(d['id'],)).fetchall()
            d['sources']=[dict(x) for x in src]; out.append(d)
    return out
def delete_paper(pid):
    try: pid=int(pid)
    except: return False
    with connect() as c:
        row=c.execute('SELECT file_path FROM papers WHERE id=?',(pid,)).fetchone()
        if not row:return False
        c.execute('DELETE FROM papers WHERE id=?',(pid,))
    p=Path(row['file_path']).resolve() if row['file_path'] else None
    if p and p.is_relative_to(UPLOAD_DIR.resolve()): p.unlink(missing_ok=True)
    folder=(EXTRACTED_DIR/str(pid)).resolve()
    if folder.is_relative_to(EXTRACTED_DIR.resolve()) and folder.exists(): shutil.rmtree(folder,ignore_errors=True)
    return True


def create_analysis_run(paper_id):
    now = datetime.now(timezone.utc).isoformat()
    with connect() as c:
        cur = c.execute(
            "INSERT INTO analysis_runs(paper_id,status,stage,message,started_at) VALUES(?,?,?,?,?)",
            (int(paper_id), "QUEUED", "UPLOAD", "Waiting for analysis worker", now),
        )
        return int(cur.lastrowid)


def update_analysis_run(run_id, status, stage, message="", completed=False):
    now = datetime.now(timezone.utc).isoformat()
    with connect() as c:
        c.execute(
            "UPDATE analysis_runs SET status=?,stage=?,message=?,completed_at=? WHERE id=?",
            (status, stage, message, now if completed else None, int(run_id)),
        )
        c.execute(
            "INSERT INTO analysis_logs(run_id,stage,status,message,created_at) VALUES(?,?,?,?,?)",
            (int(run_id), stage, status, message, now),
        )
    log_stage(f"run-{run_id}", stage, status, message)


def get_analysis_run(run_id):
    try:
        run_id = int(run_id)
    except (TypeError, ValueError):
        return None
    with connect() as c:
        row = c.execute(
            "SELECT r.*,p.title,p.filename FROM analysis_runs r LEFT JOIN papers p ON p.id=r.paper_id WHERE r.id=?",
            (run_id,),
        ).fetchone()
    return dict(row) if row else None


def mark_interrupted_analysis_runs():
    """Mark in-process jobs interrupted by a server restart; never imply they resumed."""
    now = datetime.now(timezone.utc).isoformat()
    with connect() as c:
        rows = c.execute(
            "SELECT id FROM analysis_runs WHERE status IN ('QUEUED','RUNNING')"
        ).fetchall()
        for row in rows:
            run_id = int(row["id"])
            c.execute(
                "UPDATE analysis_runs SET status='FAILED',stage='SERVER_RESTART',message=?,completed_at=? WHERE id=?",
                ("The API restarted before this in-process job completed. Please upload the PDF again.", now, run_id),
            )
            c.execute(
                "INSERT INTO analysis_logs(run_id,stage,status,message,created_at) VALUES(?,?,?,?,?)",
                (run_id, "SERVER_RESTART", "FAILED", "In-process job interrupted by API restart", now),
            )
