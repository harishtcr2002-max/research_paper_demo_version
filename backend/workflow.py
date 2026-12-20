from typing import Any,TypedDict
from langgraph.graph import END,StateGraph
from backend.config import SYNTHESIS_GROUP_SIZE
from backend.logger import log_stage
from backend.llm_provider import chat
from backend.pdf_processing import chunk_text,extract_pdf
class PaperState(TypedDict,total=False):
    run_id:str; file_path:str; paper_id:str; extracted_text:str; metadata:dict; assets:dict; chunks:list[str]; chunk_notes:list[str]; report:str
CHUNK_SYSTEM_PROMPT="""Analyse only the supplied research-paper excerpt. Preserve page markers. Extract claims, research question, methods, datasets, experimental setup, metrics, results, assumptions, limitations and definitions. Do not infer facts absent from this excerpt."""
REDUCTION_SYSTEM_PROMPT="""Consolidate supplied intermediate research notes. Merge repetition, preserve disagreements and page references. Do not introduce facts."""
FINAL_SYSTEM_PROMPT="""You are an expert research-paper reviewer. Use only supplied paper excerpts and notes. Do not invent results, datasets, metrics or conclusions. Say Not stated when absent. Produce Markdown sections: Overview; Research Problem and Objectives; Main Contributions; Methodology and System Design; Datasets and Experimental Setup; Evaluation Metrics; Key Findings and Results; Figures and Tables; Strengths; Limitations and Threats to Validity; Future Work; Important Terms; Overall Assessment. Retain page references. Do not claim figures were visually interpreted just because extracted."""
def extract_node(s):
    log_stage(s['run_id'],'PDF_EXTRACTION','STARTED',s['file_path']); r=extract_pdf(s['file_path'],s['run_id'],s['paper_id'])
    return {'extracted_text':r['text'],'metadata':r['metadata'],'assets':r['assets']}
def chunk_node(s):
    chunks=chunk_text(s['extracted_text']);
    if not chunks: raise ValueError('No text chunks were created.')
    log_stage(s['run_id'],'CHUNKING','SUCCESS',f'chunks={len(chunks)}'); return {'chunks':chunks}
def analysis_node(s):
    notes=[]
    for i,chunk in enumerate(s['chunks'],1):
        log_stage(s['run_id'],'CHUNK_ANALYSIS','STARTED',f'{i}/{len(s["chunks"])}')
        note=chat('Analyse this excerpt. Preserve page markers.\n\n'+chunk,system=CHUNK_SYSTEM_PROMPT)
        if not note.strip(): raise RuntimeError(f'Empty LLM note for chunk {i}')
        notes.append(note.strip()); log_stage(s['run_id'],'CHUNK_ANALYSIS','SUCCESS',f'{i}/{len(s["chunks"])}')
    return {'chunk_notes':notes}
def synth_node(s):
    notes=list(s['chunk_notes']); level=1; title=s.get('metadata',{}).get('title','Not stated')
    while len(notes)>SYNTHESIS_GROUP_SIZE:
        reduced=[]
        for i in range(0,len(notes),SYNTHESIS_GROUP_SIZE):
            group=notes[i:i+SYNTHESIS_GROUP_SIZE]
            reduced.append(chat(f'Paper: {title}\nConsolidate these notes and preserve page references:\n'+'\n\n'.join(group),system=REDUCTION_SYSTEM_PROMPT))
        if len(reduced)>=len(notes): raise RuntimeError('Synthesis reduction made no progress.')
        notes=reduced; level+=1
    report=chat(f'Paper: {title}\nWrite the complete research review from these notes:\n'+'\n\n'.join(notes),system=FINAL_SYSTEM_PROMPT)
    if not report.strip(): raise RuntimeError('Empty final report')
    log_stage(s['run_id'],'FINAL_SYNTHESIS','SUCCESS',f'levels={level-1}')
    return {'report':report.strip()}
def build_graph():
    g=StateGraph(PaperState); g.add_node('extract',extract_node); g.add_node('chunk',chunk_node); g.add_node('analyse',analysis_node); g.add_node('synth',synth_node)
    g.set_entry_point('extract'); g.add_edge('extract','chunk'); g.add_edge('chunk','analyse'); g.add_edge('analyse','synth'); g.add_edge('synth',END); return g.compile()
PAPER_GRAPH=build_graph()
def run_analysis(file_path,run_id=None,paper_id='pending'):
    run_id=run_id or 'analysis-run'; log_stage(run_id,'WORKFLOW','STARTED',file_path)
    result=PAPER_GRAPH.invoke({'run_id':run_id,'paper_id':str(paper_id),'file_path':str(file_path)})
    log_stage(run_id,'WORKFLOW','SUCCESS','Analysis completed')
    return {k:result[k] for k in ('metadata','assets','report','chunks','chunk_notes')}
