from backend.llm_provider import chat
from backend.retrieval.hybrid_search import hybrid_search
SYSTEM="You compare research papers carefully. Use only supplied excerpts. Do not invent experimental settings or results. State Not stated when evidence is missing. Cite paper titles, chunk numbers and pages. Compare research objective, methodology, datasets, metrics, findings, limitations and future work."
def compare(question,paper_ids=None):
    hits=hybrid_search(question,limit=20,paper_ids=paper_ids)
    evidence='\n\n'.join(f"[Paper: {h['title']}; chunk {h['chunk_number']}; pages {h.get('page_start')}-{h.get('page_end')}]\n{h['chunk_text'][:5000]}" for h in hits)
    report=chat(f"Comparison request: {question}\n\nEvidence:\n{evidence or 'No evidence retrieved.'}",system=SYSTEM)
    return {'comparison':report,'sources':[{'paper_id':h['paper_id'],'title':h['title'],'chunk_id':h['id'],'chunk_number':h['chunk_number'],'page_start':h['page_start'],'page_end':h['page_end']} for h in hits]}
