from backend.llm_provider import chat
from backend.retrieval.hybrid_search import hybrid_search
from backend.storage import add_message,get_messages
CHAT_SYSTEM="""You are a careful research assistant. Answer using only the supplied retrieved research-paper evidence and recent conversation context. Cite sources inline as [Paper: title, chunk N, page X] where page information exists. If the library evidence does not answer the question, say so clearly. Never invent paper contents, results, metrics, or citations. Distinguish evidence from your own explanation."""
def answer(session_id,question):
    history=get_messages(session_id)[-8:]
    context_history='\n'.join(f"{m['role']}: {m['content']}" for m in history)
    results=hybrid_search(question)
    evidence=[]
    for r in results:
        page=f"pages {r['page_start']}-{r['page_end']}" if r.get('page_start') else 'page not identified'
        evidence.append(f"[Paper: {r['title']}; chunk {r['chunk_number']}; {page}]\n{r['chunk_text'][:6500]}")
    add_message(session_id,'user',question)
    prompt=f"Recent conversation:\n{context_history}\n\nQuestion: {question}\n\nRetrieved evidence:\n"+('\n\n'.join(evidence) if evidence else 'No matching evidence was retrieved.')
    response=chat(prompt,system=CHAT_SYSTEM)
    sources=[{'id':r['id'],'score':r.get('score',0)} for r in results]
    add_message(session_id,'assistant',response,sources)
    return {'answer':response,'sources':[{'paper_id':r['paper_id'],'paper_title':r['title'],'chunk_id':r['id'],'chunk_number':r['chunk_number'],'page_start':r['page_start'],'page_end':r['page_end'],'score':r.get('score',0)} for r in results]}
