import sys
import time
from pathlib import Path

import requests
import streamlit as st

# Ensure the project root is importable when Streamlit is launched
# from the project root, the frontend folder, or a hosted runner.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import API_BASE_URL
st.set_page_config(page_title='Research Paper Analyser V5',page_icon='📚',layout='wide')
API=API_BASE_URL
st.title('📚 Research Paper Analyser V5')
st.caption('Research library · chunk-level analysis · hybrid RAG assistant · paper comparison')
def req(method,path,**kwargs):
    r=requests.request(method,API+path,timeout=kwargs.pop('timeout',300),**kwargs)
    if not r.ok:
        try: msg=r.json().get('detail',r.text)
        except Exception: msg=r.text
        st.error(f'API error {r.status_code}: {msg}'); return None
    return r.json() if r.content else {}
with st.sidebar:
    st.subheader('Backend')
    h=req('GET','/health',timeout=5)
    st.success('Connected' if h else 'Not connected')
    st.caption(API)
tabs=st.tabs(['Upload','Library & Analysis','Research Chat','Compare Papers'])
with tabs[0]:
    up=st.file_uploader('Upload research paper PDF',type=['pdf'])
    if up and st.button('Analyse and index paper',type='primary'):
        queued=req('POST','/papers/analyse',files={'file':(up.name,up.getvalue(),'application/pdf')},timeout=120)
        if queued:
            st.info(f"Upload accepted. Paper ID {queued['paper_id']} · Analysis run {queued['run_id']}")
            progress=st.progress(0)
            status_line=st.empty()
            completed=None
            # The API performs the long-running work after returning the upload response.
            # Polling keeps the API responsive and avoids a long upload-request timeout.
            for attempt in range(1800):
                time.sleep(2)
                state=req('GET',f"/analysis-runs/{queued['run_id']}",timeout=15)
                if not state:
                    status_line.error('Could not read analysis status. Check the API terminal and logs.')
                    break
                status_line.write(f"Status: {state['status']} · Stage: {state.get('stage','')} · {state.get('message','')}")
                progress.progress(min((attempt+1)/1800,0.99))
                if state['status'] in ('COMPLETED','FAILED'):
                    completed=state
                    break
            if completed and completed['status']=='COMPLETED':
                progress.progress(1.0)
                paper=req('GET',f"/papers/{queued['paper_id']}")
                if paper:
                    st.success(f"Saved Paper {paper['id']}: {paper['title']}")
                    chunks=req('GET',f"/papers/{queued['paper_id']}/chunks") or []
                    st.write(f"Chunks saved: {len(chunks)} · Indexed: {bool(paper.get('indexed'))}")
                    if 'Vector indexing warning:' in completed.get('message',''):
                        st.warning(completed['message'])
                    st.markdown(paper['report'])
            elif completed and completed['status']=='FAILED':
                st.error('Analysis failed: '+completed.get('message','Unknown error'))
            elif not completed:
                st.warning('Analysis is still running. Refresh the Library page in a moment; the run continues on the API.')
with tabs[1]:
    papers=req('GET','/papers') or []
    if not papers: st.info('Upload your first paper to begin.')
    else:
        ids=[p['id'] for p in papers]; labels={p['id']:f"{p['title']} — {p['filename']}" for p in papers}
        selected=st.selectbox('Select paper',ids,format_func=lambda x:labels[x],key='paper_select')
        p=req('GET',f'/papers/{selected}')
        if p:
            st.subheader(p['title']); st.caption(f"Paper ID {p['id']} · {p['page_count']} pages · Indexed: {bool(p['indexed'])}")
            st.markdown(p['report'])
            chunks=req('GET',f'/papers/{selected}/chunks') or []
            with st.expander(f'Inspect {len(chunks)} saved chunks and LLM notes'):
                for c in chunks:
                    with st.expander(f"Chunk {c['chunk_number']} · pages {c['page_start']}–{c['page_end']}"):
                        st.markdown('**LLM note**'); st.write(c.get('llm_note') or 'Not available'); st.markdown('**Original text**'); st.text(c['chunk_text'])
            if st.button('Delete paper and its vectors',type='secondary'):
                if req('DELETE',f'/papers/{selected}'): st.success('Paper deleted.'); st.rerun()
with tabs[2]:
    sessions=req('GET','/chat/sessions') or []
    col1,col2=st.columns([3,1])
    with col1:
        if sessions:
            sid=st.selectbox('Conversation', [x['id'] for x in sessions],format_func=lambda x:next((f"#{x} — {s['title']}" for s in sessions if s['id']==x),str(x)))
        else: sid=None
    with col2:
        if st.button('New conversation'):
            created=req('POST','/chat/sessions',json={'title':'Research conversation'})
            if created: st.session_state['active_session']=created['id']; st.rerun()
    sid=st.session_state.get('active_session',sid)
    if sid:
        history=req('GET',f'/chat/sessions/{sid}/messages') or []
        for m in history:
            with st.chat_message(m['role']):
                st.markdown(m['content'])
                if m.get('sources'):
                    with st.expander('Sources'): st.dataframe(m['sources'],width='stretch')
        question=st.chat_input('Ask a question across your research library')
        if question:
            with st.spinner('Searching vectors and keywords, then generating a cited answer...'):
                result=req('POST',f'/chat/sessions/{sid}/messages',json={'message':question},timeout=300)
            if result:
                st.chat_message('user').write(question); st.chat_message('assistant').markdown(result['answer'])
                with st.expander('Retrieved evidence'): st.dataframe(result['sources'],width='content')
                st.rerun()
    else: st.info('Create a conversation to ask questions across your library.')
with tabs[3]:
    papers=req('GET','/papers') or []
    if not papers: st.info('Upload papers before comparing them.')
    else:
        selected=st.multiselect('Limit comparison to selected papers (empty means entire library)',[p['id'] for p in papers],format_func=lambda x:next(p['title'] for p in papers if p['id']==x))
        q=st.text_area('What would you like to compare?',placeholder='Compare methodology, datasets, evaluation metrics and limitations.')
        if st.button('Generate comparison',type='primary',disabled=not q.strip()):
            with st.spinner('Retrieving evidence across papers and comparing...'):
                result=req('POST','/compare',json={'question':q,'paper_ids':selected or None},timeout=600)
            if result: st.markdown(result['comparison']); st.subheader('Evidence sources'); st.dataframe(result['sources'],use_container_width=True)
