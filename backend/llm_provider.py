import requests
from backend.config import LLM_PROVIDER,OLLAMA_BASE_URL,OLLAMA_MODEL,OPENAI_BASE_URL,OPENAI_API_KEY,OPENAI_MODEL,LLM_TEMPERATURE,LLM_TIMEOUT
SYSTEM_PROMPT='You are a careful research-paper analyst. Use only evidence supplied. Do not invent facts. If absent, say Not stated.'
def _ollama(messages):
    r=requests.post(f'{OLLAMA_BASE_URL}/api/chat',json={'model':OLLAMA_MODEL,'messages':messages,'stream':False,'options':{'temperature':LLM_TEMPERATURE}},timeout=LLM_TIMEOUT); r.raise_for_status(); return r.json()['message']['content']
def _compatible(messages):
    if not OPENAI_API_KEY: raise RuntimeError('OPENAI_API_KEY is empty; configure .env or use Ollama.')
    r=requests.post(f'{OPENAI_BASE_URL}/chat/completions',headers={'Authorization':f'Bearer {OPENAI_API_KEY}'},json={'model':OPENAI_MODEL,'messages':messages,'temperature':LLM_TEMPERATURE},timeout=LLM_TIMEOUT); r.raise_for_status(); return r.json()['choices'][0]['message']['content']
def chat(prompt,system=SYSTEM_PROMPT):
    messages=[{'role':'system','content':system},{'role':'user','content':prompt}]
    if LLM_PROVIDER=='ollama':return _ollama(messages)
    if LLM_PROVIDER in ('openai','openai_compatible','groq','huggingface'):return _compatible(messages)
    raise ValueError(f'Unsupported LLM_PROVIDER: {LLM_PROVIDER}')
