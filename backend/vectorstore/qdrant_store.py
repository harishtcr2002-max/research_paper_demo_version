from qdrant_client import QdrantClient, models
from backend.config import QDRANT_PATH,QDRANT_COLLECTION,EMBEDDING_DIMENSIONS
from backend.vectorstore.embeddings import service
_client=None
def client():
    global _client
    if _client is None: _client=QdrantClient(path=str(QDRANT_PATH))
    return _client
def ensure_collection():
    c=client()
    if not c.collection_exists(QDRANT_COLLECTION): c.create_collection(collection_name=QDRANT_COLLECTION,vectors_config=models.VectorParams(size=EMBEDDING_DIMENSIONS,distance=models.Distance.COSINE))
def index_chunks(paper_id,chunks,model_name):
    ensure_collection(); vectors=service.embed_documents([x['text'] for x in chunks]); points=[]
    for item,vector in zip(chunks,vectors):
        points.append(models.PointStruct(id=int(item['segment_id']),vector=vector,payload={'segment_id':int(item['segment_id']),'chunk_id':int(item['chunk_id']),'paper_id':int(paper_id),'chunk_number':item['chunk_number'],'model':model_name}))
    if points: client().upsert(collection_name=QDRANT_COLLECTION,points=points,wait=True)
    return len(points)
def search(query,limit=15,paper_ids=None):
    ensure_collection(); vector=service.embed_query(query)
    c=client()
    query_filter=None
    if paper_ids:
        ids=[int(x) for x in paper_ids]
        query_filter=models.Filter(must=[models.FieldCondition(key='paper_id',match=models.MatchAny(any=ids))])
    # New qdrant-client API
    if hasattr(c,'query_points'):
        res=c.query_points(collection_name=QDRANT_COLLECTION,query=vector,query_filter=query_filter,limit=limit,with_payload=True)
        pts=res.points
    else: pts=c.search(collection_name=QDRANT_COLLECTION,query_vector=vector,query_filter=query_filter,limit=limit,with_payload=True)
    return [{'id':int(p.payload['chunk_id']),'segment_id':int(p.payload['segment_id']),'paper_id':int(p.payload['paper_id']),'score':float(p.score)} for p in pts]
def delete_paper_vectors(paper_id):
    if client().collection_exists(QDRANT_COLLECTION):
        client().delete(collection_name=QDRANT_COLLECTION,points_selector=models.FilterSelector(filter=models.Filter(must=[models.FieldCondition(key='paper_id',match=models.MatchValue(value=int(paper_id)))])),wait=True)
def close():
    global _client
    if _client is not None: _client.close(); _client=None
