from app.embeddings.clip_model import CLIPEmbeddingModel
from app.vectordb.chroma_client import ChromaVectorDB

embedder = CLIPEmbeddingModel()
vectordb = ChromaVectorDB()

print("TOTAL VECTORS IN DB:", vectordb.collection.count())

query_embedding = embedder.embed_text("solar system")

results = vectordb.query(query_embedding)

print(results)
