import os
import chromadb

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

CHROMA_PATH = os.path.join(PROJECT_ROOT, "data", "chroma")


class ChromaVectorDB:
    def __init__(self):
        # ✅ Correct way in new ChromaDB
        self.client = chromadb.PersistentClient(
            path=CHROMA_PATH
        )

        self.collection = self.client.get_or_create_collection(
            name="multimodal_knowledge"
        )

    def add_embedding(self, embedding, metadata, doc_id):
        self.collection.add(
            ids=[doc_id],
            embeddings=[embedding.tolist()],
            metadatas=[metadata]
        )

    def query(self, embedding, top_k=3):
        return self.collection.query(
            query_embeddings=[embedding.tolist()],
            n_results=top_k
        )
