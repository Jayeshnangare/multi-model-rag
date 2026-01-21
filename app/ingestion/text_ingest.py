import os
from app.embeddings.clip_model import CLIPEmbeddingModel
from app.vectordb.chroma_client import ChromaVectorDB


class TextIngestor:
    def __init__(self):
        self.embedder = CLIPEmbeddingModel()
        self.vectordb = ChromaVectorDB()

    def ingest_text_file(self, file_path: str):
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        embedding = self.embedder.embed_text(content)

        metadata = {
            "type": "text",
            "source": file_path
        }

        doc_id = f"text_{os.path.basename(file_path)}"

        self.vectordb.add_embedding(embedding, metadata, doc_id)

        print(f"✅ Ingested text: {file_path}")
