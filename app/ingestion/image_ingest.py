import os
from app.embeddings.clip_model import CLIPEmbeddingModel
from app.vectordb.chroma_client import ChromaVectorDB


class ImageIngestor:
    def __init__(self):
        self.embedder = CLIPEmbeddingModel()
        self.vectordb = ChromaVectorDB()

    def ingest_image(self, image_path: str):
        embedding = self.embedder.embed_image(image_path)

        metadata = {
            "type": "image",
            "path": image_path
        }

        doc_id = f"image_{os.path.basename(image_path)}"

        self.vectordb.add_embedding(embedding, metadata, doc_id)

        print(f"✅ Ingested image: {image_path}")
