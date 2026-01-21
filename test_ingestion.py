from app.ingestion.text_ingest import TextIngestor
from app.ingestion.image_ingest import ImageIngestor
from app.vectordb.chroma_client import ChromaVectorDB

text_ingestor = TextIngestor()
image_ingestor = ImageIngestor()

text_ingestor.ingest_text_file(
    "knowledge_base/text/solar_system.md"
)

image_ingestor.ingest_image(
    "knowledge_base/images/planets.png"
)

# 🔍 DEBUG: CHECK COLLECTION COUNT
vectordb = ChromaVectorDB()
print("TOTAL VECTORS IN DB:", vectordb.collection.count())
