from app.embeddings.clip_model import CLIPEmbeddingModel

model = CLIPEmbeddingModel()

text_vec = model.embed_text("solar system")
print("Text embedding shape:", text_vec.shape)
