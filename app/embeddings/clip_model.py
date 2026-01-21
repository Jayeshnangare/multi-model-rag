import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image


class CLIPEmbeddingModel:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model = CLIPModel.from_pretrained(
            "openai/clip-vit-base-patch32"
        ).to(self.device)

        self.processor = CLIPProcessor.from_pretrained(
            "openai/clip-vit-base-patch32"
        )

    def embed_text(self, text: str):
        inputs = self.processor(
            text=[text],
            return_tensors="pt",
            padding=True
        ).to(self.device)

        with torch.no_grad():
            embeddings = self.model.get_text_features(**inputs)

        return embeddings.cpu().numpy()[0]

    def embed_image(self, image_path: str):
        image = Image.open(image_path).convert("RGB")

        inputs = self.processor(
            images=image,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            embeddings = self.model.get_image_features(**inputs)

        return embeddings.cpu().numpy()[0]
