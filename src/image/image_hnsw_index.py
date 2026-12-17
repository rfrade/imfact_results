from pathlib import Path
from PIL import Image
import numpy as np
import hnswlib
import torch
from torchvision import models
from tqdm import tqdm
import pickle


class ImageHNSWIndex:
    def __init__(self, dim=768, space="cosine", device=None, batch_size=64):
        self.dim = dim
        self.space = space
        self.paths = []
        self.index = None
        self.batch_size = batch_size

        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        weights = models.ViT_B_16_Weights.DEFAULT
        model = models.vit_b_16(weights=weights)
        model.heads = torch.nn.Identity()
        model.eval()
        model.to(self.device)

        self.model = model
        self.preprocess = weights.transforms()

    def _load_image(self, image_path: str):
        return Image.open(image_path).convert("RGB")

    @torch.no_grad()
    def embed_batch(self, image_paths) -> np.ndarray:
        images = [self.preprocess(self._load_image(p)) for p in image_paths]
        x = torch.stack(images, dim=0).to(self.device, non_blocking=True)

        emb = self.model(x)
        emb = torch.nn.functional.normalize(emb, p=2, dim=1)

        return emb.cpu().numpy().astype("float32")

    @torch.no_grad()
    def embed_image(self, image_path: str) -> np.ndarray:
        return self.embed_batch([image_path])[0]

    def build_from_folder(self, folder: str, extensions=(".jpg", ".jpeg", ".png", ".webp")):
        folder = Path(folder)
        self.paths = [p for p in folder.rglob("*") if p.suffix.lower() in extensions]

        if not self.paths:
            raise ValueError("No images found.")

        vectors = []

        for i in tqdm(range(0, len(self.paths), self.batch_size)):
            batch_paths = [str(p) for p in self.paths[i:i + self.batch_size]]
            vectors.append(self.embed_batch(batch_paths))

        vectors = np.vstack(vectors)

        self.index = hnswlib.Index(space=self.space, dim=self.dim)
        self.index.init_index(max_elements=len(self.paths), ef_construction=200, M=16)
        self.index.add_items(vectors, ids=np.arange(len(self.paths)))
        self.index.set_ef(50)

    def save(self, index_path: str, metadata_path: str = None):
        if self.index is None:
            raise RuntimeError("Index has not been built yet.")

        self.index.save_index(index_path)

        metadata = {
            "paths": [str(p) for p in self.paths],
            "dim": self.dim,
            "space": self.space,
        }

        metadata_path = metadata_path or f"{index_path}.meta"

        with open(metadata_path, "wb") as f:
            pickle.dump(metadata, f)

    def load(self, index_path: str, metadata_path: str = None):
        metadata_path = metadata_path or f"{index_path}.meta"

        with open(metadata_path, "rb") as f:
            metadata = pickle.load(f)

        self.paths = metadata["paths"]
        self.dim = metadata["dim"]
        self.space = metadata["space"]

        self.index = hnswlib.Index(space=self.space, dim=self.dim)
        self.index.load_index(index_path)

    def query(self, image_path: str, top_k: int = 5):
        if self.index is None:
            raise RuntimeError("Index has not been built yet.")

        q = self.embed_image(image_path).reshape(1, -1)
        labels, distances = self.index.knn_query(q, k=top_k)

        return [
            {
                "path": str(self.paths[idx]),
                "distance": float(dist),
                "similarity": float(1 - dist),
            }
            for idx, dist in zip(labels[0], distances[0])
        ]
