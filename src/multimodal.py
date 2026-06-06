"""Chinese-CLIP 多模态检索 — 仅负责跨模态（至少一端是图片）.

    from src.multimodal import MultimodalRetriever

    mr = MultimodalRetriever()
    mr.build()                              # 首次运行：构建索引

    mr.search_images("游泳池干净吗")          # 文本 → 图片
    mr.search_images_batch(["早餐","泳池"])   #   批量版（一次 forward）
    mr.search_by_image("img.jpg")            # 图片 → 文本
    mr.search_by_image_batch(["a.jpg","b.jpg"])  #   批量版
    mr.stats                                 # {'images': 50, 'texts': 200, ...}
"""
import os, json, warnings, threading
from io import BytesIO
from typing import Union

import numpy as np
import pandas as pd
import requests
import torch
from PIL import Image

warnings.filterwarnings("ignore")

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; HotelReview/1.0)"}


class MultimodalRetriever:
    """中文多模态检索引擎 — 仅跨模态（文本→图片 / 图片→文本）.

    search_images() 和 search_by_image() 支持并发调用，build() 需串行.
    """

    def __init__(self, device: str = "cpu"):
        self.device = device
        self._model = None
        self._processor = None
        self._chroma = None
        self._comment_df = None
        self._lock = threading.Lock()

    # ── lazy load (thread-safe) ──
    @property
    def model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    self._load_model()
        return self._model

    def _load_model(self):
        from transformers import ChineseCLIPModel, ChineseCLIPProcessor
        print("Loading Chinese-CLIP...")
        self._model = ChineseCLIPModel.from_pretrained(
            "OFA-Sys/chinese-clip-vit-base-patch16"
        ).eval().to(self.device)
        self._processor = ChineseCLIPProcessor.from_pretrained(
            "OFA-Sys/chinese-clip-vit-base-patch16"
        )

    @property
    def processor(self):
        if self._processor is None:
            _ = self.model
        return self._processor

    @property
    def chroma(self):
        if self._chroma is None:
            with self._lock:
                if self._chroma is None:
                    import chromadb
                    self._chroma = chromadb.PersistentClient(path="./data/vectors")
        return self._chroma

    @property
    def comments(self) -> pd.DataFrame:
        if self._comment_df is None:
            self._comment_df = pd.read_parquet("data/hotel_reviews_table.parquet")
        return self._comment_df

    # ── embedding ──
    def _embed_text(self, texts: list[str]) -> np.ndarray:
        inputs = self.processor(
            text=texts, return_tensors="pt", padding=True, truncation=True, max_length=77
        ).to(self.device)
        with torch.no_grad():
            feat = self.model.get_text_features(**inputs)
        if hasattr(feat, "pooler_output"):
            feat = feat.pooler_output
        feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat.cpu().numpy().astype(np.float32)

    def _embed_image(self, image: Image.Image) -> np.ndarray:
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            feat = self.model.get_image_features(**inputs)
        if hasattr(feat, "pooler_output"):
            feat = feat.pooler_output
        feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat.squeeze().cpu().numpy().astype(np.float32)

    def _load_image(self, source: Union[str, Image.Image]) -> Image.Image:
        if isinstance(source, Image.Image):
            return source.convert("RGB")
        if source.startswith(("http://", "https://")):
            resp = requests.get(source, timeout=10, headers=HEADERS)
            resp.raise_for_status()
            return Image.open(BytesIO(resp.content)).convert("RGB")
        return Image.open(source).convert("RGB")

    # ── build ──
    def build(self, data_dir: str = "data", image_limit: int = 50, text_limit: int = 300):
        """构建/重建多模态索引."""
        os.makedirs(data_dir, exist_ok=True)
        image_dir = os.path.join(data_dir, "images")
        os.makedirs(image_dir, exist_ok=True)
        df = self.comments

        # image index
        print(f"Indexing images (limit={image_limit})...")
        img_embs, img_meta, img_ids = [], [], []
        for idx, row in df.head(image_limit).iterrows():
            try:
                urls = json.loads(row["images"])
                if not urls:
                    continue
                resp = requests.get(urls[0], timeout=10, headers=HEADERS)
                if resp.status_code != 200:
                    continue
                img = Image.open(BytesIO(resp.content)).convert("RGB")
                img_id = f"img_{idx}"
                img.save(os.path.join(image_dir, f"{img_id}.jpg"), quality=85)
                emb = self._embed_image(img)
                img_embs.append(emb.tolist())
                img_meta.append({
                    "image_id": img_id,
                    "comment_id": str(row.get("_id", idx)),
                    "comment": str(row["comment"])[:200],
                    "score": float(row["score"]),
                    "room_type": str(row.get("fuzzy_room_type", "")),
                })
                img_ids.append(img_id)
            except Exception:
                continue

        img_coll = self.chroma.get_or_create_collection(
            "hotel_images", metadata={"hnsw:space": "cosine"}
        )
        if img_embs:
            img_coll.upsert(
                ids=img_ids, embeddings=img_embs, metadatas=img_meta,
                documents=[m["comment"] for m in img_meta],
            )
        print(f"  Images: {len(img_embs)}")

        # text index (for image→text search) — batched
        print(f"Indexing texts (limit={text_limit})...")
        batch_texts, batch_meta, batch_ids = [], [], []
        txt_embs_all, txt_meta_all, txt_ids_all = [], [], []
        batch_size = 32

        for idx, row in df.head(text_limit).iterrows():
            comment = str(row["comment"])[:300]
            if not comment.strip():
                continue
            batch_texts.append(comment)
            batch_meta.append({
                "comment_id": str(row.get("_id", idx)),
                "content": comment,
                "score": float(row["score"]),
                "publish_date": str(row.get("publish_date", "")),
                "room_type": str(row.get("fuzzy_room_type", "")),
            })
            batch_ids.append(str(row.get("_id", idx)))
            if len(batch_texts) >= batch_size:
                embs = self._embed_text(batch_texts)
                txt_embs_all.extend(embs.tolist())
                txt_meta_all.extend(batch_meta)
                txt_ids_all.extend(batch_ids)
                batch_texts, batch_meta, batch_ids = [], [], []
        # remaining
        if batch_texts:
            embs = self._embed_text(batch_texts)
            txt_embs_all.extend(embs.tolist())
            txt_meta_all.extend(batch_meta)
            txt_ids_all.extend(batch_ids)

        txt_coll = self.chroma.get_or_create_collection(
            "hotel_comments", metadata={"hnsw:space": "cosine"}
        )
        if txt_embs_all:
            txt_coll.upsert(
                ids=txt_ids_all, embeddings=txt_embs_all, metadatas=txt_meta_all,
                documents=[m["content"] for m in txt_meta_all],
            )
        print(f"  Texts: {len(txt_embs_all)}")
        print("Build complete.")

    # ── search ──
    def _dump(self, results, top_k: int) -> list[dict]:
        out = []
        if not results["ids"] or not results["ids"][0]:
            return out
        for i in range(min(top_k, len(results["ids"][0]))):
            sim = max(0.0, 1.0 - results["distances"][0][i])
            meta = results["metadatas"][0][i] if results["metadatas"] else {}
            out.append({
                "rank": i + 1,
                "similarity": round(sim, 4),
                "comment": meta.get("comment") or meta.get("content", "")[:200],
                "score": meta.get("score"),
                "room_type": meta.get("room_type"),
                "image_id": meta.get("image_id"),
            })
        return out

    def search_images(self, query: str, top_k: int = 5) -> list[dict]:
        """文本 → 图片."""
        return self.search_images_batch([query], top_k)[0]

    def search_images_batch(self, queries: list[str], top_k: int = 5) -> list[list[dict]]:
        """文本 → 图片 (批量). 一次 forward 处理多个 query."""
        embs = self._embed_text(queries)
        coll = self.chroma.get_collection("hotel_images")
        return [
            self._dump(coll.query(query_embeddings=[e.tolist()], n_results=top_k), top_k)
            for e in embs
        ]

    def search_by_image(self, image: Union[str, Image.Image], top_k: int = 10) -> list[dict]:
        """图片 → 文本."""
        return self.search_by_image_batch([image], top_k)[0]

    def search_by_image_batch(self, images: list[Union[str, Image.Image]], top_k: int = 10) -> list[list[dict]]:
        """图片 → 文本 (批量). 一次 forward 处理多张图片."""
        imgs = [self._load_image(img) for img in images]
        # CLIP processor stacks images into a single batch tensor
        inputs = self.processor(images=imgs, return_tensors="pt").to(self.device)
        with torch.no_grad():
            feats = self.model.get_image_features(**inputs)
        if hasattr(feats, "pooler_output"):
            feats = feats.pooler_output
        feats = feats / feats.norm(dim=-1, keepdim=True)
        embs = feats.cpu().numpy().astype(np.float32)
        coll = self.chroma.get_collection("hotel_comments")
        return [
            self._dump(coll.query(query_embeddings=[e.tolist()], n_results=top_k), top_k)
            for e in embs
        ]

    @property
    def stats(self) -> dict:
        try:
            return {
                "images": self.chroma.get_collection("hotel_images").count(),
                "texts": self.chroma.get_collection("hotel_comments").count(),
                "comments_total": len(self.comments),
            }
        except Exception:
            return {"images": 0, "texts": 0, "comments_total": 0}


if __name__ == "__main__":
    mr = MultimodalRetriever()
    print(f"Stats: {mr.stats}")

    print("\n=== search_images('游泳池') ===")
    for r in mr.search_images("游泳池", top_k=3):
        print(f"  [{r['similarity']:.3f}] {r['comment'][:80]}...")

    print("\nDone.")
