import json
import uuid
from datetime import datetime, timezone

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from backend.config import (
    EMBED_DIM,
    EPISODES_PATH,
    FAISS_INDEX_PATH,
    RRF_K,
    TOP_K,
)
from backend import ollama_client


class EpisodicStore:
    def __init__(self):
        self.episodes: list[dict] = []
        self.index: faiss.IndexFlatIP = faiss.IndexFlatIP(EMBED_DIM)
        self.bm25: BM25Okapi | None = None

    def load(self):
        if EPISODES_PATH.exists():
            with open(EPISODES_PATH) as f:
                self.episodes = json.load(f)

        if FAISS_INDEX_PATH.exists():
            self.index = faiss.read_index(str(FAISS_INDEX_PATH))

        self._rebuild_bm25()

    def save(self):
        with open(EPISODES_PATH, "w") as f:
            json.dump(self.episodes, f, indent=2)
        faiss.write_index(self.index, str(FAISS_INDEX_PATH))

    def _rebuild_bm25(self):
        active = [ep for ep in self.episodes if not ep.get("suppressed")]
        if active:
            tokenized = [ep["content"].lower().split() for ep in active]
            self.bm25 = BM25Okapi(tokenized)
        else:
            self.bm25 = None

    async def add_episode(self, role: str, content: str) -> dict:
        embedding = await ollama_client.embed(content)
        vec = np.array([embedding], dtype=np.float32)
        faiss.normalize_L2(vec)

        episode = {
            "id": str(uuid.uuid4()),
            "role": role,
            "content": content,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "suppressed": False,
        }

        self.episodes.append(episode)
        self.index.add(vec)
        self._rebuild_bm25()
        self.save()
        return episode

    async def search(self, query: str, top_k: int = TOP_K) -> list[dict]:
        active_indices = [
            i for i, ep in enumerate(self.episodes) if not ep.get("suppressed")
        ]
        if not active_indices:
            return []

        # FAISS dense search over all vectors, then filter
        query_vec = np.array([await ollama_client.embed(query)], dtype=np.float32)
        faiss.normalize_L2(query_vec)
        n_search = min(self.index.ntotal, top_k * 3)
        scores, indices = self.index.search(query_vec, n_search)

        faiss_ranking = {}
        rank = 0
        for idx, score in zip(indices[0], scores[0]):
            if idx == -1:
                continue
            if idx in active_indices and not self.episodes[idx].get("suppressed"):
                faiss_ranking[idx] = rank
                rank += 1

        # BM25 sparse search over active episodes only
        bm25_ranking = {}
        if self.bm25:
            tokenized_query = query.lower().split()
            bm25_scores = self.bm25.get_scores(tokenized_query)
            sorted_bm25 = sorted(enumerate(bm25_scores), key=lambda x: -x[1])
            for rank, (local_idx, _score) in enumerate(sorted_bm25[:top_k * 3]):
                global_idx = active_indices[local_idx]
                bm25_ranking[global_idx] = rank

        # Reciprocal Rank Fusion
        all_indices = set(faiss_ranking.keys()) | set(bm25_ranking.keys())
        fused = []
        for idx in all_indices:
            score = 0.0
            if idx in faiss_ranking:
                score += 1.0 / (RRF_K + faiss_ranking[idx])
            if idx in bm25_ranking:
                score += 1.0 / (RRF_K + bm25_ranking[idx])
            fused.append((idx, score))

        fused.sort(key=lambda x: -x[1])
        return [self.episodes[idx] for idx, _ in fused[:top_k]]

    def list_episodes(self, include_suppressed: bool = False) -> list[dict]:
        episodes = self.episodes if include_suppressed else [
            ep for ep in self.episodes if not ep.get("suppressed")
        ]
        return list(reversed(episodes))


store = EpisodicStore()
