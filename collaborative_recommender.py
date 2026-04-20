import torch
import json

from tracerec.algorithms.sequential_based.sequential_embedder import SequentialEmbedder
from tracerec.algorithms.graph_based.rotate import RotatE

from recommend import calc_recommendations


class CollaborativeRecommender:
    def __init__(self, checkpoint: str, users_path: str, grades_path: str, item_embedder: RotatE) -> None:
        self.embedder: SequentialEmbedder = torch.load(checkpoint, weights_only=False)
        self.embedder.eval()
        self.embedder.requires_grad_(False)
        with open(users_path, "r") as f:
            self.user_data = json.load(f)
        with open(grades_path, "r") as f:
            self.grades_data = json.load(f)

        self.item_embedder = item_embedder

        self._init_pass_user_embeddings()

    def _init_pass_user_embeddings(self):
        user_ids = [int(uid) for uid in self.user_data.keys() if self.grades_data[uid] == "Pass"]
        self.pass_user_embeddings = {}
        for uid in user_ids:
            user_sequence = self.user_data[str(uid)][-self.embedder.max_seq_length:]
            if len(user_sequence) < self.embedder.max_seq_length:
                user_sequence = user_sequence + [0] * (
                    self.embedder.max_seq_length - len(user_sequence)
                )
            user_tensor = self.item_embedder.transform(user_sequence).unsqueeze(0).to(self.embedder.device)
            with torch.no_grad():
                embedding = self.embedder(user_tensor).squeeze(0)
            self.pass_user_embeddings[uid] = embedding

    def embed_user(self, user_id: int) -> torch.Tensor:
        user_sequence = self.user_data[str(user_id)][-self.embedder.max_seq_length:]
        if len(user_sequence) < self.embedder.max_seq_length:
            user_sequence = user_sequence + [0] * (
                self.embedder.max_seq_length - len(user_sequence)
            )
        user_tensor = self.item_embedder.transform(user_sequence).unsqueeze(0).to(self.embedder.device)
        with torch.no_grad():
            embedding = self.embedder(user_tensor).squeeze(0)
        return embedding

    def recommend(self, user_id: int, top_k: int = 10) -> list[int]:
        recommendations = calc_recommendations(
            user_embs=self.pass_user_embeddings,
            target_emb=self.embed_user(user_id),
            user_id=user_id,
            paths=self.user_data,
            target_path=self.user_data[str(user_id)],
            top=top_k,
            similarity_exponent=1.0,
        )

        return recommendations
