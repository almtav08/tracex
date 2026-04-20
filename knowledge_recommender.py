import torch
import json

from tracerec.algorithms.graph_based.rotate import RotatE


class KnowledgeRecommender:
    def __init__(self, checkpoint: str, resources_path: str) -> None:
        self.embedder: RotatE = torch.load(checkpoint, weights_only=False)
        self.embedder.eval()
        self.embedder.requires_grad_(False)
        with open(resources_path, "r") as f:
            resources = json.load(f)
        self.resources = [res["recid"] for res in resources]

    def _prepare_triples_tensor(self, item_id: int, is_pass: bool) -> torch.Tensor:
        num_resources = len(self.resources)
        relation_idx = 0 if is_pass else 1
        triples = []
        for res_idx in range(num_resources):
            if res_idx != item_id:
                triples.append([item_id, relation_idx, res_idx])
        return torch.tensor(triples, dtype=torch.long)
    
    def get_embedder(self) -> RotatE:
        return self.embedder

    def recommend(self, item_id: int, is_pass: bool, top_k: int = 10) -> list[int]:
        triples_tensor = self._prepare_triples_tensor(item_id, is_pass)
        
        scores = self.embedder(triples_tensor).cpu().detach().numpy()

        top_k_indices = scores.argsort()[:top_k]
        recommended_item_ids = [triples_tensor[i, 2].item() for i in top_k_indices]

        return recommended_item_ids
