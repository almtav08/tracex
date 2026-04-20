import torch
import json
import pandas as pd
from random import randint

from tracerec.algorithms.graph_based.rotate import RotatE
from tracerec.data.triples.triples_manager import TriplesManager
from tracerec.samplers.path_based_sampler import PathBasedNegativeSampler
from tracerec.metrics.map import mean_average_precision


def prepare_triples_tensor(item_id: int, is_pass: bool) -> torch.Tensor:
    num_resources = 122
    relation_idx = 0 if is_pass else 1
    triples = []
    for res_idx in range(num_resources):
        if res_idx != item_id:
            triples.append([item_id, relation_idx, res_idx])
    return torch.tensor(triples, dtype=torch.long)


def recommend(item_id: int, is_pass: bool, model, top_k: int = 10) -> list[int]:
    triples_tensor = prepare_triples_tensor(item_id, is_pass)
    scores = model(triples_tensor).cpu().detach().numpy()

    top_k_indices = scores.argsort()[:top_k]
    recommended_item_ids = [triples_tensor[i, 2].item() for i in top_k_indices]

    return recommended_item_ids


with open("database/forward_graph.json", "r") as f:
    forward = json.load(f)
with open("database/remedial_graph.json", "r") as f:
    backward = json.load(f)

triples = []
for head_str, tails in forward.items():
    head = int(head_str)
    for tail in tails:
        triples.append([head, 0, int(tail)])
for head_str, tails in backward.items():
    head = int(head_str)
    for tail in tails:
        triples.append([head, 1, int(tail)])

exprimets = pd.read_csv("testing/know.csv")

n_folds = 10

results = []
for index, row in exprimets.iterrows():

    maps = []

    for fold in range(n_folds):
        model = RotatE(
            num_entities=122,
            num_relations=2,
            embedding_dim=int(row["ed"]),
            device="cpu",
            norm=1,
        )
        model.compile(
            optimizer=torch.optim.Adam,
            criterion=torch.nn.MarginRankingLoss(margin=float(row["mg"])),
        )

        triples_manager = TriplesManager(triples)

        train_x, _, _, _ = triples_manager.split(
            train_ratio=1, relation_ratio=True, random_state=randint(0, 100), device="cpu"
        )

        sampler = PathBasedNegativeSampler(
            triples_manager,
            corruption_ratio=0,
            device="cpu",
            min_distance=2.0,
        )
        train_x_neg = sampler.sample(train_x, num_samples=1, random_state=42)

        # Fit the model
        model.fit(
            train_x,
            train_x_neg,
            num_epochs=200,
            batch_size=int(row["bs"]),
            lr=float(row["lr"]),
            verbose=False,
        )

        model.eval()

        y_pred = []
        y_true = []

        for i in list(forward.keys()):
            recs = recommend(item_id=int(i), is_pass=True, model=model, top_k=7)
            y_pred.append(recs)
            trues = [int(tail) for tail in forward.get(str(i), [])[:7]]
            y_true.append(trues)

        for i in list(backward.keys()):
            recs = recommend(item_id=int(i), is_pass=False, model=model, top_k=7)
            y_pred.append(recs)
            trues = [int(tail) for tail in backward.get(str(i), [])[:7]]
            y_true.append(trues)

        map_score = mean_average_precision(y_true, y_pred)
        maps.append(map_score)

    avg_map = sum(maps) / n_folds
    results.append(
        {
            "lr": row["lr"],
            "ed": row["ed"],
            "mg": row["mg"],
            "bs": row["bs"],
            "map": avg_map,
        }
    )
    print(
        f"LR: {row['lr']}, ED: {row['ed']}, MG: {row['mg']}, BS: {row['bs']} => MAP: {avg_map}"
    )

results_df = pd.DataFrame(results)
results_df.to_csv("testing/know_results.csv", index=False)