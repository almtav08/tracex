import json
import random
import torch
import numpy as np
import pandas as pd

from tracerec.algorithms.graph_based.rotate import RotatE
from tracerec.data.paths.path_manager import PathManager
from tracerec.algorithms.sequential_based.caser import CaserEncoder
from tracerec.losses.supcon import SupConLoss
from sklearn.model_selection import StratifiedKFold

from knowledge_recommender import KnowledgeRecommender
from metrics import calculate_path_metrics_from_maps
from rank_fusion import reciprocal_rank_fusion, cascade_filtering
from recommend import apk, calc_recommendations, hit_ratio, mean_reciprocal_rank, ndcgk


with open("database/paths.json", "r") as f:
    paths = json.load(f)
with open("database/grades.json", "r") as f:
    grades = json.load(f)
with open("database/forward_graph.json", "r") as f:
    rel1 = json.load(f)
with open("database/remedial_graph.json", "r") as f:
    rel2 = json.load(f)
rel1 = {int(k): v for k, v in rel1.items()}
rel2 = {int(k): v for k, v in rel2.items()}

paths = {int(k): v for k, v in paths.items()}
# grades = [0 if g == "Fail" else 1 for g in grades.values()]

graph_embeder: RotatE = torch.load("./states/know.pth", weights_only=False)
graph_embeder.eval()

know_recom = KnowledgeRecommender(
    checkpoint="states/know.pth", resources_path="database/resources.json"
)

max_seq_len = 225

student_ids = list(paths.keys())
student_labels = [0 if grades[str(uid)] == "Fail" else 1 for uid in student_ids]

n_folds = 5
skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

fold_map = []
fold_ndcg = []
fold_hr = []
fold_mrr = []
fold_coverage_ratios = []
fold_backward_ratios = []
fold_repeat_ratios = []
fold_progress_ratios = []
fold_frac_allowed_edges = []
fold_novelty = []

for fold, (train_idx_loc, test_idx_loc) in enumerate(
    skf.split(student_ids, student_labels)
):
    print(f"Procesando Fold {fold + 1}/{n_folds}...")

    train_keys = [student_ids[i] for i in train_idx_loc]
    test_keys = [student_ids[i] for i in test_idx_loc]

    train_path_manager = PathManager(
        {i: paths[k] for i, k in enumerate(train_keys)},
        [student_labels[k] for k in train_keys],
        max_seq_len,
        graph_embeder,
    )

    test_path_manager = PathManager(
        {i: paths[k] for i, k in enumerate(test_keys)},
        [student_labels[k] for k in test_keys],
        max_seq_len,
        graph_embeder,
    )

    train_x, train_y, train_masks, _, _, _ = train_path_manager.split(train_ratio=1.0, device="cuda", relation_ratio=True, random_state=42)
    test_x, test_y, test_masks, _, _, _ = test_path_manager.split(train_ratio=1.0, device="cuda", relation_ratio=True, random_state=42)

    caser = CaserEncoder(
        embedding_dim=graph_embeder.embedding_dim,
        max_seq_length=max_seq_len,
        num_vert_filters=8,
        num_hori_filters=2,
        hori_filter_sizes=(2, 3, 4),
        device="cuda",
    )

    caser.compile(optimizer=torch.optim.Adagrad, criterion=SupConLoss())

    caser.fit(
        train_x,
        train_y,
        train_masks,
        num_epochs=500,
        batch_size=4,
        lr=1e-06,
        verbose=False,
    )

    caser.eval()

    train_embeddings_pass = []
    train_embeddings_fail = []

    with torch.no_grad():
        user_embeddings = {}
        user_paths = {}

        for idx in train_path_manager.train_indexes:
            if student_labels[train_keys[idx]] == 0:
                continue
            data = train_path_manager.paths[idx]
            mask = train_path_manager.attention_mask[idx]

            emb = caser(
                data.unsqueeze(0).to(device="cuda"),
                mask.unsqueeze(0).to(device="cuda"),
            )
            user_embeddings[idx] = emb.squeeze(0).cpu().detach()
            user_paths[idx] = paths[train_keys[idx]]

        popularity_map = {}
        for idx, path in user_paths.items():
            for item in path:
                if item not in popularity_map:
                    popularity_map[item] = 0
                popularity_map[item] += 1

        max_popularity = max(popularity_map.values())
        for item in popularity_map:
            popularity_map[item] /= max_popularity

        for i in range(1, len(popularity_map) + 1):
            if i not in popularity_map:
                popularity_map[i] = 0.0

        all_map = []
        all_ndcg = []
        all_hr = []
        all_mrr = []
        coverage_ratios = []
        backward_ratios = []
        repeat_ratios = []
        progress_ratios = []
        frac_allowed_edges = []
        novelty = []
        top = 10

        aux_paths = {}
        aux_grades = []
        for idx in test_path_manager.train_indexes:
            n_interactions = (
                test_path_manager.attention_mask[idx] == 0
            ).sum().item() // 2
            aux_paths[idx] = paths[test_keys[idx]][:n_interactions]
            aux_grades.append(student_labels[test_keys[idx]])
        aux_path_manager = PathManager(
            aux_paths, aux_grades, max_seq_len, graph_embeder
        )

        for idx, path in aux_path_manager.paths.items():
            data = path
            n_interactions = (aux_path_manager.attention_mask[idx] == 0).sum().item()
            target_emb = (
                caser(
                    data.unsqueeze(0).to(device="cuda"),
                    aux_path_manager.attention_mask[idx].unsqueeze(0).to(device="cuda"),
                )
                .squeeze(0)
                .cpu()
                .detach()
            )
            target_path = paths[test_keys[idx]][:n_interactions]

            if (
                student_labels[test_keys[idx]] == 0
            ):  # If the grade is Fail, we do not calculate metrics, just the coverage ratio
                steps = 3
                coverage_ratios_rec = []
                backward_ratios_rec = []
                repeat_ratios_rec = []
                progress_ratios_rec = []
                frac_allowed_edges_rec = []
                novelty_rec = []

                # Generar todas las combinaciones posibles de recomendaciones para n pasos
                def generate_coverage_ratios(current_path, remaining_steps, emb, is_pass):
                    if remaining_steps == 0:
                        # Calcular coverage ratio para el path actual
                        metrics = calculate_path_metrics_from_maps(
                            current_path, rel1, rel2, 120, popularity_map, steps
                        )
                        coverage_ratios_rec.append(metrics["coverage_ratio"])
                        backward_ratios_rec.append(metrics["backward_prereq_ratio"])
                        repeat_ratios_rec.append(metrics["revisit_ratio"])
                        progress_ratios_rec.append(metrics["progress_ratio"])
                        frac_allowed_edges_rec.append(metrics["frac_allowed_edges"])
                        novelty_rec.append(metrics["novelty"])
                        return

                    # Obtener recomendaciones para el path actual
                    collab_recoms = calc_recommendations(
                        user_embeddings, emb, user_paths, current_path, top=top
                    )

                    know_recoms = know_recom.recommend(
                        item_id=current_path[-1], is_pass=is_pass, top_k=top
                    )

                    recommendations = reciprocal_rank_fusion(
                        [collab_recoms, know_recoms], top
                    )

                    # recommendations = cascade_filtering(
                    #     collab_recoms, know_recoms, limit=top
                    # )

                    # Para cada recomendación, continuar recursivamente
                    for rec in recommendations:
                        new_path = current_path + [rec]
                        # Recalcular embedding con el nuevo path
                        if len(new_path) <= max_seq_len:
                            # Crear tensor del nuevo path
                            new_data = torch.zeros(max_seq_len, dtype=torch.long)
                            new_data[: len(new_path)] = torch.tensor(
                                new_path[:max_seq_len]
                            )
                            new_data_emb = graph_embeder.transform(new_data).squeeze(0)
                            new_mask = torch.ones(max_seq_len, dtype=torch.long)
                            new_mask[: len(new_path)] = 0

                            # Calcular nuevo embedding
                            new_emb = caser(
                                new_data_emb.unsqueeze(0).to(device="cuda"),
                                new_mask.unsqueeze(0).to(device="cuda"),
                            )
                            new_emb = new_emb.squeeze(0).cpu().detach()

                            new_is_pass = bool(random.getrandbits(1))

                            generate_coverage_ratios(
                                new_path, remaining_steps - 1, new_emb, new_is_pass
                            )

                last_item = target_path[-1]
                next_item_original = paths[test_keys[idx]][n_interactions]

                is_pass = True
                if next_item_original in rel2.get(last_item, []):
                    is_pass = False

                # Iniciar la generación recursiva
                generate_coverage_ratios(target_path, steps, target_emb, is_pass)

                # Calcular coverage ratio original
                metrics = calculate_path_metrics_from_maps(
                    paths[test_keys[idx]][: n_interactions + steps],
                    rel1,
                    rel2,
                    120,
                    popularity_map,
                    steps,
                )

                coverage_ratios.append(
                    np.mean(coverage_ratios_rec) - metrics["coverage_ratio"]
                )
                backward_ratios.append(
                    np.mean(backward_ratios_rec) - metrics["backward_prereq_ratio"]
                )
                repeat_ratios.append(
                    np.mean(repeat_ratios_rec) - metrics["revisit_ratio"]
                )
                progress_ratios.append(
                    np.mean(progress_ratios_rec) - metrics["progress_ratio"]
                )
                frac_allowed_edges.append(
                    np.mean(frac_allowed_edges_rec) - metrics["frac_allowed_edges"]
                )
                novelty.append(np.mean(novelty_rec) - metrics["novelty"])
            else:
                Y_true = paths[test_keys[idx]][n_interactions:]

                collab_recoms = calc_recommendations(
                    user_embeddings, target_emb, user_paths, target_path, top=top
                )

                last_item = target_path[-1]
                next_item_original = paths[test_keys[idx]][n_interactions]

                is_pass = True
                if next_item_original in rel2.get(last_item, []):
                    is_pass = False

                know_recoms = know_recom.recommend(
                    item_id=last_item, is_pass=is_pass, top_k=top
                )

                recommendations = reciprocal_rank_fusion(
                    [collab_recoms, know_recoms], top
                )

                # recommendations = cascade_filtering(
                #     collab_recoms, know_recoms, limit=top
                # )

                true_set = Y_true[: (n_interactions // 5)]

                all_map.append(apk(true_set, recommendations, k=top))
                all_ndcg.append(ndcgk(true_set, recommendations, k=top))
                all_hr.append(hit_ratio(true_set, recommendations, k=top))
                all_mrr.append(mean_reciprocal_rank(true_set, recommendations, k=top))

        mean_map = np.mean(all_map)
        mean_ndcg = np.mean(all_ndcg)
        mean_hr = np.mean(all_hr)
        mean_mrr = np.mean(all_mrr)
        mean_coverage_ratios = np.mean(coverage_ratios)
        mean_backward_ratios = np.mean(backward_ratios)
        mean_repeat_ratios = np.mean(repeat_ratios)
        mean_progress_ratios = np.mean(progress_ratios)
        mean_frac_allowed_edges = np.mean(frac_allowed_edges)
        mean_novelty = np.mean(novelty)

        fold_map.append(mean_map)
        fold_ndcg.append(mean_ndcg)
        fold_hr.append(mean_hr)
        fold_mrr.append(mean_mrr)
        fold_coverage_ratios.append(mean_coverage_ratios)
        fold_backward_ratios.append(mean_backward_ratios)
        fold_repeat_ratios.append(mean_repeat_ratios)
        fold_progress_ratios.append(mean_progress_ratios)
        fold_frac_allowed_edges.append(mean_frac_allowed_edges)
        fold_novelty.append(mean_novelty)

torch.save(caser, "states/caser.pth")

    # Print results
print(
    {
        "mean_map": np.mean(fold_map),
        "mean_ndcg": np.mean(fold_ndcg),
        "mean_hr": np.mean(fold_hr),
        "mean_mrr": np.mean(fold_mrr),
        "mean_coverage_ratio": np.mean(fold_coverage_ratios),
        "mean_backward_ratio": np.mean(fold_backward_ratios),
        "mean_repeat_ratio": np.mean(fold_repeat_ratios),
        "mean_progress_ratio": np.mean(fold_progress_ratios),
        "mean_frac_allowed_edges": np.mean(fold_frac_allowed_edges),
        "mean_novelty": np.mean(fold_novelty),
    }
)
