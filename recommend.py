from collections import defaultdict
import torch
import numpy as np


def torch_cosine_similarity(embedding1, embedding2):
    dot_product = torch.dot(embedding1, embedding2)
    norm_embedding1 = torch.linalg.norm(embedding1)
    norm_embedding2 = torch.linalg.norm(embedding2)
    similarity = dot_product / (norm_embedding1 * norm_embedding2)
    return similarity.cpu().numpy()[()]


def calc_recommendations(
    user_embs: dict,
    target_emb: torch.Tensor,
    user_id: int,
    paths: dict,
    target_path: list,
    top: int,
    similarity_exponent: float = 1.0,
):
    scores = []
    for user, user_emb in user_embs.items():
        if user == user_id:
            continue
        score = torch_cosine_similarity(target_emb, user_emb)
        scores.append((user, score))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    similar_users = [(user, score) for user, score in scores]

    target_item = target_path[-1]
    recommendations = defaultdict(float)
    max_preference = 0

    for neig_user, score in similar_users[: len(similar_users) // 2]:
        weighted_similarity = score**similarity_exponent
        # Calculate the resource path for the neighbor user
        neig_path = []
        for resource in paths[str(neig_user)]:
            if len(neig_path) == 0 or neig_path[-1] != resource:
                neig_path.append(resource)

        # Obtain the ocurrence of the last item of the target user, if the item is not found, set the starting # index to 0
        last_item_idx = (
            neig_path.index(target_item) + 1 if target_item in neig_path else 0
        )

        # Iterate over the neighbor's path starting from the index after the last item
        for idx in range(last_item_idx, len(neig_path)):
            item_id = neig_path[idx]
            # The score is incremented by the inverse of the index + 1 to prioritize earlier items
            recommendations[item_id] += weighted_similarity * (1 / (idx + 1))
            # Update the maximum preference score if the current item's score is higher
            max_preference = max(max_preference, recommendations[item_id])

    # Normalize the recommendation scores by dividing by the maximum preference score
    for item in recommendations:
        recommendations[item] /= max_preference

    # If the item is already in the target user path it is removed
    for item in target_path:
        recommendations.pop(item, None)

    recommendations_s = sorted(
        recommendations.items(), key=lambda x: x[1], reverse=True
    )[:top]
    # Return only the item keys (ordered by their scores)
    return [item for item, _ in recommendations_s]


def apk(y_true, y_pred, k=10):
    """Average Precision at K"""
    if len(y_pred) > k:
        y_pred = y_pred[:k]

    score = 0.0
    hits = 0.0
    for i, p in enumerate(y_pred):
        if p in y_true:
            hits += 1
            score += hits / (i + 1.0)
    return score / min(len(y_true), k) if y_true else 0.0


def ndcgk(y_true, y_pred, k=10):
    """Normalized DCG at K"""
    if len(y_pred) > k:
        y_pred = y_pred[:k]

    dcg = 0.0
    for i, p in enumerate(y_pred):
        if p in y_true:
            dcg += 1.0 / np.log2(i + 2)

    # Ideal DCG
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(y_true), k)))
    return dcg / idcg if idcg > 0 else 0.0


def hit_ratio(y_true, y_pred, k=10):
    """Hit Ratio at K"""
    if len(y_pred) > k:
        y_pred = y_pred[:k]
    return 1.0 if any(p in y_true for p in y_pred) else 0.0


def mean_reciprocal_rank(y_true, y_pred, k=10):
    """
    Compute Reciprocal Rank for a single user using predicted ranking.
    y_true: set de ítems relevantes
    y_pred: lista ordenada de ítems recomendados
    k: máximo cutoff
    """
    if len(y_pred) > k:
        y_pred = y_pred[:k]

    for i, p in enumerate(y_pred):
        if p in y_true:
            return 1.0 / (i + 1)  # posición del primer acierto
    return 0.0  # ningún acierto en top-k
