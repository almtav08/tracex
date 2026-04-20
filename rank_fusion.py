from collections import defaultdict
from typing import List, Any


def reciprocal_rank_fusion(
    ranked_lists: List[List[Any]], limit: int = 10, c: int = 60
) -> List[Any]:
    """
    Perform Reciprocal Rank Fusion on multiple ranked lists.

    Parameters:
    ranked_lists: A list of lists, where each sublist contains document IDs in ranked order.
    limit: The number of top documents to consider from each list (cutoff).
    c: The constant used in the RRF formula (usually 60).

    Returns:
    A single fused ranked list of document IDs.
    """
    score_dict = defaultdict(float)

    for current_list in ranked_lists:
        # Iteramos solo hasta el límite definido
        for rank, doc_id in enumerate(current_list[:limit], start=1):
            # Fórmula: 1 / (constante + ranking)
            score_dict[doc_id] += 1 / (c + rank)

    # Ordenar por puntaje descendente
    fused_ranking = sorted(score_dict.items(), key=lambda item: item[1], reverse=True)

    # Extraer solo los IDs
    return [doc_id for doc_id, score in fused_ranking]


def cascade_filtering(
    primary_list: List[Any], secondary_list: List[Any], limit: int = 10
) -> List[Any]:
    """
    Realiza un filtrado en cascada (Re-ranking).

    Lógica:
    1. Se toman los mejores 'limit' candidatos de la primary_list (Candidatos).
    2. Se reordenan estos candidatos según su aparición en la secondary_list (Prioridad).
    3. Los elementos que estaban en la primary pero NO en la secondary se añaden al final
       (para no perder recomendaciones).

    Parameters:
    primary_list: La lista que define el "Pool" de candidatos (ej. Deep Learning).
    secondary_list: La lista que define el "Orden" preferido (ej. Grafo de Conocimiento).
    limit: Número de candidatos a extraer del modelo primario.

    Returns:
    Lista reordenada.
    """
    # 1. Definir el pool de candidatos (top K del modelo primario)
    candidates = set(primary_list[:limit])

    final_ranking = []

    # 2. Fase de Reordenamiento:
    # Recorremos la lista secundaria (prioridad). Si un elemento de la secundaria
    # está en nuestros candidatos, lo agregamos primero.
    for item in secondary_list:
        if item in candidates:
            final_ranking.append(item)
            candidates.remove(item)  # Lo sacamos del set para no duplicar

    # 3. Fase de Relleno (Fallback):
    # Si quedan candidatos que el modelo secundario no mencionó,
    # los agregamos al final en su orden original relativo (del primario).
    # Esto es crucial para mantener la "novedad" si el grafo es muy estricto.
    for item in primary_list[:limit]:
        if item in candidates:
            final_ranking.append(item)

    return final_ranking
