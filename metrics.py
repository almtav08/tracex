import json
import numpy as np


def get_total_items(item_maps_list):
    """
    Calcula el número total de items únicos a partir de una lista de mapas
    de relaciones (como prereq_map, revisit_map).
    """
    total_items_set = set()
    for item_map in item_maps_list:
        for key, values in item_map.items():
            try:
                total_items_set.add(int(key))
            except ValueError:
                pass  # Ignorar si la clave no es convertible a int
            for val in values:
                try:
                    total_items_set.add(int(val))
                except ValueError:
                    pass  # Ignorar si el valor no es convertible

    return len(total_items_set)


def calculate_path_metrics_from_maps(
    path, prereq_map, revisit_map, total_resources, popularity_map, steps
):
    """
    Calcula métricas clave para una sola secuencia (lista) de items,
    utilizando mapas de prerrequisitos y revisitas.

    Args:
        path (list): La secuencia ordenada de items (nodos) visitados.
                     Ej: [101, 102, 103, 102]
        prereq_map (dict): Mapa de prerrequisitos {item_A: [item_B, ...]}
                           donde A es prerrequisito de B.
        revisit_map (dict): Mapa de revisitas {item_A: [item_B, ...]}
                            donde B es una revisita/remedial para A.
        total_resources (int): El número total de recursos únicos en el
                               currículo para 'coverage_ratio'.

    Returns:
        dict: Un diccionario con las métricas calculadas.
    """

    unique_resources_visited = len(set(path))
    coverage_ratio = (
        unique_resources_visited / total_resources if total_resources > 0 else 0.0
    )

    total_trans = max(len(path) - 1, 0)

    path_length = len(
        path[-steps:]
    )  # Considerar solo los últimos 'steps' items para novedad
    novelty = 0.0
    if path_length > 0:
        novelty_sum = 0
        for item in path[-steps:]:
            try:
                item_id = int(item)
                # Obtener el score de popularidad (default a 0 si no está en el mapa)
                pop_score = popularity_map.get(item_id, 0.0)
                novelty_sum += 1 - pop_score
            except (ValueError, TypeError):
                continue  # Ignorar items no válidos
        novelty = novelty_sum / path_length

    # Si no hay transiciones (path de 0 o 1 item), las demás métricas son 0
    if total_trans == 0:
        return {
            "progress_ratio": 0.0,
            "backward_prereq_ratio": 0.0,
            "revisit_ratio": 0.0,
            "frac_allowed_edges": 0.0,
            "coverage_ratio": coverage_ratio,
        }

    # --- Inicializar contadores ---
    forward_moves = 0
    backward_prereq_moves = 0
    revisit_moves = 0

    # --- 2. Calcular Ratios de Movimiento ---
    for i in range(total_trans):
        try:
            # Convertimos a int para asegurar la búsqueda en los mapas
            item_A = int(path[i])  # Clic anterior
            item_B = int(path[i + 1])  # Clic actual
        except (ValueError, TypeError):
            continue  # Ignorar si un item no es convertible (ej. None, "inicio")

        if item_A == item_B:
            continue  # Ignorar auto-loops

        # Comprobamos movimiento de PROGRESO (item_A es prerequisito de item_B)
        # Nota: Los mapas deben usar keys de tipo INT
        if item_B in prereq_map.get(item_A, []):
            forward_moves += 1

        # Comprobamos movimiento de RETROCESO (item_B es prerequisito de item_A)
        elif item_A in prereq_map.get(item_B, []):
            backward_prereq_moves += 1

        # Comprobamos movimiento de REVISITA (item_B está en la lista de revisita de item_A)
        elif item_B in revisit_map.get(item_A, []):
            revisit_moves += 1

    # Calcular ratios finales
    progress_ratio = forward_moves / total_trans
    backward_prereq_ratio = backward_prereq_moves / total_trans
    revisit_ratio = revisit_moves / total_trans

    allowed_moves = forward_moves + revisit_moves
    frac_allowed_edges = allowed_moves / total_trans

    return {
        "progress_ratio": progress_ratio,
        "backward_prereq_ratio": backward_prereq_ratio,
        "revisit_ratio": revisit_ratio,
        "coverage_ratio": coverage_ratio,
        "novelty": novelty,
        "frac_allowed_edges": frac_allowed_edges,
    }
