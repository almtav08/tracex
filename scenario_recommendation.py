import json
from collaborative_recommender import CollaborativeRecommender
from content_agent import ContentAgent
from knowledge_recommender import KnowledgeRecommender
from llm_client import LLMClient
from nudge_agent import NudgeAgent
from recommender import RecommenderAgent


if __name__ == "__main__":

    with open("models/ideal_profile.json", "r") as f:
        IDEAL_PROFILE = json.load(f)

    with open("models/behavior.json", "r") as f:
        METRIC_BEHAVIOR = json.load(f)

    PROJECT_ID = ""
    REGION = "us-central1"

    ideal_user_profile = IDEAL_PROFILE.copy()

    llm_client = LLMClient(
        project_id=PROJECT_ID,
        location=REGION,
    )

    nudge_agent = NudgeAgent(
        ideal_profile=IDEAL_PROFILE,
        metric_behavior=METRIC_BEHAVIOR,
        llm_client=llm_client,
        tolerance_good=0.8,
        tolerance_bad=1.1,
    )

    know_recom = KnowledgeRecommender(
        checkpoint="states/know.pth", resources_path="database/resources.json"
    )

    collab_recom = CollaborativeRecommender(
        checkpoint="states/sasrec.pth",
        users_path="database/paths.json",
        grades_path="database/grades.json",
        item_embedder=know_recom.get_embedder(),
    )

    krag_agent = ContentAgent(
        forward_graph="database/forward_graph.json",
        remedial_graph="database/remedial_graph.json",
        content_data="database/content_data.json",
        llm_client=llm_client,
        knowledge_recommender=know_recom,
        collaborative_recommender=collab_recom,
    )

    recommender = RecommenderAgent(
        nudge_agent=nudge_agent,
        kgrag_agent=krag_agent,
        llm_client=llm_client,
    )

    results = {}

    print(f"\n--- Generating Recommendation for Scenario 1 - The ideal student ---")

    last_item = "54"
    last_item_name = "C6: El modo framebuffer de la NDS"

    user_profile = ideal_user_profile.copy()

    recommendation = recommender.recommend(
        user_profile=user_profile,
        last_visited_item=last_item,
        max_recommendations=2,
        last_item_name=last_item_name,
        user_id="48",
        is_pass=True,
        generate="both",
    )

    results["scenario_1"] = recommendation["message"]

    print(f"\n--- Generating Recommendation for Scenario 2 - The Procrastinator ---")

    last_item = "54"
    last_item_name = "C6: El modo framebuffer de la NDS"

    user_profile = ideal_user_profile.copy()
    user_profile["procrastination_ratio"] = 1.5

    recommendation = recommender.recommend(
        user_profile=user_profile,
        last_visited_item=last_item,
        max_recommendations=2,
        last_item_name=last_item_name,
        user_id="49",
        is_pass=True,
        generate="both",
    )

    results["scenario_2"] = recommendation["message"]

    print(f"\n--- Generating Recommendation for Scenario 3 - The confused ---")

    last_item = "55"
    last_item_name = "Notas: Insertar imágenes en modo framebuffer de la NDS"

    user_profile = ideal_user_profile.copy()
    user_profile["backward_prereq_ratio"] = 0.1

    recommendation = recommender.recommend(
        user_profile=user_profile,
        last_visited_item=last_item,
        max_recommendations=2,
        last_item_name=last_item_name,
        user_id="50",
        is_pass=False,
        generate="both",
    )

    results["scenario_3"] = recommendation["message"]

    print(f"\n--- Generating Recommendation for Scenario 4 - The weekend player ---")

    last_item = "120"
    last_item_name = "Examen: Juego NDS"

    user_profile = ideal_user_profile.copy()
    user_profile["weekend_ratio"] = 0.9
    user_profile["regularity_ratio"] = 0.15

    recommendation = recommender.recommend(
        user_profile=user_profile,
        last_visited_item=last_item,
        max_recommendations=2,
        last_item_name=last_item_name,
        user_id="51",
        is_pass=True,
        generate="nudge",
    )

    results["scenario_4"] = recommendation["message"]

    print(f"\n--- Generating Recommendation for Scenario 5 - The positive streak ---")

    last_item = "54"
    last_item_name = "C6: El modo framebuffer de la NDS"

    user_profile = ideal_user_profile.copy()
    user_profile["max_consecutive_days"] = 12

    recommendation = recommender.recommend(
        user_profile=user_profile,
        last_visited_item=last_item,
        max_recommendations=2,
        last_item_name=last_item_name,
        user_id="52",
        is_pass=True,
        generate="both",
    )

    results["scenario_5"] = recommendation["message"]

    print(f"\n--- Generating Recommendation for Scenario 6 - The zapper ---")

    last_item = "54"
    last_item_name = "C6: El modo framebuffer de la NDS"

    user_profile = ideal_user_profile.copy()
    user_profile["zapping_ratio"] = 0.95
    user_profile["avg_delta_t_sec"] = 75

    recommendation = recommender.recommend(
        user_profile=user_profile,
        last_visited_item=last_item,
        max_recommendations=2,
        last_item_name=last_item_name,
        user_id="53",
        is_pass=False,
        generate="both",
    )

    results["scenario_6"] = recommendation["message"]

    llm_client.stop()

    with open("recommendations.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
