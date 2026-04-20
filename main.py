import json
from collaborative_recommender import CollaborativeRecommender
from content_agent import ContentAgent
from knowledge_recommender import KnowledgeRecommender
from tracerec.metrics.map import mean_average_precision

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

    llm_client = LLMClient(
        project_id=PROJECT_ID,
        location=REGION,
    )

    know_recom = KnowledgeRecommender(
        checkpoint="states/know.pth", resources_path="database/resources.json"
    )

    collab_recom = CollaborativeRecommender(
        checkpoint="states/caser.pth",
        users_path="database/paths.json",
        grades_path="database/grades.json",
        item_embedder=know_recom.get_embedder(),
    )

    content_agent = ContentAgent(
        forward_graph="database/forward_graph.json",
        remedial_graph="database/remedial_graph.json",
        content_data="database/content_data.json",
        llm_client=llm_client,
        knowledge_recommender=know_recom,
        collaborative_recommender=collab_recom,
    )

    nudge_agent = NudgeAgent(
        ideal_profile=IDEAL_PROFILE,
        metric_behavior=METRIC_BEHAVIOR,
        llm_client=llm_client,
        tolerance_good=0.8,
        tolerance_bad=1.1,
    )

    recommender = RecommenderAgent(
        nudge_agent=nudge_agent,
        kgrag_agent=content_agent,
        llm_client=llm_client,
    )

    last_item = "115"
    last_item_name = "Instrucciones entregable laboratorio 12"

    user_profile = IDEAL_PROFILE.copy()
    user_profile["backward_prereq_ratio"] = 0.2

    recommendation = recommender.recommend(
        user_profile=user_profile,
        last_visited_item=last_item,
        max_recommendations=2,
        last_item_name=last_item_name,
        user_id="34",
        is_pass=False,
        generate="nudge",
    )

    llm_client.stop()

    print(f"\n--- Final Recommendation ---\n{recommendation['message']}\n")
