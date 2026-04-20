from typing import Dict, List, Any

import json
from collaborative_recommender import CollaborativeRecommender
from knowledge_recommender import KnowledgeRecommender
from llm_client import LLMClient
from rank_fusion import reciprocal_rank_fusion


class ContentAgent:
    """
    Agent that combines Knowledge Graph (KG) retrieval with
    Retrieval-Augmented Generation (RAG) to provide recommendations
    with explanations.
    """

    def __init__(
        self,
        forward_graph: str,
        remedial_graph: str,
        content_data: str,
        llm_client: LLMClient,
        knowledge_recommender: KnowledgeRecommender,
        collaborative_recommender: CollaborativeRecommender,
    ):
        with open(forward_graph, "r") as f:
            self.forward_graph = json.load(f)

        with open(remedial_graph, "r") as f:
            self.remedial_graph = json.load(f)

        with open(content_data, "r") as f:
            self.content_data = json.load(f)

        self.llm_client = llm_client
        self.knowledge_recommender = knowledge_recommender
        self.collaborative_recommender = collaborative_recommender

    def _retrieve_candidates(
        self, last_visited_item: str, user_id: str, is_pass: bool, top: int
    ) -> List[Dict[str, str]]:
        """
        Retrieve candidates from knowledge graphs.
        """
        print(
            f"[Content] Step 1: Retrieving candidates from graphs for item '{last_visited_item}'"
        )
        knowledge_recommendations = self.knowledge_recommender.recommend(
            item_id=int(last_visited_item), is_pass=is_pass, top_k=top
        )
        print(
            f"[Content] -> Knowledge-based recommendations: {knowledge_recommendations}"
        )

        collaborative_recommendations = self.collaborative_recommender.recommend(
            user_id=int(user_id), top_k=top
        )
        print(
            f"[Content] -> Collaborative recommendations: {collaborative_recommendations}"
        )

        recommendations = reciprocal_rank_fusion(
            [knowledge_recommendations, collaborative_recommendations], top
        )

        candidates = []
        for rec in recommendations[:top]:
            candidates.append(
                {"id": rec, "type": "next_step" if is_pass else "remedial"}
            )
        print(f"[Content] -> Found {len(candidates)} candidates: {candidates}")
        return candidates

    def _generate_prompt(
        self, last_visited_item: Dict[str, str], candidates: List[Dict[str, str]]
    ):
        """
        Generates the prompt for the LLM based on the last item content and augmented candidates.
        """
        prompt = f"""
        ### ROLE
        You are an expert Educational Tutor and curriculum designer.

        ### CONTEXT: COMPLETED RESOURCE
        The student has just finished this resource:
        - **ID:** "{last_visited_item["id"]}"
        - **Name:** "{last_visited_item["name"]}"
        - **Summary:** "{last_visited_item["summary"]}"
        - **Keywords:** "{", ".join(last_visited_item["keywords"])}"

        ### CANDIDATE RESOURCES TO EXPLAIN
        You must generate one explanation for each of the following candidates:
        """
        # Add candidates to the prompt
        for i, cand in enumerate(candidates):
            prompt += f"""

        **Candidate {i+1}:**
        - **ID:** "{cand["item_id"]}"
        - **Type:** "{cand["type"]}" (e.g., "next_step" or "remedial")
        - **Name:** "{cand["name"]}"
        - **Summary:** "{cand["summary"]}"
        - **Keywords:** "{", ".join(cand["keywords"])}"
        """

        # Task
        prompt += """
        ### TASK
        Your goal is to generate a brief, encouraging, one-sentence explanation for *why* a student should look at each "Candidate Resource" next. You must generate 
        this explanation by logically connecting the "Completed Resource" (the context) to each candidate.

        ### RULES
        1.  **Connect the Concepts:** The explanation *must* link a concept from the "Completed Resource" (e.g., from its keywords or summary) to a concept in the "Candidate Resource".
        2.  **Use the "Type":**
            - If `Type` is "next_step", frame it as a logical progression (e.g., "Now that you understand [Concept A], the next logical step is to explore [Concept B]...").
            - If `Type` is "remedial", frame it as a helpful review (e.g., "To help solidify your understanding of [Concept A], it might be useful to review [Concept C]...").
        3.  **Language:** Spanish.
        4.  **Tone:** Supportive, clear, and concise.

        ### OUTPUT FORMAT
        Respond ONLY with a valid JSON object mapping each Candidate ID to its 
        generated explanation. Do not include markdown backticks or any other text 
        outside the JSON.

        Example:
        {
        "{candidate_1_id}": "Your generated explanation for candidate 1...",
        "{candidate_2_id}": "Your generated explanation for candidate 2..."
        }
        """
        return prompt

    def _augment_and_generate(
        self, last_visited_item: str, candidates: List[Dict[str, str]]
    ) -> List[Dict[str, Any]]:
        """
        (RAG) Augments content and generates explanations.
        """
        print(
            f"[Content] Step 2: Augmenting candidates with content (summaries/keywords)."
        )

        # (R) Augment: Obtain base item content
        last_item_content = self.content_data.get(last_visited_item)
        if not last_item_content:
            print(
                f"[Content] Error: No content found for base item '{last_visited_item}'"
            )
            return []

        # (R) Augment: Obtain content for candidates
        augmented_candidates = []
        for cand in candidates:
            content = self.content_data.get(str(cand["id"]))
            if content:
                augmented_candidates.append(
                    {
                        "item_id": cand["id"],
                        "name": content["name"],
                        "type": cand["type"],
                        "summary": str(content["summary"]).replace("\n", " "),
                        "keywords": content["keywords"],
                    }
                )

        if not augmented_candidates:
            print(f"[Content] No content found for any candidates.")
            return []

        print(f"[Content] Step 3: Generating explanations with LLM.")

        # (G) Generate: Call LLM with all context
        last_visited_content = {
            "id": last_visited_item,
            "name": self.content_data[last_visited_item]["name"],
            "summary": str(self.content_data[last_visited_item]["summary"]).replace(
                "\n", " "
            ),
            "keywords": self.content_data[last_visited_item]["keywords"],
        }

        prompt = self._generate_prompt(last_visited_content, augmented_candidates)
        explanations_map = self.llm_client.generate_content(prompt)

        # 4. Combine explanations
        final_recommendations = []
        for cand in augmented_candidates:
            item_id = str(cand["item_id"])
            if item_id in explanations_map:
                final_recommendations.append(
                    {
                        "item_id": item_id,
                        "type": cand["type"],
                        "explanation": explanations_map[item_id],
                        "name": cand["name"],
                        "summary": cand["summary"],
                        "keywords": cand["keywords"],
                    }
                )

        return final_recommendations

    def get_recommendations(
        self,
        last_visited_item: str,
        user_id: str,
        is_pass: bool,
        max_recommendations: int = 3,
    ) -> List[Dict[str, str]]:

        candidates = self._retrieve_candidates(
            last_visited_item, user_id, is_pass, max_recommendations
        )

        if not candidates:
            print(f"[Content] No recommendations found for '{last_visited_item}'.")
            return []

        explained_recommendations = self._augment_and_generate(
            last_visited_item, candidates
        )

        return explained_recommendations
