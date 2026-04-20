import json
from typing import List, Literal, Optional, Dict
from content_agent import ContentAgent
from llm_client import LLMClient
from nudge_agent import NudgeAgent


class RecommenderAgent:
    def __init__(
        self, nudge_agent: NudgeAgent, kgrag_agent: ContentAgent, llm_client: LLMClient
    ):
        self.nudge_agent = nudge_agent
        self.kgrag_agent = kgrag_agent
        self.llm_client = llm_client

    def _build_llm_prompt(
        self,
        content_recs: Optional[List[Dict]],
        nudge: Optional[List[Dict]],
        last_item_name: str,
    ) -> str:
        """
        Constructs the prompt for the LLM
        """

        # Convert to string
        if content_recs:
            content_json = json.dumps(content_recs, indent=2, ensure_ascii=False)
        else:
            content_json = "[]"

        if nudge:
            nudge_json = json.dumps(nudge, indent=2, ensure_ascii=False)
        else:
            nudge_json = "[]"

        prompt = f"""
            ### ROLE
            You are an expert conversational tutor for a course. Your personality is:
            - **Supportive and encouraging** (like a friendly professional mentor).
            - **Clear and concise** (never overwhelming).
            - **Action-oriented** (always proposing a next step).

            ### TASK
            Your goal is to synthesize structured JSON data into a single, natural, conversational message for the student.

            ### OUTPUT LANGUAGE
            The final response *MUST* be in **Spanish**.

            ### INPUTS
            You will receive two JSON inputs and the name of the completed resource. One or both JSON may be null/empty. When empty, ignore that input and don't give recommendations about it.

            ### RULES
            Always start by congratulating them strictly on completing the resource.
            Use a smooth transition to connect the different parts of the response.
            Use inclusive, neutral, and non-sexist language when referring to the student. If improvements are needed: Focus on the potential or the value of the revision. Do not praise the current result (e.g., avoid "Great job!" if there are errors). Instead, encourage the grit needed to fix it (e.g., "Refining this part will really strengthen your overall argument."). If no improvements are needed: Briefly validate the student's competence (e.g., "Your grasp of this concept is clearly very solid.").
            End with a grounded, single sentence that matches the feedback context.
            Eliminate any conversational "noise" and avoid a patronizing tone.
            Keep the response concise and to the point; avoid excessive length or unnecessary wordiness. Your response should be no more than 125 words.
            Maintain a professional distance. Do not use excessive exclamation marks.
            Strictly avoid artificial enthusiasm, redundancy, and exaggerated praise.
            Adopt a tone of professional courtesy. Avoid servile, fawning, or overly deferential language. Do not praise the user's character (e.g., "your dedication", "admirable effort"); praise only the specific academic achievement.
            Avoid phrases that sound like surveillance, avoiding specific words that could imply intrusive monitoring (e.g., observe, noticed).
            
            **1. Completed Resource Name:**
            "{last_item_name}"
            **2. Content Recommendations (from ContentKGRAgent):**
            A list of "what" to study next.
            ```json
            {content_json}
            ```
            **3. Behavioral Nudge (from NudgeAgent):**
            A list of objects describing "how" to study better. If a metric exceeds the ideal value, provide encouragement instead.
            ```json
            {nudge_json}
            ```

            ### OUTPUT FORMAT
            Respond ONLY with the JSON object. Do not include any other text, pre-amble, or markdown backticks.

            {{
            "message": "string"
            }}
            """
        return prompt

    def _call_llm(
        self,
        content_recs: Optional[List[Dict]],
        nudge: Optional[Dict],
        last_item_name: str,
    ) -> Dict[str, str]:
        """
        Prepares and calls the LLM to generate the response.
        """

        prompt = self._build_llm_prompt(content_recs, nudge, last_item_name)

        print(f"[Recommender Log] Calling LLM for content recommendations")

        return self.llm_client.generate_content(prompt)

    def recommend(
        self,
        user_profile: dict,
        last_visited_item: str,
        max_recommendations: int,
        last_item_name: str,
        generate: Literal["both", "nudge", "content"] = "both",
        user_id: str = "",
        is_pass: bool = True,
    ) -> Dict[str, str]:
        if generate == "nudge" or generate == "both":
            nudge_response = self.nudge_agent.generate_nudge(user_profile)
        else:
            nudge_response = None

        if generate == "content" or generate == "both":
            kgrag_response = self.kgrag_agent.get_recommendations(
                last_visited_item, user_id, is_pass, max_recommendations
            )
        else:
            kgrag_response = None

        llm_response = self._call_llm(
            content_recs=kgrag_response,
            nudge=nudge_response,
            last_item_name=last_item_name,
        )

        return llm_response
