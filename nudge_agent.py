from typing import Any, Dict, Optional
from google import genai
from google.genai.types import GenerateContentConfig

from llm_client import LLMClient


class NudgeAgent:
    """
    Agent responsible for generating nudges based on user performance metrics
    compared to an ideal profile. Utilizes a large language model (LLM) to create
    personalized nudge structures in JSON format.
    """

    def __init__(
        self,
        ideal_profile: Dict[str, float],
        metric_behavior: Dict[str, Dict[str, Any]],
        llm_client: LLMClient,
        tolerance_good: float = 0.8,
        tolerance_bad: float = 1.1,
    ):
        """
        Initializes the agent with the central knowledge.

        Args:
            ideal_profile: The metric profile of the "passing student".
            metric_behavior: The dictionary that defines the direction and glossary of each metric.
            llm_client: An instance of an LLM client (e.g. OpenAI, Gemini) that has a method for generating the nudge.
            tolerance_good: Factor for metrics to maximize (e.g. 0.8 = 80%).
            tolerance_bad: Factor for metrics to minimize (e.g. 1.1 = 110%).
        """
        self.ideal_profile = ideal_profile
        self.metric_behavior = metric_behavior
        self.llm_client = llm_client
        self.tolerance_good = tolerance_good
        self.tolerance_bad = tolerance_bad
        self.epsilon = 1e-6  # To avoid division by zero

    def _calculate_deviation_scores(
        self, user_profile: Dict[str, float]
    ) -> Dict[str, float]:
        """
        Calculates the proportional deviation score for all metrics.
        A higher score means a worse and more urgent deviation.
        """
        deviation_scores = {}
        improvement_scores = {}  # Para almacenar las puntuaciones "buenas"
        has_any_deviation = False  # Flag para eficiencia

        for metric, behavior in self.metric_behavior.items():

            ideal_val = self.ideal_profile.get(metric)
            user_val = user_profile.get(metric)

            # If any data is missing, we cannot calculate the deviation
            if ideal_val is None or user_val is None:
                deviation_scores[metric] = 0.0
                improvement_scores[metric] = 0.0
                continue

            direction = behavior.get("direction", 0)

            if direction == 1:
                # --- Metric to MAXIMIZE ---
                # The threshold is *below* the ideal
                if ideal_val >= 0:
                    # Normal: 100 (ideal) -> 80 (threshold)
                    threshold = ideal_val * self.tolerance_good
                else:
                    # Negativo: -100 (ideal) -> -120 (threshold)
                    # (Usamos la tolerancia "externa" para ir MÁS negativo)
                    threshold = ideal_val * self.tolerance_bad

                if user_val < threshold:
                    # --- DESVIACIÓN (Mal) ---
                    # Qué tan lejos está el usuario del umbral (proporcional)
                    score = (threshold - user_val) / (threshold + self.epsilon)
                    deviation_scores[metric] = score
                    improvement_scores[metric] = 0.0
                    has_any_deviation = True  # Marcamos que encontramos una desviación
                else:
                    # --- SIN DESVIACIÓN (Bien) ---
                    deviation_scores[metric] = 0.0
                    # Calculamos la *mejora* potencial sobre el ideal
                    improvement = (user_val - ideal_val) / (ideal_val + self.epsilon)
                    improvement_scores[metric] = max(0.0, improvement)  # Solo > 0

            elif direction == -1:
                # --- Metric to MINIMIZE ---
                # The threshold is *above* the ideal
                if ideal_val >= 0:
                    # Normal: 100 (ideal) -> 120 (threshold)
                    threshold = ideal_val * self.tolerance_bad
                else:
                    # Negativo: -100 (ideal) -> -80 (threshold)
                    # (Usamos la tolerancia "interna" para ir MÁS cerca de 0)
                    threshold = ideal_val * self.tolerance_good
                if user_val > threshold:
                    # --- DESVIACIÓN (Mal) ---
                    # Qué tan lejos está el usuario del umbral (proporcional)
                    score = (user_val - threshold) / (threshold + self.epsilon)
                    deviation_scores[metric] = score
                    improvement_scores[metric] = 0.0
                    has_any_deviation = True  # Marcamos que encontramos una desviación
                else:
                    # --- SIN DESVIACIÓN (Bien) ---
                    deviation_scores[metric] = 0.0
                    # Calculamos la *mejora* potencial sobre el ideal
                    improvement = (ideal_val - user_val) / (ideal_val + self.epsilon)
                    improvement_scores[metric] = max(0.0, improvement)  # Solo > 0

            else:
                deviation_scores[metric] = 0.0  # Metric not considered
                improvement_scores[metric] = 0.0

        # --- Comprobación Final ---
        # Combinar deviation_scores e improvement_scores
        combined_scores = {K: max(deviation_scores[K], improvement_scores[K]) for K in deviation_scores}
        return combined_scores

    def _find_worst_metric(self, deviation_scores: Dict[str, float]) -> Optional[Dict[str, float]]:
        """Finds the metric with the highest deviation score."""
        if not deviation_scores:
            return {}

        # Find the metrics with deviation > 0
        filtered_scores = {k: v for k, v in deviation_scores.items() if v > 0.0}

        return filtered_scores

    def _build_llm_prompt(
        self,
        metrics: dict,
        user_val: dict,
        ideal_val: dict,
        glossary: dict,
        direction: dict,
    ) -> str:
        """
        Constructs the prompt for the LLM
        """
        directions_texts = {}
        for metric in metrics:
            dir = direction[metric]
            if dir == 1:
                if user_val[metric] < ideal_val[metric]:
                    directions_texts[metric] = "Higher is better. The student's value is below the ideal and should be increased."
                else:
                    directions_texts[metric] = "Higher is better. The student's value is above the ideal and should be maintained."
            else:
                if user_val[metric] > ideal_val[metric]:
                    directions_texts[metric] = "Lower is better. The student's value is above the ideal and should be decreased."
                else:
                    directions_texts[metric] = "Lower is better. The student's value is below the ideal and should be maintained."

        prompt = f"""
            ### ROLE
            You are an expert Educational Psychologist and motivational coach. Your goal is to 
            help a student succeed by providing a supportive, data-driven "nudge".

            ### TASK
            Generate a list of JSON objects for a behavioral nudge. The nudge must be 
            supportive, empathetic, and actionable. If the student's metric improves
            the desired direction, acknowledge the progress.

            ### CONTEXT
            You must base your nudge on the following metrics, which have been identified as
            the highest priority for this student. 
            """
        for metric in metrics:
            prompt += f"""
            * **Metric to Address:** "{metric}"
            * **Metric Definition:** "{glossary[metric]}"
            * **Desired Direction:** "{directions_texts[metric]}"
            * **Student's Value:** {user_val[metric]:.4f}
            * **Ideal Value (Pass Group):** {ideal_val[metric]:.4f}
            """

        prompt += """
            ### RULES
            1.  **Tone:** Must be "supportive". NEVER be critical, shaming, or alarming.
            2.  **Observation:** A neutral, data-informed statement. (e.g., "I noticed..."). Do not include the data value.
            3.  **Insight:** The "why". Explain *why* this metric matters, connecting it positively to success. (e.g., "Students who pass find that...")
            4.  **Suggestion:** A single, concrete, and *small* actionable step. Make it feel easy to do. (e.g., "How about trying...")
            5.  **Call to Action:** A specific, low-friction directive designed to trigger immediate off-screen behavior or reflection. (e.g., "Take 5 minutes to...")

            ### OUTPUT FORMAT
            Respond ONLY with the list of JSON objects. Do not include any other text, pre-amble, or markdown backticks.

            [
            {{
            "metric_name": "string",
            "tone": "string",
            "observation": "string",
            "insight": "string",
            "suggestion": "string",
            "call_to_action": "string"
            }},
            ...
            ]
            """
        return prompt

    def _call_llm_for_nudge(
        self, metrics: dict, user_val: dict, ideal_val: dict
    ) -> Dict[str, str]:
        """
        Prepares and calls the LLM to generate the nudge structure.
        """
        glossary = {}
        direction = {}
        for metric in metrics:
            behavior = self.metric_behavior[metric]
            glossary[metric] = behavior["glossary"]
            direction[metric] = behavior["direction"]

        prompt = self._build_llm_prompt(
            metrics, user_val, ideal_val, glossary, direction
        )

        print(f"[NudgeAgent Log] Calling LLM for metric: {', '.join(metrics.keys())}")

        return self.llm_client.generate_content(prompt)

    def generate_nudge(
        self, user_profile: Dict[str, float]
    ) -> Optional[Dict[str, str]]:
        """
        Creates a nudge structure if the user is deviating significantly from the ideal profile.

        Args:
            user_profile: The user's current metric profile.

        Returns:
            A dictionary (JSON) with the nudge structure, or None if no nudge is needed.
        """
        deviation_scores = self._calculate_deviation_scores(user_profile)

        metrics_to_nudge = self._find_worst_metric(deviation_scores)

        if not metrics_to_nudge:
            print("[NudgeAgent Log] No nudge needed. User is within tolerance.")
            return None

        user_val = {}
        ideal_val = {}
        for metric_to_nudge in metrics_to_nudge:
            user_val[metric_to_nudge] = user_profile[metric_to_nudge]
            ideal_val[metric_to_nudge] = self.ideal_profile[metric_to_nudge]

        nudge_structure = self._call_llm_for_nudge(
            metrics=metrics_to_nudge, user_val=user_val, ideal_val=ideal_val
        )

        return nudge_structure
