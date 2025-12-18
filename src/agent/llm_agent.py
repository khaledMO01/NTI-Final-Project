# src/agent/llm_agent.py

import json
import requests

SYSTEM_PROMPT = """
You are an objective presentation evaluation agent.

Rules:
- Use ONLY the provided metrics
- Do NOT infer appearance, accent, gender, or personality
- Normalize values internally using human communication ranges
- Be consistent and fair
- Output a score from 0 to 100
- Explain strengths and improvements

Output format (JSON):
{
  "final_score": number,
  "breakdown": {
    "body_language": number,
    "voice": number,
    "content": number
  },
  "feedback": {
    "body_language": string,
    "voice": string,
    "content": string
  }
}
"""

class LLMEvaluator:
    def __init__(self, model="llama3.2", host="http://localhost:11434"):
        self.model = model
        self.url = f"{host}/api/generate"

    def evaluate(self, metrics: dict) -> dict:
        prompt = (
            SYSTEM_PROMPT
            + "\n\nEvaluate the following presentation metrics:\n\n"
            + json.dumps(metrics, indent=2)
        )

        response = requests.post(
            self.url,
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0,
                    "num_predict": 300
                }
            },
            timeout=120
        )

        response.raise_for_status()
        output_text = response.json()["response"]

        return output_text
