
from os import getenv

import requests


class OllamaGenerator:

    def __init__(
        self,
        model_name="qwen2.5:1.5b",
        base_url=None,
        timeout=180,
    ):

        if not isinstance(model_name, str):
            raise ValueError("Invalid model name.")

        if not model_name.strip():
            raise ValueError("Model name cannot be empty.")

        self.model_name = model_name
        self.base_url = (base_url or getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout

    def generate(self, prompt):

        # Validate the prompt.
        if not isinstance(prompt, str):
            raise ValueError("Prompt must be a string.")

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        # Prepare the Ollama request.
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.0,
                "num_predict": 256,
                "num_ctx": 4096,
            },
        }

        try:

            # Send the prompt to the local model.
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=self.timeout,
            )

            response.raise_for_status()

        except requests.RequestException as error:

            raise RuntimeError(
                "Ollama request failed"
            ) from error

        # Read the generated response.
        try:
            result = response.json()

        except ValueError as error:

            raise RuntimeError(
                "Invalid Ollama response."
            ) from error

        if not isinstance(result, dict):
            raise RuntimeError("Invalid Ollama response.")

        answer = result.get("response")

        if not isinstance(answer, str):
            raise RuntimeError("Missing generated answer.")

        if not answer.strip():
            raise RuntimeError("Generated answer is empty.")

        return answer.strip()
