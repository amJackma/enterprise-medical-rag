import ollama


class LocalLLM:
    def __init__(
        self,
        model_name: str = "mistral",
        temperature: float = 0.2,
        max_tokens: int = 256,
    ):
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(self, prompt: str, stream: bool = False) -> str:
        try:
            if stream:
                full_response = ""
                for chunk in ollama.chat(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    options={
                        "temperature": self.temperature,
                        "num_predict": self.max_tokens,
                    },
                    stream=True,
                ):
                    content = chunk["message"]["content"]
                    print(content, end="", flush=True)
                    full_response += content
                print()
                return full_response

            else:
                response = ollama.chat(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    options={
                        "temperature": self.temperature,
                        "num_predict": self.max_tokens,
                    },
                )

                return response["message"]["content"]

        except Exception as e:
            raise RuntimeError(f"LLM generation failed: {e}")
