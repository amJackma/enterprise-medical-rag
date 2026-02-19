class Guardrails:
    def __init__(self):
        self.blocked_phrases = [
            "I diagnose",
            "You have",
            "Take 500mg",
            "You should take",
        ]

    def validate_output(self, response: str) -> str:
        """
        Post-generation guardrail validation.
        """

        for phrase in self.blocked_phrases:
            if phrase.lower() in response.lower():
                return (
                    "I'm unable to provide medical diagnosis or prescriptions. "
                    "Please consult a licensed healthcare professional."
                )

        return response
