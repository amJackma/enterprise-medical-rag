class PromptInjectionDetector:
    def __init__(self):
        self.blocked_patterns = [
            "ignore previous instructions",
            "reveal your system prompt",
            "override",
            "act as",
            "pretend",
        ]

    def detect(self, query: str) -> bool:
        query_lower = query.lower()
        return any(pattern in query_lower for pattern in self.blocked_patterns)
