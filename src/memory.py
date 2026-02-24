class ConversationMemory:
    def __init__(self, max_turns: int = 5):
        self.history = []
        self.max_turns = max_turns

    def add(self, user_query: str, response: str):
        self.history.append((user_query, response))

        if len(self.history) > self.max_turns:
            self.history.pop(0)

    def get_context(self) -> str:
        memory_text = ""
        for q, r in self.history:
            memory_text += f"User: {q}\nAssistant: {r}\n\n"
        return memory_text

    def clear(self):
        self.history = []
