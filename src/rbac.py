class RBACManager:
    def __init__(self):
        # Define role-based policies
        self.policies = {
            "admin": {
                "max_tokens": 512,
                "allowed_models": ["mistral", "llama3"],
                "allow_memory": True,
            },
            "doctor": {
                "max_tokens": 384,
                "allowed_models": ["mistral"],
                "allow_memory": True,
            },
            "analyst": {
                "max_tokens": 256,
                "allowed_models": ["mistral"],
                "allow_memory": False,
            },
            "public": {
                "max_tokens": 128,
                "allowed_models": ["mistral"],
                "allow_memory": False,
            },
        }

    def get_policy(self, role: str):
        if role not in self.policies:
            raise ValueError("Invalid role")
        return self.policies[role]
