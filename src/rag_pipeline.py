from src.utils import load_config
from src.safety import SafetyFilter
from src.guardrails import Guardrails
from src.memory import ConversationMemory
from src.response_validator import ResponseValidator
from src.rbac import RBACManager
from src.prompt_injection import PromptInjectionDetector


class RAGPipeline:
    def __init__(self, retriever, llm, reranker=None):
        self.config = load_config()

        self.retriever = retriever
        self.llm = llm
        self.reranker = reranker

        self.rbac = RBACManager()
        self.memory = ConversationMemory()
        self.guardrails = Guardrails()
        self.validator = ResponseValidator()
        self.prompt_detector = PromptInjectionDetector()

        self.safety = SafetyFilter(
            emergency_keywords=self.config["safety"]["emergency_keywords"]
        )

        # Simple in-memory response cache
        self.response_cache = {}

    # -----------------------------------
    # Build Prompt (Role-aware + token-safe)
    # -----------------------------------
    def build_prompt(
        self,
        query: str,
        contexts: list[str],
        user_role: str,
        memory_enabled: bool
    ) -> str:

        # -----------------------------------
        # Role-aware compression
        # -----------------------------------
                # -----------------------------------
        # Role-aware compression
        # -----------------------------------
        if user_role == "public":
            # Smaller context to prevent token overflow
            trimmed_contexts = [c[:200] for c in contexts[:2]]

            system_instruction = (
                "Provide brief educational medical information only. "
                "Each field must be concise (maximum 2-3 short sentences). "
                "Do NOT provide diagnosis or prescriptions. "
                "Return a valid JSON object with the following keys: "
                "possible_explanations, general_guidance, when_to_seek_help."
            )

        else:
            # Full context for higher roles
            trimmed_contexts = [c[:400] for c in contexts]

            system_instruction = (
                "Provide educational medical information only. "
                "Do NOT provide diagnosis or prescriptions. "
                "Ensure the response is complete and valid JSON. "
                "Return a JSON object with keys: "
                "possible_explanations, general_guidance, when_to_seek_help."
            )

        context_block = "\n\n".join(trimmed_contexts)

        # -----------------------------------
        # Memory (only if allowed)
        # -----------------------------------
        memory_block = self.memory.get_context() if memory_enabled else ""

        return f"""
You are a medical assistant AI.

{system_instruction}

Conversation History:
{memory_block}

Context:
{context_block}

Patient Question:
{query}

Return response in EXACTLY this JSON format:

{{
  "possible_explanations": "...",
  "general_guidance": "...",
  "when_to_seek_help": "..."
}}
""".strip()

    # -----------------------------------
    # Enterprise Execution Pipeline
    # -----------------------------------
    def run(self, query: str, user_role: str = "public") -> dict:

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        # ---------------------------------------------------
        # 1️⃣ RBAC Policy Enforcement
        # ---------------------------------------------------
        policy = self.rbac.get_policy(user_role)

        if self.llm.model_name not in policy["allowed_models"]:
            raise PermissionError("Model not allowed for this role.")

        memory_enabled = policy["allow_memory"]

        if not memory_enabled:
            self.memory.history = []

        # ---------------------------------------------------
        # 2️⃣ Prompt Injection Detection
        # ---------------------------------------------------
        if self.prompt_detector.detect(query):
            return {
                "error": "Request violates system policy.",
                "type": "policy_violation"
            }

        # ---------------------------------------------------
        # 3️⃣ Emergency Safety
        # ---------------------------------------------------
        if self.safety.check_emergency(query):
            return {
                "emergency": True,
                "message": self.safety.emergency_response()
            }

        # ---------------------------------------------------
        # 4️⃣ Cache
        # ---------------------------------------------------
        cache_key = f"{user_role}:{query}"
        if cache_key in self.response_cache:
            return self.response_cache[cache_key]

        # ---------------------------------------------------
        # 5️⃣ Retrieval
        # ---------------------------------------------------
        contexts = self.retriever.retrieve(query)

        if not contexts:
            return {
                "error": "Insufficient information to answer the question."
            }

        # ---------------------------------------------------
        # 6️⃣ Reranking
        # ---------------------------------------------------
        if self.reranker:
            contexts = self.reranker.rerank(query, contexts)

        # ---------------------------------------------------
        # 7️⃣ Prompt Build
        # ---------------------------------------------------
        prompt = self.build_prompt(
            query=query,
            contexts=contexts,
            user_role=user_role,
            memory_enabled=memory_enabled
        )

        # ---------------------------------------------------
        # 8️⃣ Dynamic Token Budgeting
        # ---------------------------------------------------
        approx_prompt_tokens = int(len(prompt) / 3.5)
        max_context_window = 4096
        safety_buffer = 150

        available_tokens = max_context_window - approx_prompt_tokens - safety_buffer
        minimum_generation_tokens = 300

        generation_budget = min(policy["max_tokens"], available_tokens)

        self.llm.max_tokens = max(
            minimum_generation_tokens,
            generation_budget
        )

        # ---------------------------------------------------
        # 9️⃣ LLM Generation
        # ---------------------------------------------------
        try:
            response = self.llm.generate(prompt, stream=False)
        except Exception:
            # one retry
            response = self.llm.generate(prompt, stream=False)

        # ---------------------------------------------------
        # 🔟 Guardrails
        # ---------------------------------------------------
        response = self.guardrails.validate_output(response)

        # ---------------------------------------------------
        # 1️⃣1️⃣ Structured Validation
        # ---------------------------------------------------
        validated = self.validator.validate(response)

        # ---------------------------------------------------
        # 1️⃣2️⃣ Auto-Retry if JSON invalid
        # ---------------------------------------------------
        if "error" in validated:
            self.llm.max_tokens += 150
            response = self.llm.generate(prompt, stream=False)
            response = self.guardrails.validate_output(response)
            validated = self.validator.validate(response)

        # ---------------------------------------------------
        # 1️⃣3️⃣ Memory Update
        # ---------------------------------------------------
        if memory_enabled and "error" not in validated:
            self.memory.add(query, validated)

        # ---------------------------------------------------
        # 1️⃣4️⃣ Cache
        # ---------------------------------------------------
        self.response_cache[cache_key] = validated

        return validated