from src.utils import load_config
from src.safety import SafetyFilter
from src.guardrails import Guardrails
from src.memory import ConversationMemory
from src.response_validator import ResponseValidator
from src.rbac import RBACManager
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
        self.safety = SafetyFilter(
            emergency_keywords=self.config["safety"]["emergency_keywords"]
        )

        # Simple in-memory response cache
        self.response_cache = {}

    # -----------------------------------
    # Build prompt
    # -----------------------------------
    def build_prompt(self, query: str, contexts: list[str]) -> str:
        """
        Build structured medical prompt with memory + controlled context size.
        """

        # Limit each chunk length to prevent token explosion
        trimmed_contexts = [c[:500] for c in contexts]
        context_block = "\n\n".join(trimmed_contexts)

        # Add conversation memory
        memory_block = self.memory.get_context()

        prompt = f"""
You are a medical assistant AI.

IMPORTANT:
- Provide educational information only.
- Do NOT provide a diagnosis.
- Do NOT prescribe medication.
- If the information is insufficient, say so clearly.
- Return your answer STRICTLY in valid JSON format.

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
"""

        return prompt.strip()

    # -----------------------------------
    # Run pipeline
    # -----------------------------------
def run(self, query: str, user_role: str = "public") -> dict:
    """
    Enterprise-grade RAG execution pipeline with:
    - RBAC enforcement
    - Prompt injection detection
    - Safety filter
    - Retrieval + Reranking
    - Guardrails
    - Structured validation
    - Memory control
    - Caching
    """

    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    # ---------------------------------------------------
    # 1️⃣ RBAC Policy Enforcement (FIRST)
    # ---------------------------------------------------
    policy = self.rbac.get_policy(user_role)

    # Enforce model access
    if self.llm.model_name not in policy["allowed_models"]:
        raise PermissionError("Model not allowed for this role.")

    # Enforce token limit
    self.llm.max_tokens = policy["max_tokens"]

    # Enforce memory access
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
    # 3️⃣ Safety Layer (Emergency Handling)
    # ---------------------------------------------------
    if self.safety.check_emergency(query):
        return {
            "emergency": True,
            "message": self.safety.emergency_response()
        }

    # ---------------------------------------------------
    # 4️⃣ Response Cache (After Policy Checks)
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
    # 7️⃣ Prompt Construction
    # ---------------------------------------------------
    prompt = self.build_prompt(query, contexts)

    # ---------------------------------------------------
    # 8️⃣ LLM Generation (Streaming)
    # ---------------------------------------------------
    response = self.llm.generate(prompt, stream=True)

    # ---------------------------------------------------
    # 9️⃣ Guardrails Post-Processing
    # ---------------------------------------------------
    response = self.guardrails.validate_output(response)

    # ---------------------------------------------------
    # 🔟 Structured Validation
    # ---------------------------------------------------
    validated = self.validator.validate(response)

    # ---------------------------------------------------
    # 1️⃣1️⃣ Memory Update (If Allowed)
    # ---------------------------------------------------
    if memory_enabled:
        self.memory.add(query, response)

    # ---------------------------------------------------
    # 1️⃣2️⃣ Cache Response
    # ---------------------------------------------------
    self.response_cache[cache_key] = validated

    return validated

