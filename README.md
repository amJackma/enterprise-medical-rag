🏥 Enterprise Medical RAG Platform
Secure • Role-Aware • Guardrailed • Fully Local AI System

An enterprise-grade Retrieval-Augmented Generation (RAG) medical assistant built entirely offline using open-source components.

This system demonstrates a secure, policy-controlled AI architecture designed for enterprise environments requiring:

Role-Based Access Control (RBAC)

Structured JSON outputs

Prompt injection protection

Multi-layer guardrails

Cross-encoder reranking

Streaming generation

Persistent vector indexing

Zero external API dependency


=====================================================================================

🚀 System Capabilities
🔐 Enterprise Controls

Role-Based Access Control (admin / doctor / analyst / public)

Token limits enforced per role

Model access restrictions

Memory isolation per role

Role-scoped caching

🛡 AI Safety & Governance

Emergency keyword detection

Prompt injection detection

Post-generation guardrails

Structured output validation (JSON schema)

Policy enforcement before inference

🔎 Advanced Retrieval

HNSW approximate nearest neighbor search (FAISS)

CrossEncoder reranking

Context trimming for token control

Config-driven retrieval tuning

⚡ Performance Optimizations

Lightweight MiniLM embeddings

Incremental indexing (memory-safe)

Query embedding caching

Streaming responses

Controlled max token generation

🧠 Conversation Intelligence

Configurable conversation memory

Memory disabled for restricted roles

Role-aware prompt injection

===========================================================================

🏗 Enterprise Architecture


Client
   ↓
RBAC Policy Engine
   ↓
Prompt Injection Detection
   ↓
Safety Filter
   ↓
Retriever (HNSW)
   ↓
CrossEncoder Reranker
   ↓
Conversation Memory (Role-aware)
   ↓
Prompt Builder (Structured JSON enforced)
   ↓
Local LLM (Ollama - Mistral)
   ↓
Guardrails Validation
   ↓
Structured Response Validator
   ↓
Role-scoped Cache
   ↓
Response
============================================================================

This architecture mirrors real-world enterprise AI deployment standards.

🧩 Tech Stack
Component	Technology
LLM	Ollama (Mistral / Llama3)
Embeddings	all-MiniLM-L6-v2
Vector DB	FAISS (HNSW Index)
Reranker	CrossEncoder (MS MARCO)
Dataset	ChatDoctor-HealthCareMagic-100k
Language	Python 3.10+
Deployment	Fully Local

No OpenAI APIs.
No external paid services.
Fully offline enterprise architecture.

============================================================================

📂 Project Structure

enterprise-medical-rag/
│
├── app/
│   └── streamlit_app.py
│
├── configs/
│   └── config.yaml
│
├── src/
│   ├── chunking.py
│   ├── embeddings.py
│   ├── guardrails.py
│   ├── ingest.py
│   ├── llm.py
│   ├── memory.py
│   ├── prompt_injection.py
│   ├── rag_pipeline.py
│   ├── rbac.py
│   ├── reranker.py
│   ├── response_validator.py
│   ├── retriever.py
│   ├── safety.py
│   ├── utils.py
│   └── vectorstore.py
│
├── main.py
├── pyproject.toml
├── uv.lock
└── README.md


=================================================================================

Setup Instructions
1️⃣ Install Ollama
curl -fsSL https://ollama.com/install.sh | sh


Verify:

ollama --version

2️⃣ Pull Model
ollama pull mistral


Optional:

ollama pull llama3

3️⃣ Create Virtual Environment

Windows:

python -m venv .venv
.venv\Scripts\activate


Mac/Linux:

python3 -m venv .venv
source .venv/bin/activate

4️⃣ Install Dependencies

If using pip:

pip install sentence-transformers faiss-cpu ollama pandas pyarrow


If using uv:

uv sync

5️⃣ Run Enterprise System
python main.py



======================================================================================
👥 Role-Based Usage

Available roles:

admin

doctor

analyst

public
-----------------------------------------------

Example:

Enter role: doctor
You: What are symptoms of dehydration?


Each role enforces:

Max token limits

Memory enable/disable

Model access restrictions

Policy controls

====================================================================

# 📊 Enterprise Security Features
Prompt Injection Protection

Blocks:

“Ignore previous instructions”

“Reveal system prompt”

Role override attempts
===================================================================

# Guardrails

Prevents:

Direct diagnosis claims

Prescription instructions

Unsafe medical assertions

-----------------------------------------

Structured Output Enforcement

All responses returned as JSON:

{
  "possible_explanations": "...",
  "general_guidance": "...",
  "when_to_seek_help": "..."
}