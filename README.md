# 📈 FinsightAI
**Enterprise-Grade Financial Intelligence RAG Pipeline**

FinsightAI is a high-performance Retrieval-Augmented Generation (RAG) system designed to parse, index, and analyze complex financial documents (10-Ks, 10-Qs, Annual Reports). It transforms static PDF data into an interactive, conversational intelligence platform.

## 🚀 Functionality
* **Dynamic Ingestion:** Upload PDF financial reports directly through the UI.
* **Financial RAG:** Context-aware Q&A using Llama 3.1 with specialized financial reasoning.
* **Hybrid Storage:** Dual-layer storage using MinIO (Object Store) and Qdrant (Vector Database).
* **Deep Traceability:** Full observability of every query, retrieval chunk, and model response.
* **Semantic Caching:** Blazing fast repeat queries by caching embedding intents.

---

## 🏗️ Architecture & Components


1.  **Ingestion Engine:** Orchestrates the flow from raw PDF to vectorized chunks.
2.  **Storage Layer:** * **MinIO:** Acts as the "Source of Truth" for raw document persistence.
    * **Qdrant:** High-performance vector engine for semantic similarity search.
3.  **Inference Layer:** Groq-powered Llama 3.1 for ultra-low latency response generation.
4.  **Observability:** Arize Phoenix for real-time OTLP tracing and pipeline debugging.

---

## 💻 Tech Stack
| Component | Technology |
| :--- | :--- |
| **LLM** | Llama 3.1 (via Groq) |
| **Orchestration** | LlamaIndex |
| **Vector Database** | Qdrant |
| **Object Storage** | MinIO |
| **UI Framework** | Streamlit |
| **Observability** | Arize Phoenix |
| **Data Format** | OpenTelemetry (OTLP) |

---

## 🛠️ Local Setup Guide

### 1. Prerequisites
* Docker & Docker Compose
* Python 3.11+
* Groq API Key

### 2. Infrastructure Setup (Docker)
Spin up the database, storage, and observability containers:
```bash
docker-compose up -d
```
* **MinIO:** `http://localhost:9001` (Console)
* **Qdrant:** `http://localhost:6333`
* **Phoenix:** `http://localhost:6006`

### 3. Python Environment
```bash
# Create and activate environment
python -m venv finsight_env
source finsight_env/bin/activate  # Windows: .\finsight_env\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 4. Configuration
Create a `.env` file in the root directory:
```text
GROQ_API_KEY=your_groq_key_here
LLAMA_CLOUD_API_KEY=your_llama_key_here
```

### 5. Launch
```bash
streamlit run src/app.py
```

---

## 📜 License
MIT License - Developed as a high-performance financial RAG template.
