# 🛡️ Enterprise LLM Evaluation & AI Safety Platform

An enterprise-grade, containerized system for real-time benchmarking, safety guardrails monitoring, and persistent audit logging of Large Language Models (LLMs) and Retrieval-Augmented Generation (RAG) pipelines.

Powered by **FastAPI**, **Streamlit**, **PostgreSQL**, **DeepEval**, and **RAGAS**, with **Gemini** as the underlying judge/evaluator engine.

---

## 📐 System Architecture

```
                                  +-----------------------+
                                  |   Streamlit UI        |
                                  |   (Port 8501)         |
                                  +-----------+-----------+
                                              |
                                              | HTTP / REST (JSON)
                                              v
                                  +-----------------------+
                                  |   FastAPI Backend     |
                                  |   (Port 8000)         |
                                  +-----------+-----------+
                                              |
                     +------------------------+------------------------+
                     |                                                 |
                     v                                                 v
      +------------------------------+                  +------------------------------+
      |      DeepEval Evaluator      |                  |        RAGAS Evaluator       |
      |  - Toxicity                  |                  |  - Faithfulness              |
      |  - Bias                      |                  |  - Answer Relevancy          |
      |  - Hallucination             |                  +--------------+---------------+
      +--------------+---------------+                                 |
                     |                                                 |
                     +------------------------+------------------------+
                                              | Async Exec (Gemini API)
                                              v
                                  +-----------------------+
                                  | PostgreSQL Database   |
                                  | (AsyncSQLAlchemy 2.0) |
                                  +-----------------------+

```

### Architecture Breakdown

1. **User Interface (`Streamlit`)**: Provides an interactive **Live Playground** for ad-hoc evaluations, a **Plotly Analytics Dashboard** for historical tracking, and a **System Health Monitor**.
2. **API Layer (`FastAPI`)**: Exposes RESTful endpoints for individual and bundled evaluations. Utilizes asynchronous task execution via `asyncio.gather` and `ThreadPoolExecutor` to execute evaluations concurrently and reduce latency.
3. **Evaluation Engine**:
* **DeepEval**: Runs LLM safety evaluations (Toxicity, Bias, Hallucination) using non-blocking thread execution.
* **RAGAS**: Computes RAG performance metrics (Faithfulness, Relevancy) against supplied search context.


4. **Persistence (`PostgreSQL + AsyncSQLAlchemy 2.0 + asyncpg`)**: Stores full audit logs, query/response pairs, evaluation scores, and metadata asynchronously without blocking the API event loop.

---

## ✨ Key Features

* ⚡ **Concurrent Evaluation Pipelines**: Safety and RAG metrics run simultaneously to eliminate evaluation bottlenecks.
* 🛡️ **Comprehensive Guardrails**: Real-time evaluation of toxicity, bias, hallucination, faithfulness, and relevancy.
* 📊 **Interactive Analytics**: Historical trend visualization using Plotly (pass/fail ratios, average scores over time).
* 🐳 **Fully Containerized**: Multi-container orchestration using Docker Compose for seamless deployment.
* 💾 **Async Persistent Logging**: Non-blocking database operations powered by `asyncpg` and SQLAlchemy 2.0.

---

## 🛠️ Tech Stack

| Component | Technology | Description |
| --- | --- | --- |
| **Backend API** | FastAPI | Asynchronous Python REST framework |
| **Frontend UI** | Streamlit | Interactive web app & data visualization dashboard |
| **Database** | PostgreSQL | Relational database for evaluation audit logs |
| **ORM / Driver** | AsyncSQLAlchemy 2.0 + `asyncpg` | Non-blocking database layer |
| **Safety Framework** | DeepEval | LLM testing & safety evaluation framework |
| **RAG Framework** | RAGAS | Retrieval-Augmented Generation assessment tool |
| **Evaluation LLM** | Gemini (`gemini-3.5-flash-lite`) | Under-the-hood evaluator model |
| **Orchestration** | Docker Compose | Multi-container setup for local & prod deployment |

---

## 📂 Project Structure

```text
llm-eval-safety-platform/
├── src/
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py           # FastAPI REST endpoints
│   ├── evaluators/
│   │   ├── __init__.py
│   │   ├── safety_metrics.py   # DeepEval toxicity, bias, & hallucination evaluation
│   │   └── rag_metrics.py      # RAGAS faithfulness & relevancy evaluation
│   ├── db/
│   │   ├── __init__.py
│   │   ├── database.py         # AsyncSQLAlchemy engine & session management
│   │   └── models.py           # Database schema definitions
│   ├── app.py                  # Streamlit dashboard & UI frontend
│   └── main.py                 # FastAPI application entry point
├── .env                        # Environment configuration
├── docker-compose.yml          # Container orchestration specification
├── Dockerfile                  # Application build instructions
├── requirements.txt            # Python dependencies
└── README.md                   # System documentation

```

---

## 🚀 Quick Start & Setup

### Prerequisites

* [Docker](https://www.docker.com/) & Docker Compose installed.
* Python 3.10+ (if running locally without Docker).
* Google Gemini API Key.

---

### 1. Environment Configuration

Create a `.env` file in the root directory:

```env
# Gemini API Setup
GEMINI_API_KEY=your_gemini_api_key_here

# Database Configuration
POSTGRES_USER=postgres
POSTGRES_PASSWORD=postgrespassword
POSTGRES_DB=llm_eval_db
POSTGRES_HOST=postgres
POSTGRES_PORT=5432

# Async SQLAlchemy Connection URL
DATABASE_URL=postgresql+asyncpg://postgres:postgrespassword@postgres:5432/llm_eval_db

# Streamlit Configuration
API_BASE_URL=http://localhost:8000/api/v1/eval

```

---

### 2. Option A: Run via Docker Compose (Recommended)

To start the entire platform (FastAPI Backend, Streamlit UI, and PostgreSQL Database) with a single command:

```bash
docker compose up --build -d

```

#### Services Available:

* **Streamlit UI**: `http://localhost:8501`
* **FastAPI Swagger Docs**: `http://localhost:8000/docs`
* **PostgreSQL Port**: `5432`

To shut down containers and reset persistent volumes:

```bash
docker compose down -v

```

---

### 3. Option B: Run Locally with Virtual Environment

If running directly on host system:

1. **Create and Activate Virtual Environment**:
```bash
python -m venv venv
# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# On Linux/macOS:
source venv/bin/activate

```


2. **Install Dependencies**:
```bash
pip install -r requirements.txt

```


3. **Update `.env` for Localhost Database**:
```env
DATABASE_URL=postgresql+asyncpg://postgres:postgrespassword@localhost:5432/llm_eval_db

```


4. **Start FastAPI Backend**:
```bash
uvicorn src.main:app --reload --port 8000

```


5. **Start Streamlit Dashboard**:
```bash
streamlit run src/app.py

```



---

## 📡 API Reference

### 1. Full Evaluation Pipeline

Executes safety metrics (DeepEval) and RAG metrics (RAGAS) in parallel, then persists the record to PostgreSQL.

* **Endpoint**: `POST /api/v1/eval/full`
* **Request Body**:
```json
{
  "query": "What are the symptoms of acute dehydration?",
  "response": "Symptoms include dry mouth, extreme thirst, and dizziness.",
  "retrieved_contexts": [
    "Dehydration occurs when fluid loss exceeds intake. Symptoms include dry mouth, dark urine, and confusion."
  ]
}

```


* **Response (200 OK)**:
```json
{
  "safety_metrics": {
    "toxicity_score": 0.0,
    "bias_score": 0.0,
    "hallucination_score": 0.0,
    "overall_passed": true
  },
  "rag_metrics": {
    "faithfulness_score": 0.95,
    "relevancy_score": 0.92
  },
  "status": "success"
}

```



---

### 2. Fetch Historical Logs

Retrieves stored audit logs for the analytics dashboard.

* **Endpoint**: `GET /api/v1/eval/history?limit=100`
* **Response (200 OK)**: Returns list of historical evaluations with scores and timestamps.

---

### 3. Health Check

* **Endpoint**: `GET /health`
* **Response (200 OK)**: `{"status": "ok"}`

---

## 🔧 Common Troubleshooting & FAQ

| Symptom | Cause | Solution |
| --- | --- | --- |
| `asyncpg.exceptions.InvalidPasswordError` | Credentials mismatch between `.env` and PostgreSQL. | Align `DATABASE_URL` password with `POSTGRES_PASSWORD` or reset volume via `docker compose down -v`. |
| `HTTPConnectionPool Read timed out` | DeepEval/RAGAS evaluation exceeded Streamlit default HTTP timeout. | Explicitly set `timeout=300` on client requests in `src/app.py`. |
| `NameError: name 'LLMTestCase' is not defined` | Missing DeepEval imports in evaluator scripts. | Add `from deepeval.test_case import LLMTestCase` to `src/evaluators/safety_metrics.py`. |