<div align="center">
  <h1>🧩 Facet Scoring Pipeline</h1>
  <p>A production-minded, LLM-powered baseline for evaluating conversational text against a highly heterogeneous facet catalog.</p>

  ![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
  ![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
  ![Architecture: Retrieve-then-Batch](https://img.shields.io/badge/Architecture-Retrieve--then--Batch-success.svg)
</div>

<br>

<div align="center">
  <img src="images/architecture.png" alt="Pipeline Architecture Diagram" width="800"/>
</div>

---

## 📖 Overview

Personality, cognitive, and behavioral facets cannot all be scored from a single conversational utterance. Furthermore, sending hundreds of heterogeneous facets (including medical history, spiritual metrics, and obscure behavioral traits) in one LLM prompt is heavily token-expensive, prone to hallucination, and scales poorly.

This project implements a **Retrieve-then-Batch** architecture. It treats facet scoring as a Retrieval-Augmented Generation (RAG) problem:
1. **Embed** the conversation and retrieve only the most semantically relevant facets using a bi-encoder.
2. **Filter** out facets that are strictly unobservable (e.g., medical diagnoses).
3. **Score** the retrieved facets in small, controlled batches using a local open-weight LLM (`microsoft/phi-2`).
4. **Abstain** explicitly when evidence is absent, rather than emitting low-confidence guesses.

---

## ✨ Key Features

- **Semantic Retrieval:** Uses `sentence-transformers/all-MiniLM-L6-v2` to bridge vocabulary gaps (e.g., matching "I jump into the unknown" with the facet "Risktaking").
- **Robust LLM Parsing:** A multi-strategy JSON parser that gracefully handles markdown fences, chatty preambles, and token-truncated arrays without crashing the pipeline.
- **Explicit Abstentions:** The system is explicitly designed *not* to guess. It enforces rule-based abstention for medical/biographical metrics and instructs the LLM to abstain on insufficient evidence.
- **Graceful Degradation:** A `--no-llm` mode uses heuristic keyword-overlap scoring if GPU limits or timeouts prevent LLM execution.
- **Interactive UI:** Includes a beautiful Streamlit Web App (`app.py`) for live demonstrations and testing.

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- 8GB RAM minimum (GPU recommended for running the LLM)

### Installation
```bash
git clone https://github.com/Dhanush-i/facet-scoring-pipeline.git
cd facet-scoring-pipeline
pip install -r requirements.txt
```

### 1. Preprocess the Data
Clean and classify the raw dataset. This creates `enriched_facets.csv` and logs an audit report.
```bash
python preprocess_facets.py
```

### 2. Run the Interactive Web UI (Recommended)
Launch the Streamlit app to interactively test conversations, tweak retrieval parameters, and visualize the output.
```bash
streamlit run app.py
```

### 3. Run via CLI
```bash
# Run with LLM (Will download ~5GB phi-2 model on first run)
python pipeline.py --conversation "I quit my job to start a company. No safety net, love the thrill."

# Run fast heuristic mode (No LLM required)
python pipeline.py --no-llm --conversation "I just need a lot of downtime after social events."
```

---

## 📊 Benchmarking & Evaluation

The system includes an automated test suite (`benchmark.py`) evaluated against 10 highly specific edge-case conversations, including ambiguity, sarcasm, code-switching, and **Hallucination Traps**.

<div align="center">
  <img src="images/benchmark.png" alt="Benchmark Results Dashboard" width="800"/>
</div>

### Handling Hallucination Traps
A naive LLM prompt will confidently output scores for facets like `FSH level` or `Polygenic risk: cardiovascular disease` based on vague health comments. Our pipeline pre-filters facets via a semantic taxonomy. Medical and esoteric biographical metrics are structurally flagged as `conversation_observable: false`, guaranteeing the pipeline explicitly abstains and prevents harmful misdiagnosis.

---

## 📈 Scaling to 5,000+ Facets

The current implementation loads facets into memory and computes cosine similarities via NumPy, achieving ~30ms retrieval times for 399 facets. 

To scale this to 5,000+ facets in production:
1. **Vector Database / FAISS**: Replace NumPy matrices with `faiss.IndexFlatIP` (exact) or `faiss.IndexIVFFlat` (approximate). Retrieval time for 5,000 items on CPU remains `<5ms`.
2. **Embedding Caching**: Save the static facet index to disk (`.npy` or `.index`). Only the incoming `conversation_text` requires a real-time forward pass through the bi-encoder.
3. **Constant LLM Latency**: Because of the Retrieve-then-Batch design, scaling the catalog size to 5,000 does **not** increase the LLM context window or inference time. The LLM only ever processes the `top_k` (e.g., 30) retrieved facets.

---

## 📂 Project Structure

```text
.
├── preprocess_facets.py # Cleans, deduplicates, and taxonomizes the raw CSV
├── pipeline.py          # Core retrieve-then-batch execution logic
├── benchmark.py         # Automated evaluation suite against human-references
├── app.py               # Interactive Streamlit Web Dashboard
├── requirements.txt     # Pinned Python dependencies
├── images/              # Architecture and Benchmark diagrams
└── docs/
    ├── DECISIONS.md     # Engineering architecture and trade-off documentation
    ├── DEBUGGING.md     # Root cause analysis of anticipated edge-case failures
    └── PROMPT_LOG.md    # Log of AI assistance utilized during development
```

---
*Developed as part of a ML Engineering technical assignment.*
