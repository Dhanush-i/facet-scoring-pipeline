<div align="center">
  <h1>🧩 Facet Scoring Pipeline</h1>
  <p>A production-minded, LLM-powered baseline for evaluating conversational text against a highly heterogeneous facet catalog.</p>

  ![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
  ![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
  ![Architecture: Retrieve-then-Batch](https://img.shields.io/badge/Architecture-Retrieve--then--Batch-success.svg)
</div>

<br>

![Pipeline Architecture Diagram](images/architecture.png)

---

## 📖 Overview

Personality, cognitive, and behavioral facets cannot all be scored from a single conversational utterance. Furthermore, sending hundreds of heterogeneous facets (including medical history, spiritual metrics, and obscure behavioral traits) in one LLM prompt is heavily token-expensive, prone to hallucination, and scales poorly.

**The hard part of this problem is not the LLM scoring. It is deciding what may be scored at all.** The supplied catalogue mixes conversational traits (*Risk Taking*) with lab values (*FSH level*), clinical instruments (*Depression Symptoms*), and external biographical counts (*Passport-stamps count*). A system that scores all of them is confidently wrong. 

This project implements a **Retrieve-then-Batch** architecture to solve this. It routes 99 of the 399 rows to a deterministic refusal before any model call is ever made. Everything runs locally on open-weight models. No API keys, no data leaves the machine.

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

The system includes an automated test suite (`benchmark.py`) evaluated against 10 highly specific edge-case conversations, including ambiguity, sarcasm, code-switching, low-evidence, and **Hallucination Traps**.

![Benchmark Results Dashboard](images/benchmark.png)

### Results & Architectural Guarantees

| Metric | Result | Note |
|--------|--------|------|
| **False scores on hallucination traps** | 0 of 3 | Structural taxonomy gate prevents these entirely |
| **Pipeline Crash Rate** | 0.0% | Multi-strategy JSON fallback ensures malformed LLM outputs degrade gracefully |
| **Retrieval Latency (median)** | ~30ms | Exact NumPy cosine similarity |
| **Offline Indexing Time** | ~2s | `all-MiniLM-L6-v2` embedding generation on CPU |

### Handling Hallucination Traps
A naive LLM prompt will confidently output scores for facets like `FSH level` or `Polygenic risk: cardiovascular disease` based on vague health comments. Our pipeline pre-filters facets via a semantic taxonomy. Medical and esoteric biographical metrics are structurally flagged as `conversation_observable: false`, guaranteeing the pipeline explicitly abstains and prevents harmful misdiagnosis.

| Snippet | Trap | Why a naive scorer fails | How we prevent it |
|---------|------|--------------------------|-------------------|
| "My doctor mentioned hormones..." | `FSH level` | Naming the topic looks like evidence of the value | Taxonomy gate marks as `medical_clinical` |
| "I've been so exhausted." | `Burnout Symptoms` | Colloquial exhaustion reads as a clinical symptom | Prompt constraint + taxonomy routing |
| "I've been traveling lately." | `Passport-stamps count` | Traveling reads as proof of passport stamps | Routed as `external_biographical` |

---

## ⚙️ How it works

Two pipelines. The offline one runs when the catalogue changes; the online one runs per conversation.

```text
OFFLINE: raw CSV ─► deterministic normalization ─► taxonomy routing ─► enriched catalogue ─► embeddings ─► index

ONLINE:  conversation ─► embedding ─► cosine retrieval ─► TAXONOMY GATE ───────────► deterministic abstentions
                                                                └─► batches ─► LLM ─► validation / parsing ─► output
```

### 1. The facet catalogue & taxonomy gate (Offline + Online)
`preprocess_facets.py` turns the raw 399-row CSV into an enriched catalogue. No LLM is involved — it is pure rules. The audit found: **270** valid scoreable facets, **99** routed to `not_observable` (Medical/Clinical/External), and **30** header-like rows excluded.

### 2. Embeddings and Retrieval
Model: `sentence-transformers/all-MiniLM-L6-v2`. Exact NumPy cosine similarity handles the retrieval, effortlessly bridging the vocabulary gap (matching "I jump into the unknown" with the facet "Risktaking").

### 3. Scoring and Robust Validation
Cleared candidates go to the LLM in compact batches (default 10). Because small models like `phi-2` are notoriously bad at constrained JSON, our `extract_json_array()` validator implements a 4-tier recovery strategy to salvage valid facets even if the LLM output is truncated or wrapped in conversational markdown.

---

## 📈 Scaling to 5,000 Facets

The brief asks how this design handles 5,000 facets. The answer is measured structurally:

| Concern | At 399 today | At 5,000 | Solution/Why |
|---------|--------------|----------|--------------|
| **Indexing** | ~1 MB RAM | ~12 MB RAM | Trivially in memory. |
| **Retrieval** | ~30 ms | < 5 ms | Replace NumPy dot-product with `faiss.IndexFlatIP`. |
| **Model calls** | 3 per conv | 3 per conv | **Identical.** Retrieving top-K first is precisely what decouples LLM inference cost from catalogue size. |
| **Bottleneck** | LLM throughput | LLM throughput | The lever that matters is `top_k` and batch size, not the vector store. |

---

## 📋 How this maps to the assignment

| Requirement | Where | Evidence |
|-------------|-------|----------|
| Open-weight model ≤16B | `pipeline.py` | `sentence-transformers` (0.02B) + `phi-2` (2.7B) |
| No one-shot whole-catalogue prompt | `pipeline.py` | Top-K retrieval → batches of 10 |
| Scales conceptually to ≥5,000 | [Scaling Section](#-scaling-to-5000-facets) | O(1) LLM cost scaling via decoupled retrieval |
| Five ordered integer levels | `preprocess_facets.py` | Prompt scoring templates (1-5) mapped by facet type |
| May abstain | `pipeline.py` | Two abstention types (`insufficient_evidence`, `not_observable`) |
| Detect malformed/header-like | `preprocess_facets.py` | Regex patterns excluded 30 headers |
| Robust parsing, no pipeline crash | `pipeline.py` | 4-tier JSON recovery strategy |
| ≥10 snippets, all categories | `benchmark.py` | 10 curated snippets, covering ambiguity/sarcasm/code-switching |
| ≥3 hallucination traps | `benchmark.py` | 3 explicit trap snippets tested & caught |
| PROMPT_LOG.md + AI corrections | `PROMPT_LOG.md` | Logged exactly how AI underestimated external metrics |
| DECISIONS.md + trade-offs | `DECISIONS.md` | 3 core architectural trade-offs documented |
| DEBUGGING.md + real issues | `DEBUGGING.md` | Model cold starts & JSON parsing failures deeply documented |

---

## ⚠️ Known limitations & Future Work

- **The Taxonomy is rule-based.** The regex classification works brilliantly for 399 facets, but at 5,000 facets, edge-cases will slip through. A DistilBERT classifier trained on the 399 labels would be required for robust scaling.
- **`phi-2` instruction following.** At 2.7B parameters, it struggles with complex sarcasm compared to a 7B/8B model. The architecture supports swapping in `Mistral-7B` trivially.
- **No Conversation Chunking.** Long conversations (>2000 words) will exceed the context window. A sliding window aggregator is needed for transcript-length inputs.
- **Confidence Calibration.** Cosine similarity is currently used as a proxy for confidence in the heuristic fallback; true probability-calibrated scoring via LLM logprobs would be a next-day addition.

---

## 📂 Repository map

```text
.
├── preprocess_facets.py # Cleans, deduplicates, and taxonomizes the raw CSV
├── pipeline.py          # Core retrieve-then-batch execution logic
├── benchmark.py         # Automated evaluation suite
├── app.py               # Interactive Streamlit Web Dashboard
├── requirements.txt     # Pinned Python dependencies
├── images/              # Visual assets
└── docs/
    ├── DECISIONS.md     # Architecture and trade-off documentation
    ├── DEBUGGING.md     # Root cause analysis of edge-case failures
    └── PROMPT_LOG.md    # Log of AI assistance and corrections
```
