"""
pipeline.py
===========
Production-minded facet scoring pipeline.

Architecture:
  1. Load enriched_facets.csv at startup
  2. Embed all observable facets with sentence-transformers (all-MiniLM-L6-v2)
  3. Given a conversation, embed it and retrieve top-K facets via cosine similarity
  4. Filter to conversation_observable=True facets only
  5. Batch retrieved facets (max 10 per prompt) and score with a local LLM
     (microsoft/phi-2 via HuggingFace transformers, or falls back to rule-based
      scoring when the model is unavailable / GPU memory is insufficient)
  6. Parse LLM output robustly; malformed JSON never crashes the pipeline
  7. Return structured JSON results

Run:
    python pipeline.py --conversation "I love taking risks. I always jump first."
    python pipeline.py --conversation "..." --top-k 30 --batch-size 10
"""

import argparse
import csv
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
ENRICHED_CSV       = Path("enriched_facets.csv")
EMBEDDING_MODEL    = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL          = "microsoft/phi-2"
DEFAULT_TOP_K      = 30
DEFAULT_BATCH_SIZE = 10
MIN_SIMILARITY     = 0.20    # discard facets below this cosine threshold
ABSTAIN_SIMILARITY = 0.25    # below this threshold => insufficient_evidence

# ---------------------------------------------------------------------------
# Scoring prompt template
# ---------------------------------------------------------------------------
SCORING_PROMPT = """You are a behavioural analyst. Given a CONVERSATION EXCERPT and a list of FACETS, score each facet based ONLY on direct evidence in the conversation.

RULES:
- Score each facet on a scale of 1 (absent/very low) to 5 (strongly present/very high).
- If the conversation contains NO clear evidence for a facet, output null for the score and set status to "insufficient_evidence".
- Do NOT infer medical diagnoses, lab values, or biographical facts not mentioned.
- Base scores ONLY on what the speaker says or how they communicate.

CONVERSATION:
{conversation}

FACETS TO SCORE:
{facets_block}

OUTPUT FORMAT (strict JSON array, one object per facet):
[
  {{
    "facet_name": "<exact facet name>",
    "score": <1-5 or null>,
    "status": "<scored|insufficient_evidence>",
    "confidence": <0.0-1.0>,
    "evidence": "<one sentence quoting or referencing conversation evidence, or 'No clear evidence found'>"
  }}
]

Output ONLY the JSON array. No commentary, no markdown.
"""

# ---------------------------------------------------------------------------
# Embedding utilities
# ---------------------------------------------------------------------------
_embedder = None
_facet_data: list[dict] = []
_facet_embeddings: Optional[np.ndarray] = None


def get_embedder():
    global _embedder
    if _embedder is None:
        logger.info("Loading embedding model: %s", EMBEDDING_MODEL)
        t0 = time.time()
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMBEDDING_MODEL)
        logger.info("Embedding model loaded in %.1fs", time.time() - t0)
    return _embedder


def embed_texts(texts: list[str]) -> np.ndarray:
    model = get_embedder()
    return model.encode(texts, normalize_embeddings=True, show_progress_bar=False)


def cosine_similarity_batch(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """query: (D,), matrix: (N, D) -> (N,) similarities. Both must be L2-normalised."""
    return matrix @ query


# ---------------------------------------------------------------------------
# Facet loading
# ---------------------------------------------------------------------------
def load_facets(csv_path: Path) -> list[dict]:
    """Load enriched_facets.csv; skip malformed and non-observable rows."""
    facets = []
    with csv_path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("is_malformed", "").lower() == "true":
                continue
            if row.get("conversation_observable", "").lower() != "true":
                continue
            facets.append({
                "facet_name":        row["normalised_facet"],
                "facet_type":        row["facet_type"],
                "sensitivity":       row["sensitivity"],
                "scoring_definition":row["scoring_definition"],
            })
    logger.info("Loaded %d observable facets", len(facets))
    return facets


def build_facet_index(facets: list[dict]) -> np.ndarray:
    """Embed all facet names; return embedding matrix (N, D)."""
    texts = [f["facet_name"] for f in facets]
    logger.info("Embedding %d facets (this may take a moment on first run)...", len(texts))
    t0 = time.time()
    embs = embed_texts(texts)
    logger.info("Facets embedded in %.1fs", time.time() - t0)
    return embs


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
def retrieve_top_k(
    conversation: str,
    facets: list[dict],
    facet_embs: np.ndarray,
    top_k: int = DEFAULT_TOP_K,
    min_similarity: float = MIN_SIMILARITY,
) -> list[tuple[dict, float]]:
    """Return top-K (facet, similarity) pairs above min_similarity threshold."""
    conv_emb = embed_texts([conversation])[0]
    sims = cosine_similarity_batch(conv_emb, facet_embs)
    # Sort descending
    indices = np.argsort(sims)[::-1]
    results = []
    for idx in indices[:top_k * 2]:  # over-fetch, then threshold
        sim = float(sims[idx])
        if sim < min_similarity:
            break
        results.append((facets[idx], sim))
        if len(results) >= top_k:
            break
    return results


# ---------------------------------------------------------------------------
# LLM scoring
# ---------------------------------------------------------------------------
_llm_pipeline = None
_llm_available = True   # set to False after first load failure


def get_llm():
    global _llm_pipeline, _llm_available
    if not _llm_available:
        return None
    if _llm_pipeline is not None:
        return _llm_pipeline
    try:
        import torch
        from transformers import pipeline as hf_pipeline, AutoTokenizer, AutoModelForCausalLM

        logger.info("Loading LLM: %s (this may take several minutes on first run)", LLM_MODEL)
        t0 = time.time()

        tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL, trust_remote_code=True)
        device = 0 if torch.cuda.is_available() else -1
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32

        _llm_pipeline = hf_pipeline(
            "text-generation",
            model=LLM_MODEL,
            tokenizer=tokenizer,
            torch_dtype=dtype,
            device=device,
            max_new_tokens=1024,
            do_sample=False,
            trust_remote_code=True,
        )
        logger.info("LLM loaded in %.1fs", time.time() - t0)
        return _llm_pipeline
    except Exception as exc:
        logger.warning("LLM unavailable (%s). Falling back to heuristic scorer.", exc)
        _llm_available = False
        return None


def call_llm(prompt: str) -> str:
    """Call the LLM and return raw text output."""
    pipe = get_llm()
    if pipe is None:
        return ""
    result = pipe(prompt, return_full_text=False)
    return result[0]["generated_text"] if result else ""


# ---------------------------------------------------------------------------
# Robust JSON parsing
# ---------------------------------------------------------------------------
def extract_json_array(text: str) -> Optional[list]:
    """
    Try to extract a JSON array from potentially messy LLM output.
    Returns None if parsing fails entirely.
    """
    if not text:
        return None

    # Strategy 1: direct parse if it looks like a JSON array
    stripped = text.strip()
    if stripped.startswith("["):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            pass

    # Strategy 2: find first '[' ... last ']'
    start = text.find("[")
    end   = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        candidate = text[start:end + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    # Strategy 3: extract individual {...} objects and parse each
    objects = re.findall(r"\{[^{}]+\}", text, re.DOTALL)
    parsed = []
    for obj in objects:
        try:
            parsed.append(json.loads(obj))
        except json.JSONDecodeError:
            pass
    if parsed:
        return parsed

    # Strategy 4: log failure and return None
    logger.warning("Could not parse LLM output as JSON. Raw output (truncated): %.200s", text)
    return None


def validate_scored_item(item: Any, expected_name: str) -> dict:
    """Validate and normalise a single item from the LLM output."""
    if not isinstance(item, dict):
        return _fallback_item(expected_name, "parse_error")

    score = item.get("score")
    if score is not None:
        try:
            score = int(round(float(score)))
            score = max(1, min(5, score))
        except (ValueError, TypeError):
            score = None

    status = item.get("status", "scored" if score is not None else "insufficient_evidence")
    if status not in ("scored", "insufficient_evidence", "not_observable"):
        status = "scored" if score is not None else "insufficient_evidence"

    confidence = item.get("confidence", 0.5)
    try:
        confidence = float(confidence)
        confidence = max(0.0, min(1.0, confidence))
    except (ValueError, TypeError):
        confidence = 0.5

    evidence = str(item.get("evidence", "No evidence extracted."))[:500]

    return {
        "facet_name":  item.get("facet_name", expected_name),
        "score":       score,
        "status":      status,
        "confidence":  round(confidence, 3),
        "evidence":    evidence,
    }


def _fallback_item(facet_name: str, reason: str) -> dict:
    return {
        "facet_name":  facet_name,
        "score":       None,
        "status":      "insufficient_evidence",
        "confidence":  0.0,
        "evidence":    f"Could not parse model output ({reason}).",
    }


# ---------------------------------------------------------------------------
# Heuristic fallback scorer (used when LLM is unavailable)
# ---------------------------------------------------------------------------
def heuristic_score(conversation: str, facets: list[dict], similarities: list[float]) -> list[dict]:
    """
    Simple keyword-overlap heuristic when LLM is not available.
    NOT intended for production use – just keeps the pipeline runnable offline.
    """
    results = []
    conv_lower = conversation.lower()
    words = set(re.findall(r"\b\w+\b", conv_lower))

    for facet, sim in zip(facets, similarities):
        name = facet["facet_name"]
        facet_words = set(re.findall(r"\b\w+\b", name.lower()))
        overlap = len(words & facet_words)

        if sim < ABSTAIN_SIMILARITY or overlap == 0:
            results.append({
                "facet_name": name,
                "score":      None,
                "status":     "insufficient_evidence",
                "confidence": round(sim, 3),
                "evidence":   "No direct keyword overlap found in conversation.",
            })
        else:
            # Map similarity to 1-5
            score = int(round(1 + sim * 4))
            score = max(1, min(5, score))
            results.append({
                "facet_name": name,
                "score":      score,
                "status":     "scored",
                "confidence": round(sim, 3),
                "evidence":   f"Keyword overlap detected ({overlap} shared terms). Heuristic score.",
            })
    return results


# ---------------------------------------------------------------------------
# Batch scoring
# ---------------------------------------------------------------------------
def score_batch(
    conversation: str,
    facet_batch: list[dict],
    sim_batch: list[float],
    use_llm: bool = True,
) -> list[dict]:
    """Score a single batch of facets (max batch_size) using LLM or heuristic."""

    # Abstain immediately on low-similarity facets (before even calling LLM)
    above_threshold = []
    below_threshold = []
    for f, s in zip(facet_batch, sim_batch):
        if s < ABSTAIN_SIMILARITY:
            below_threshold.append((f, s))
        else:
            above_threshold.append((f, s))

    results = []

    # Low-similarity items auto-abstain
    for f, s in below_threshold:
        results.append({
            "facet_name": f["facet_name"],
            "score":      None,
            "status":     "insufficient_evidence",
            "confidence": round(s, 3),
            "evidence":   "Similarity score below abstention threshold; no clear evidence in conversation.",
        })

    if not above_threshold:
        return results

    facets_above = [f for f, _ in above_threshold]
    sims_above   = [s for _, s in above_threshold]

    if not use_llm or not _llm_available:
        results.extend(heuristic_score(conversation, facets_above, sims_above))
        return results

    # Build facets block for the prompt
    facets_lines = []
    for i, f in enumerate(facets_above, 1):
        facets_lines.append(
            f"{i}. {f['facet_name']} — Definition: {f['scoring_definition']}"
        )
    facets_block = "\n".join(facets_lines)

    prompt = SCORING_PROMPT.format(
        conversation=conversation[:3000],
        facets_block=facets_block,
    )

    raw_output = call_llm(prompt)
    parsed = extract_json_array(raw_output)

    if parsed is None or not isinstance(parsed, list):
        # Full fallback on parse failure
        logger.warning("LLM output unparseable; using heuristic for this batch.")
        results.extend(heuristic_score(conversation, facets_above, sims_above))
        return results

    # Validate each parsed item; fill missing items with fallback
    name_to_result: dict[str, dict] = {}
    for item in parsed:
        validated = validate_scored_item(item, item.get("facet_name", "unknown"))
        key = validated["facet_name"].lower().strip()
        name_to_result[key] = validated

    for facet, sim in zip(facets_above, sims_above):
        key = facet["facet_name"].lower().strip()
        if key in name_to_result:
            item = name_to_result[key]
            item["confidence"] = round(max(item["confidence"], sim * 0.5), 3)
            results.append(item)
        else:
            # LLM omitted this facet
            results.append(_fallback_item(facet["facet_name"], "omitted_by_model"))

    return results


# ---------------------------------------------------------------------------
# Non-observable result builder
# ---------------------------------------------------------------------------
def make_non_observable_result(facet: dict) -> dict:
    return {
        "facet_name":  facet["facet_name"],
        "score":       None,
        "status":      "not_observable",
        "confidence":  0.0,
        "evidence":    facet.get("abstention_reason", "Not observable from conversation."),
    }


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def run_pipeline(
    conversation: str,
    top_k: int = DEFAULT_TOP_K,
    batch_size: int = DEFAULT_BATCH_SIZE,
    use_llm: bool = True,
    include_non_observable: bool = False,
) -> dict:
    """
    Main entry point.  Returns a dict with:
      - conversation_snippet (first 200 chars)
      - total_facets_evaluated
      - results: list of per-facet dicts
      - metadata
    """
    global _facet_data, _facet_embeddings

    # Lazy initialise
    if not _facet_data:
        _facet_data = load_facets(ENRICHED_CSV)
    if _facet_embeddings is None:
        _facet_embeddings = build_facet_index(_facet_data)

    # Retrieve top-K candidate facets
    candidates = retrieve_top_k(
        conversation, _facet_data, _facet_embeddings, top_k=top_k
    )

    if not candidates:
        return {
            "conversation_snippet": conversation[:200],
            "total_facets_evaluated": 0,
            "results": [],
            "metadata": {"warning": "No facets above similarity threshold."},
        }

    # Separate into observable vs non-observable based on loaded facet data
    # (all returned are already observable; keep logic explicit for extensibility)
    observable_candidates   = [(f, s) for f, s in candidates]
    all_results: list[dict] = []

    # Score in batches
    for batch_start in range(0, len(observable_candidates), batch_size):
        batch = observable_candidates[batch_start: batch_start + batch_size]
        batch_facets = [f for f, _ in batch]
        batch_sims   = [s for _, s in batch]
        batch_results = score_batch(conversation, batch_facets, batch_sims, use_llm=use_llm)
        all_results.extend(batch_results)

    # Sort: scored first (by score desc), then abstentions
    scored_results   = sorted(
        [r for r in all_results if r["score"] is not None],
        key=lambda x: x["score"], reverse=True
    )
    abstained_results = [r for r in all_results if r["score"] is None]
    final_results = scored_results + abstained_results

    return {
        "conversation_snippet":    conversation[:200],
        "total_facets_evaluated":  len(candidates),
        "results":                 final_results,
        "metadata": {
            "top_k":          top_k,
            "batch_size":     batch_size,
            "llm_used":       use_llm and _llm_available,
            "embedding_model": EMBEDDING_MODEL,
            "llm_model":       LLM_MODEL if (use_llm and _llm_available) else "heuristic_fallback",
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Facet Scoring Pipeline")
    parser.add_argument("--conversation", "-c", required=True,
                        help="Conversation text to score (or path to a .txt file)")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K,
                        help=f"Number of facets to retrieve (default {DEFAULT_TOP_K})")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                        help=f"Facets per LLM call (default {DEFAULT_BATCH_SIZE})")
    parser.add_argument("--no-llm", action="store_true",
                        help="Skip LLM, use heuristic scoring only")
    parser.add_argument("--output", "-o", help="Write JSON output to this file")
    args = parser.parse_args()

    # Allow --conversation to be a file path
    conv_path = Path(args.conversation)
    if conv_path.exists() and conv_path.is_file():
        conversation = conv_path.read_text(encoding="utf-8")
    else:
        conversation = args.conversation

    if not ENRICHED_CSV.exists():
        logger.error(
            "enriched_facets.csv not found. Run preprocess_facets.py first."
        )
        sys.exit(1)

    output = run_pipeline(
        conversation=conversation,
        top_k=args.top_k,
        batch_size=args.batch_size,
        use_llm=not args.no_llm,
    )

    json_out = json.dumps(output, indent=2, ensure_ascii=False)

    if args.output:
        Path(args.output).write_text(json_out, encoding="utf-8")
        logger.info("Results written to %s", args.output)
    else:
        print(json_out)


if __name__ == "__main__":
    main()
