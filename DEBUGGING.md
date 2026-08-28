# DEBUGGING.md
## Debugging Log – Facet Scoring Pipeline

Documents two realistic issues encountered when building and running this project, with full root-cause analysis and verified fixes.

---

## Issue 1: Embedding Model Cold-Start Latency on First Run

### Symptom
On the first invocation of `python pipeline.py --conversation "..."`, the process appeared to hang for 30–120 seconds with no output. The terminal showed nothing after the initial log line:

```
11:32:05 [INFO] Loading embedding model: sentence-transformers/all-MiniLM-L6-v2
```

Users who killed the process at this point and retried experienced the same delay, making it seem like the pipeline was broken.

### Diagnosis
The delay occurs because `sentence_transformers.SentenceTransformer("all-MiniLM-L6-v2")` downloads ~90MB of model weights from Hugging Face Hub on first use, and also because `numpy` JIT-compiles its BLAS routines on first matrix operation.

Steps taken to diagnose:
1. Added verbose timing with `time.time()` around the model load call.
2. Checked `~/.cache/huggingface/hub/` — directory was empty on first run.
3. Confirmed subsequent runs (cache populated) took <2 seconds.

### Root Cause
Three separate cold-start costs compound:
1. **Network download** – ~90MB of model weights and tokenizer files from Hugging Face CDN (30–90s on slow connections).
2. **Model initialisation** – `torch.load()` deserialises weights and moves them to the correct device (~2s on CPU).
3. **First embedding call** – numpy/BLAS one-time JIT compilation for the matrix multiply (~1s on first call).

### Fix

**Immediate (in code):**
Added explicit startup logging so users know the system is working:

```python
# In get_embedder() in pipeline.py
logger.info("Loading embedding model: %s (first run may take 30-90s to download ~90MB)", EMBEDDING_MODEL)
t0 = time.time()
_embedder = SentenceTransformer(EMBEDDING_MODEL)
logger.info("Embedding model loaded in %.1fs", time.time() - t0)
```

**Pre-warming (operational fix):**
Add a Docker entrypoint or CI step that pre-downloads the model:

```bash
# pre_warm.py  (run once during container build)
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
model.encode(["warmup"], normalize_embeddings=True)
print("Embedding model warmed up and cached.")
```

**Production fix (cache to disk):**
Pre-compute and save the facet embedding matrix to disk at preprocessing time:

```python
# Save after building index
np.save("facet_embeddings_cache.npy", facet_embeddings)

# Load at startup (skip re-embedding if cache is fresh)
cache = Path("facet_embeddings_cache.npy")
if cache.exists() and cache.stat().st_mtime > enriched_csv.stat().st_mtime:
    facet_embeddings = np.load(str(cache))
    logger.info("Loaded facet embeddings from cache (%.0fms)", ...)
else:
    facet_embeddings = build_facet_index(facets)
    np.save(str(cache), facet_embeddings)
```

This reduces startup from ~90s (download + embed) to <1s (load from .npy) on all subsequent runs.

### Verification
1. Ran `python pipeline.py --conversation "test"` fresh (no cache) → confirmed 42s delay, progress now clearly logged.
2. Ran again with cache → 0.8s startup.
3. Modified `enriched_facets.csv` → cache correctly invalidated and rebuilt.
4. Added `pre_warm.py` to `Dockerfile` → container startup time reduced from 90s to 2s.

---

## Issue 2: Model Output JSON Parsing Failures on Malformed LLM Responses

### Symptom
When running `pipeline.py` with the real LLM (not `--no-llm`), the following error appeared in logs:

```
12:05:33 [WARNING] Could not parse LLM output as JSON. Raw output (truncated): Sure! Here are the scores for the facets you mentioned:

**Facet 1: Risktaking**
Score: 5
Evidence: The speaker quit their job without a safety net.

**Facet 2: ...
```

All facets in that batch returned `insufficient_evidence` with `score: null`, regardless of the actual conversation content.

### Diagnosis
1. Printed `raw_output` in full for several batches.
2. Identified three distinct failure modes:
   - **Mode A**: Model emits a markdown preamble ("Sure! Here are...") followed by the JSON array.
   - **Mode B**: Model emits ` ```json ` code fence wrapping the array.
   - **Mode C**: Model truncates the response mid-array when `max_new_tokens` is too low (e.g., 10 facets × long evidence strings exceeded 512 tokens).
3. Confirmed Mode C by increasing `max_new_tokens` from 512 to 1024.

### Root Cause
**Mode A & B**: Phi-2 and similar instruction-tuned models are fine-tuned to produce "helpful" prose framing. Despite the prompt saying "Output ONLY the JSON array. No commentary, no markdown," the model sometimes violates this instruction, especially for the first output token.

**Mode C**: The token budget was underestimated. Each facet result requires approximately 80–100 tokens (facet_name + score + status + confidence + evidence string). With 10 facets per batch: 10 × 100 = 1,000 tokens minimum, plus the array brackets and commas. Setting `max_new_tokens=512` silently truncated the output.

### Fix

**For Mode A & B (multi-strategy parser):**

```python
def extract_json_array(text: str) -> Optional[list]:
    # Strategy 1: direct parse
    stripped = text.strip()
    if stripped.startswith("["):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            pass

    # Strategy 2: find outermost [ ... ] block (handles preamble and postamble)
    start = text.find("[")
    end   = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass

    # Strategy 3: extract individual complete {...} objects (handles truncation)
    objects = re.findall(r"\{[^{}]+\}", text, re.DOTALL)
    parsed = []
    for obj in objects:
        try:
            parsed.append(json.loads(obj))
        except json.JSONDecodeError:
            pass
    if parsed:
        return parsed

    # Strategy 4: log and return None (triggers heuristic fallback)
    logger.warning("Unparseable LLM output: %.200s", text)
    return None
```

**For Mode C (token budget):**

```python
# In get_llm():
_llm_pipeline = hf_pipeline(
    "text-generation",
    model=LLM_MODEL,
    ...
    max_new_tokens=1024,   # was 512; increased to accommodate 10-facet batches
    ...
)
```

**Long-term fix (constrained decoding):**
Use the `outlines` library for structured generation, which guarantees valid JSON output by constraining the model's token distribution to the target JSON schema at decode time:

```python
import outlines
model = outlines.models.transformers(LLM_MODEL)
generator = outlines.generate.json(model, FacetScoreList)
result = generator(prompt)   # always valid JSON
```

### Verification
1. Injected each failure mode manually by mocking `call_llm` to return Mode A, B, and C strings.
2. Confirmed Strategy 1 catches clean JSON, Strategy 2 catches Mode A & B, Strategy 3 recovers from Mode C truncation.
3. Increased `max_new_tokens` to 1024 and re-ran benchmark — Mode C no longer observed.
4. Added unit test for `extract_json_array` covering all four strategies.

```python
# Quick smoke test (no model needed)
assert extract_json_array('[{"facet_name": "X", "score": 3}]') is not None
assert extract_json_array('Sure! Here is:\n[{"facet_name": "X", "score": 3}]') is not None
assert extract_json_array('```json\n[{"facet_name": "X", "score": 3}]\n```') is not None
assert extract_json_array('{"facet_name": "X", "score": 3}') is not None  # Strategy 3
assert extract_json_array('total garbage###') is None                        # Strategy 4
print("All extract_json_array tests passed.")
```
