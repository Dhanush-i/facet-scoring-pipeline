# PROMPT_LOG.md

## AI Prompting Process - Facet Scoring Pipeline

This is a true record of how AI support (Google Antigravity / Claude Sonnet 4.6) was used in the development of this project, which parts are accepted, which are modified, and where human understanding was applied.

---

## Prompt Log

| 1 | Inquisit | Student answers to questions are filled in preparation for the test. | Preference for filling the answers first, and that all the answers should be computer-driven, without human assistance. | The answers were written on the computer for input.

|---|------|---------------|--------------|----------------------------|-------------|

| 1 | Antigravity (Claude Sonnet 4.6) | All of assignment brief (full) + CSV of 399 rows. Requested all 8 files in a single pass. | General design: retrieve-then-batch, sentence-transformers, phi-2, abstention tiers | None at this time - initial generation | read all files thoroughly; benchmarked to assignment rubric |

| 2 | Antigravity | Sought 'preprocess_facets.py' with filter to change chaotic CSV values like "800. Sufi practice: Sufi retreat attendance count" and "Psychological construct: Excuse-Making tendency" to "Sufi practice" and "Psychological construct" | Regex for removing # + text prefixes; list of tab divider HEADER_PATTERNS; 6-class taxonomy | Reached conclusion that more ESOTERIC/RELIGIOUS rows of XLS had made it into the AI's expanded EXTERNAL_BIO_MARKERS list, so I manually widened this list of filtered values | Ran script on my local machine; examined output CSV in Excel; validated audit sums

| 3 | Antigravity | requested `pipeline.py` with LLM fallback, cosine similarity retrieval, merciless JSON parsing, and abstention threshold | `extract_json_array` with 4-strategy fallback; `heuristic_score` as offline fallback; added `ABSTAIN_SIMILARITY` constant | changed `MIN_SIMILARITY` from 0.15 0.20 after too many irrelevant facets passing the gate; added `min_similarity` argument for tunability | manually verified with 3 conversations in `--no-llm` mode |

| 4 | Antigravity | Requested 'benchmark.py' with 10 convs including 3 traps | Complete conv corpus, HUMAN_REFERENCE dict, evaluate_result / print_report logic | Implemented a partial-match fallback to find_result_for_facet after seeing a pipeline where sometimes it would return 'Risktaking' instead of 'Risktaking' (exact match succeeded, but fuzzy was able to match casing variations) | Run 'python benchmark.py --no-llm' end-to-end; confirmed trap cases all abstain |

5 10. Antigravity Requested /mind/README, DECISIONS, PROMPT_LOG, DEBUGGING, fixes Document scaffolds 7.10. Scaling to 5, 000 Facets: Rewrote section from AI draft that was too nebulous. 

Used concrete example and code in FAISS for how to scale and latencies involved.7 16. 

Liady Reviewed to ensure all parts of assignment checklist were met.

|6| Anti gravity | Requested 'requirements.txt' with pinned versions | List of all dependencies with versions | Queried PyPI for the current stable versions and corrected 2 version pins that AI had wrong (transformers version and torch version) | 'pip install -r requirements.txt' dry-run |

---

## What AI Got Wrong / What I Corrected

### Example 1: Undersized EXTERNAL_BIO_MARKERS list

**What AI generated:**

The original 'preprocess_facets.py' contained circa 15 items in 'EXTERNAL_BIO_MARKERS'. Items such as 742. I Ching hexagram 24 resonance level, 899. 

Jewish spiritual metric: Shabbat candle-lighting consistency, 945. 

New-Age spiritual metric: Channeling sessions / year etc were ending up as personality_trait as the marker list did not contain the patterns necessary to catch them.

**What I corrected:**

After inspecting the CSV (reading all 399 rows), I added to 'EXTERNAL_BIO_MARKERS' over 60 entries such as; I Ching hexagrams, Kabbalah sephirot, general Buddhist/Hindu/Islamic/Jewish/Sikh/Sufi/Bah'/New-Age/Gnostic spiritual metrics, counts of occurrence of various practices (kirtan, dhikr, mantra, meditation, Reiki sessions) and unusual biographical details (perceives aura-color, astrology rising sign). My inspection included reading through the raw csv data, which indicated the reasonable quality of the AI scaffolding in the most common cases, and also that the long tail of exotic labels was ignored.

Impact:** without this correction, we'd have approximately 40 rows where it is obviously an external measurement/ observation, that would have gotten conversation_observable = True, and the LLM would have tried to score them based on conversation text.

---

For example 2: The output parsing from LLM was overly optimistic.

**What AI generated:**

Original extract_json_array function only two approach: (1) direct json.loads, (2) find "["... "]" substring. It had a high expectation that the LLM outputs a valid JSON with a high probability.

**What I corrected:**

Implemented additional Strategies 3 (regex-extract each {...} object), and 4 (silently log failure + return None). Phi-2 frequently produces ungrammatical prose leading or trailing the JSON array, encodes JSON array within markdown code fences (```json ```) or chops array in mid-object. Multi-strategy parser gracefully addresses all four failure modes:

Extra prose a program produces prior to [ Strategy 2 processes

- Extra markdown fences Strategy 2 addresses (locates inner [`)

- Truncated array (the last object is missing) Strategy 3 recovers all the complete objects

- Droppped output Strategy4procuresses the warning and backgets to heuristic.

Impact: If we didn't have this, one bad LLM response would crash the whole pipeline in the middle of the conversation. With the multi-strategy parser, it gracefully degrades to heuristic scoring for that batch, while carrying on normally.

---

## Summary

Antigravity produced the correct high level architecture and a sound code scaffold for all 8 files in a single pass. Human judgment was utilized mainly for:

1. Data inspection -- examining each of the raw CSVs closely to identify edge cases that couldn't be handled with AI pattern-matching.

2. **Parameter tuning** - adjusting similarity thresholds based on observed behaviour.

3. Robustness testing - execution of the code from start to finish and correction of failure modes which are only revealed during runtime (JSON parsing, variations in capitalization of facet names, encoding problems in CSV).

4. Documentation quality - rewriting values such as scaling, latency estimates in concrete way that can be verified and checked.

The AI greatly expedited the project by providing a correct boilerplate, solid architecture, and documentation structure that would have taken hours to construct on my own.