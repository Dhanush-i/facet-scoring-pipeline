# DECISIONS.md
## Engineering Design Decisions – Facet Scoring Pipeline

---

### Decision 1: Retrieval-then-batch instead of score-all-facets

| Dimension | Detail |
|-----------|--------|
| **Ambiguity / Problem** | The facet catalogue has 399 entries today and must scale to 5,000+. A naive approach would send all facets to the LLM in a single prompt, or call the LLM once per facet. Neither is viable at scale. |
| **Options Considered** | **A) Single mega-prompt** – Send all facets + conversation in one call. Exceeds context windows (GPT-4: 128k, Phi-2: 2k effective), costs proportional to catalogue size, and LLMs degrade in accuracy with very long context. **B) One call per facet** – 399 individual LLM calls per conversation. Latency: 399 × ~200ms = ~80s. Completely infeasible. **C) Retrieve-then-batch** – Use semantic similarity to retrieve the top-K most relevant facets, then score them in batches of ≤10 facets per LLM call. |
| **Choice Made** | Option C: retrieve-then-batch. Top-K = 30 facets retrieved via cosine similarity; scored in batches of 10 → 3 LLM calls per conversation. |
| **Trade-off** | **Upside:** Sub-linear scaling to 5,000+ facets; each conversation costs O(log N) retrieval + O(K/batch_size) LLM calls, not O(N). **Downside:** Facets that are semantically distant from the conversation are never scored, even if they would have been relevant. This is mitigated by setting top-K conservatively high (30) and using a high-quality embedding model. A missed facet that is genuinely relevant is preferable to hallucinated scores on irrelevant facets. |

---

### Decision 2: Sentence-transformers over BM25 for retrieval

| Dimension | Detail |
|-----------|--------|
| **Ambiguity / Problem** | Given a free-text conversation, which retrieval method best surfaces the semantically relevant facets? Facet names like "Risktaking" or "Dauntlessness" share no surface tokens with a conversation like "I love jumping into things without a plan." |
| **Options Considered** | **A) BM25 (TF-IDF / keyword matching)** – Computationally trivial, no model required. Fails on vocabulary mismatch: "love jumping into things" matches nothing in "Risktaking". **B) Cross-encoder re-ranking** – Very accurate, but requires a full forward pass for each (conversation, facet) pair → O(N) inference calls, back to the scaling problem. **C) Bi-encoder sentence-transformers** – Encode conversation and all facets independently into a shared embedding space. Cosine similarity in embedding space captures semantic similarity across vocabulary mismatch. O(1) per-conversation retrieval after O(N) one-time embedding at startup. |
| **Choice Made** | Option C: `all-MiniLM-L6-v2` bi-encoder for both facet indexing and conversation embedding. 384-dimensional embeddings, ~22ms per batch on CPU. |
| **Trade-off** | **Upside:** Handles paraphrases and vocabulary mismatch; scales to 5,000+ facets with FAISS in <5ms retrieval; embeddings are computed once at startup. **Downside:** Embedding model can surface superficially similar facets that are semantically wrong ("Hesitation" and "Decisiveness" both mention decision-making). This is corrected at the LLM scoring stage, which reads the actual conversation text. BM25 remains useful as a re-ranking complement for exact-match facets; a hybrid BM25 + embedding retriever would be a natural upgrade. |

---

### Decision 3: Explicit abstention instead of low-confidence scores

| Dimension | Detail |
|-----------|--------|
| **Ambiguity / Problem** | How should the pipeline handle facets for which there is no conversational evidence? Two approaches exist: (a) always return a numeric score with a low confidence flag, or (b) return null with an explicit `insufficient_evidence` or `not_observable` status. |
| **Options Considered** | **A) Always score** – Return 1-5 for every facet. Use confidence < 0.3 as an implicit "unreliable" flag. Simple to implement. **B) Low-confidence threshold** – Return a score only when confidence > threshold. The threshold is a hyperparameter requiring calibration; consumers still receive a number they may misuse. **C) Explicit abstention with status codes** – Return `null` score and a status string (`insufficient_evidence` | `not_observable`) with a textual reason. Two-tier: rule-based for non-observable types (medical/biographical), LLM-guided for evidence absence. |
| **Choice Made** | Option C: explicit two-tier abstention. Non-observable facets (medical_clinical, external_biographical) are pre-filtered and always return `not_observable` regardless of LLM output. For observable facets, the LLM is instructed to return `null` when no clear evidence exists. A similarity threshold (<0.30) provides a rule-based backstop. |
| **Trade-off** | **Upside:** Prevents downstream consumers from treating hallucinated scores as real evidence. Explicitly prevents medical misdiagnosis from conversation text. Audit trail is clear – `abstention_reason` field explains every null. **Downside:** Abstention is binary; there is no graduated "weak evidence" tier. In some use cases a probabilistic score with calibrated uncertainty would be more useful. Adding a `weak_evidence` tier (score returned but flagged) is a planned extension. |
