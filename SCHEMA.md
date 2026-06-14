# CCE Input/Output JSON Schema

This document specifies the file formats the two CCE evaluation scripts
(`eval_cce_main.py`, `eval_cce_counterfactual.py`) consume and produce, so that
a future Chinese-LCR benchmark author can run the protocol on their own systems
without reading the source.

All identifiers (query ids `qid`, candidate document ids `cand`) are treated as
**strings**. Relevance grades are integers; the NDCG gain follows the KELLER
convention `gain(g) = 2^(g-1) if g >= 1 else 0`, with a `did`-descending
tie-break.

---

## 1. Per-system score JSON (one file per system per benchmark) - REQUIRED

Each retrieval/reranking system contributes one JSON file of scores over the
shared candidate pool:

```json
{
  "scores": {
    "<qid>": { "<cand>": <float score>, "<cand>": <float score>, ... },
    "<qid>": { ... },
    ...
  }
}
```

* Higher score = more relevant. Scores need not be normalized; only the induced
  ranking per query is used.
* Every system must score the **same** `(qid, cand)` pool (the scripts enforce
  pool consistency across systems and abort on mismatch).
* File naming (default layout, override with `--cache-dir`):
  `"{stem}_{benchtag}_scores.json"`, e.g. `bm25_lecardv2_baseline_scores.json`.
  Stems used in the paper: `bm25`, `bge_m3`, `sailer_zh`,
  `chinese_roberta_wwm_ext`, `qwen3-reranker-8b`, `keller_ckpt600`.

### 1a. Occluded score JSON (counterfactual script only) - REQUIRED for `eval_cce_counterfactual.py`

Identical schema to (1), but produced by re-scoring after charge-name occlusion
of the fact fields. Default naming `"{stem}_{benchtag}occluded_scores.json"`
(KELLER uses the `_both_` pipeline-internal variant). The script computes
`ΔNDCG = NDCG_baseline − NDCG_occluded` per query.

---

## 2. qrels (graded relevance labels) - REQUIRED

Two accepted formats, auto-selected by `--bench`:

* **TREC** (used for LeCaRDv2): whitespace-separated `qid 0 docid grade` per line.
* **JSON** (used for LeCaRDv1 / CAIL2022): `{ "<qid>": { "<docid>": <grade int>, ... }, ... }`.

Override path with `--qrels`. The "relevant" threshold used by the construction probe is
`grade >= 2`.

---

## 3. Query gold-charge source (strata definition) - REQUIRED

JSON-lines, one query object per line. Two accepted schemas, auto-selected by `--bench`:

* **LeCaRDv2** (`--bench v2`): `{ "id": "<qid>", "law": ["<charge>", ...] }`
* **LeCaRDv1 / CAIL2022** (`--bench v1|cail2022`): `{ "ridx": "<qid>", "crime": ["<charge>", ...] }`

The **first** listed charge is the query's primary charge stratum. Override path
with `--gold`.

---

## 4. Charge occlusion whitelist (counterfactual provenance) - OPTIONAL

`charge_whitelist.json`: a JSON **list** of 258 PRC criminal-law charge-name
strings used to build the occlusion masks. It is bundled here
(sha256 `4c87ec911d6a9aa45689e082d17c84d1eaee1d23cd387c53aaff383f33351315`).
It is an **audit echo only**: the counterfactual script consumes the
*pre-occluded* score JSONs (1a), so the whitelist is recorded for provenance and
the script runs without it. Point at it with `--lexicon` to record its hash in
the output.

---

## 5. Output result JSON

Each script writes one result JSON (`--out`) containing per-system NDCG@10,
charge-stratified NDCG@10, cluster-bootstrap CIs, the 10-pair Holm-corrected
FWER table, rank-reversal / differential-drop decisions, and the SHA-256 of every
input file for provenance. The result JSONs reproducing the paper's tables are
provided under `results/`.
