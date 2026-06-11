# CCE — Charge-Controlled Evaluation for Chinese Legal Case Retrieval

Code, result data, and the locked protocol for the paper:

> **Charge as a Construct-Validity Factor in Chinese Legal Case Retrieval: A Cross-Benchmark Audit**
> Yao Liu, Tien-Ping Tan, Zhilan Liu.
> arXiv: _to appear_ (link added after upload). Correspondence: `tienping@usm.my`.

CCE is an evaluation packet, not a retrieval method. It lets you (a) reproduce the
paper's numbers from the released per-query result JSONs, and (b) run the same
charge-controlled checks on **your own** Chinese-LCR systems before reading an
NDCG@10 score as legal-reasoning ability.

## What the paper finds

On LeCaRDv2, a model-free rule that ranks candidates only by whether they share
the query's primary charge (ties broken by BM25) recovers **99.2%** of the gap
between BM25 and the best trained system, with no detectable difference from the
best trained system itself. This is largely **by design**: LeCaRDv2 defines top
relevance through the crime's key constitutive elements, which substantially
encode the charge, so same-charge cases are relevant almost by construction
(relevance lift 4.49; charge-to-relevance macro-AUC 0.871). The contribution is
not to reveal that charge predicts relevance (the rubric says so) but to
**quantify how far that structure propagates into NDCG@10 and how much it varies
across benchmarks**:

- Holding charge fixed leaves only a small within-charge residual
  (**+0.026** NDCG@10, cluster-bootstrap CI excluding zero, about a quarter of the
  trained reranker's advantage over BM25).
- The same charge-only rule recovers **84.3%** of the gap on LeCaRDv1 and falls
  **out of spec** on CAIL2022, with the charge-to-relevance signal weakening in
  step (macro-AUC 0.871 / 0.759 / 0.728).

We make no claim that any specific system relies on charge; the claim is
benchmark-level.

## Contents

```
eval_cce_main.py            charge-stratified NDCG@10, cluster bootstrap, Holm FWER, rank-reversal
eval_cce_counterfactual.py  charge-name occlusion ΔNDCG, differential-drop FWER
compute_closure_ci.py       query-paired bootstrap for the oracle closure / gap CIs
SCHEMA.md                   exact input/output JSON formats
PROTOCOL.md                 the 5 locked decision rules (authoritative text: paper Appendix A)
charge_whitelist.json       258 PRC charge names (occlusion provenance)
results/                    the result JSON behind every table in the paper
```

`results/` holds the per-query outputs behind every table: the sufficiency oracle
and predicted-charge cascade (`cce_oracle_cascade_{v2,v1,cail2022}_results.json`),
the construction probe (`cce_construction_results.json`), the charge-stratified
scores (`cce_main_{v2,v1,cail2022}_results.json`), the charge-name occlusion
(`cce_counterfactual_{v2,v1,cail2022}_results.json`), the within-charge residual
(`cce_within_charge_v2_results.json`), and the closure CIs
(`cce_sufficiency_closure_{v2,v1}_results.json`).

## Requirements

Python 3.9+, `numpy`. No GPU, no model weights — the scripts consume per-system
**score JSONs**, not models.

## Reproduce a paper number

```bash
python3 compute_closure_ci.py results/cce_oracle_cascade_v2_results.json KELLER
```

regenerates the LeCaRDv2 oracle-closure CI by query-paired bootstrap directly from
the released per-query NDCG.

## Run the protocol on your own benchmark

Produce one baseline (and, for the counterfactual, one charge-name-occluded) score
JSON per system in the `SCHEMA.md` format, then:

```bash
python3 eval_cce_main.py \
    --bench v2 \
    --cache-dir /path/to/your/score_jsons \
    --qrels     /path/to/your/qrels.trec \
    --gold      /path/to/your/query_gold.jsonl \
    --out       results/cce_main_v2.json

python3 eval_cce_counterfactual.py \
    --bench v2 \
    --cache-dir /path/to/your/score_jsons \
    --qrels     /path/to/your/qrels.trec \
    --gold      /path/to/your/query_gold.jsonl \
    --lexicon   charge_whitelist.json \
    --out       results/cce_cf_v2.json
```

The scripts run the protocol unchanged on new data.

## Reproducibility

- NDCG: KELLER convention `gain(g)=2^(g-1) if g>=1 else 0`, `did`-descending
  tie-break, depth `k=10` (sensitivity `--ndcg-k 5|20`).
- Charge-cluster bootstrap `B=10000`, base seed `20260528` (sensitivity seeds
  `20260529`, `20260530`); construction-probe AUC CIs `B=2000`; cascade classifier
  seed `20260526`.
- `charge_whitelist.json` sha256 =
  `4c87ec911d6a9aa45689e082d17c84d1eaee1d23cd387c53aaff383f33351315` (258 entries).
- Every result JSON records the sha256 of all of its inputs.
- Each result JSON records a `script_sha256` for the *generator* that produced it; the
  bundled `eval_cce_main.py` / `eval_cce_counterfactual.py` are lightly cleaned, numerically
  equivalent versions of those generators (the NDCG, candidate-pool, tie-break, and bootstrap
  logic is unchanged and reproduces the released per-system values).

### Scope

This bundle releases the **evaluation and statistics layer**: NDCG@10 over the
qrels-only candidate pool, charge-cluster bootstrap CIs, Holm correction, the
closure-ratio CI, and the audit decision rules, computed over the underlying
per-system per-query score JSONs used to produce the released result JSONs. The
per-system **score-generation step** (running each ranker and the model-free
charge-overlap oracle rule) is described in Section 4 of the paper; its runner is
not bundled here. The 65 per-system score JSONs behind our numbers (~8 MB) are
available from the authors on request.

## Citation

```bibtex
@article{liu2026cce,
  title   = {Charge as a Construct-Validity Factor in Chinese Legal Case
             Retrieval: A Cross-Benchmark Audit},
  author  = {Liu, Yao and Tan, Tien-Ping and Liu, Zhilan},
  journal = {arXiv preprint},
  year    = {2026},
  note    = {arXiv ID to appear}
}
```

## License

MIT (see `LICENSE`).
