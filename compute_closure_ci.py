#!/usr/bin/env python3
"""Recompute the sufficiency-oracle closure CI and the oracle-vs-best gap CI from the
released per-query NDCG@10 in cce_oracle_cascade_<bench>_results.json. Query-paired
bootstrap; fully self-contained from the released result file (no external data).

  closure = (mean_oracle - mean_BM25) / (mean_best - mean_BM25)
  best-trained on LeCaRDv2 = KELLER.

Usage:
  python3 compute_closure_ci.py results/cce_oracle_cascade_v2_results.json KELLER \
          results/cce_sufficiency_closure_v2_results.json
"""
import json, sys
import numpy as np


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "results/cce_oracle_cascade_v2_results.json"
    best = sys.argv[2] if len(sys.argv) > 2 else "KELLER"
    out_path = sys.argv[3] if len(sys.argv) > 3 else None

    d = json.load(open(src))
    pq = d["per_qid"]
    seed = int(d.get("bootstrap_seed", 20260527))
    B = int(d.get("bootstrap_B", 10000))
    qids = sorted(pq["BM25"].keys())
    bm = np.array([pq["BM25"][q] for q in qids], dtype=float)
    bt = np.array([pq[best][q] for q in qids], dtype=float)
    orc = np.array([pq["oracle"][q] for q in qids], dtype=float)
    n = len(qids)

    closure_pt = (orc.mean() - bm.mean()) / (bt.mean() - bm.mean())
    gap_pt = orc.mean() - bt.mean()

    rng = np.random.default_rng(seed)
    cl, gp = [], []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        mb, mk, mo = bm[idx].mean(), bt[idx].mean(), orc[idx].mean()
        if mk != mb:
            cl.append((mo - mb) / (mk - mb))
        gp.append(mo - mk)
    cl = np.array(cl); gp = np.array(gp)
    out = {
        "bench": d.get("bench"),
        "best_system": best,
        "n_queries": n,
        "bootstrap_B": B,
        "bootstrap_seed": seed,
        "method": "query-paired bootstrap of closure=(oracle-BM25)/(best-BM25) over released per_qid NDCG@10",
        "closure_pct_point": round(float(closure_pt) * 100, 1),
        "closure_pct_ci95": [round(float(np.percentile(cl, 2.5)) * 100, 1),
                              round(float(np.percentile(cl, 97.5)) * 100, 1)],
        "oracle_minus_best_gap_point": round(float(gap_pt), 4),
        "oracle_minus_best_gap_ci95": [round(float(np.percentile(gp, 2.5)), 3),
                                       round(float(np.percentile(gp, 97.5)), 3)],
    }
    print(json.dumps(out, indent=2))
    if out_path:
        json.dump(out, open(out_path, "w"), indent=2, ensure_ascii=False)
        print("[wrote]", out_path)


if __name__ == "__main__":
    main()
