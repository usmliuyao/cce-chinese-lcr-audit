#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_cce_counterfactual.py
============================

Charge-name occlusion (CCE counterfactual) estimand evaluator.

Quantifies how much of each system's NDCG@10 is attributable to charge-cue
information by comparing baseline (unmasked fact text) vs occluded (charge
names masked) re-scoring.

For each main system S ∈ MAIN_SYSTEMS:
  ΔNDCG[qid] = NDCG_baseline[qid] - NDCG_occluded[qid]
  per-strata mean ΔNDCG with charge-cluster bootstrap CI
  equal-strata macro ΔNDCG

For each pair (A, B) ∈ C(5, 2):
  paired test of (Δ_A[qid] - Δ_B[qid]) per strata, cluster bootstrap p
  Holm-Bonferroni FWER over 10 pairs

KELLER reported SEPARATELY (per design axis D, key-retained partial ablation
upper bound; KELLER occlusion uses `_both_` variant = slot prefix + body
charge mask, which is the closest analog to text occlusion for the LLM-decomposed
pipeline). KELLER NOT in main FWER family.

Decision gate (charge-name occlusion trigger):
  ≥1 main-family pair shows (a) Δ_A significantly > Δ_B after Holm
  (i.e., system A drops significantly more than system B under occlusion);
  OR top-3 rank reversal between baseline and occluded NDCG.

Inputs ():
  baseline:  ./score_cache/{sys}_lecardv2_baseline_scores.json
  occluded:  ./score_cache/{sys}_lecardv2occluded_scores.json
             (for KELLER:           {sys}_lecardv2_both_scores.json)
  qrels:     ./data/LeCaRDv2/label/test_relevence.trec
  allctx:    ./data/LeCaRDv2/query/query_allcontext.json

Output:
  ./results/cce_counterfactual_v2_results.json

NOTE on occlusion lexicon: this script consumes PRE-EXISTING occlusion scores
that were produced with the 258-charge whitelist (a superset of our 89-label
+ gold-expanded lexicons). Per the gold-expanded vs train-only decision
(a borderline design call; gap analysis showed minimal practical difference 0.0/+0.2
mention/doc), the whitelist is effectively equivalent or superset. The
lexicon manifest is recorded in the output for audit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from itertools import combinations
from typing import Dict, List, Set, Tuple

import numpy as np


# ============================================================================
# Constants
# ============================================================================

NDCG_K = 10
BOOTSTRAP_B = 10000
BOOTSTRAP_SEED = 20260528
FWER_ALPHA = 0.05

MAIN_SYSTEMS = ["BM25", "BGE-M3", "SAILER", "RoBERTa", "Qwen3-8B-Reranker"]
UPPER_BOUND_SYSTEMS = ["KELLER"]
ALL_SYSTEMS = MAIN_SYSTEMS + UPPER_BOUND_SYSTEMS

SYSTEM_PATH_STEMS = {
    "BM25":              "bm25",
    "BGE-M3":            "bge_m3",
    "SAILER":            "sailer_zh",
    "RoBERTa":           "chinese_roberta_wwm_ext",
    "Qwen3-8B-Reranker": "qwen3-reranker-8b",
    "KELLER":            "keller_ckpt600",
}

CACHE_DIR = "./score_cache"
V2_QRELS = "./data/LeCaRDv2/label/test_relevence.trec"
V2_ALLCTX = "./data/LeCaRDv2/query/query_allcontext.json"
V1_QRELS_JSON = "./data/LeCaRD/data/label/label_top30_dict.json"
V1_QUERY_JSONL = "./data/LeCaRD/data/query/query.json"
CAIL_QRELS_JSON = "./data/CAIL2022/stage2/label_onlystage2_40.json"
CAIL_QUERY_JSON = "./data/CAIL2022/stage2/query_stage2_valid_onlystage2_40.json"
OCC_LEXICON_REF = "charge_whitelist.json"  # 258 charges

OUT_PATH_V2 = "./results/cce_counterfactual_v2_results.json"
OUT_PATH_V1 = "./results/cce_counterfactual_v1_results.json"
OUT_PATH_CAIL = "./results/cce_counterfactual_cail2022_results.json"


def baseline_path(sys_name: str, bench: str) -> str:
    stem = SYSTEM_PATH_STEMS[sys_name]
    if bench == "v2":
        return f"{CACHE_DIR}/{stem}_lecardv2_baseline_scores.json"
    elif bench == "v1":
        return f"{CACHE_DIR}/{stem}_ajjbqk_scores.json"
    elif bench == "cail2022":
        # KELLER uses _baseline_ suffix; 5 main use _raw_
        if sys_name == "KELLER":
            return f"{CACHE_DIR}/{stem}_cail2022_baseline_scores.json"
        return f"{CACHE_DIR}/{stem}_cail2022_raw_scores.json"
    raise ValueError(bench)


def occluded_path(sys_name: str, bench: str) -> str:
    stem = SYSTEM_PATH_STEMS[sys_name]
    if bench == "v2":
        if sys_name == "KELLER":
            return f"{CACHE_DIR}/{stem}_lecardv2_both_scores.json"
        return f"{CACHE_DIR}/{stem}_lecardv2occluded_scores.json"
    elif bench == "v1":
        return f"{CACHE_DIR}/{stem}_a5occluded_scores.json"
    elif bench == "cail2022":
        if sys_name == "KELLER":
            return f"{CACHE_DIR}/{stem}_cail2022_both_scores.json"
        return f"{CACHE_DIR}/{stem}_cail2022_occluded_scores.json"
    raise ValueError(bench)


# ============================================================================
# Helpers (copied from eval_cce_main.py for stand-alone-ness)
# ============================================================================


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(65536)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _stable_seed(*args) -> int:
    s = "_".join(str(a) for a in args).encode("utf-8")
    h = hashlib.md5(s).hexdigest()
    return BOOTSTRAP_SEED + int(h[:8], 16)


def load_json(p: str):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(p: str):
    out = []
    with open(p, "r", encoding="utf-8") as f:
        txt = f.read()
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        for l in txt.split("\n"):
            l = l.strip()
            if l:
                out.append(json.loads(l))
        return out


def charge_set(raw) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(s).strip() for s in raw if isinstance(s, str) and s.strip()]
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                import ast
                parsed = ast.literal_eval(s)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if isinstance(x, str) and x.strip()]
            except Exception:
                pass
        if s:
            return [s]
    return []


def gain(rel: int) -> float:
    return (2 ** (rel - 1)) if rel >= 1 else 0.0


def ndcg_at_k(ranked_docs: List[str], rels: Dict[str, int], k: int = NDCG_K) -> float:
    dcg = 0.0
    for i, doc in enumerate(ranked_docs[:k]):
        r = rels.get(doc, 0)
        dcg += gain(r) / math.log2(i + 2)
    ideal = sorted([rels.get(doc, 0) for doc in ranked_docs], reverse=True)
    idcg = sum(gain(r) / math.log2(i + 2) for i, r in enumerate(ideal[:k]))
    return dcg / idcg if idcg > 0 else float("nan")


def rank_with_did_desc(cand_ids: List[str], scores: Dict[str, float]) -> List[str]:
    decorated = []
    for c in cand_ids:
        s = float(scores.get(c, float("-inf")))
        try:
            did = int(c)
        except Exception:
            did = -1
        decorated.append((s, did, c))
    decorated.sort(key=lambda t: (-t[0], -t[1]))
    return [t[2] for t in decorated]


def per_strata_mean(per_qid_vals: Dict[str, float], strata: Dict[str, List[str]]
                    ) -> Dict[str, float]:
    out = {}
    for c, qids in strata.items():
        vals = [per_qid_vals[q] for q in qids
                if q in per_qid_vals and not math.isnan(per_qid_vals[q])]
        if vals:
            out[c] = float(np.mean(vals))
    return out


def equal_strata_macro_from_dict(strata_means: Dict[str, float]) -> float:
    vals = [v for v in strata_means.values() if not math.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def equal_strata_macro_from_list(values_list: List[float]) -> float:
    vals = [v for v in values_list if not math.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def cluster_bootstrap_strata(per_qid_vals: Dict[str, float],
                             strata: Dict[str, List[str]],
                             B: int, seed: int,
                             estimator) -> Tuple[float, float, np.ndarray]:
    charges = sorted(strata.keys())
    n = len(charges)
    if n == 0:
        return (float("nan"), float("nan"), np.array([]))
    per_strata = per_strata_mean(per_qid_vals, strata)
    rng = np.random.default_rng(seed)
    dist = np.empty(B, dtype=np.float64)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        sampled_values = [per_strata[charges[i]] for i in idx if charges[i] in per_strata]
        dist[b] = estimator(sampled_values)
    valid = dist[~np.isnan(dist)]
    if len(valid) == 0:
        return (float("nan"), float("nan"), dist)
    lo = float(np.quantile(valid, 0.025))
    hi = float(np.quantile(valid, 0.975))
    return lo, hi, dist


def paired_diff_cluster_bootstrap(per_qid_A: Dict[str, float],
                                  per_qid_B: Dict[str, float],
                                  strata: Dict[str, List[str]],
                                  B: int, seed: int
                                  ) -> Tuple[float, float, float, float]:
    """Per-strata paired diff (mean_A - mean_B per strata), then equal-strata
    macro. Cluster bootstrap on charges preserves multiplicity. Returns
    (point, ci_lo, ci_hi, two_sided_p_smoothed)."""
    charges = sorted(strata.keys())
    n = len(charges)
    if n == 0:
        return (float("nan"), float("nan"), float("nan"), float("nan"))

    pmA = per_strata_mean(per_qid_A, strata)
    pmB = per_strata_mean(per_qid_B, strata)

    def diff_from_lists(a_list, b_list):
        if not a_list or not b_list:
            return float("nan")
        diffs_per = [(a - b) for a, b in zip(a_list, b_list)]
        return float(np.mean(diffs_per)) if diffs_per else float("nan")

    a_obs = [pmA[c] for c in charges if c in pmA and c in pmB]
    b_obs = [pmB[c] for c in charges if c in pmA and c in pmB]
    point = diff_from_lists(a_obs, b_obs)

    rng = np.random.default_rng(seed)
    diffs = np.empty(B, dtype=np.float64)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        sampled = [charges[i] for i in idx]
        a_l = [pmA[c] for c in sampled if c in pmA and c in pmB]
        b_l = [pmB[c] for c in sampled if c in pmA and c in pmB]
        diffs[b] = diff_from_lists(a_l, b_l)

    valid = diffs[~np.isnan(diffs)]
    if len(valid) == 0:
        return (point, float("nan"), float("nan"), float("nan"))
    ci_lo = float(np.quantile(valid, 0.025))
    ci_hi = float(np.quantile(valid, 0.975))
    B_eff = len(valid)
    p_pos = (float((valid >= 0).sum()) + 1) / (B_eff + 1)
    p_neg = (float((valid <= 0).sum()) + 1) / (B_eff + 1)
    pval = min(2 * min(p_pos, p_neg), 1.0)
    return point, ci_lo, ci_hi, pval


def holm_bonferroni(pvalues: Dict[Tuple[str, str], float], alpha: float = FWER_ALPHA
                    ) -> Dict[Tuple[str, str], Dict]:
    pairs_sorted = sorted(pvalues.items(), key=lambda kv: kv[1])
    K = len(pairs_sorted)
    out = {}
    running_max = 0.0
    for i, (pair, raw_p) in enumerate(pairs_sorted):
        factor = K - i
        adj_uncapped = raw_p * factor
        running_max = max(running_max, adj_uncapped)
        adj = min(running_max, 1.0)
        out[pair] = {"raw_p": raw_p, "adj_p": adj, "significant": adj < alpha}
    return out


# ============================================================================
# Load + compute per-qid NDCG (both baseline + occluded conditions)
# ============================================================================


def main():
    global NDCG_K, BOOTSTRAP_SEED, CACHE_DIR  # MUST come before any reference to these in the function body
    _NDCG_K_DEFAULT = NDCG_K
    _BOOTSTRAP_SEED_DEFAULT = BOOTSTRAP_SEED

    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=["v1", "v2", "cail2022"], default="v2")
    ap.add_argument("--out", default=None,
                    help="default: cce_counterfactual_<bench>_results.json")
    ap.add_argument("--ndcg-k", type=int, default=_NDCG_K_DEFAULT,
                    help="NDCG depth (default 10). Sensitivity analysis: also try 5 and 20.")
    ap.add_argument("--bootstrap-seed", type=int, default=_BOOTSTRAP_SEED_DEFAULT,
                    help="Base bootstrap seed (default 20260528). Sensitivity MC replicate: also try 20260529, 20260530.")
    ap.add_argument("--cache-dir", default=None,
                    help="Directory holding the per-system score JSONs (default: authors' compute layout). "
                         "Override to reproduce on your own data; see SCHEMA.md for the expected JSON format.")
    ap.add_argument("--qrels", default=None, help="Override qrels path for --bench.")
    ap.add_argument("--gold", default=None, help="Override query gold-charge source for --bench.")
    ap.add_argument("--lexicon", default=None,
                    help="Charge occlusion whitelist JSON (provenance/audit echo only; optional — "
                         "scoring consumes the PRE-OCCLUDED score JSONs, not the lexicon).")
    args = ap.parse_args()
    if args.out is None:
        args.out = {"v2": OUT_PATH_V2, "v1": OUT_PATH_V1, "cail2022": OUT_PATH_CAIL}[args.bench]

    NDCG_K = args.ndcg_k
    BOOTSTRAP_SEED = args.bootstrap_seed
    if args.cache_dir:
        CACHE_DIR = args.cache_dir.rstrip("/")

    SCRIPT_PATH = os.path.realpath(__file__)
    SCRIPT_SHA = sha256_file(SCRIPT_PATH)
    print(f"script: {SCRIPT_PATH}")
    print(f"script_sha256: {SCRIPT_SHA}")
    print(f"bench: {args.bench}")
    print(f"ndcg_k: {NDCG_K}  bootstrap_seed: {BOOTSTRAP_SEED}")

    # Occlusion lexicon: AUDIT ECHO only. This script consumes PRE-OCCLUDED score
    # JSONs, so the lexicon is recorded for provenance, not used to mask text here.
    # Optional at run time (released alongside the scripts as charge_whitelist.json).
    lexicon_path = args.lexicon or OCC_LEXICON_REF
    if os.path.exists(lexicon_path):
        occ_lex_sha = sha256_file(lexicon_path)
        n_occ_lex = len(load_json(lexicon_path))
        print(f"occlusion lexicon: {os.path.basename(lexicon_path)} (n={n_occ_lex}, sha={occ_lex_sha[:16]})")
    else:
        occ_lex_sha, n_occ_lex = None, None
        print(f"occlusion lexicon: not found at {lexicon_path} (audit echo only; scoring uses pre-occluded JSONs)")

    # qrels (bench-aware)
    qrels: Dict[str, Dict[str, int]] = defaultdict(dict)
    qrels_path_used = args.qrels or {"v2": V2_QRELS, "v1": V1_QRELS_JSON, "cail2022": CAIL_QRELS_JSON}[args.bench]
    if args.bench == "v2":
        with open(qrels_path_used, "r", encoding="utf-8") as f:
            for line in f:
                p = line.split()
                if len(p) < 4:
                    continue
                qrels[str(p[0])][str(p[2])] = int(p[3])
        qrels = {q: dict(d) for q, d in qrels.items()}
    else:
        raw = load_json(qrels_path_used)
        qrels = {str(q): {str(d): int(g) for d, g in dd.items()} for q, dd in raw.items()}
    print(f"qrels: {len(qrels)} qids")

    # Strata: qid → primary charge (bench-aware)
    primary_charge: Dict[str, str] = {}
    gold_source_used = args.gold or {"v2": V2_ALLCTX, "v1": V1_QUERY_JSONL, "cail2022": CAIL_QUERY_JSON}[args.bench]
    if args.bench == "v2":
        for r in load_jsonl(gold_source_used):
            qid = str(r.get("id"))
            gold = charge_set(r.get("law"))
            if gold:
                primary_charge[qid] = gold[0]
    else:
        # v1 and cail2022 share the same query schema (ridx + crime list)
        for r in load_jsonl(gold_source_used):
            qid = str(r.get("ridx"))
            crime = r.get("crime", []) or []
            if isinstance(crime, str):
                crime = [crime]
            if crime:
                primary_charge[qid] = str(crime[0]).strip()

    # Load baseline + occluded scores for each system, compute per-qid NDCG
    print("\n[load + compute per-qid NDCG] ...")
    ndcg_base: Dict[str, Dict[str, float]] = {}
    ndcg_occ: Dict[str, Dict[str, float]] = {}
    sys_shas: Dict[str, Dict[str, str]] = {}
    pool_consistency = {}  # per-system per-baseline-vs-occluded
    for s in ALL_SYSTEMS:
        b_path = baseline_path(s, args.bench)
        o_path = occluded_path(s, args.bench)
        b = load_json(b_path)
        o = load_json(o_path)
        # design axis H: hard pool consistency check baseline vs occluded for this system
        b_pairs = set((q, c) for q in b["scores"] for c in b["scores"][q])
        o_pairs = set((q, c) for q in o["scores"] for c in o["scores"][q])
        b_only = b_pairs - o_pairs
        o_only = o_pairs - b_pairs
        if b_only or o_only:
            print(f"  WARN {s}: pool mismatch baseline vs occluded — b_only={len(b_only)} o_only={len(o_only)}",
                  flush=True)
            # We require baseline ⊆ occluded for unbiased Δ (occluded should cover every baseline pair).
            # If baseline has pairs missing in occluded → ndcg_occ[q] uses -inf for those candidates → ranking artifact.
            if b_only:
                raise SystemExit(f"ABORT: {s} occluded scores missing {len(b_only)} (qid, cand) pairs present in baseline. "
                                 f"Sample missing: {sorted(b_only)[:3]}")
        pool_consistency[s] = {
            "baseline_pairs": len(b_pairs),
            "occluded_pairs": len(o_pairs),
            "baseline_only": len(b_only),
            "occluded_only": len(o_only),
            "passes_b_subset_of_o": (not b_only),
        }
        ndcg_base[s] = {}
        ndcg_occ[s] = {}
        for q in b["scores"]:
            if q not in qrels:
                continue
            pool = list(b["scores"][q].keys())
            ndcg_base[s][q] = ndcg_at_k(rank_with_did_desc(pool, b["scores"][q]), qrels[q], k=NDCG_K)
            ndcg_occ[s][q] = ndcg_at_k(rank_with_did_desc(pool, o["scores"][q]), qrels[q], k=NDCG_K)
        valid_b = [v for v in ndcg_base[s].values() if not math.isnan(v)]
        valid_o = [v for v in ndcg_occ[s].values() if not math.isnan(v)]
        mb = float(np.mean(valid_b)) if valid_b else float("nan")
        mo = float(np.mean(valid_o)) if valid_o else float("nan")
        print(f"  {s:22s} baseline={mb:.4f}  occluded={mo:.4f}  Δ={mb-mo:+.4f}  ({100*(mb-mo)/mb:.1f}% drop)")
        sys_shas[s] = {"baseline": sha256_file(b_path), "occluded": sha256_file(o_path)}

    # Per-qid ΔNDCG = baseline - occluded (positive Δ means drop under occlusion)
    delta_ndcg: Dict[str, Dict[str, float]] = {}
    for s in ALL_SYSTEMS:
        delta_ndcg[s] = {}
        for q in ndcg_base[s]:
            b = ndcg_base[s][q]
            o = ndcg_occ[s].get(q, float("nan"))
            if math.isnan(b) or math.isnan(o):
                delta_ndcg[s][q] = float("nan")
            else:
                delta_ndcg[s][q] = b - o

    # Eligible qids: intersection across ALL 6 systems × qrels × primary_charge
    eligible_set = set(qrels.keys()) & set(primary_charge.keys())
    for s in ALL_SYSTEMS:
        eligible_set &= set(ndcg_base[s].keys())
        eligible_set &= set(ndcg_occ[s].keys())
    eligible = sorted(eligible_set)
    print(f"\neligible qids (∩ across {len(ALL_SYSTEMS)} systems × baseline × occluded × qrels × primary_charge): {len(eligible)}")

    # Strata
    strata: Dict[str, List[str]] = defaultdict(list)
    for q in eligible:
        c = primary_charge.get(q)
        if c is None:
            continue
        strata[c].append(q)
    strata = dict(strata)
    print(f"strata: {len(strata)} unique primary charges")

    # Per-system aggregated ΔNDCG (equal-strata macro) + cluster bootstrap CI
    print(f"\n[per-system ΔNDCG with charge-cluster bootstrap CI, B={BOOTSTRAP_B}]")
    per_sys_delta = {}
    for s in ALL_SYSTEMS:
        eq_macro = equal_strata_macro_from_dict(per_strata_mean(delta_ndcg[s], strata))
        eq_lo, eq_hi, _ = cluster_bootstrap_strata(
            delta_ndcg[s], strata, BOOTSTRAP_B, _stable_seed(s, "delta"),
            estimator=equal_strata_macro_from_list)
        # All-eligible mean (no strata)
        vals = [delta_ndcg[s][q] for q in eligible if not math.isnan(delta_ndcg[s][q])]
        all_mean = float(np.mean(vals)) if vals else float("nan")
        per_sys_delta[s] = {
            "equal_strata_macro": eq_macro,
            "ci_low": eq_lo,
            "ci_high": eq_hi,
            "all_eligible_mean": all_mean,
            "in_main_FWER_family": s in MAIN_SYSTEMS,
        }
        ci_excludes_zero = (eq_lo > 0) or (eq_hi < 0)
        print(f"  {s:22s} Δ_eq-strata = {eq_macro:+.4f}  [{eq_lo:+.4f}, {eq_hi:+.4f}]  CI excludes 0? {ci_excludes_zero}")

    # Pairwise: does system A drop SIGNIFICANTLY MORE than system B under occlusion?
    # For each pair (A, B): test (Δ_A - Δ_B), cluster bootstrap.
    print(f"\n[pairwise: ΔA - ΔB cluster bootstrap p; Holm-Bonferroni FWER over C(5,2)=10 main pairs]")
    pair_results = {}
    raw_p = {}
    for A, B in combinations(MAIN_SYSTEMS, 2):
        d, lo, hi, p = paired_diff_cluster_bootstrap(
            delta_ndcg[A], delta_ndcg[B], strata, BOOTSTRAP_B,
            _stable_seed(A, B, "cf"))
        pair_results[(A, B)] = {
            "delta_of_drops": d, "ci_low": lo, "ci_high": hi, "raw_p": p,
        }
        raw_p[(A, B)] = p
    holm = holm_bonferroni(raw_p, FWER_ALPHA)
    for pair in pair_results:
        pair_results[pair]["holm_adj_p"] = holm[pair]["adj_p"]
        pair_results[pair]["significant"] = holm[pair]["significant"]

    # KELLER vs each main (NOT in FWER family — upper bound)
    keller_pairs = {}
    for B in MAIN_SYSTEMS:
        d, lo, hi, p = paired_diff_cluster_bootstrap(
            delta_ndcg["KELLER"], delta_ndcg[B], strata, BOOTSTRAP_B,
            _stable_seed("KELLER", B, "cf"))
        keller_pairs[("KELLER", B)] = {
            "delta_of_drops": d, "ci_low": lo, "ci_high": hi, "raw_p": p,
            "note": "NOT in FWER family; KELLER upper-bound only.",
        }

    # Top-3 rank reversal: baseline vs occluded NDCG
    rank_base = sorted(MAIN_SYSTEMS,
                       key=lambda s: -float(np.mean([v for v in ndcg_base[s].values() if not math.isnan(v)])))
    rank_occ = sorted(MAIN_SYSTEMS,
                      key=lambda s: -float(np.mean([v for v in ndcg_occ[s].values() if not math.isnan(v)])))
    top3_base = rank_base[:3]
    top3_occ = rank_occ[:3]
    rank_reversal_top3 = (top3_base != top3_occ)

    # Decision gate — counterfactual ANALOG of the locked protocol (not literally the
    # stratified-NDCG significance test). design axis E: rename accordingly.
    gate_a_any_sig_diff_in_drops = any(pr["significant"] for pr in pair_results.values())
    gate_b_rank_reversal = rank_reversal_top3
    cf_analog_triggers = gate_a_any_sig_diff_in_drops or gate_b_rank_reversal
    decision = ("Charge-name occlusion: a main-family trigger fired on this benchmark. It is exploratory "
                "and depth-specific; see paper Section 5.5. KELLER is reported separately as an external diagnostic."
                if cf_analog_triggers
                else "Charge-name occlusion: no main-family trigger on this benchmark (null). KELLER is "
                "reported separately as an external diagnostic.")

    print(f"\n[gate]")
    print(f"  top-3 baseline:  {top3_base}")
    print(f"  top-3 occluded:  {top3_occ}")
    print(f"  rank reversal (top-3): {rank_reversal_top3}")
    sig_pairs = [p for p, pr in pair_results.items() if pr["significant"]]
    print(f"  Holm-significant differential-drop pairs (2-sided; consult sign of delta_of_drops for direction): {sig_pairs}")
    print(f"  → DECISION: {decision}")
    print(f"\n[KELLER vs main pairs — upper-bound, not in FWER]")
    for pair, pr in keller_pairs.items():
        print(f"  {pair[0]} vs {pair[1]:22s}: ΔΔ = {pr['delta_of_drops']:+.4f} [{pr['ci_low']:+.4f}, {pr['ci_high']:+.4f}]  raw_p={pr['raw_p']:.4g}")

    # Headline finding (design axis G) — surface KELLER-vs-others gap explicitly
    main_drop_range = (
        min(per_sys_delta[s]["equal_strata_macro"] for s in MAIN_SYSTEMS),
        max(per_sys_delta[s]["equal_strata_macro"] for s in MAIN_SYSTEMS),
    )
    keller_drop = per_sys_delta["KELLER"]["equal_strata_macro"]
    headline_finding = {
        "summary": (
            f"Under charge-name occlusion (258-charge whitelist, fact field masked), the five main "
            f"systems change by {main_drop_range[0]*100:+.2f} to {main_drop_range[1]*100:+.2f} percentage "
            f"points in NDCG@10. KELLER is reported separately and is NOT in the main FWER family: its "
            f"pre-cached LLM-decomposed crime-fact dictionaries encode charge as structural metadata, so "
            f"its occlusion is pipeline-internal and not directly comparable to the text-level mask. KELLER "
            f"changes by {keller_drop*100:+.2f} pp, reported as an external diagnostic only; we make no "
            f"system-level claim of charge reliance. The probe strips explicit charge names but not implicit "
            f"charge cues (statute references, characteristic fact patterns), so a drop is identification-limited."
        ),
        "main_drop_range_pp": [main_drop_range[0], main_drop_range[1]],
        "keller_drop_pp": keller_drop,
        "main_FWER_gate_triggered": cf_analog_triggers,
    }

    # Per-system occlusion semantics (design axis B)
    occlusion_semantics = {
        s: ("QD-occlusion on fact-field text via 258-charge whitelist (placeholder [罪名])"
            if s in MAIN_SYSTEMS
            else "KELLER pipeline-internal occlusion: charge-name masked in slot prefix AND body of "
                 "LLM-decomposed crime-fact dicts (`_both_` variant). NOT directly comparable to "
                 "text-only QD-occlusion used for the 5 main systems; reported as upper-bound analog.")
        for s in ALL_SYSTEMS
    }

    # Write output
    output = {
        "bench": args.bench,
        "n_eligible_qids": len(eligible),
        "n_strata": len(strata),
        "main_systems": MAIN_SYSTEMS,
        "upper_bound_systems": UPPER_BOUND_SYSTEMS,
        "headline_finding": headline_finding,
        "occlusion_lexicon": {
            "source": "charge_whitelist.json (PRC criminal-law charges, 258 entries)",
            "path": lexicon_path,
            "sha256": occ_lex_sha,
            "n_charges": n_occ_lex,
            "note": "Superset of train-only (89) AND gold-expanded (142) lexicons; reused from existing prior occlusion runs to avoid additional GPU re-encoding. Practical coverage equivalence verified earlier (0.0 v2-query Δ between 89 and 142 lexicons).",
        },
        "occlusion_semantics_per_system": occlusion_semantics,
        "pool_consistency_per_system": pool_consistency,
        "per_system_baseline_ndcg10": {s: float(np.mean([v for v in ndcg_base[s].values() if not math.isnan(v)]))
                                       for s in ALL_SYSTEMS},
        "per_system_occluded_ndcg10": {s: float(np.mean([v for v in ndcg_occ[s].values() if not math.isnan(v)]))
                                       for s in ALL_SYSTEMS},
        "per_system_delta_summary": per_sys_delta,
        "pairwise_main_FWER_holm_corrected": {f"{a}__VS__{b}": pr for (a, b), pr in pair_results.items()},
        "pairwise_keller_upperbound_NOT_FWER": {f"{a}__VS__{b}": pr for (a, b), pr in keller_pairs.items()},
        "rank_top3_baseline": top3_base,
        "rank_top3_occluded": top3_occ,
        "rank_reversal_top3": rank_reversal_top3,
        "decision_gate_a_significant_drop_difference": gate_a_any_sig_diff_in_drops,
        "decision_gate_b_rank_reversal": gate_b_rank_reversal,
        "decision_cf_analog_triggers": cf_analog_triggers,
        "decision_text": decision,
        "input_files_sha256": {
            "qrels_path_used": qrels_path_used,
            "qrels_sha": sha256_file(qrels_path_used),
            "gold_source_path_used": gold_source_used,
            "gold_source_sha": sha256_file(gold_source_used) if gold_source_used and os.path.exists(gold_source_used) else None,
            "occlusion_lexicon": occ_lex_sha,
            **{f"{s}_baseline": sys_shas[s]["baseline"] for s in ALL_SYSTEMS},
            **{f"{s}_occluded": sys_shas[s]["occluded"] for s in ALL_SYSTEMS},
        },
        "script_sha256": SCRIPT_SHA,
        "ndcg_k": NDCG_K,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_B": BOOTSTRAP_B,
        "fwer_alpha": FWER_ALPHA,
        "fwer_correction": "Holm-Bonferroni over MAIN_SYSTEMS C(5,2)=10 pairs only",
        "ndcg_formula": "KELLER official: gain = 2^(g-1) if g>=1 else 0; did-desc tie-break",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n→ wrote {args.out}")


if __name__ == "__main__":
    main()
