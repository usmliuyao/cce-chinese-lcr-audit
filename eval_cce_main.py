#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_cce_main.py
=================

Charge-stratified (CCE main) estimand evaluator.

For LeCaRDv2 test-160, compute under SHARED 160 qid × 4795 (qid, cand) pool:

  A. STANDARD NDCG@10        (all 160 qids, macro mean) — comparison baseline
  B. Charge-stratified NDCG@10
     B.1 equal-strata macro  (PRIMARY estimand; equal weight per charge stratum)
     B.2 query-weighted      (sensitivity check; equal weight per query)
  C. CHARGE-CLUSTER BOOTSTRAP CI (resample CHARGE STRATA with replacement)
  D. PAIRWISE PAIRED TEST per system pair
     D.1 standard NDCG significance test (paired Δ over qids)
     D.2 CCE-stratified significance test (paired Δ per-strata then macro)
  E. HOLM-BONFERRONI FWER over 10 main pairs (5 systems C(5,2))
  F. RANK REVERSAL CHECK: top-3 system ordering under standard vs CCE

Decision gate (charge-stratified trigger): fires if >=1 system
pair shows (a) standard-significant + (b) charge-stratified-non-significant (after Holm
FWER), OR top-3 rank reversal (under corrected significance).

KELLER reported SEPARATELY (per design axis D / Stage 3 design): 5 main systems
form the FWER family; KELLER vs each of the 5 reported as 5 additional pairs
NOT in the FWER family, labeled "upper bound on charge-independent capability".
Rationale: KELLER's pre-cached LLM-decomposed query_fact/doc_fact dicts have
charge as dict keys — counterfactual occlusion cannot fully strip charge from
KELLER's input without re-running Qwen-72B. KELLER's standard NDCG IS valid
(no occlusion needed for main estimand), but main FWER family should be the
5 systems whose counterfactual (next script) IS clean.

Multi-charge queries: primary_charge = first gold charge in
query_allcontext.law list (deterministic; alternative is fractional membership
but adds complexity without clear benefit).

Strata with n_queries < 3: included in main computation but flagged in output
("small_strata" list); they contribute equally to equal-strata macro but have
high per-strata variance.

Inputs ():
  ./score_cache/{bm25,bge_m3,sailer_zh,chinese_roberta_wwm_ext,qwen3-reranker-8b,keller_ckpt600}_lecardv2_baseline_scores.json
  ./data/LeCaRDv2/label/test_relevence.trec
  ./data/LeCaRDv2/query/query_allcontext.json

Outputs:
  ./results/cce_main_v2_results.json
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

# Main systems for the FWER family (5 systems → 10 pairs)
MAIN_SYSTEMS = ["BM25", "BGE-M3", "SAILER", "RoBERTa", "Qwen3-8B-Reranker"]
UPPER_BOUND_SYSTEMS = ["KELLER"]   # reported separately, NOT in FWER family
ALL_SYSTEMS = MAIN_SYSTEMS + UPPER_BOUND_SYSTEMS

SYSTEM_PATHS_V2 = {
    "BM25":              "./score_cache/bm25_lecardv2_baseline_scores.json",
    "BGE-M3":            "./score_cache/bge_m3_lecardv2_baseline_scores.json",
    "SAILER":            "./score_cache/sailer_zh_lecardv2_baseline_scores.json",
    "RoBERTa":           "./score_cache/chinese_roberta_wwm_ext_lecardv2_baseline_scores.json",
    "Qwen3-8B-Reranker": "./score_cache/qwen3-reranker-8b_lecardv2_baseline_scores.json",
    "KELLER":            "./score_cache/keller_ckpt600_lecardv2_baseline_scores.json",
}
SYSTEM_PATHS_V1 = {
    "BM25":              "./score_cache/bm25_ajjbqk_scores.json",
    "BGE-M3":            "./score_cache/bge_m3_ajjbqk_scores.json",
    "SAILER":            "./score_cache/sailer_zh_ajjbqk_scores.json",
    "RoBERTa":           "./score_cache/chinese_roberta_wwm_ext_ajjbqk_scores.json",
    "Qwen3-8B-Reranker": "./score_cache/qwen3-reranker-8b_ajjbqk_scores.json",
    "KELLER":            "./score_cache/keller_ckpt600_ajjbqk_scores.json",
}
SYSTEM_PATHS_CAIL = {
    "BM25":              "./score_cache/bm25_cail2022_raw_scores.json",
    "BGE-M3":            "./score_cache/bge_m3_cail2022_raw_scores.json",
    "SAILER":            "./score_cache/sailer_zh_cail2022_raw_scores.json",
    "RoBERTa":           "./score_cache/chinese_roberta_wwm_ext_cail2022_raw_scores.json",
    "Qwen3-8B-Reranker": "./score_cache/qwen3-reranker-8b_cail2022_raw_scores.json",
    "KELLER":            "./score_cache/keller_ckpt600_cail2022_baseline_scores.json",
}
V2_QRELS = "./data/LeCaRDv2/label/test_relevence.trec"
V2_ALLCTX = "./data/LeCaRDv2/query/query_allcontext.json"
V1_QRELS_JSON = "./data/LeCaRD/data/label/label_top30_dict.json"
V1_QUERY_JSONL = "./data/LeCaRD/data/query/query.json"
CAIL_QRELS_JSON = "./data/CAIL2022/stage2/label_onlystage2_40.json"
CAIL_QUERY_JSON = "./data/CAIL2022/stage2/query_stage2_valid_onlystage2_40.json"

OUT_PATH_V2 = "./results/cce_main_v2_results.json"
OUT_PATH_V1 = "./results/cce_main_v1_results.json"
OUT_PATH_CAIL = "./results/cce_main_cail2022_results.json"


# ============================================================================
# Helpers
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
    """Deterministic seed from args (avoids non-reproducible Python hash()).

    The literal salt strings passed in (e.g. "fixc", "std", "cf") are frozen RNG
    identifiers that fix the released bootstrap CIs; they are internal seed labels,
    not result labels, and must not be renamed.
    """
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
    """Return charges as a list (preserving order) so we can take 'first' as primary."""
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


# ============================================================================
# NDCG (KELLER convention: gain = 2^(g-1) if g>=1 else 0; did-desc tie-break)
# ============================================================================


def gain(rel: int) -> float:
    return (2 ** (rel - 1)) if rel >= 1 else 0.0


def ndcg_at_k_for_ranking(ranked_docs: List[str], rels: Dict[str, int],
                          k: int = NDCG_K) -> float:
    dcg = 0.0
    for i, doc in enumerate(ranked_docs[:k]):
        r = rels.get(doc, 0)
        dcg += gain(r) / math.log2(i + 2)
    ideal = sorted([rels.get(doc, 0) for doc in ranked_docs], reverse=True)
    idcg = 0.0
    for i, r in enumerate(ideal[:k]):
        idcg += gain(r) / math.log2(i + 2)
    if idcg == 0:
        return float("nan")  # undefined NDCG (no positive in pool) — design axis H
    return dcg / idcg


def rank_with_did_desc(cand_ids: List[str], scores: Dict[str, float]) -> List[str]:
    """Sort by score desc, did desc (KELLER convention)."""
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


# ============================================================================
# Load all data
# ============================================================================


def load_all_data(bench: str):
    """bench ∈ {'v1', 'v2', 'cail2022'}"""
    print(f"[load] bench={bench} systems + qrels + strata...", flush=True)
    if bench == "v2":
        sys_paths = SYSTEM_PATHS_V2
        qrels_path = V2_QRELS
        qrels_is_trec = True
    elif bench == "v1":
        sys_paths = SYSTEM_PATHS_V1
        qrels_path = V1_QRELS_JSON
        qrels_is_trec = False
    elif bench == "cail2022":
        sys_paths = SYSTEM_PATHS_CAIL
        qrels_path = CAIL_QRELS_JSON
        qrels_is_trec = False
    else:
        raise ValueError(f"unknown bench: {bench}")

    sys_scores: Dict[str, Dict[str, Dict[str, float]]] = {}
    sys_shas: Dict[str, str] = {}
    for s, p in sys_paths.items():
        d = load_json(p)
        sys_scores[s] = d["scores"]
        sys_shas[s] = sha256_file(p)
        print(f"  {s:20s} qids={len(d['scores'])}", flush=True)

    # qrels
    qrels: Dict[str, Dict[str, int]] = defaultdict(dict)
    if qrels_is_trec:
        with open(qrels_path, "r", encoding="utf-8") as f:
            for line in f:
                p = line.split()
                if len(p) < 4:
                    continue
                qrels[str(p[0])][str(p[2])] = int(p[3])
        qrels = {q: dict(d) for q, d in qrels.items()}
    else:
        # v1 qrels: JSON dict {qid: {did: grade}}
        raw = load_json(qrels_path)
        qrels = {str(q): {str(d): int(g) for d, g in dd.items()} for q, dd in raw.items()}
    qrels_sha = sha256_file(qrels_path)
    print(f"  qrels  qids={len(qrels)} sha={qrels_sha[:16]}...", flush=True)

    # strata: qid → primary charge (first gold label)
    primary_charge: Dict[str, str] = {}
    all_q_gold: Dict[str, List[str]] = {}
    if bench == "v2":
        for r in load_jsonl(V2_ALLCTX):
            qid = str(r.get("id"))
            gold = charge_set(r.get("law"))
            all_q_gold[qid] = gold
            if gold:
                primary_charge[qid] = gold[0]
        gold_source_path = V2_ALLCTX
    elif bench == "v1":
        # v1: gold from query.json `crime` field
        for r in load_jsonl(V1_QUERY_JSONL):
            qid = str(r.get("ridx"))
            crime = r.get("crime", []) or []
            if isinstance(crime, str):
                crime = [crime]
            gold = [str(c).strip() for c in crime if isinstance(c, str) and str(c).strip()]
            all_q_gold[qid] = gold
            if gold:
                primary_charge[qid] = gold[0]
        gold_source_path = V1_QUERY_JSONL
    elif bench == "cail2022":
        # CAIL2022: gold from query.json `crime` field, qid = ridx (same shape as v1)
        for r in load_jsonl(CAIL_QUERY_JSON):
            qid = str(r.get("ridx"))
            crime = r.get("crime", []) or []
            if isinstance(crime, str):
                crime = [crime]
            gold = [str(c).strip() for c in crime if isinstance(c, str) and str(c).strip()]
            all_q_gold[qid] = gold
            if gold:
                primary_charge[qid] = gold[0]
        gold_source_path = CAIL_QUERY_JSON
    gold_source_sha = sha256_file(gold_source_path)
    print(f"  query gold qids={len(all_q_gold)} (with primary charge={len(primary_charge)}) sha={gold_source_sha[:16]}...", flush=True)

    # Pool consistency: compute eligible qid intersection across all 6 systems
    eligible_qids = set(sys_scores["BM25"].keys())
    for s in ALL_SYSTEMS[1:]:
        eligible_qids &= set(sys_scores[s].keys())
    n_dropped_qids = {s: len(set(sys_scores[s].keys()) - eligible_qids) for s in ALL_SYSTEMS}
    print(f"  eligible qids (∩ across {len(ALL_SYSTEMS)} systems): {len(eligible_qids)} "
          f"(dropped per system: {n_dropped_qids})", flush=True)

    # Within eligible qids, enforce (qid, cand) pair consistency
    def _pairs_for(s):
        return set((q, c) for q in eligible_qids if q in sys_scores[s] for c in sys_scores[s][q])
    ref_pairs = _pairs_for("BM25")
    for s in ALL_SYSTEMS[1:]:
        pairs = _pairs_for(s)
        if pairs != ref_pairs:
            miss = ref_pairs - pairs
            extra = pairs - ref_pairs
            raise SystemExit(f"POOL MISMATCH within eligible_qids: {s} differs from BM25; "
                             f"missing={len(miss)} extra={len(extra)}")
    print(f"  pool consistency within eligible: ALL {len(ALL_SYSTEMS)} systems share {len(ref_pairs)} (qid, cand) pairs ✓", flush=True)
    # Restrict sys_scores + qrels + primary_charge to eligible qids
    sys_scores = {s: {q: sys_scores[s][q] for q in eligible_qids} for s in ALL_SYSTEMS}
    qrels = {q: qrels[q] for q in eligible_qids if q in qrels}
    primary_charge = {q: primary_charge[q] for q in eligible_qids if q in primary_charge}

    return {
        "bench": bench,
        "sys_scores": sys_scores,
        "sys_shas": sys_shas,
        "qrels": qrels,
        "qrels_sha": qrels_sha,
        "primary_charge": primary_charge,
        "all_q_gold": all_q_gold,
        "gold_source_path": gold_source_path,
        "gold_source_sha": gold_source_sha,
    }


# ============================================================================
# Per-query NDCG per system
# ============================================================================


def compute_per_qid_ndcg(data: Dict) -> Dict[str, Dict[str, float]]:
    """Returns per_qid[sys][qid] = NDCG@10."""
    print("\n[compute] per-qid NDCG@10 ...", flush=True)
    per_qid: Dict[str, Dict[str, float]] = {s: {} for s in ALL_SYSTEMS}
    bm = data["sys_scores"]["BM25"]
    qrels = data["qrels"]
    eligible = sorted(set(bm.keys()) & set(qrels.keys()))
    for s in ALL_SYSTEMS:
        ss = data["sys_scores"][s]
        for q in eligible:
            pool = list(bm[q].keys())  # same pool for all systems
            scores = {c: float(ss[q].get(c, float("-inf"))) for c in pool}
            ranked = rank_with_did_desc(pool, scores)
            per_qid[s][q] = ndcg_at_k_for_ranking(ranked, qrels[q], NDCG_K)
        valid = [v for v in per_qid[s].values() if not math.isnan(v)]
        print(f"  {s:20s} mean NDCG@10 = {(sum(valid)/len(valid) if valid else float('nan')):.4f} (n={len(valid)})",
              flush=True)
    return per_qid, eligible


# ============================================================================
# Stratified estimands
# ============================================================================


def build_strata(eligible: List[str], primary_charge: Dict[str, str]) -> Dict[str, List[str]]:
    """qid → primary charge; return {charge: [qid, ...]}, skipping qids w/o charge."""
    strata: Dict[str, List[str]] = defaultdict(list)
    for q in eligible:
        c = primary_charge.get(q)
        if c is None:
            continue  # qid with no gold charge — excluded from stratified eval
        strata[c].append(q)
    return dict(strata)


def per_strata_mean(per_qid_sys: Dict[str, float], strata: Dict[str, List[str]]
                    ) -> Dict[str, float]:
    """Per-stratum mean NDCG (nan-safe). Returns {charge: mean_ndcg}.
    Strata where all qids are nan → nan (excluded from later aggregation)."""
    out = {}
    for c, qids in strata.items():
        vals = [per_qid_sys[q] for q in qids if q in per_qid_sys and not math.isnan(per_qid_sys[q])]
        if vals:
            out[c] = float(np.mean(vals))
    return out


def equal_strata_macro_from_dict(strata_means: Dict[str, float]) -> float:
    """Equal weight per charge stratum (design axis A: primary estimand).
    Use for point estimate (unique strata, no duplicates)."""
    vals = [v for v in strata_means.values() if not math.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def equal_strata_macro_from_list(values_list: List[float]) -> float:
    """Same as _from_dict but accepts a list with duplicates preserved
    (for cluster bootstrap which samples with replacement). NaN-safe."""
    vals = [v for v in values_list if not math.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def query_weighted_mean(per_qid_sys: Dict[str, float], strata: Dict[str, List[str]]) -> float:
    """Equal weight per query, excluding qids without primary charge."""
    qids_in_strata = set(q for qs in strata.values() for q in qs)
    vals = [per_qid_sys[q] for q in qids_in_strata
            if q in per_qid_sys and not math.isnan(per_qid_sys[q])]
    return float(np.mean(vals)) if vals else float("nan")


# ============================================================================
# Cluster bootstrap (resample charge clusters)
# ============================================================================


def cluster_bootstrap_strata(per_qid_sys: Dict[str, float],
                             strata: Dict[str, List[str]],
                             B: int, seed: int,
                             estimator) -> Tuple[float, float, np.ndarray]:
    """Cluster bootstrap (Cameron & Miller 2015): resample G clusters with
    replacement, PRESERVING multiplicity (duplicate clusters count multiple
    times). Estimator operates on a LIST (not dict) so duplicates are kept.

    estimator: callable(values_list: List[float]) → scalar.
    Returns (ci_low, ci_high, bootstrap_distribution_nan_filtered).
    """
    charges = sorted(strata.keys())
    n = len(charges)
    if n == 0:
        return (float("nan"), float("nan"), np.array([]))
    per_strata = per_strata_mean(per_qid_sys, strata)  # may omit fully-NaN strata
    rng = np.random.default_rng(seed)
    dist = np.empty(B, dtype=np.float64)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        # Preserve multiplicity: list comprehension, NOT dict
        sampled_values = [per_strata[charges[i]] for i in idx if charges[i] in per_strata]
        dist[b] = estimator(sampled_values)
    valid = dist[~np.isnan(dist)]
    if len(valid) == 0:
        return (float("nan"), float("nan"), dist)
    lo = float(np.quantile(valid, 0.025))
    hi = float(np.quantile(valid, 0.975))
    return lo, hi, dist


def paired_test_cluster_bootstrap(per_qid_A: Dict[str, float],
                                  per_qid_B: Dict[str, float],
                                  strata: Dict[str, List[str]],
                                  B: int, seed: int,
                                  estimand: str
                                  ) -> Tuple[float, float, float, float]:
    """Cluster bootstrap paired test (Cameron & Miller 2015): resample
    charge clusters with replacement, PRESERVING multiplicity (duplicate
    clusters contribute duplicate qid rows or duplicate strata-mean terms).

    estimand: 'equal_strata' (mean over sampled cluster means) or
              'query_weighted' (mean over all qids in sampled clusters,
              with repeated clusters contributing their qids multiple times).

    Returns (point_diff, ci_low, ci_high, two_sided_p).

    p-value uses +1/(B+1) smoothing to avoid p=0 (cluster-bootstrap convention).
    """
    charges = sorted(strata.keys())
    n = len(charges)
    if n == 0:
        return (float("nan"), float("nan"), float("nan"), float("nan"))

    per_strata_A = per_strata_mean(per_qid_A, strata)
    per_strata_B = per_strata_mean(per_qid_B, strata)

    def eq_from_lists(a_list, b_list):
        """Equal-strata macro: mean of per-strata diffs, preserving multiplicity."""
        if not a_list or not b_list:
            return float("nan")
        # a_list and b_list are aligned: same sampled cluster sequence
        diffs_per = [(a - b) for a, b in zip(a_list, b_list)]
        return float(np.mean(diffs_per)) if diffs_per else float("nan")

    def qw_from_qids(qids_A_repeated, qids_B_repeated):
        """Query-weighted: mean of per-qid values over the multiset of qids
        from sampled clusters (with multiplicity)."""
        a = [per_qid_A[q] for q in qids_A_repeated
             if q in per_qid_A and not math.isnan(per_qid_A[q])
             and q in per_qid_B and not math.isnan(per_qid_B[q])]
        b = [per_qid_B[q] for q in qids_B_repeated
             if q in per_qid_A and not math.isnan(per_qid_A[q])
             and q in per_qid_B and not math.isnan(per_qid_B[q])]
        if not a or not b:
            return float("nan")
        return float(np.mean(a)) - float(np.mean(b))

    # Point estimate: unweighted observed cluster sequence
    sampled_obs = charges
    if estimand == "equal_strata":
        a_obs = [per_strata_A[c] for c in sampled_obs if c in per_strata_A and c in per_strata_B]
        b_obs = [per_strata_B[c] for c in sampled_obs if c in per_strata_A and c in per_strata_B]
        point = eq_from_lists(a_obs, b_obs)
    elif estimand == "query_weighted":
        all_qids = [q for c in sampled_obs for q in strata[c]]
        point = qw_from_qids(all_qids, all_qids)
    else:
        raise ValueError(estimand)

    rng = np.random.default_rng(seed)
    diffs = np.empty(B, dtype=np.float64)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        sampled = [charges[i] for i in idx]  # preserves multiplicity
        if estimand == "equal_strata":
            a_list = [per_strata_A[c] for c in sampled if c in per_strata_A and c in per_strata_B]
            b_list = [per_strata_B[c] for c in sampled if c in per_strata_A and c in per_strata_B]
            diffs[b] = eq_from_lists(a_list, b_list)
        else:
            # qw: each sampled cluster contributes ALL its qids (so duplicate
            # cluster sample → its qids appear twice)
            qids_rep = [q for c in sampled for q in strata[c]]
            diffs[b] = qw_from_qids(qids_rep, qids_rep)

    valid = diffs[~np.isnan(diffs)]
    if len(valid) == 0:
        return (point, float("nan"), float("nan"), float("nan"))
    ci_lo = float(np.quantile(valid, 0.025))
    ci_hi = float(np.quantile(valid, 0.975))
    # 2-sided p with +1/(B+1) smoothing (avoids p=0, conservative)
    B_eff = len(valid)
    p_pos = (float((valid >= 0).sum()) + 1) / (B_eff + 1)
    p_neg = (float((valid <= 0).sum()) + 1) / (B_eff + 1)
    pval = min(2 * min(p_pos, p_neg), 1.0)
    return point, ci_lo, ci_hi, pval


def holm_bonferroni(pvalues: Dict[Tuple[str, str], float], alpha: float = FWER_ALPHA
                    ) -> Dict[Tuple[str, str], Dict]:
    """Holm-Bonferroni step-down FWER correction with monotonic-max enforcement.

    adj_p[i] = max(adj_p[i-1], raw_p[i] * (K - i))  for i sorted by raw_p ascending,
    capped at 1.0. Significant iff adj_p < alpha.

    The running max ensures adjusted p-values are non-decreasing along the
    sorted sequence (per Holm 1979 step-down rule); otherwise a higher-rank
    test could be deemed significant while a lower-rank (smaller raw_p) one
    is not, violating coherence.
    """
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
# Main eval
# ============================================================================


def main():
    global NDCG_K, BOOTSTRAP_SEED  # MUST come before any reference to these in the function body
    global SYSTEM_PATHS_V2, SYSTEM_PATHS_V1, SYSTEM_PATHS_CAIL
    global V2_QRELS, V2_ALLCTX, V1_QRELS_JSON, V1_QUERY_JSONL, CAIL_QRELS_JSON, CAIL_QUERY_JSON
    _NDCG_K_DEFAULT = NDCG_K
    _BOOTSTRAP_SEED_DEFAULT = BOOTSTRAP_SEED

    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=["v1", "v2", "cail2022"], default="v2")
    ap.add_argument("--out", default=None,
                    help="default: cce_main_<bench>_results.json")
    ap.add_argument("--ndcg-k", type=int, default=_NDCG_K_DEFAULT,
                    help="NDCG depth (default 10). Sensitivity analysis: also try 5 and 20.")
    ap.add_argument("--bootstrap-seed", type=int, default=_BOOTSTRAP_SEED_DEFAULT,
                    help="Base bootstrap seed (default 20260528). Sensitivity MC replicate: also try 20260529, 20260530.")
    ap.add_argument("--cache-dir", default=None,
                    help="Directory holding the per-system score JSONs (default: authors' compute layout). "
                         "Override to reproduce on your own data; see SCHEMA.md for the expected JSON format.")
    ap.add_argument("--qrels", default=None, help="Override qrels path for --bench.")
    ap.add_argument("--gold", default=None, help="Override query gold-charge source for --bench.")
    args = ap.parse_args()
    if args.out is None:
        args.out = {"v2": OUT_PATH_V2, "v1": OUT_PATH_V1, "cail2022": OUT_PATH_CAIL}[args.bench]

    NDCG_K = args.ndcg_k
    BOOTSTRAP_SEED = args.bootstrap_seed
    if args.cache_dir:
        _base = args.cache_dir.rstrip("/")
        for _d in (SYSTEM_PATHS_V2, SYSTEM_PATHS_V1, SYSTEM_PATHS_CAIL):
            for _k in list(_d):
                _d[_k] = _d[_k].replace("./score_cache", _base)
    if args.qrels:
        if args.bench == "v2":
            V2_QRELS = args.qrels
        elif args.bench == "v1":
            V1_QRELS_JSON = args.qrels
        else:
            CAIL_QRELS_JSON = args.qrels
    if args.gold:
        if args.bench == "v2":
            V2_ALLCTX = args.gold
        elif args.bench == "v1":
            V1_QUERY_JSONL = args.gold
        else:
            CAIL_QUERY_JSON = args.gold

    SCRIPT_PATH = os.path.realpath(__file__)
    SCRIPT_SHA = sha256_file(SCRIPT_PATH)
    print(f"script: {SCRIPT_PATH}")
    print(f"script_sha256: {SCRIPT_SHA}")
    print(f"bench: {args.bench}")
    print(f"ndcg_k: {NDCG_K}  bootstrap_seed: {BOOTSTRAP_SEED}")

    data = load_all_data(args.bench)
    per_qid, eligible = compute_per_qid_ndcg(data)

    # Build strata
    strata = build_strata(eligible, data["primary_charge"])
    print(f"\n[strata] {len(strata)} unique primary charges across {len(eligible)} eligible qids")
    small_strata = {c: len(qs) for c, qs in strata.items() if len(qs) < 3}
    print(f"  small strata (n<3): {len(small_strata)} — flagged but included")
    strata_size_dist = sorted([len(qs) for qs in strata.values()], reverse=True)
    print(f"  strata size distribution (top 10): {strata_size_dist[:10]}")

    # Per-system CCE scores + CI
    print(f"\n[stratified] computing equal-strata macro + query-weighted + CI (B={BOOTSTRAP_B}) ...")
    stratified = {}
    standard = {}
    # Standard all-eligible mean (over ALL eligible qids, regardless of primary-charge availability)
    # Reported separately so reader sees both denominators.
    standard_all_eligible = {}
    for s in ALL_SYSTEMS:
        vals = [v for v in per_qid[s].values() if not math.isnan(v)]
        standard_all_eligible[s] = {
            "mean_ndcg10_all_eligible": float(np.mean(vals)) if vals else float("nan"),
            "n_used": len(vals),
        }

    for s in ALL_SYSTEMS:
        # Standard mean over the SUBSET of qids that belong to a primary-charge stratum
        # (matched denominator for direct comparison with the stratified estimand)
        std_qw = query_weighted_mean(per_qid[s], strata)
        std_eq = equal_strata_macro_from_dict(per_strata_mean(per_qid[s], strata))
        std_lo, std_hi, _ = cluster_bootstrap_strata(
            per_qid[s], strata, BOOTSTRAP_B, _stable_seed(s, "std"),
            estimator=equal_strata_macro_from_list)
        standard[s] = {
            "mean_qw": std_qw,
            "mean_eqstrata": std_eq,
            "ci_low_eqstrata": std_lo,
            "ci_high_eqstrata": std_hi,
        }

        # CCE: equal-strata macro (primary estimand)
        eq_macro = equal_strata_macro_from_dict(per_strata_mean(per_qid[s], strata))
        eq_lo, eq_hi, _ = cluster_bootstrap_strata(
            per_qid[s], strata, BOOTSTRAP_B, _stable_seed(s, "fixc"),
            estimator=equal_strata_macro_from_list)

        qw = query_weighted_mean(per_qid[s], strata)
        stratified[s] = {
            "equal_strata_macro": eq_macro,
            "ci_low": eq_lo, "ci_high": eq_hi,
            "query_weighted": qw,
        }
        print(f"  {s:20s} stratified(eq-strata) = {eq_macro:.4f} [{eq_lo:.4f}, {eq_hi:.4f}]  qw = {qw:.4f}")

    # Per-strata raw numbers per system (for paper appendix)
    per_strata_all: Dict[str, Dict[str, float]] = {}
    for s in ALL_SYSTEMS:
        per_strata_all[s] = per_strata_mean(per_qid[s], strata)

    # Pairwise paired tests + Holm FWER (over MAIN_SYSTEMS only, per design axis D)
    print(f"\n[pairwise] main systems C(5,2) = 10 pairs (KELLER separate)")
    pair_results = {}
    raw_p_std = {}
    raw_p_stratified = {}
    for A, B in combinations(MAIN_SYSTEMS, 2):
        # Standard NDCG paired test
        d_std, lo_s, hi_s, p_std = paired_test_cluster_bootstrap(
            per_qid[A], per_qid[B], strata, BOOTSTRAP_B,
            _stable_seed(A, B, "std"),
            estimand="query_weighted")
        # CCE paired test (equal-strata)
        d_fxc, lo_f, hi_f, p_fxc = paired_test_cluster_bootstrap(
            per_qid[A], per_qid[B], strata, BOOTSTRAP_B,
            _stable_seed(A, B, "fixc"),
            estimand="equal_strata")
        pair_results[(A, B)] = {
            "standard_delta": d_std, "standard_ci": [lo_s, hi_s], "standard_p_raw": p_std,
            "stratified_delta": d_fxc, "stratified_ci": [lo_f, hi_f], "stratified_p_raw": p_fxc,
        }
        raw_p_std[(A, B)] = p_std
        raw_p_stratified[(A, B)] = p_fxc

    holm_std = holm_bonferroni(raw_p_std, FWER_ALPHA)
    holm_stratified = holm_bonferroni(raw_p_stratified, FWER_ALPHA)
    for pair in pair_results:
        pair_results[pair]["standard_holm_adj_p"] = holm_std[pair]["adj_p"]
        pair_results[pair]["standard_significant"] = holm_std[pair]["significant"]
        pair_results[pair]["stratified_holm_adj_p"] = holm_stratified[pair]["adj_p"]
        pair_results[pair]["stratified_significant"] = holm_stratified[pair]["significant"]
        pair_results[pair]["gate_trigger_a"] = (holm_std[pair]["significant"]
                                                and not holm_stratified[pair]["significant"])

    # KELLER vs each main system (5 pairs, NOT in FWER family — upper bound)
    keller_pairs = {}
    for B in MAIN_SYSTEMS:
        d_std, lo_s, hi_s, p_std = paired_test_cluster_bootstrap(
            per_qid["KELLER"], per_qid[B], strata, BOOTSTRAP_B,
            _stable_seed("KELLER", B, "std"),
            estimand="query_weighted")
        d_fxc, lo_f, hi_f, p_fxc = paired_test_cluster_bootstrap(
            per_qid["KELLER"], per_qid[B], strata, BOOTSTRAP_B,
            _stable_seed("KELLER", B, "fixc"),
            estimand="equal_strata")
        keller_pairs[("KELLER", B)] = {
            "standard_delta": d_std, "standard_ci": [lo_s, hi_s], "standard_p_raw": p_std,
            "stratified_delta": d_fxc, "stratified_ci": [lo_f, hi_f], "stratified_p_raw": p_fxc,
            "note": "NOT in FWER family; KELLER counterfactual upper bound only.",
        }

    # Rank reversal check — the locked protocol wording: "rank reversal in top-3 systems".
    # Strict reading: compare top-3 sets/order only, not full 5-system order.
    sys_rank_std = sorted(MAIN_SYSTEMS, key=lambda s: -standard[s]["mean_qw"])
    sys_rank_fxc = sorted(MAIN_SYSTEMS, key=lambda s: -stratified[s]["equal_strata_macro"])
    top3_std = sys_rank_std[:3]
    top3_fxc = sys_rank_fxc[:3]
    rank_reversal_top3 = (top3_std != top3_fxc)  # full-list reversal NOT considered (design axis 8)

    # Decision gate
    gate_a = any(pr["gate_trigger_a"] for pr in pair_results.values())
    gate_b = rank_reversal_top3
    stratified_trigger = gate_a or gate_b

    decision = ("Charge-stratified evaluation: a trigger fired on this benchmark. It is a "
                "descriptive alert (small-strata-sensitive, not a significant flip); see paper Section 5.4."
                if stratified_trigger
                else "Charge-stratified evaluation: no trigger on this benchmark (null).")

    print(f"\n[gate] standard top-3: {top3_std}")
    print(f"       stratified top-3: {top3_fxc}")
    print(f"       rank reversal (top-3 only): {rank_reversal_top3}")
    print(f"       significance-change pairs:")
    for pair, pr in pair_results.items():
        if pr["gate_trigger_a"]:
            print(f"         {pair[0]} vs {pair[1]}: std significant ({pr['standard_holm_adj_p']:.3g}), "
                  f"stratified NOT significant ({pr['stratified_holm_adj_p']:.3g})")
    print(f"       → DECISION: {decision}")

    # Format outputs
    output = {
        "bench": data["bench"],
        "n_eligible_qids": len(eligible),
        "n_qids_in_strata": sum(len(qs) for qs in strata.values()),
        "n_strata": len(strata),
        "small_strata_n_lt_3": list(small_strata.keys()),
        "strata_size_distribution": strata_size_dist,
        "main_systems": MAIN_SYSTEMS,
        "upper_bound_systems": UPPER_BOUND_SYSTEMS,
        "stratified_estimand_primary": "equal_strata_macro",
        "stratified_estimand_sensitivity": "query_weighted",
        "per_system_standard_matched_denominator": standard,
        "per_system_standard_all_eligible": standard_all_eligible,
        "per_system_stratified": stratified,
        "per_strata_per_system": per_strata_all,
        "pairwise_main_FWER": {f"{a}__VS__{b}": pr for (a, b), pr in pair_results.items()},
        "pairwise_keller_upperbound_NOT_FWER": {f"{a}__VS__{b}": pr for (a, b), pr in keller_pairs.items()},
        "rank_top3_standard": top3_std,
        "rank_top3_stratified": top3_fxc,
        "rank_reversal_top3": rank_reversal_top3,
        "decision_gate_a_significance_change": gate_a,
        "decision_gate_b_rank_reversal": gate_b,
        "decision_stratified_trigger": stratified_trigger,
        "decision_text": decision,
        "input_files_sha256": {
            "qrels": data["qrels_sha"],
            "gold_source": data["gold_source_sha"],
            "gold_source_path": data["gold_source_path"],
            **{f"system_{s}": data["sys_shas"][s] for s in ALL_SYSTEMS},
        },
        "script_sha256": SCRIPT_SHA,
        "ndcg_k": NDCG_K,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_B": BOOTSTRAP_B,
        "fwer_alpha": FWER_ALPHA,
        "fwer_correction": "Holm-Bonferroni over MAIN_SYSTEMS pairs only (10 pairs)",
        "ndcg_formula": "KELLER official: gain = 2^(g-1) if g>=1 else 0; did-desc tie-break",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n→ wrote {args.out}")


if __name__ == "__main__":
    main()
