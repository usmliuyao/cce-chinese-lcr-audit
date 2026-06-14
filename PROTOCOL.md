# CCE - Locked Decision Rules

The authoritative text is Appendix A of the paper. This is a plain-text copy for
the supplementary packet. Rules 1–4 were specified **before** the cross-benchmark
results were computed; the Rule 5 threshold values were fixed during analysis and
are pre-registered for application to **future** benchmarks (hence descriptive,
not confirmatory, on the three benchmarks reported in the paper).

**Rule 1 - Primary NDCG depth.** Primary depth `k=10` (LCR field convention,
KELLER protocol). Report `k∈{5,20}` as sensitivity. A trigger that holds at
`k=10` but not at `k=5` or `k=20` is labeled *depth-specific*.

**Rule 2 - Stratified trigger.** Declared at NDCG@10 if either:
(a) some system pair shows standard-NDCG paired-bootstrap `p<0.05` AND
charge-stratified-NDCG paired-bootstrap `p>=0.05` (both Holm-corrected) - a
*significance flip*; or (b) the top-3 system ordering changes between standard
and charge-stratified NDCG@10 - a *rank reversal*.

**Rule 3 - Counterfactual trigger.** Declared at NDCG@10 if some pair in
the 5-system main family shows a Holm-corrected (α=0.05) significant differential
NDCG drop under charge-name occlusion. KELLER is excluded from this family as an
external diagnostic (its LLM-decomposed pipeline keeps charge as structural
metadata, so text-level occlusion is not comparable).

**Rule 4 - Multi-charge handling.** Primary stratum = the first gold charge per
query (deterministic). As sensitivity, recompute with all-charges fractional
membership (weight `1/|charges|` per stratum); if it deviates from the primary by
more than 1 NDCG@10 point, report both.

**Rule 5 - Out-of-spec handling (tri-state).** Using the gap
`g = NDCG@10(best-trained) − NDCG@10(oracle)` and closure
`κ = (NDCG@10(oracle) − NDCG@10(BM25)) / (NDCG@10(best) − NDCG@10(BM25))`:
* **Within-band** if `g ≤ 0.005`: report "oracle ≈ best-trained" (descriptive band, not an equivalence test).
* **Partial** if `g > 0.005` and `κ ≥ 80%`: report closure `κ`.
* **Out of spec** if `g > 0.005` and `κ < 80%`: exclude from the primary sufficiency roll-up.

Equivalence tolerance `ε_eq = 0.005` (one NDCG@10 rounding unit); closure
threshold `ε_cl = 80%`.

On the paper's three benchmarks: LeCaRDv2 (g=0.0012, Within-band),
LeCaRDv1 (g=0.0254, κ=84.3%, Partial), CAIL2022 (g=0.0197, κ=77.4%, Out of spec).
