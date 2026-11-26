# 04 — Strategy validation & promotion protocol

A strategy moves through **five gates**. Each gate's criteria are written into a `prereg.yaml` *before* the gate is run (Hands-On ch9). Every run at every gate is a ledger record (`research.ledger`) and counts toward `n_trials` for deflation.

```
 G0 Spec ─► G1 Signal triage ─► G2 Walk-forward backtest ─► G3 Robustness ─► G4 Holdout (once) ─► G5 Shadow → canary → live
```

## G0 — Strategy specification (no data touched)
Written answers to (ML4T ch6, Bernut ch8 mandate):
1. Mechanism: who pays us and why (edge source from `01_first_principles §2`).
2. Universe & tradability rules (PIT), decision cadence, holding period, label horizon.
3. Score → weight mapping, allocator, constraints, overlays.
4. Cost-model class and parameters.
5. Top 3 failure modes and what each would look like in the data.
6. Data split: dev (train+validation) / holdout dates, fixed now.

## G1 — Univariate signal triage (dev data only) — ML4T ch7; extended by SPEC-11 §11.2
*Implemented in `quantfund research`. G1 also requires: random-control verdict ALIVE; uniqueness (|mean rank corr| with every existing candidate) < 0.7; no ERROR tripwire (IC > 0.10). Naive and HAC t are always shown together.*

Pass all of:
* mean daily IC > 0 with Newey-West t ≥ 2 **or** BH-FDR survival across the searched set (q = 0.10);
* sign consistency ≥ 60% of folds;
* IC decay compatible with rebalance cadence (IC at the holding horizon ≥ ½ peak IC);
* rank autocorrelation implying turnover the cost model can bear (break-even proxy > 2× assumed cost).

## G2 — Walk-forward backtest (dev data) — ML4T ch16, Hands-On ch10
`PurgedWalkForward`, purge = label horizon, expanding unless ≥ 5 years per fold. Pass all of:
* net Sharpe > 0.5 *and* beats the passive own-universe benchmark (equal weight) on net Sharpe point estimate;
* survives **5 bp one-way** extra cost (C2);
* break-even cost ≥ 2× assumed cost;
* every complex component passes its **knockout test** vs. its simple counterpart (ridge vs GBM, inverse-vol vs optimiser, overlay on/off).

## G2b — Factor neutralisation (SPEC-10 §10.4)
Residual IC t_HAC ≥ 2 (or ≥ 50% of raw IC *when raw IC t_HAC ≥ 2*), alpha t_HAC ≥ 2 vs. risk-model factors, Sharpe above the 95th percentile of a same-universe placebo, unintended style exposures within bounds ≥ 95% of rebalances (bounds presuppose in-solver factor bands, SPEC-12 §12.4). The prereg names the intended factors, which are not neutralised. Run: `uv run quantfund g2b --config <cfg> --intended momentum`.

## G3 — Robustness — Hands-On ch11, ML4T ch16/19
* Forensics: no ERROR flags; WARN flags explained in writing.
* Parameter sensitivity: report a neighbourhood grid; deploy the **plateau centre** (median of params within 10% of best), not the peak.
* Regime slices: no regime with Sharpe < −1 unless the mechanism predicts it.
* Cost grid 0.5×…3× and stress matrix reported.
* **PSR(0) ≥ 0.95** and **DSR ≥ 0.90** using *effective* trials (SPEC-11 §11.4; raw K shown alongside).
* **PBO ≤ 0.25** and White's Reality Check p ≤ 0.10 across the declared candidate set.

## G4 — Holdout, run exactly once (enforced in code by `research.lifecycle`, SPEC-11 §11.6)
Frozen code (git hash) and config hash. Judge only against the preregistered rules; "would I have decided this before seeing the result?" Pass ⇒ G5. Fail ⇒ graveyard; any re-try needs **new** holdout data. Ambiguous ⇒ the four diagnostics (regime breakdown, signal frequency train vs holdout, rolling beat-rate, parameter sensitivity), then resolve per Hands-On ch9 step 7.

## G5 — Deployment ladder — ML4T ch25–26, HFT ch1
1. **Shadow** ≥ 60 sessions (≥ 2 rebalance cycles): live runner in `dry_run`; daily parity check — yesterday's live targets must equal a backtest replay on the same data (technical divergence ⇒ halt and fix).
2. **Canary**: 5–10% of intended capital, ≥ 60 sessions; promotion if realisation ratio ≥ 0.5, no DD beyond backtest max, execution cost ≤ 1.5× model.
3. **Full**: scale 25 → 50 → 100%. Retire triggers (pre-committed): CRITICAL alert, or live 126d Sharpe below expected − 1 SE for 2 consecutive months, or PSI > 0.25 on a top feature *with* performance decay (drift × decay matrix).

## Decision buckets for any comparison (Hands-On ch7)
* **A** significantly worse → reject.
* **B** significantly better → proceed (not deploy).
* **C** inconclusive (usual) → continue only if economic rationale **and** favourable point estimate **and** structural advantage (simpler, cheaper, lower turnover). Document.
