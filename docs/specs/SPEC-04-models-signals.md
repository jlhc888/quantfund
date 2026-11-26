# SPEC-04 — Models & signals (`quantfund.models`, `quantfund.signals`)

## 04.1 Split-aware preprocessing (`models.preprocessing.CrossSectionalPreprocessor`) — ML4T ch7, ch11
Fit on training rows only; same object transforms train and test.
1. Winsorise each feature at train-fitted 1st/99th percentiles.
2. Standardise with train-fitted mean/std (or per-date cross-sectional rank when `mode="rank"`, which is stateless).
3. Missing values → 0 after standardisation **plus** `<feature>_missing` indicator columns when `add_missing_indicators`.
* **AC-04.1.1** Fitted parameters depend only on the training slice (changing test data does not change them).

## 04.2 Models
* `models.linear.RidgeModel(alphas=logspace(-2, 8, 21))` — chooses α by inner purged CV on the training fold, metric = mean daily IC (ML4T ch11: useful α scales with n, so search wide).
* `models.gbm.GBMModel` — sklearn `HistGradientBoostingRegressor(loss="absolute_error", max_leaf_nodes=15, learning_rate=0.05, max_iter=300, early_stopping=True, l2_regularization=1.0)`; `use_lightgbm=True` if extra installed. Defaults: shallow trees + MAE loss + early stopping (ML4T ch12).
* Both implement `fit(X, y, sample_weight=None)`, `predict(X)`.

## 04.3 Walk-forward model pipeline (`models.pipeline.walk_forward_predict`)
```python
def walk_forward_predict(features: dict[str, pd.DataFrame], label: pd.DataFrame,
                         model_factory, cv: PurgedWalkForward,
                         sample_weight: pd.DataFrame | None = None) -> pd.DataFrame  # OOS scores date×symbol
```
* Stacks features into long format, for each fold fits preprocessor + model on train, predicts test. Output contains predictions **only for test-fold dates** (NaN elsewhere).
* **AC-04.3.1** With a label that is pure noise the OOS IC is ≈ 0; with a planted signal (synthetic) Ridge OOS IC > 0.02.
* **AC-04.3.2** No prediction is made for a date that was in its own training set.

## 04.4 Strategy registry (`signals.strategies`)
A strategy is a **pure function** `(panel: Panel, params: dict) -> Scores (C2)` registered by name. The live runner and backtest call the same function (P1).

| name | score | source |
|---|---|---|
| `momentum_12_1` | cross-sectional rank of vol-scaled 12-1 momentum | Cookbook ch7, ML4T ch8 |
| `short_reversal` | rank of `reversal_z(21)` | Cookbook ch9 |
| `regime_relative` | Bernut `regime_score` on relative-to-benchmark OHLC | Bernut ch3–4 |
| `low_vol` | rank of −Yang-Zhang vol (63d) | Cookbook ch7 |
| `ml_ridge` | OOS walk-forward Ridge prediction on a compact feature set | ML4T ch11 |
| `composite` | equal-weight average of cs_zscores of component strategies | ML4T ch20 ensembles |

Scores are masked by the PIT universe (`eligible`).

## 04.5 Score → target weights (`portfolio.construction.scores_to_weights`)
Modes: `long_only_topk` (top k or quantile, equal or allocator-weighted), `long_short_quantile` (top/bottom quantile, legs normalised separately so each leg = gross/2 → dollar neutral), `score_weighted` (`w = s/Σ|s|`). Then allocator, constraints and overlays (SPEC-05). Rebalance schedule: `daily | weekly | monthly` (weights held constant between rebalance dates; drift handled by engine).

## 04.6 Agent signal gate (`signals.agent_gate`) — Agents ch8, ch12; ML4T ch24
```python
class AgentSignal(BaseModel):
    symbol: str; as_of: date; direction: Literal["LONG","FLAT","SHORT"]
    conviction: int  # 0–100
    horizon_days: int; thesis: str; evidence: list[str]   # source ids
    model_id: str; prompt_hash: str; trace_id: str
```
`gate(signals, universe, as_of, min_conviction=60, model_cutoffs)` → `Scores` or rejections:
* reject if symbol not in universe at `as_of`, `evidence` empty (ground-or-abstain), `as_of` ≤ model training cutoff (contamination), conviction < min, or `as_of` in the future.
* Score = `direction_sign × conviction/100`. Output is a *score*, never a weight or order.
* **AC-04.6.1** An uncited signal is rejected with reason `INSUFFICIENT_EVIDENCE`.
