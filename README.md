# STAR-CAST: Auditable Fraud Detection with Extended Isolation Forest

**Unsupervised credit-card fraud detection that outputs human-readable IF-THEN rule cards instead of opaque anomaly scores, evaluated under a leakage-free, time-aware protocol with bootstrapped confidence intervals.**

![Example STAR-CAST rule card](docs/rule_card.png)

---

## The problem

Fraud models flag transactions but rarely explain *why*. Analysts get a score, not a reason, which slows investigations and erodes trust in the model. This project asks two questions:

1. Does **Extended Isolation Forest (EIF)** actually beat vanilla Isolation Forest under realistic operating constraints?
2. Can anomaly scores be converted into **stable, auditable rules** an analyst can act on?

## What was built

| Component | Description |
|---|---|
| **Time-aware evaluation protocol** | Chronological 70/15/15 train/validation/test split. All preprocessing fit on train only (`Amount → log1p → z`, `Time → z`, PCA features `V1-V28` passthrough) to prevent leakage. |
| **Detector suite** | Isolation Forest, Extended Isolation Forest, a multi-seed EIF ensemble, and PyOD reference baselines HBOS, COPOD, ECOD, KNN, and LOF. All trained fully label-free. |
| **Two-stage evaluation** | Ranking first (PR-AUC, Max-F1, Precision@K), then thresholds **frozen on validation** and applied once to test at FPR targets (0.5% / 0.3% / 0.2%) and recall targets (0.60 / 0.70 / 0.75). |
| **Uncertainty quantification** | Hourly block-bootstrap 95% confidence intervals on PR-AUC and on post-threshold precision/recall/F1/alert volume. |
| **STAR-CAST rule extraction** | For each flagged transaction: build a local k-NN neighborhood, bootstrap depth-3 trees, extract a consensus IF-THEN rule, and report **stability** (exact rule and feature set), **fidelity** to the model decision, **local agreement**, **coverage**, plus a **minimal-change probe** that tests whether moving one feature across its rule boundary flips the decision. |

## Dataset

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (MLG-ULB): 284,807 transactions, 492 frauds (**~0.17% prevalence**). The chronological test window holds **42,722 transactions and 52 frauds (0.12%)**, and every number below is conditioned on that window. Not redistributed here, download it from Kaggle and place it in `data/` (see [Running it](#running-it)).

## Results

All numbers below come from a single run of the notebook in this repo. Thresholds were fit on validation and applied once to test, with no re-tuning.

**Threshold-free ranking (test set).**

| Model | PR-AUC | Max-F1 |
|---|---|---|
| HBOS | **0.139** | **0.325** |
| COPOD | 0.103 | 0.263 |
| KNN-dist | 0.082 | 0.196 |
| ECOD | 0.072 | 0.218 |
| EIF ensemble | 0.054 | 0.167 |
| EIF | 0.053 | 0.164 |
| Isolation Forest | 0.050 | 0.149 |
| LOF | 0.001 | 0.002 |

The poster also reports a Mahalanobis (Ledoit-Wolf) baseline at 0.046. That model belongs to the earlier course pipeline and is not part of this notebook, so it stays out of the table.

At 0.12% prevalence, **PR-AUC is the honest metric.** ROC-AUC looks flattering on data this imbalanced and is not used for any claim here.

**What the numbers say, including the parts that did not go our way.**

- **EIF beats plain Isolation Forest on ranking.** PR-AUC 0.053 against 0.050, Max-F1 0.164 against 0.149, and precision at 200 (the share of the top 200 alerts that are real fraud) 0.095 against 0.070. The ensemble adds a little more. The hypothesis holds, but the margin is small.
- **Density and tail detectors beat both by a wide margin.** HBOS at 0.139 is about 2.6 times EIF. Much of the fraud signal in `V1-V28` lives in univariate tails, which is exactly what histogram and copula methods exploit. We report this instead of burying it.
- **LOF fails outright.** At 0.001 it scores below what random ranking gets at this base rate. Local density comparison does not work on this representation.
- **Ranking quality and threshold transfer are not the same thing.** EIF ranks above IF, but at thresholds frozen on validation, IF catches as many or more frauds with fewer alerts. That gap only becomes visible because thresholds were never re-tuned on test.

**Operating points (thresholds frozen on validation, applied once to test).**

| Target | Model | Alerts | Frauds caught (of 52) | Precision | Realized FPR |
|---|---|---|---|---|---|
| FPR 0.5% | IF | 149 | 10 | 6.7% | 0.33% |
| FPR 0.5% | EIF | 131 | 8 | 6.1% | 0.29% |
| FPR 0.5% | EIF ensemble | 128 | 8 | 6.25% | 0.28% |
| Recall 0.75 | IF | 738 | 34 | 4.6% | 1.65% |
| Recall 0.75 | EIF | 804 | 34 | 4.2% | 1.80% |
| Recall 0.75 | EIF ensemble | 803 | 34 | 4.2% | 1.80% |

Two things worth noticing. Every model lands **under** its FPR target on test, which is the honest cost of freezing thresholds on validation rather than fitting them to the test set. And at the strictest target (FPR 0.2%) both EIF variants catch **zero** frauds while IF catches one.

**The confidence intervals are wide enough to prevent most claims.** With 52 frauds in the test window, hourly block-bootstrap 95% intervals are large. At the 0.5% FPR point, the EIF ensemble gives precision 0.0625 with an interval of 0.000 to 0.127, and recall 0.154 with an interval of 0.000 to 0.308. The lower bound is zero. **No model in this table can be declared better than another at these operating points**, and saying so is more useful than picking a winner the data does not support.

**STAR-CAST rule cards (25 highest-scoring test transactions).**

| Metric | Value | Meaning |
|---|---|---|
| Exact-rule stability | 0.070 | how often the identical rule reappears across 100 bootstraps |
| Feature-set stability | 0.246 | how often the same feature set reappears |
| Fidelity | 0.791 | agreement with the detector on held-out neighbors |
| Local agreement | 0.944 | when the rule fires, how often the detector agrees |
| Coverage | 0.1925 | share of the local neighborhood the rule covers |
| Mean rule length | 1.4 | 18 of 25 rules are a single condition |
| Flip success | **0 of 25** | see below |

The two stability numbers tell one story. Exact rule matching is a harsh test, because two bootstrap runs can pick the same feature and differ only in the split value, which is what happens here. The feature set is roughly 3.5 times more stable than the exact rule, and three features carry 27 of the 35 conditions across all 25 cards. Rules are also short: most are a single condition, which is about as auditable as an explanation gets.

**The minimal-change probe never succeeded.** For all 25 cards, moving one feature just across its rule boundary never dropped the score below the alert threshold. These transactions are anomalous in a way that does not rest on one borderline value. The rules describe the decision faithfully, but they are not a recipe for evading it, which matters if rule cards are ever shown to people who could act on them.

**Takeaway:** the practical recommendation is a hybrid. Use fast density triage for ranking, and EIF with STAR-CAST for the reviewed tier where an auditable reason is required.

## Tech stack

`Python` · `scikit-learn` · `PyOD` (HBOS, COPOD, ECOD, KNN, LOF) · `Extended Isolation Forest` · `pandas` · `NumPy` · `Matplotlib` · `joblib`

## Running it

```bash
git clone https://github.com/Drew-Patrick/starcast-fraud-explainability.git
cd starcast-fraud-explainability
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) into `data/`, then run:

```bash
jupyter notebook notebooks/starcast_pipeline.ipynb
```

The notebook also runs in Google Colab. It auto-detects Colab and mounts Drive, otherwise it uses a local `FraudEIF_Project/` directory.

## Repository layout

```
├── notebooks/
│   └── starcast_pipeline.ipynb   # full pipeline: prep → detectors → eval → rule cards
├── docs/
│   ├── GC0251_poster.pdf         # conference poster with figures
│   └── rule_card.png             # example rule card from this run
├── data/                         # (gitignored) place creditcard.csv here
└── requirements.txt
```

## Differences from the poster

The conference poster (`docs/GC0251_poster.pdf`) reports the same experiment. The ranking reproduced: every AP value on the poster for a model this notebook trains matches this run exactly, to every digit the poster prints. The poster's Mahalanobis row comes from the earlier pipeline and was not re-run here. Three interpretability claims did not survive re-running the code, and they are corrected here rather than quietly dropped.

- **The poster calls the rules "high stability."** Measured, exact-rule stability is 0.070 and feature-set stability is 0.246. The features a rule picks are reasonably consistent, the exact split values are not. "High stability" is not supportable.
- **Figure 4 on the poster shows a rule card reading `V2 <= -6.916 and V27 > -2.000`.** The second condition was a bug. sklearn marks leaf nodes with feature index -2 and threshold -2.0, the rule extractor filtered for -1 instead, and Python's negative indexing turned that sentinel into a column name. With the fix, that card is a single condition, `V2 <= -6.916`.
- **The poster says a minimal change would flip the decision, giving "increasing V2 slightly above -6.916" as the example.** With the flip probe repaired, that card does not flip, and neither do the other 24. Moving one feature across its rule boundary never dropped the score below the alert threshold.

Two smaller points of precision. The poster's claim that EIF gives superior early precision holds against Isolation Forest (precision at 200 of 0.095 against 0.070) but the density baselines lead the overall ranking by a wide margin, so competitive is the right word there, not superior. And the poster does not report that at validation-frozen thresholds, IF catches as many or more frauds than EIF with fewer alerts, which is visible in the operating points table above.

## Limitations & next steps

- **Raw `Time` is currently a model feature, and the split is chronological.** `Time` is z-scored on the training window, so every test observation sits above the maximum training value on that axis by construction, all test points look extreme on one dimension regardless of whether they are fraudulent. This plausibly confounds the density-vs-EIF comparison above. The notebook has a `DROP_TIME` flag for running the ablation without it, and a stationary cyclical encoding (`hour_of_day` to sin/cos) is the better long-term fix. The ranking may change.
- Results are conditioned on the **PCA-transformed** feature representation released with this dataset, so conclusions may not transfer to raw transaction features.
- **The local agreement metric in the rule cards measures agreement with the detector's own decision**, not ground truth fraud labels. The poster calls this validated precision, the code now uses the honest name.
- The test window contains only **52 frauds**, so every absolute number here carries a wide confidence interval. The bootstrap CIs in the notebook and in the Results table make this explicit rather than hiding it.
- Next: engineer non-PCA behavioral features, add drift monitoring, and evaluate whether STAR-CAST rules stay stable across time windows.

## Authors & attribution

Course research project, Kennesaw State University, Department of Computer Science. Advisor: **Dan Lo, Ph.D.**

Team: **Drew Patrick**, Ram Sai Sivakoti, Rohit Malik, Vardhineedi Surya Kamal, Venkata Sasidhar Reddy Palagundla.


## References

1. Hariri, S., Carrasco Kind, M., & Brunner, R. J. (2021). Extended Isolation Forest. *IEEE TKDE*, 33(4), 1479-1489.
2. Liu, F. T., Ting, K. M., & Zhou, Z. H. (2008). Isolation Forest. *IEEE ICDM*, 413-422.
3. Arcudi, A., et al. (2024). Enhancing Interpretability and Generalizability in Extended Isolation Forests. *Engineering Applications of AI*, 138, 109409.
4. Crupi, R., et al. (2024). Decision Tree Outlier Regressor to Explain Anomalies (DTOR). arXiv:2403.10903.

## License

MIT, see [LICENSE](LICENSE).
