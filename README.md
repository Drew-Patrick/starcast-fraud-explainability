# STAR-CAST: Auditable Fraud Detection with Extended Isolation Forest

**Unsupervised credit-card fraud detection that outputs human-readable IF–THEN rule cards instead of opaque anomaly scores — evaluated under a leakage-free, time-aware protocol with bootstrapped confidence intervals.**

<!-- Add a screenshot of a STAR-CAST rule card here (docs/rule_card.png) — this is the single
     most compelling visual in the project. Delete this comment once added. -->

---

## The problem

Fraud models flag transactions but rarely explain *why*. Analysts get a score, not a reason, which slows investigations and erodes trust in the model. This project asks two questions:

1. Does **Extended Isolation Forest (EIF)** actually beat vanilla Isolation Forest under realistic operating constraints?
2. Can anomaly scores be converted into **stable, auditable rules** an analyst can act on?

## What was built

| Component | Description |
|---|---|
| **Time-aware evaluation protocol** | Chronological 70/15/15 train/validation/test split. All preprocessing fit on train only (`Amount → log1p → z`, `Time → z`, PCA features `V1–V28` passthrough) to prevent leakage. |
| **Detector suite** | Isolation Forest, Extended Isolation Forest, multi-seed EIF ensemble, Mahalanobis (Ledoit–Wolf), and density baselines HBOS / COPOD / ECOD (PyOD). All trained fully label-free. |
| **Two-stage evaluation** | Ranking first (PR-AUC, Max-F1, Precision@K), then thresholds **frozen on validation** and applied once to test at FPR targets (0.5% / 0.3% / 0.2%) and recall targets (0.60 / 0.70 / 0.75). |
| **Uncertainty quantification** | Hourly block-bootstrap 95% confidence intervals on PR-AUC and on post-threshold precision/recall/F1/alert volume. |
| **STAR-CAST rule extraction** | For each flagged transaction: build a local k-NN neighborhood, bootstrap depth-2/3 trees, extract a consensus IF–THEN rule, and report **stability**, **fidelity** to the model decision, **validated local precision**, **coverage**, plus a **minimal-change suggestion** that would flip the decision. |

## Dataset

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (MLG-ULB) — 284,807 transactions, 492 frauds (**~0.17% prevalence**). Not redistributed here; download it from Kaggle and place it in `data/` (see [Running it](#running-it)).

## Results

**Threshold-free ranking (test set, average precision):**

| Model | AP (PR-AUC) |
|---|---|
| HBOS | **0.139** |
| COPOD | 0.103 |
| ECOD | 0.072 |
| EIF ensemble | 0.0537 |
| EIF | 0.0534 |
| Isolation Forest | 0.0498 |
| Mahalanobis (Ledoit–Wolf) | 0.0456 |

ROC-AUC for IF/EIF/ensemble sits around 0.94, but under 0.17% prevalence **PR-AUC is the honest metric** — ROC-AUC is flattering here and we report it only for reference.

**What the numbers actually say — including the part that didn't go our way:**

- **EIF consistently beats IF** (0.0534 vs 0.0498) and gains slightly from ensembling. The hypothesis held.
- **But density/tail detectors beat both by a wide margin** on these PCA-style features (HBOS at 0.139 is ~2.6× EIF). Much of the fraud signal in `V1–V28` lives in univariate tails, which is exactly what HBOS and COPOD are built to exploit. We report this rather than burying it.
- At a realistic **FPR = 0.5%**, all detectors produce workable alert volumes with non-trivial recall. EIF stays operationally competitive and gives **stronger early precision (Precision@K)** — the region that matters most for analyst triage.
- STAR-CAST rules showed high decision fidelity and stability in local neighborhoods, with validated precision on nearby held-out points.

**Takeaway:** the practical recommendation is a hybrid — fast density triage for ranking, EIF + STAR-CAST for the reviewed tier where an auditable reason is required.

## Tech stack

`Python` · `scikit-learn` · `PyOD` (HBOS, COPOD, ECOD) · `Extended Isolation Forest` · `pandas` · `NumPy` · `Matplotlib` · `joblib`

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

The notebook also runs in Google Colab — it auto-detects Colab and mounts Drive, otherwise it uses a local `FraudEIF_Project/` directory.

## Repository layout

```
├── notebooks/
│   └── starcast_pipeline.ipynb   # full pipeline: prep → detectors → eval → rule cards
├── docs/
│   └── GC0251_poster.pdf         # conference poster with figures
├── data/                         # (gitignored) place creditcard.csv here
└── requirements.txt
```

## Limitations & next steps

- **Raw `Time` is currently a model feature, and the split is chronological.** `Time` is z-scored on the training window, so every test observation sits above the maximum training value on that axis by construction — all test points look extreme on one dimension regardless of whether they are fraudulent. This plausibly confounds the density-vs-EIF comparison above. A re-run using a stationary cyclical encoding (`hour_of_day` → sin/cos) instead of raw elapsed seconds is pending, and the ranking may change.
- Results are conditioned on the **PCA-transformed** feature representation released with this dataset; conclusions may not transfer to raw transaction features.
- **"Validated local precision" in the rule cards measures agreement with the detector's own decision**, not agreement with ground-truth fraud labels — the local surrogate is fit against model output. It is a second fidelity measure and should be read as one.
- The `flip_success` (minimal-change) field is under repair: it compared a single-model score against an ensemble-scaled threshold, and tested only the first literal of each rule.
- The test set contains only ~74 frauds, so absolute AP values carry wide confidence intervals — the bootstrap CIs in the notebook make this explicit.
- Next: engineer non-PCA behavioral features, add drift monitoring, and evaluate whether STAR-CAST rules stay stable across time windows.

## Authors & attribution

Course research project, Kennesaw State University, Department of Computer Science. Advisor: **Dan Lo, Ph.D.**

Team: **Drew Patrick**, Ram Sai Sivakoti, Rohit Malik, Vardhineedi Surya Kamal, Venkata Sasidhar Reddy Palagundla.

<!-- REPLACE THIS with your actual contribution before publishing. Example:
     My contribution: designed the time-aware evaluation protocol and block-bootstrap CI
     framework, implemented the EIF ensemble, and built the STAR-CAST rule extraction. -->

## References

1. Hariri, S., Carrasco Kind, M., & Brunner, R. J. (2021). Extended Isolation Forest. *IEEE TKDE*, 33(4), 1479–1489.
2. Liu, F. T., Ting, K. M., & Zhou, Z. H. (2008). Isolation Forest. *IEEE ICDM*, 413–422.
3. Arcudi, A., et al. (2024). Enhancing Interpretability and Generalizability in Extended Isolation Forests. *Engineering Applications of AI*, 138, 109409.
4. Crupi, R., et al. (2024). Decision Tree Outlier Regressor to Explain Anomalies (DTOR). arXiv:2403.10903.

## License

MIT — see [LICENSE](LICENSE).
