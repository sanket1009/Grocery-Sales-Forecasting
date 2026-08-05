# 🛒 Forecasting Grocery Sales — And Learning Why "Yesterday" Isn't the Best Predictor

> **What if the day of the week tells you more about tomorrow's sales than yesterday's sales do?**
> That's the finding this project is built around — and it wasn't the thing we set out to prove.

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Best RMSE](https://img.shields.io/badge/Best%20RMSE-16.60-9cf.svg)]()
[![Best SMAPE](https://img.shields.io/badge/Best%20SMAPE-51.01%25-9cf.svg)]()
[![Kaggle](https://img.shields.io/badge/Data-Corporaci%C3%B3n%20Favorita-orange.svg)](https://www.kaggle.com/competitions/favorita-grocery-sales-forecasting)

---

## TL;DR

We built a gradient-boosting forecasting system for Corporación Favorita — Ecuador's largest grocery retailer (54 stores, 4,000+ products, 125M+ historical sales records) — to predict daily unit sales per store-item combination. Rather than just chasing a leaderboard score, we ran a **systematic ablation study**: adding one feature group at a time, across four model families, to attribute performance gains to specific signals instead of just reporting a final number.

**Headline result:** adding item-store sales-history features cut SMAPE by **26.3 percentage points** — by far the single largest gain in the project, dwarfing every other change including model choice itself. Final result: **RMSE 16.60, SMAPE 51.01%**, down from a 77–80% external-signals-only baseline.

| Configuration | Features | Best RMSE | Best SMAPE |
|---|---|---|---|
| Baseline (external signals only) | 19 | 20.40 (Random Forest) | 77.17% (XGBoost) |
| + Sales history (Phase 1) | 28 | 15.43 (LightGBM) | 53.04% (XGBoost) |
| + News signals (Phase 2) | 36 | 15.55 (LightGBM) | 53.20% (XGBoost) |
| **+ Refinements + log1p (Phase 3, final)** | **32** | **16.60 (XGBoost/LightGBM)** | **51.01% (CatBoost)** |

*(Full 16-combination breakdown — all 4 models × all 4 phases — is in the table further down and in the report.)*

---

## The Journey

### Where we started

We picked this dataset because it's messier than the toy problems you usually get in coursework — 125 million+ daily records spanning January 2013 through August 2017, 54 stores across 22 cities, 4,036 unique products across 33 families, plus five supplementary tables (oil prices, transactions, store metadata, holidays) that all needed to be joined without leaking future information into the past. Corporación Favorita is also genuinely oil-export-dependent as an economy, which gave us a legitimate reason to fold a macroeconomic signal into a grocery forecasting problem.

We trained on a windowed subset — August 2016 through July 2017 (37.25M rows), with a 28-day buffer before that for lag warm-up — validated on August 1–15, 2017 (1.57M rows), and the task ultimately asks for 3.4 million predictions across the August 16–31, 2017 test window. We deliberately didn't train on the full four-year history: the earlier years are a lower-volume regime that would have miscalibrated the model for current demand levels.

### EDA that was prescriptive, not decorative

Every chart we made was in service of a specific modeling decision, not just exploration for its own sake:

- **Sales are growing and right-skewed** (mean 8.14, std 26.70, max 89,440 in a single row) → this motivated both the windowed training period and a `log1p` target transform later on.
- **Saturday and Sunday run ~30–35% above midweek**, consistently, across the whole training window → this is the single most stable pattern in the dataset, and it's exactly why `day_of_week` and weekly lag features became central to the model.
- **Promoted items sell 77% more on average**, but only 11.8% of rows are promoted → this justified not just a promotion flag, but a promotion-by-sales-history interaction term later, since a promo means something very different for a high-volume item versus a low-volume one.
- **Store transaction counts correlate almost linearly with unit sales** → lagged transaction counts became a legitimate foot-traffic proxy feature.
- **National holidays show a 12% sales uplift**, and critically, that uplift ramps up gradually in the days *before* the holiday rather than switching on overnight → this is what pushed us toward continuous "days to/since holiday" features instead of a binary flag.

![Average unit sales by day of week](figures/avg_sales_by_day_of_week.png)

### Phase 1 — Sales history was the whole ballgame

We added four sales lags (1, 7, 14, 28 days) and rolling means/std-devs on top of an external-signals-only baseline. This one feature group took SMAPE from the 77–80% range down to ~53% — a **26.3 percentage point drop**, and by far the largest single improvement anywhere in the project. What made this result convincing rather than lucky was that **all four model families** (Random Forest, XGBoost, LightGBM, CatBoost) improved by almost identical margins. That consistency is the evidence that the *feature*, not the *architecture*, was doing the work: external signals can describe the context around a sale (what day it is, whether a holiday's near), but they can't answer the one question that matters most — what did this specific item at this specific store actually sell recently?

### Phase 2 — Chasing an idea that didn't pan out (and that's okay)

We tested whether daily news volume — using a HuffPost headlines dataset (209,527 articles, 2012–2022) — could proxy consumer sentiment relevant to grocery purchasing. We built 8 features: category counts, share-of-daily-news, 7-day rolling smoothing, and an economy-news "spike" flag, all properly shifted to avoid leakage.

**Result: no measurable improvement.** All four models performed the same or slightly worse, and news-feature importance scores came in around 0.015 — detected by the models, essentially ignored by them. We kept this in the project as a legitimate negative result rather than hiding it, and we can point to exactly why it failed: HuffPost covers U.S. news cycles with no causal link to Ecuadorian consumer behavior, and the features were date-level only — identical across all 218,000 store-item time series on a given day, with no product-category specificity that might have let a food-news signal correlate specifically with grocery and produce categories.

### Phase 3 — Refining what actually worked

Rather than chasing more external signals, we went back and refined the feature group that had already proven itself: sales history. We added a 3-day rolling mean (short-term momentum), a 21-day mean (filling the gap between the 14- and 28-day windows), a 7-day rolling median (more outlier-resistant than the mean), continuous holiday-proximity features, a promotion × rolling-mean interaction term, `week_of_year` for annual seasonality, and a `log1p` transform on the target itself.

This pushed SMAPE down another ~2 percentage points to **51.01%**, though RMSE actually rose slightly (15.43 → 16.60) — an expected and deliberate tradeoff, since `log1p` optimizes for *relative* error (which is what SMAPE measures) at a small cost to absolute error on high-volume items. Across this final configuration, **all four models converged to within about 0.1 percentage points of each other in SMAPE** — a strong signal that the feature set, not model architecture, was the binding constraint the whole time.

![RMSE and SMAPE across all models and phases](figures/rmse_smape_all_models_all_phases.png)

### The insight we didn't expect

Feature importance from the final LightGBM model ranked `day_of_week` **first** — ahead of item number, ahead of every single sales lag, including yesterday's sales (`sales_lag_1`). We went in assuming recent sales momentum would dominate. Instead, the model found that knowing *what day it is* carries more information than knowing *what happened yesterday*. Grocery shopping is ritual — people shop on weekends and avoid mid-week — and that rhythm turned out to be a more stable signal than short-term momentum, which is noisier and more sensitive to one-off events like stockouts or unplanned promos.

![Feature importance, Phase 3 LightGBM](figures/feature_importance_phase3_lightgbm.png)

### Why the model doesn't (and shouldn't) hit 0% SMAPE

The residual ~51% SMAPE isn't a modeling failure — it's a structural property of the metric interacting with the data. SMAPE's denominator shrinks toward zero whenever actual sales are near zero, so a prediction of even one unit on a day an item truly didn't sell produces an error approaching 200% for that row, regardless of how good the model is elsewhere. Zero-sale rates aren't uniform either — non-grocery categories like Home Appliances (>14% zero-sale rows) and Books (>10%) carry far more of this penalty than core grocery categories, which sit near zero. Three of the four model architectures converging to within 0.02 percentage points of each other in the final configuration is itself evidence that this floor is a property of the data, not something a better model could push through — that would take a fundamentally different architecture (see Future Work below).

### Turning it into a report and a deck — and staying honest about it

Once results were locked, we spent real time making sure every claim downstream was accurate rather than just polished. We went back through earlier report drafts and corrected things we'd let slip — a rolling-mean feature that was said to dominate importance but didn't, a percentage-improvement figure that needed to be scoped correctly to the log1p scale, an unsupported claim about holiday feature rankings, and a "monotonic improvement" claim that wasn't quite true once we checked the numbers closely. For the presentation, we ran the same audit against actual notebook outputs, catching a slide that conflated the 41.5M-row *training window* with the 125M+ row *full dataset*, and flagged an illustrative business-cost estimate as exactly that — illustrative, not derived from the data.

---

## Full Results — All 16 Model × Phase Combinations

All metrics on the original sales scale (Phase 3 predictions inverted from log1p), Aug 1–15, 2017 validation window, trained on the full 41.5M-row dataset.

| Phase | Model | RMSE | SMAPE (%) |
|---|---|---|---|
| Baseline (19 features) | Random Forest | 20.40 | 79.32 |
| Baseline | LightGBM | 21.08 | 77.79 |
| Baseline | XGBoost | 21.16 | 77.17 |
| Baseline | CatBoost | 21.38 | 79.92 |
| Phase 1: + sales history (28 features) | LightGBM | 15.43 | 53.25 |
| Phase 1 | Random Forest | 15.44 | 53.54 |
| Phase 1 | XGBoost | 15.72 | 53.04 |
| Phase 1 | CatBoost | 15.75 | 53.75 |
| Phase 2: + news signals (36 features) | LightGBM | 15.55 | 53.29 |
| Phase 2 | Random Forest | 15.64 | 54.06 |
| Phase 2 | CatBoost | 15.69 | 53.91 |
| Phase 2 | XGBoost | 15.86 | 53.20 |
| Phase 3: refined + log1p (32 features) | XGBoost | 16.60 | 51.02 |
| Phase 3 | LightGBM | 16.60 | 51.03 |
| Phase 3 | CatBoost | 16.76 | **51.01** |
| Phase 3 | Random Forest | 16.80 | 51.10 |

**Key takeaways from the ablation:** sales history > external signals > refined temporal features > news, in terms of impact. Training on the full 41.5M rows instead of a 100K-row development sample reduced RMSE by 22.2% on its own — rare item-store combinations simply don't appear often enough in a small sample to be learned reliably.

---

## Repo Structure

```
├── notebooks/
│   └── AML_Favorita_FullData.ipynb     # Full pipeline: EDA → feature engineering → 16 model runs → results
├── report/
│   └── report.pdf                      # Full IS557 write-up (ablation study, methods, discussion)
├── slides/
│   └── presentation.pptx               # Final presentation deck
├── figures/
│   ├── daily_sales_training_window.png
│   ├── avg_sales_by_day_of_week.png
│   ├── promo_vs_no_promo.png
│   ├── feature_importance_phase3_lightgbm.png
│   └── rmse_smape_all_models_all_phases.png
├── requirements.txt
└── README.md
```

*(Note: the notebook and report were originally named `AML_Favorita_FullData.ipynb`, `Final_Report_Group_4.pdf`, and `Final__Group_4.pptx` — renamed here for repo clarity. Say the word if you'd rather keep the original filenames.)*

## Tech Stack

- **Modeling:** Random Forest, XGBoost, LightGBM, CatBoost (`scikit-learn`, `xgboost`, `lightgbm`, `catboost`)
- **Data engineering:** `pandas`, `numpy` — chunked CSV reads (2M-row chunks), vectorized rolling/lag features grouped by (store, item)
- **Visualization:** `matplotlib` (headless `Agg` backend for HPC compatibility)
- **Compute:** University of Illinois HPC cluster (Keeling) — 18 CPUs, 240GB RAM, ~8 hours total training time across all 16 runs

## Running It

```bash
git clone <this-repo>
cd <this-repo>
pip install -r requirements.txt
```

Download the following into a `data/` folder:
- `train.csv`, `test.csv`, `oil.csv`, `transactions.csv`, `stores.csv`, `holidays_events.csv` from the [Kaggle Corporación Favorita competition](https://www.kaggle.com/competitions/favorita-grocery-sales-forecasting/data)
- `news.csv` — derived from the [HuffPost News Category Dataset](https://www.kaggle.com/datasets/rmisra/news-category-dataset), filtered/aggregated to food and economy categories (see notebook Section 6)

Then run `notebooks/AML_Favorita_FullData.ipynb` top to bottom. Set `USE_FULL_DATA = True` in the config cell to train on the full ~41.5M-row window (requires a machine with substantial RAM); set it to `False` to iterate quickly on a 100K-row development sample.

## Future Work

- **Two-stage zero-inflated model** — a binary classifier predicts whether any sale occurs, then a regressor estimates quantity only for predicted non-zero rows. This is the most direct path past the structural SMAPE floor.
- **Local Ecuadorian news sources** instead of HuffPost, with category-level (not just date-level) granularity, to give the news signal an actual chance of correlating with Ecuadorian grocery demand.
- **Per-product-family specialized models** — Grocery I and Beverages (~40% of volume) likely behave differently from Produce and Dairy, where holiday spikes and perishability matter more.
- **LightGBM × CatBoost ensemble** — their complementary tree-growth strategies (leaf-wise vs. symmetric) could reduce variance without much added bias.
- **SHAP-based feature attribution** in place of split-gain importance, for more reliable per-prediction explanations.

---

*Developed as part of a graduate Applied Machine Learning course project (IS557, University of Illinois Urbana-Champaign).*
