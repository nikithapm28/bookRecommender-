# Model Evaluation Results

Generated: 2026-12-09T20:49:55

## Setup

- Target: `rating (individual user-book star rating, 1-5)`.
- Split: deterministic hash split by user-book, approximately 80% train / 20% test (seed 210).
- Models train on 143,895 sampled training interactions and are scored on 35,644 sampled test interactions; train-only user/book rating aggregates use all training rows.
- Missing numeric values are imputed with training medians and categorical values with training modes inside each model pipeline.
- Aggregate book ratings and rating-count columns are excluded from model features because they are derived from ratings and could leak target information.

## Rating prediction

| Model | RMSE (lower is better) | MAE (lower is better) | R-squared |
|---|---:|---:|---:|
| Global mean baseline | 0.9950 | 0.7774 | -0.0000 |
| Linear Regression | 0.8615 | 0.6736 | 0.2503 |
| Random Forest | 0.8630 | 0.6744 | 0.2477 |

![RMSE comparison](figures/rating_rmse.svg)

## Top-10 recommendation evaluation

Ranking metrics use the full catalog of books not rated in each selected reader's training history; held-out ratings of 4 or 5 are relevant.
| Method | Readers | Precision@10 | Recall@10 | NDCG@10 | Catalog coverage | Average training popularity |
|---|---:|---:|---:|---:|---:|---:|
| Popularity baseline | 100 | 0.0750 | 0.0494 | 0.0906 | 0.0030 | 13523.6 |
| Linear Regression | 100 | 0.0010 | 0.0005 | 0.0022 | 0.0011 | 282.1 |
| Random Forest | 100 | 0.0070 | 0.0037 | 0.0141 | 0.0174 | 1222.2 |

![NDCG at 10 comparison](figures/recommendation_ndcg10.svg)

### Cold-start groups

**Popularity baseline**
- 100 or more: 39 readers, Recall@10 0.0666, NDCG@10 0.1359.
- 20-99: 61 readers, Recall@10 0.0385, NDCG@10 0.0616.

**Linear Regression**
- 100 or more: 39 readers, Recall@10 0.0000, NDCG@10 0.0000.
- 20-99: 61 readers, Recall@10 0.0009, NDCG@10 0.0036.

**Random Forest**
- 100 or more: 39 readers, Recall@10 0.0066, NDCG@10 0.0250.
- 20-99: 61 readers, Recall@10 0.0019, NDCG@10 0.0072.

### Paired comparison

Wilcoxon signed-rank tests compare each regressor with the popularity baseline using per-reader NDCG@10; Holm-adjusted p-values are included where enough readers were evaluated.

- Linear Regression: 100 readers, p=4.552057533206961e-10, Holm-adjusted p=9.104115066413922e-10.
- Random Forest: 100 readers, p=1.338619938303412e-08, Holm-adjusted p=1.338619938303412e-08.

## Interpretation notes

Interpret the model results as a reproducible project comparison, not proof that a model is best for all readers. The rating-regression test sample is a small deterministic subset of the full 5.98-million-row dataset so both Linear Regression and Random Forest can run locally; ranking metrics are averaged over the selected readers listed above. Check the JSON file for exact sample counts and history-group metrics.
