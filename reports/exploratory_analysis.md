# Exploratory Data Analysis

The core ratings table has **5,976,479 ratings**, **53,424 users**, and **10,000 books**. The overall mean rating is **3.92 out of 5**.

## Rating distribution

![Rating distribution](figures/eda_rating_distribution.svg)

Ratings are concentrated at four and five stars. This positive skew makes a global mean rating a useful baseline and means ranking metrics should focus on held-out ratings of four or five.

## Rating history concentration

![Ratings per book](figures/eda_book_rating_counts.svg)

Books have a median of **248** ratings (minimum 8; maximum 22,806). The long tail motivates reporting performance by history size as well as an overall average.

## Reader history

![Reader rating history groups](figures/eda_user_history.svg)

Readers contribute very different amounts of feedback, so a single score can hide cold-start behavior. The fixed 80/20 split is applied within each reader's observed ratings.

## Additional metadata integration

| Source | Records | Exact ISBN matches to Goodbooks |
|---|---:|---:|
| huggingface_pfaha | 499,840 | 453 |
| kaggle_goodreadsbooks | 11,127 | 1,628 |

ISBN matching is exact after validation; unmatched catalog records are retained in SQL for auditing and are not forced into the Goodbooks catalog. The proposal's book-to-tag mapping and to-read file were not present, so those links are not analyzed.
