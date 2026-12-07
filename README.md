# Tata Play Subscriber Retention & Support Copilot

## Overview

This repository implements the complete synthetic Tata Play retention and support capstone as four connected parts:

- **Part A:** audit, clean, store, and query subscriber and recharge data.
- **Part B:** train and evaluate a leakage-safe churn model.
- **Part C:** create customer segments, predict next-cycle recharge, and rank revenue at risk.
- **Part D:** classify tickets, extract structured records, retrieve grounded policy answers, and write retention briefs.

All data and policies are synthetic and fictional. All monetary values are in Indian Rupees (INR). No hosted service or account is required for reproduction.

### Repository Structure

```text
generate_data.py
mock_llm.py
requirements.txt
PartA/
PartB/
PartC/
PartD/
data/
sql/
outputs/
README.md
```

## Reproduce

Use Python 3.11 or 3.12. Run every command from the repository root, in order.

1. `python -m venv .venv`
2. `.venv\Scripts\Activate.ps1`
3. `python -m pip install --upgrade pip`
4. `python -m pip install -r requirements.txt`
5. `python generate_data.py`
6. `python PartA\audit.py`
7. `python PartA\clean_subscribers.py`
8. `python PartA\clean_recharges.py`
9. `python PartA\copy_plans.py`
10. `python PartA\store_query.py`
11. Verify the SQL queries:

    ```powershell
    python -c "import sqlite3, pathlib; conn=sqlite3.connect('file:data/tataplay.db?mode=ro', uri=True); sql='\n'.join(line for line in pathlib.Path('sql/queries.sql').read_text(encoding='utf-8').splitlines() if not line.lstrip().startswith('--')); [conn.execute(query) for query in sql.split(';') if query.strip()]; conn.close(); print('verified sql/queries.sql')"
    ```

12. `python PartB\B2.py`
13. `python PartC\run_part_c.py`
14. `python PartD\run_part_d.py`

The supplied data generator must be run first after environment setup. It produces deterministic raw data using seed 42 and ends with this exact line:

```text
generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5
```

Running `python generate_data.py` overwrites the generated raw CSV files and policy text files under `data/raw/` and `data/policies/`.

The pinned reference environment is pandas 3.1.1, numpy 2.4.6, scikit-learn 1.9.1, joblib 1.6.0, pydantic 2.14.4, langchain-core 1.8.4, chromadb 1.5.9, sentence-transformers 6.3.0, and requests 2.34.2. If the exact package versions are unavailable, record the versions used for final reproduction.

Part D normally downloads `all-MiniLM-L6-v2` once through `sentence-transformers` and caches it locally. Chroma's built-in `ONNXMiniLM_L6_V2` embedding function is allowed as an alternative. The reproduction flow uses the supplied offline `mock_llm.py`; no API key or network call is needed. Call `mock_llm.reset()` before each independent run.

## Part A — Data Foundation

### Audit findings

The raw exports contain:

- 2,415 subscriber rows and 17 columns.
- 15 exact duplicate subscriber rows.
- 2,400 distinct subscriber IDs.
- 13,055 recharge rows and 6 columns.
- 60 exact duplicate recharge rows.
- 12,995 distinct recharge IDs.
- 10 recharge rows for unknown subscribers.

Raw subscriber missing values are age 99, payment mode 116, and next-cycle recharge 516. Raw-data issues include 6 impossible ages, 22 distinct city spellings, 6 distinct auto-renew spellings, 366 text-formatted recharge amounts, 6 status spellings, and 10 unknown-subscriber recharges.

| Raw subscriber column | Read type | Missing | Missing % |
| --- | --- | ---: | ---: |
| subscriber_id | string | 0 | 0.00% |
| city | string | 0 | 0.00% |
| plan_id | string | 0 | 0.00% |
| tenure_months | int64 | 0 | 0.00% |
| age | float64 | 99 | 4.10% |
| payment_mode | string | 116 | 4.80% |
| auto_renew | string | 0 | 0.00% |
| add_on_count | int64 | 0 | 0.00% |
| monthly_recharge_inr | int64 | 0 | 0.00% |
| hours_watched_per_week | float64 | 0 | 0.00% |
| hd_hours_per_week | float64 | 0 | 0.00% |
| sports_hours_per_week | float64 | 0 | 0.00% |
| channels_watched | int64 | 0 | 0.00% |
| support_calls_90d | int64 | 0 | 0.00% |
| closure_request_logged | string | 0 | 0.00% |
| next_cycle_recharge_inr | float64 | 516 | 21.37% |
| churned | int64 | 0 | 0.00% |

| Raw recharge column | Read type | Missing | Missing % |
| --- | --- | ---: | ---: |
| recharge_id | string | 0 | 0.00% |
| subscriber_id | string | 0 | 0.00% |
| recharge_date | string | 0 | 0.00% |
| amount_inr | string | 0 | 0.00% |
| status | string | 0 | 0.00% |
| channel | string | 0 | 0.00% |

### Cleaning results

- Dropped 15 duplicate subscriber rows and normalized city and auto-renew values.
- Trimmed and case-normalized cities, mapping Bangalore to Bengaluru, Bombay to Mumbai, Madras to Chennai, Calcutta to Kolkata, New Delhi to Delhi, and Hyd to Hyderabad. Trimmed and case-normalized auto-renew values, mapping Y/N to Yes/No.
- Changed 892 city values and 695 auto-renew values; final counts are 1,355 `No` and 1,045 `Yes`.
- Replaced 6 out-of-range ages with missing values. Final clean missing counts are age 104, payment mode 114, and next-cycle recharge 514.
- Did not fill genuinely unknown age or payment mode values. Next-cycle recharge is absent for churners.
- Dropped 60 duplicate recharge rows and 10 recharges for unknown subscribers, leaving 12,985 recharge rows.
- Parsed all 12,985 retained recharge dates; lower-cased 5,099 retained recharge status values and rebuilt 364 retained text-formatted amounts from subscriber monthly recharge.
- Final recharge statuses are success 11,442, failed 1,422, and pending 121.
- The clean SQLite database contains 2,400 subscribers, 12,985 recharges, and 6 plans.
- Successful recharge revenue totals INR 6,457,573.

Subscriber city counts: Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156. Churned: 514 of 2,400 (21.42%).

### SQL results

| Plan | Successful revenue (INR) | Average (INR) | Distinct subscribers |
| --- | ---: | ---: | ---: |
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

As a pandas `groupby` cross-check for Q1, Premium successful recharges total INR 1,471,199, average INR 860.35, across 339 distinct subscribers.

The no-successful-recharge left join returns 76 subscribers, 68 with zero tenure. A `LEFT JOIN` retains subscribers even when no successful-recharge row matches, leaving the recharge columns null. An `INNER JOIN` keeps only matching rows and would silently drop all 76 subscribers without a successful recharge.

The counts tied at `RANK() = 1` are Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, and Pune 4. Use `ROW_NUMBER()` with subscriber ID as a tie-breaker to select exactly one top spender per city; `RANK()` and `DENSE_RANK()` preserve all tied top spenders and therefore return more than one row for cities with ties.

For Kolkata, the first four rows are:

| Subscriber | Total (INR) | RANK | DENSE_RANK | ROW_NUMBER |
| --- | ---: | ---: | ---: | ---: |
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

TP00010 successful recharges and running totals:

| Recharge ID | Date | Amount (INR) | Running total (INR) |
| --- | --- | ---: | ---: |
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

## Part B — Churn Prediction

### Problem framing

| Question | Answer |
| --- | --- |
| Decision | Predict whether to offer a retention intervention before an April 2026 cancellation. |
| Actor | Retention desk. |
| Target | `churned`; a binary category where 1 means churned and 0 means stayed. |
| Target prevalence | 514 of 2,400 subscribers (21.42%). |
| False-negative cost | INR 1,200. |
| False-positive cost | INR 300. |

### Features, split, and leakage

Recharge features use clean recharge rows through 2026-03-31. The six-month success and failure counts are zero for subscribers with no rows. `recency_days` is missing for 76 subscribers with no successful recharge.

The 12 numeric features are `tenure_months`, `age`, `add_on_count`, `monthly_recharge_inr`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched`, `support_calls_90d`, `n_success_6m`, `n_failed_6m`, and `recency_days`. The 4 categorical features are `city`, `plan_id`, `payment_mode`, and `auto_renew`.

| Split | Rows | Churners | Use |
| --- | ---: | ---: | --- |
| Train | 1,440 | 308 | Preprocessing, model fitting, and cross-validation. |
| Validation | 480 | 103 | Model comparison and threshold selection. |
| Test | 480 | 103 | One frozen final evaluation. |

The workflow is train, then validation, then test: preprocessing and model fitting use training rows, model and threshold selection use validation rows, and the frozen choices are evaluated on test rows once. No imputer, scaler, encoder, grid search, or threshold search saw test rows.

`closure_request_logged` and `next_cycle_recharge_inr` are excluded because they are unavailable at decision time or leak the outcome. Including them gives 0.983 validation accuracy and 0.961 churn F1; excluding them gives 0.835 accuracy and 0.549 churn F1.

The leaky score is not deployable: these columns are unavailable at prediction time or expose information too close to the churn outcome. A model that depends on them cannot make a trustworthy prediction for a future retention decision.

### Preprocessing and baselines

Numeric features use median imputation and `StandardScaler`. Categorical features use most-frequent imputation and `OneHotEncoder(handle_unknown="ignore")`. Preprocessing is fitted only inside training pipelines.

| Preprocessing check | Result |
| --- | ---: |
| Transformed feature columns | 31 |
| Training median for age | 38.0 |
| Training scaler mean for tenure | 22.653 |
| Full-data tenure mean | 22.460 |
| Missing values after training transform | 0 |

The validation majority-class baseline always predicts stay: accuracy 0.785 and churn F1 0.000.

| Model | Training accuracy | Validation accuracy | Validation precision | Validation recall | Validation churn F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | — | 0.833 | 0.646 | 0.495 | 0.560 |
| Unrestricted decision tree | 1.000 | — | — | — | 0.459 |
| Default random forest | 1.000 | — | — | — | 0.514 |

### Model tuning

Five-fold `StratifiedKFold` uses shuffle and random state 42 on training rows only. The logistic-regression search has 5 combinations and 25 fits. The random-forest search has 45 combinations and 225 fits.

| Model | Best parameters | Mean CV F1 | CV F1 standard deviation |
| --- | --- | ---: | ---: |
| Logistic regression | C=100 | 0.507 | 0.035 |
| Random forest | n_estimators=100, max_depth=8, max_features=5 | 0.439 | 0.061 |

The cost function is `1,200 × false negatives + 300 × false positives`. Thresholds are searched from 0.10 to 0.90 by 0.05.

| Model | Validation threshold | Validation cost |
| --- | ---: | ---: |
| Random forest | 0.30 | INR 53,100 |
| Logistic regression | 0.20 | INR 56,400 |

Random forest is selected using validation cost: INR 53,100 versus INR 56,400 for logistic regression. Logistic regression is easier to explain to the retention desk because its coefficients show the direction and relative strength of feature associations, while a forest combines many decision trees. Logistic regression also has higher mean cross-validated F1 (0.507 versus 0.439) and lower fold-to-fold variation (standard deviation 0.035 versus 0.061). That lower variation makes its cross-validation estimate more consistent across training folds, although the random forest is chosen because the specified business-cost measure is lower.

One-time test evaluation with frozen choices:

| Model | TN | FP | FN | TP | Precision | Recall | F1 | Test cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random forest | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | INR 54,900 |
| Logistic regression | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | INR 51,000 |

The no-action test cost is INR 123,600 and the offer-everyone cost is INR 113,100.

Decision-tree validation performance:

| Max depth | Training accuracy | Validation churn F1 |
| ---: | ---: | ---: |
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

Training accuracy rises while validation F1 weakens at greater depths, so the widening gap indicates overfitting. A greedy tree keeps splitting to fit training examples, including noise and sample-specific patterns that do not generalize to unseen subscribers.

Five largest random-forest feature importances:

| Feature | Importance |
| --- | ---: |
| num__support_calls_90d | 0.196 |
| num__recency_days | 0.091 |
| num__tenure_months | 0.082 |
| num__n_success_6m | 0.079 |
| num__hd_hours_per_week | 0.067 |

Logistic-regression coefficients:

| Feature | Standardized coefficient | Interpretation |
| --- | ---: | --- |
| support_calls_90d | +1.075 | More recent support calls are associated with higher churn risk. |
| tenure_months | -0.511 | Longer tenure is associated with lower churn risk. |
| n_failed_6m | +0.211 | More failed recharges are associated with higher churn risk. |

The saved model is `outputs/churn_model.joblib` and includes the 0.30 cost threshold. Test scores are in `outputs/test_scores.csv` with 480 rows.
The selected pipeline was reloaded with `joblib.load`; its test predictions exactly matched those from the in-memory pipeline.

## Part C — Segments and Revenue at Risk

Subscribers are clustered on tenure, weekly viewing hours, and monthly recharge after standard scaling. Churn is excluded from clustering.

| K | Inertia | Silhouette |
| ---: | ---: | ---: |
| 2 | 3728.219 | 0.420 |
| 3 | 2812.958 | 0.346 |
| 4 | 2193.933 | 0.340 |
| 5 | 1781.092 | 0.343 |
| 6 | 1502.476 | 0.344 |
| 7 | 1292.830 | 0.364 |
| 8 | 1191.417 | 0.336 |

Inertia measures within-cluster squared distance and cannot increase when more centroids are added, so K=8 has lower inertia than K=2; inertia alone would keep favoring additional clusters. K=2 has the best silhouette score (0.420), suggesting the strongest cohesion and separation by that measure, but two groups offer limited business detail. K=4 is a compromise near the elbow that balances the clustering measures with four interpretable business groups.

| Segment | Size | Mean tenure | Mean hours/week | Mean monthly recharge (INR) | Churn rate | Recommended action |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Value Explorers | 593 | 23.583 | 7.077 | 301.325 | 22.428% | Low-commitment content discovery and suitable-value plan offer. |
| Loyal Viewers | 543 | 34.162 | 22.239 | 559.727 | 13.444% | Reward tenure and reinforce habitual viewing. |
| Premium | 480 | 34.202 | 33.639 | 942.323 | 10.625% | Protect high-value relationships and relevant add-ons. |
| At-Risk | 784 | 6.316 | 14.851 | 513.508 | 32.781% | Timely tailored save intervention and service resolution. |

Cluster IDs are arbitrary labels, not an ordinal ranking.

The specified subscriber (4 months, 15 hours/week, INR 520/month) maps to At-Risk. The listed Euclidean distances were computed after scaling; the nearest-centroid result agrees with `KMeans.predict`:

| Segment | Scaled distance |
| --- | ---: |
| At-Risk | 0.153 |
| Value Explorers | 1.708 |
| Loyal Viewers | 2.094 |
| Premium | 3.117 |

The viewing-feature correlation matrix is:

| Feature | Hours watched | HD hours | Sports hours | Channels watched |
| --- | ---: | ---: | ---: | ---: |
| Hours watched | 1.000 | 0.979 | 0.947 | 0.938 |
| HD hours | 0.979 | 1.000 | 0.927 | 0.921 |
| Sports hours | 0.947 | 0.927 | 1.000 | 0.891 |
| Channels watched | 0.938 | 0.921 | 0.891 | 1.000 |

Pairs above 0.9 correlation are hours/HD 0.979, hours/sports 0.947, hours/channels 0.938, HD/sports 0.927, and HD/channels 0.921.

Next-cycle recharge models use 1,886 active subscribers and these seven predictors: `monthly_recharge_inr`, `tenure_months`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched`, and `support_calls_90d`. Training rows are 1,508 and test rows are 378, with random state 42.

| Model | Best alpha | CV R2 | Test R2 | Test MAE | Test RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| LinearRegression | — | 0.994 | 0.993 | 20.157 | 24.701 |
| Ridge | 0.010 | 0.994 | 0.993 | 20.156 | 24.701 |
| Lasso | 0.100 | 0.994 | 0.993 | 20.113 | 24.649 |

Lasso exact-zero coefficients are `tenure_months`, `hours_watched_per_week`, and `channels_watched`. With correlated predictors, L1 regularization can keep one feature carrying shared signal while shrinking a redundant feature's coefficient to zero; that zero does not prove the feature has no relationship with the outcome. Across five 80% training subsamples, the population standard deviation of the standardized hours-watched coefficient is 1.945 for LinearRegression and 0.896 for Ridge at alpha 30. Ridge's lower variation shows that regularization makes this coefficient less sensitive to which training rows are sampled. Because viewing features are correlated, individual unregularized coefficients can shift substantially and should not be over-interpreted in isolation.

The highest-risk 15 subscribers have total predicted revenue at risk of INR 8,716.53, and 12 of 15 actually churned. This is a known-outcome test-set demonstration, not a forward-looking forecast.

| Rank | Subscriber | Churn probability | Predicted next recharge (INR) | Revenue at risk (INR) | Segment | Actual churn |
| ---: | --- | ---: | ---: | ---: | --- | ---: |
| 1 | TP00798 | 0.818 | 973.55 | 796.00 | Premium | 1 |
| 2 | TP02346 | 0.727 | 1,012.06 | 735.79 | Premium | 1 |
| 3 | TP02228 | 0.583 | 1,194.10 | 695.89 | Premium | 1 |
| 4 | TP00923 | 0.532 | 1,298.76 | 690.81 | Premium | 1 |
| 5 | TP00986 | 0.705 | 908.66 | 640.20 | At-Risk | 1 |
| 6 | TP00453 | 0.576 | 1,037.07 | 597.15 | At-Risk | 1 |
| 7 | TP00061 | 0.689 | 866.39 | 596.67 | At-Risk | 1 |
| 8 | TP01620 | 0.653 | 893.39 | 583.63 | At-Risk | 1 |
| 9 | TP00188 | 0.657 | 784.09 | 515.33 | Loyal Viewers | 1 |
| 10 | TP02317 | 0.443 | 1,116.04 | 494.27 | Premium | 1 |
| 11 | TP01548 | 0.366 | 1,320.75 | 483.71 | Premium | 0 |
| 12 | TP01015 | 0.402 | 1,195.13 | 480.60 | Premium | 0 |
| 13 | TP00834 | 0.651 | 726.82 | 473.37 | At-Risk | 1 |
| 14 | TP00447 | 0.443 | 1,059.25 | 469.76 | At-Risk | 0 |
| 15 | TP02113 | 0.745 | 621.59 | 463.35 | Loyal Viewers | 1 |

## Part D — Support Copilot

### Chat client

The chat client supports Bearer authorization, JSON chat completions, live/mock endpoints, HTTP 429 retry, status errors, and truncated-response warnings. It was verified with a 401 response without authorization, a 404 response for a wrong URL, and a 3-token response of `I am` with `finish_reason="length"`.

For live mode, set `LLM_MODE=live` and `OPENROUTER_API_KEY` in the environment. Keep the key out of source and `.env` files must be listed in `.gitignore`. Reproduction uses the offline mock and makes no live calls.

After resetting the mock, 30 simple calls produced 3 HTTP 429 responses. All were recovered, for 33 total calls to `post`.

The name question returned `I do not know your name.` without history and `Your name is Asha.` when the preceding name turn was included.

### Ticket classification

The weak, zero-shot, and few-shot prompts were evaluated on 146 readable tickets:

| Prompt | Valid labels | Accuracy | Recovered 429s |
| --- | ---: | ---: | ---: |
| Weak | 0 | 0/146 | 18 |
| Zero-shot | 146 | 123/146 (84.25%) | 18 |
| Few-shot | 146 | 142/146 (97.26%) | 18 |

The four few-shot errors are mixed-intent tickets:

| Ticket | True label | Predicted label | Text |
| --- | --- | --- | --- |
| T0041 | plan_change | billing | Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan. |
| T0094 | cancellation | signal | I want to cancel my subscription because the picture keeps freezing. |
| T0110 | signal | cancellation | Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night. |
| T0136 | signal | cancellation | Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help. |

For these mixed-intent cases, ask the classifier to identify the customer's primary requested action and add an explicit precedence rule when a service problem and cancellation appear together. Add dual-intent examples to the few-shot set and evaluate those cases separately so the prompt can be refined against the observed failure mode.

Chain-of-thought prompting may be worth its extra token cost for ambiguous, high-impact cases where a reviewer needs a reasoned comparison of competing intents. It is not needed for this task because the output is a single fixed label, the few-shot prompt already performs well, and the mock's classification does not require extended reasoning.

### Structured extraction

All 150 tickets were processed: 146 valid records and 4 manual-review records. Valid records on the first attempt were 118; 28 were recovered after one validation retry.

First-attempt failures comprise 16 invalid JSON replies (12 chatty replies and 4 unreadable-ticket replies), 6 invalid urgency values, and 10 invalid categories. A total of 23 rate limits were recovered.

Of valid records, 31 request a refund and 75 have no subscriber ID. Pydantic converts string urgency `"3"` to integer 3.

For the invalid-input checks, `urgency=9` raises a validation error on `urgency` with type `less_than_equal`, and `category="refund"` raises one on `category` with type `literal_error`.

| Invalid field | Pydantic error type |
| --- | --- |
| urgency | less_than_equal |
| category | literal_error |

The output is `outputs/ticket_extractions.jsonl`.
In production, `manual_review` records should be routed to a human queue and excluded from automated downstream decisions until a reviewer resolves them.

### Policy retrieval

The in-memory Chroma index uses cosine distance and `SentenceTransformerEmbeddingFunction(all-MiniLM-L6-v2)`. The 400-character chunks with 60-character overlap produce 13 chunks across five policies.

| Policy file | Chunk count |
| --- | ---: |
| cancellation_policy.txt | 2 |
| plan_change_policy.txt | 3 |
| recharge_and_refund_policy.txt | 3 |
| retention_offers_policy.txt | 3 |
| technical_support_policy.txt | 2 |

For 12 answerable questions, the expected policy is in the top 3 in 12/12 cases and ranked top 1 in 12/12 cases. Answerable top-1 similarity ranges from 0.334 to 0.637 (mean 0.514); unanswerable similarity ranges from -0.047 to 0.304. The threshold is 0.319, leaving a narrow gap of about 0.030 between the lowest answerable and highest unanswerable scores.

Grounded answer accuracy is 12/12 answerable facts and 4/4 exact fallbacks (`I don't have enough information to answer that.`) for unanswerable questions; questions below the threshold return this fallback without a model call. The ungrounded prompt invents the same answer for all 16 questions. The keyword baseline answers 9/12 questions correctly.

Meaning-based search beats keyword matching because embeddings can connect paraphrases such as “top-up” with “recharge” even when the exact words differ. The unanswerable question closest to the threshold is “Is international roaming available on the mobile app?” (similarity 0.304, retrieved from `plan_change_policy.txt`); its broad wording is semantically close to policy text, but no policy answers the roaming question.

With 200-character chunks and 30-character overlap, the index contains 25 chunks; the expected fact appears in the top 3 for 11/12 answerable questions and grounded answers contain it for 8/12. Smaller chunks can split a rule from its conditions, leaving less context in each retrieved passage. The top 3 can then omit the complete fact even when a fragment contains relevant terms.

| Question type | Expected policy | Top-1 policy | Similarity | Expected in top 3 |
| --- | --- | --- | ---: | --- |
| Answerable | recharge_and_refund_policy.txt | recharge_and_refund_policy.txt | 0.637 | Yes |
| Answerable | recharge_and_refund_policy.txt | recharge_and_refund_policy.txt | 0.575 | Yes |
| Answerable | recharge_and_refund_policy.txt | recharge_and_refund_policy.txt | 0.439 | Yes |
| Answerable | recharge_and_refund_policy.txt | recharge_and_refund_policy.txt | 0.453 | Yes |
| Answerable | plan_change_policy.txt | plan_change_policy.txt | 0.492 | Yes |
| Answerable | plan_change_policy.txt | plan_change_policy.txt | 0.407 | Yes |
| Answerable | plan_change_policy.txt | plan_change_policy.txt | 0.617 | Yes |
| Answerable | retention_offers_policy.txt | retention_offers_policy.txt | 0.612 | Yes |
| Answerable | retention_offers_policy.txt | retention_offers_policy.txt | 0.482 | Yes |
| Answerable | technical_support_policy.txt | technical_support_policy.txt | 0.334 | Yes |
| Answerable | technical_support_policy.txt | technical_support_policy.txt | 0.540 | Yes |
| Answerable | cancellation_policy.txt | cancellation_policy.txt | 0.576 | Yes |
| Unanswerable | — | recharge_and_refund_policy.txt | 0.069 | No |
| Unanswerable | — | plan_change_policy.txt | -0.047 | No |
| Unanswerable | — | retention_offers_policy.txt | 0.295 | No |
| Unanswerable | — | plan_change_policy.txt | 0.304 | No |

### Retention briefs

The priority list contains 15 test-set subscribers. Saved and re-scored churn probabilities agree to four decimal places.

| Risk band | Brief count |
| --- | ---: |
| High | 14 |
| Medium | 1 |
| Low | 0 |

| Recommended action | Brief count |
| --- | ---: |
| No retention offer applies; keep monitoring the account. | 1 |
| Offer a free add-on pack for 2 months. | 6 |
| Offer a loyalty discount of 15 percent on the next three recharges. | 4 |
| Offer an auto-renew setup call and a 7 day grace extension. | 4 |

Offer rules:

- High risk and at least 3 failed recharges: auto-renew setup call and 7-day grace extension.
- High risk, fewer than 3 failed recharges, and tenure at least 12 months: loyalty discount of 15 percent on the next three recharges.
- High risk with neither condition: free add-on pack for 2 months.
- Medium or low risk: no retention offer; continue monitoring.

All 15 briefs passed Pydantic and consistency checks and cite `retention_offers_policy.txt`.

### Generated artifacts

- `data/tataplay.db`
- `outputs/churn_model.joblib`
- `outputs/test_scores.csv`
- `outputs/segments.csv`
- `outputs/retention_priority.csv`
- `outputs/ticket_classification.csv`
- `outputs/ticket_extractions.jsonl`
- `outputs/rag_eval.csv`
- `outputs/retention_briefs.jsonl`

The priority and retention lists demonstrate the method on known test-set outcomes and are not forward-looking operational forecasts.

## Limitations and Next Steps

- The subscriber and ticket data are synthetic, so measured results may not generalize to real customers.
- Churn features use one snapshot and a six-month recharge window; seasonality and later customer behavior are not evaluated.
- The deterministic offline mock does not represent live-model variability, latency, or failure modes.
- Revenue-at-risk and retention-priority rankings use known test-set outcomes, not future subscriptions.
- The RAG rejection margin is narrow and the evaluation uses a small policy set and fixed questions.

### Next Steps

- Validate the churn model and retention ranking on later subscriber outcomes before operational use.
- Add human-reviewed ticket samples and a larger policy-question evaluation set.
- Pilot the grounded policy assistant and retention briefs with the support and retention desks before deployment.
