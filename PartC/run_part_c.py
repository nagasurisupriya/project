from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "clean" / "subscribers.csv"
SCORES_PATH = ROOT / "outputs" / "test_scores.csv"
OUTPUTS_PATH = ROOT / "outputs"

CLUSTER_FEATURES = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr",
]
REGRESSION_FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]
CORRELATION_FEATURES = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]


def make_model(model):
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )


def main():
    subscribers = pd.read_csv(DATA_PATH)
    test_scores = pd.read_csv(SCORES_PATH)
    if len(subscribers) != 2400 or not subscribers["subscriber_id"].is_unique:
        raise ValueError("Part A subscribers must contain 2,400 unique subscribers.")
    if len(test_scores) != 480 or not test_scores["subscriber_id"].is_unique:
        raise ValueError("Part B test scores must contain 480 unique subscribers.")

    OUTPUTS_PATH.mkdir(exist_ok=True)

    # K-means uses only the requested behavioural/spend features.
    cluster_scaler = StandardScaler()
    cluster_x = cluster_scaler.fit_transform(subscribers[CLUSTER_FEATURES])
    kmeans_results = []
    for k in range(2, 9):
        model = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = model.fit_predict(cluster_x)
        kmeans_results.append(
            {
                "K": k,
                "Inertia": model.inertia_,
                "Silhouette": silhouette_score(cluster_x, labels),
            }
        )
    kmeans_table = pd.DataFrame(kmeans_results)

    chosen_k = 4
    kmeans = KMeans(n_clusters=chosen_k, n_init=10, random_state=42)
    cluster_ids = kmeans.fit_predict(cluster_x)
    profile_data = subscribers.assign(segment_id=cluster_ids)
    profile = (
        profile_data.groupby("segment_id")
        .agg(
            size=("subscriber_id", "size"),
            mean_tenure_months=("tenure_months", "mean"),
            mean_hours_watched_per_week=("hours_watched_per_week", "mean"),
            mean_monthly_recharge_inr=("monthly_recharge_inr", "mean"),
            churn_rate=("churned", "mean"),
        )
        .reset_index()
    )

    at_risk_id = int(profile.loc[profile["churn_rate"].idxmax(), "segment_id"])
    premium_id = int(
        profile.loc[profile["mean_monthly_recharge_inr"].idxmax(), "segment_id"]
    )
    if at_risk_id == premium_id:
        raise ValueError("Premium and At-Risk segment designations overlap.")
    names = {at_risk_id: "At-Risk", premium_id: "Premium"}
    remaining = profile.loc[
        ~profile["segment_id"].isin([at_risk_id, premium_id])
    ].sort_values("mean_tenure_months", ascending=False)
    remaining_names = ["Loyal Viewers", "Value Explorers"]
    for (_, row), name in zip(remaining.iterrows(), remaining_names):
        names[int(row["segment_id"])] = name
    profile["segment_name"] = profile["segment_id"].map(names)
    actions = {
        "At-Risk": "Offer a timely, tailored save intervention and resolve service friction.",
        "Premium": "Protect the high-value relationship with recognition and relevant add-ons.",
        "Loyal Viewers": "Reward tenure and reinforce habitual viewing with renewal benefits.",
        "Value Explorers": "Use low-commitment content discovery and a suitable-value plan offer.",
    }
    profile["recommended_action"] = profile["segment_name"].map(actions)
    profile = profile[
        [
            "segment_id",
            "segment_name",
            "size",
            "mean_tenure_months",
            "mean_hours_watched_per_week",
            "mean_monthly_recharge_inr",
            "churn_rate",
            "recommended_action",
        ]
    ]

    segment_lookup = profile[["segment_id", "segment_name"]]
    segments = subscribers[["subscriber_id"]].copy()
    segments["segment_id"] = cluster_ids
    segments = segments.merge(segment_lookup, on="segment_id", how="left", validate="many_to_one")
    segments.to_csv(OUTPUTS_PATH / "segments.csv", index=False)

    # Verify the specified new-subscriber assignment independently from predict().
    new_subscriber = pd.DataFrame(
        [[4, 15, 520]],
        columns=CLUSTER_FEATURES,
    )
    new_scaled = cluster_scaler.transform(new_subscriber)[0]
    centroid_distances = np.linalg.norm(kmeans.cluster_centers_ - new_scaled, axis=1)
    nearest_id = int(np.argmin(centroid_distances))
    predicted_id = int(kmeans.predict(new_scaled.reshape(1, -1))[0])
    if nearest_id != predicted_id:
        raise AssertionError("Hand-computed nearest centroid differs from KMeans.predict.")
    distance_table = pd.DataFrame(
        {
            "segment_id": range(chosen_k),
            "segment_name": [names[i] for i in range(chosen_k)],
            "distance": centroid_distances,
        }
    ).sort_values("distance")
    if nearest_id != at_risk_id:
        raise AssertionError("The reference new subscriber should map to At-Risk.")

    # Correlation matrix and high-correlation pairs.
    correlations = subscribers[CORRELATION_FEATURES].corr()
    high_pairs = []
    for i, first in enumerate(CORRELATION_FEATURES):
        for second in CORRELATION_FEATURES[i + 1 :]:
            corr = correlations.loc[first, second]
            if abs(corr) > 0.9:
                high_pairs.append((first, second, corr))

    # Train spending models only on subscribers who remained active.
    retained = subscribers.loc[subscribers["churned"].eq(0)]
    x = retained[REGRESSION_FEATURES]
    y = retained["next_cycle_recharge_inr"]
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
    )
    if (len(x_train), len(x_test)) != (1508, 378):
        raise ValueError(
            f"Expected regression split 1,508/378; got {len(x_train)}/{len(x_test)}."
        )

    linear = make_model(LinearRegression())
    linear.fit(x_train, y_train)
    linear_cv_r2 = cross_val_score(
        linear, x_train, y_train, cv=5, scoring="r2"
    ).mean()
    models = {
        "LinearRegression": {
            "pipeline": linear,
            "alpha": "—",
            "cv_r2": linear_cv_r2,
        }
    }
    for name, estimator in [
        ("Ridge", Ridge()),
        ("Lasso", Lasso(max_iter=10000)),
    ]:
        search = GridSearchCV(
            make_model(estimator),
            {"model__alpha": ALPHAS},
            cv=5,
            scoring="r2",
        )
        search.fit(x_train, y_train)
        models[name] = {
            "pipeline": search.best_estimator_,
            "alpha": search.best_params_["model__alpha"],
            "cv_r2": search.best_score_,
        }

    regression_results = []
    for name, result in models.items():
        prediction = result["pipeline"].predict(x_test)
        regression_results.append(
            {
                "Model": name,
                "Best alpha": result["alpha"],
                "CV R2": result["cv_r2"],
                "Test R2": r2_score(y_test, prediction),
                "Test MAE": mean_absolute_error(y_test, prediction),
                "Test RMSE": np.sqrt(mean_squared_error(y_test, prediction)),
            }
        )
    regression_table = pd.DataFrame(regression_results)

    lasso_coefficients = models["Lasso"]["pipeline"].named_steps["model"].coef_
    zero_coefficients = [
        feature
        for feature, coefficient in zip(REGRESSION_FEATURES, lasso_coefficients)
        if coefficient == 0
    ]

    stability = {"LinearRegression": [], "Ridge (alpha=30)": []}
    for random_state in range(5):
        sample_x = x_train.sample(frac=0.8, random_state=random_state)
        sample_y = y_train.loc[sample_x.index]
        for name, estimator in [
            ("LinearRegression", LinearRegression()),
            ("Ridge (alpha=30)", Ridge(alpha=30)),
        ]:
            pipeline = make_model(estimator)
            pipeline.fit(sample_x, sample_y)
            coefficient = pipeline.named_steps["model"].coef_[
                REGRESSION_FEATURES.index("hours_watched_per_week")
            ]
            stability[name].append(coefficient)
    stability_std = {
        name: np.std(coefficients, ddof=0)
        for name, coefficients in stability.items()
    }

    # Rank all Part B test subscribers using actual Part B probabilities and
    # next-cycle spend estimates from the Ridge model trained on non-churners.
    test_rows = test_scores[["subscriber_id", "churn_probability"]].merge(
        subscribers[["subscriber_id", "churned"] + REGRESSION_FEATURES],
        on="subscriber_id",
        how="left",
        validate="one_to_one",
    )
    if test_rows[REGRESSION_FEATURES + ["churned"]].isna().any().any():
        raise ValueError("A Part B test subscriber is missing from clean subscribers.")
    test_rows["predicted_next_recharge_inr"] = models["Ridge"][
        "pipeline"
    ].predict(test_rows[REGRESSION_FEATURES])
    test_rows["revenue_at_risk_inr"] = (
        test_rows["churn_probability"] * test_rows["predicted_next_recharge_inr"]
    )
    test_rows = test_rows.merge(
        segments[["subscriber_id", "segment_name"]],
        on="subscriber_id",
        how="left",
        validate="one_to_one",
    )
    priority = (
        test_rows.sort_values(
            ["revenue_at_risk_inr", "subscriber_id"],
            ascending=[False, True],
        )
        .head(15)[
            [
                "subscriber_id",
                "churn_probability",
                "predicted_next_recharge_inr",
                "revenue_at_risk_inr",
                "segment_name",
                "churned",
            ]
        ]
    )
    churned_count = int(priority["churned"].sum())
    revenue_at_risk = float(priority["revenue_at_risk_inr"].sum())
    if churned_count < 9:
        raise ValueError(
            f"Top 15 include {churned_count} actual churners; expected at least 9."
        )
    priority.to_csv(OUTPUTS_PATH / "retention_priority.csv", index=False)

    high_pairs_table = pd.DataFrame(
        high_pairs,
        columns=["Feature 1", "Feature 2", "Correlation"],
    )

    print("K-means metrics:")
    print(kmeans_table.to_string(index=False))
    print("\nSegment profile:")
    print(profile.to_string(index=False))
    print("\nNew-subscriber centroid distances:")
    print(distance_table.to_string(index=False))
    print("\nCorrelation matrix:")
    print(correlations.to_string())
    print("\nHigh-correlation pairs:")
    print(high_pairs_table.to_string(index=False))
    print("\nSpend-model performance:")
    print(regression_table.to_string(index=False))
    print("\nExact-zero Lasso coefficients:", zero_coefficients)
    print("\nCoefficient standard deviations:", stability_std)
    print(f"\nTop-15 revenue at risk: INR {revenue_at_risk:,.2f}")
    print(f"Actual churners among top 15: {churned_count}")
    print(f"Wrote {OUTPUTS_PATH / 'segments.csv'}")
    print(f"Wrote {OUTPUTS_PATH / 'retention_priority.csv'}")


if __name__ == "__main__":
    main()
