import pandas as pd


def build_subscriber_features(subscribers, recharges):
    """Build the subscriber and six-month recharge features used by Part B."""
    snapshot = pd.Timestamp("2026-03-31")
    window_start = pd.Timestamp("2025-10-01")
    recharge_rows = recharges.copy()
    recharge_rows["recharge_date"] = pd.to_datetime(recharge_rows["recharge_date"])
    recharge_rows["status"] = recharge_rows["status"].str.strip().str.lower()

    as_of = recharge_rows.loc[recharge_rows["recharge_date"] <= snapshot].copy()
    six_months = as_of.loc[as_of["recharge_date"] >= window_start].copy()
    six_months["n_success_6m"] = six_months["status"].eq("success").astype("int64")
    six_months["n_failed_6m"] = six_months["status"].eq("failed").astype("int64")
    counts = six_months.groupby("subscriber_id")[
        ["n_success_6m", "n_failed_6m"]
    ].sum()
    last_success = (
        as_of.loc[as_of["status"].eq("success")]
        .groupby("subscriber_id")["recharge_date"]
        .max()
        .rename("last_success_date")
    )

    recharge_features = counts.join(last_success, how="outer")
    recharge_features["recency_days"] = (
        snapshot - recharge_features["last_success_date"]
    ).dt.days
    recharge_features = recharge_features.drop(
        columns="last_success_date"
    ).reset_index()
    subscriber_features = subscribers.merge(
        recharge_features,
        on="subscriber_id",
        how="left",
        validate="one_to_one",
    )
    subscriber_features[["n_success_6m", "n_failed_6m"]] = (
        subscriber_features[["n_success_6m", "n_failed_6m"]]
        .fillna(0)
        .astype("int64")
    )
    return subscriber_features
