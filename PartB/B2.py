import pandas as pd
import numpy as np
import sys
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score,accuracy_score,precision_score,recall_score
from sklearn.model_selection import train_test_split,StratifiedKFold,GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from features import build_subscriber_features

subscribers = pd.read_csv(r"data\clean\subscribers.csv")
recharges = pd.read_csv(r"data\clean\recharges.csv")
subscriber_features = build_subscriber_features(subscribers, recharges)

# Optional checks for the supplied project data.
assert subscriber_features["subscriber_id"].is_unique
assert len(subscriber_features) == len(subscribers)
assert subscriber_features["recency_days"].isna().sum() == 76


X=subscriber_features.drop(columns=["subscriber_id", "churned"])
y=subscriber_features["churned"]
xtrv, xts, ytrv, yts = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Split the 80% remainder: 75% train, 25% validation
xtr, xval, ytr, yval = train_test_split(
    xtrv, ytrv, test_size=0.25, stratify=ytrv, random_state=42
)

numerical_features=subscriber_features[["tenure_months", "age", "add_on_count",
                                        "monthly_recharge_inr", "hours_watched_per_week",
                                        "hd_hours_per_week", "sports_hours_per_week",
                                        "channels_watched", "support_calls_90d",
                                        "n_success_6m", "n_failed_6m", "recency_days"]]
categorical_features=subscriber_features[["city", "plan_id", "payment_mode", "auto_renew"]]

numeric_columns = numerical_features.columns.tolist()
categorical_columns = categorical_features.columns.tolist()

numerical_features_leak=subscriber_features[["tenure_months", "age", "add_on_count",
                                        "monthly_recharge_inr", "hours_watched_per_week",
                                        "hd_hours_per_week", "sports_hours_per_week",
                                        "channels_watched", "support_calls_90d",
                                        "n_success_6m", "n_failed_6m", "recency_days","next_cycle_recharge_inr"]]
categorical_features_leak=subscriber_features[["city", "plan_id", "payment_mode", "auto_renew",
                                          "closure_request_logged"]]
numerical_columns_leak=numerical_features_leak.columns.tolist()
categorical_columns_leak = categorical_features_leak.columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ("num", SimpleImputer(strategy="median"), numeric_columns),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_columns)
    ]
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ]
)
pipeline.fit(xtr,ytr)
yval_pred=pipeline.predict(xval)
print("Accuracy score with out leakage" ,round(accuracy_score(yval,yval_pred),3))
print("f1 score with out leakage", round(f1_score(yval,yval_pred),3))

preprocessor_leak = ColumnTransformer(
    transformers=[
            ("num", SimpleImputer(strategy="median"), numerical_columns_leak),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_columns_leak)
        ]
    )
pipeline_leak=Pipeline(
    [
        ("preprocessor_leak",preprocessor_leak),
        ("model",RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ]
)

pipeline_leak.fit(xtr,ytr)
yval_pred_leak=pipeline_leak.predict(xval)
print("Accuracy score with leakage",round(accuracy_score(yval,yval_pred_leak),3))
print("Accuracy score with leakage",round(f1_score(yval,yval_pred_leak),3))

##leaky score is not a model to ship because closure_request_logged, next_cycle_recharge_inr would not exist at prediction time and must not be a feature

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor_final = ColumnTransformer(
    transformers=[
        ("num", numeric_pipeline, numeric_columns),
        ("cat", categorical_pipeline, categorical_columns)
    ]
)

pipeline_final = Pipeline(
    steps=[
        ("preprocessor", preprocessor_final),
        ("model", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ]
)
pipeline_final.fit(xtr,ytr)

feature_names = pipeline_final.named_steps["preprocessor"].get_feature_names_out()

print("Output columns:", len(feature_names))

num_imputer = (
    pipeline_final.named_steps["preprocessor"]
    .named_transformers_["num"]
    .named_steps["imputer"]
)

age_idx = numeric_columns.index("age")

median_age = num_imputer.statistics_[age_idx]

print("Median age learned:", median_age)


scaler = (
    pipeline_final.named_steps["preprocessor"]
    .named_transformers_["num"]
    .named_steps["scaler"]
)

tenure_idx = numeric_columns.index("tenure_months")

scaler_mean = scaler.mean_[tenure_idx]

print("Scaler mean tenure:", round(scaler_mean,3))

full_data_mean = subscriber_features["tenure_months"].mean()

print("Full data mean:", round(full_data_mean,3))

X_train_transformed = pipeline_final.named_steps["preprocessor"].transform(xtr)

print(np.isnan(X_train_transformed).sum()
)

pipeline_LR=Pipeline([("preprocessor",preprocessor_final),("model",LogisticRegression(max_iter=1000))])
pipeline_LR.fit(xtr,ytr)
y_pred_LR=pipeline_LR.predict(xval)
print("accuracy score:",round(accuracy_score(y_pred_LR,yval),3))
print("precision score:",round(precision_score(yval,y_pred_LR),3))
print("recall score:",round(recall_score(yval,y_pred_LR),3))
print("f1 score:",round(f1_score(yval,y_pred_LR),3))

pipeline_DT=Pipeline([("preprocessor",preprocessor_final),("model",DecisionTreeClassifier(random_state=42))])
pipeline_RCF=Pipeline([("preprocessor",preprocessor_final),("model",RandomForestClassifier(n_estimators=100, random_state=42))])

pipeline_DT.fit(xtr,ytr)
pipeline_RCF.fit(xtr,ytr)
y_pred_DT=pipeline_DT.predict(xval)
y_pred_rcf=pipeline_RCF.predict(xval)
print("score DT,RCF", pipeline_DT.score(xtr,ytr), pipeline_RCF.score(xtr,ytr) )
print("f1 score DT,RCF",round(f1_score(y_pred_DT,yval),3),round(f1_score(y_pred_rcf,yval),3))

for depth in range(1,11):
    pipeline_DT=Pipeline([("preprocessor",preprocessor_final),("model",DecisionTreeClassifier(random_state=42,max_depth=depth))])
    pipeline_DT.fit(xtr,ytr)
    y_pred=pipeline_DT.predict(xval)
    print(f"At depth{depth}- accuracy:{pipeline_DT.score(xtr,ytr):.3f} f1:{f1_score(y_pred,yval):.3f}")

###As tree depth increases, training accuracy continues to improve, but validation F1 eventually declines, creating a widening gap between training and validation performance. This indicates overfitting because a greedy decision tree keeps splitting to perfectly fit training data, including noise and dataset-specific patterns that do not generalize well to unseen validation data.

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
param_grid_LR={"model__C":[0.01, 0.1, 1, 10, 100]}
param_grid_RCF = {
    "model__n_estimators":[50,100,150],
    "model__max_depth":[3,4,5,6,8],
    "model__max_features":[3,4,5]
}
def gridmodel(estimator,param_grid,cv,xtr,ytr):
 grid_model=GridSearchCV(estimator=estimator,
                        param_grid=param_grid,
                        cv=cv,
                        verbose=1,
                        n_jobs=-1,
                        scoring="f1",
                        refit=True)
 grid_model.fit(xtr,ytr)
 best_idx = grid_model.best_index_
 print("Best parameters:", grid_model.best_params_)
 print("Best mean CV F1:", round(grid_model.best_score_, 3))
 print("Best CV F1 std:", round(
        grid_model.cv_results_["std_test_score"][grid_model.best_index_], 3
    ))
 return grid_model

lr_search=gridmodel(pipeline_LR,param_grid_LR,skf,xtr,ytr)
rf_search=gridmodel(pipeline_RCF,param_grid_RCF,skf,xtr,ytr)

###Logistic Regression achieved the best cross-validated F1 score of 0.507 ± 0.035 with C=100. Random Forest achieved the best cross-validated F1 score of 0.439 ± 0.061 with n_estimators=100, max_depth=8 and max_features=5.
# ##Logistic Regression is more consistent because its standard deviation across folds is lower (0.035 vs 0.060). Lower variability indicates more stable performance and greater confidence that the model will generalize well to unseen data.

import numpy as np
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score



models = {
    "Logistic regression": lr_search.best_estimator_,
    "Random forest": rf_search.best_estimator_,
}
thresholds = [round(t / 100, 2) for t in range(10, 91, 5)]
results = {}

# Choose each threshold using validation data only.
for name, model in models.items():
    classifier = model.named_steps["model"]
    churn_col = list(classifier.classes_).index(1)
    val_prob = model.predict_proba(xval)[:, churn_col]
    val_costs = []

    for threshold in thresholds:
        val_pred = (val_prob >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            yval, val_pred, labels=[0, 1]
        ).ravel()
        val_costs.append(1200 * fn + 300 * fp)

    best_i = int(np.argmin(val_costs))
    results[name] = {
        "model": model,
        "threshold": thresholds[best_i],
        "validation_cost": val_costs[best_i],
    }
    print(f"{name}: validation threshold={thresholds[best_i]:.2f}, "
          f"validation cost=INR {val_costs[best_i]:,}")

# Evaluate on test only after fixing each threshold.
for name, result in results.items():
    model = result["model"]
    classifier = model.named_steps["model"]
    churn_col = list(classifier.classes_).index(1)
    test_prob = model.predict_proba(xts)[:, churn_col]
    test_pred = (test_prob >= result["threshold"]).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        yts, test_pred, labels=[0, 1]
    ).ravel()
    result["test_cost"] = 1200 * fn + 300 * fp
    result["precision"] = precision_score(yts, test_pred, zero_division=0)
    result["recall"] = recall_score(yts, test_pred, zero_division=0)
    result["f1"] = f1_score(yts, test_pred, zero_division=0)

    print(f"\n{name} test results at threshold {result['threshold']:.2f}")
    print("TN / FP / FN / TP:", tn, "/", fp, "/", fn, "/", tp)
    print(f"Precision={result['precision']:.3f}, "
          f"Recall={result['recall']:.3f}, F1={result['f1']:.3f}")
    print(f"Test cost=INR {result['test_cost']:,}")

print("\nNo-action test cost: INR", f"{1200 * int((yts == 1).sum()):,}")
print("Offer-everyone test cost: INR", f"{300 * int((yts == 0).sum()):,}")

# Pick the model using validation cost, not test results.
selected_name = min(results, key=lambda name: results[name]["validation_cost"])
selected = results[selected_name]
print("\nSelected by validation cost:", selected_name)
print("Passes test requirements:",
      selected["test_cost"] <= 74160
      and selected["recall"] >= 0.55
      and selected["f1"] >= 0.50)

import joblib

# (a) Best random-forest feature importances, using transformed names.
best_rf = rf_search.best_estimator_
rf_feature_names = best_rf.named_steps["preprocessor"].get_feature_names_out()
rf_importances = best_rf.named_steps["model"].feature_importances_
rf_top5 = (
    pd.DataFrame({"feature": rf_feature_names, "importance": rf_importances})
    .sort_values("importance", ascending=False)
    .head(5)
)
print("Top five random-forest features:")
print(rf_top5.to_string(index=False))

# Logistic-regression coefficient signs and brief business readings.
best_lr = lr_search.best_estimator_
lr_feature_names = best_lr.named_steps["preprocessor"].get_feature_names_out()
lr_coefficients = best_lr.named_steps["model"].coef_[0]
readings = {
    "support_calls_90d": "More support calls are associated with higher churn risk.",
    "tenure_months": "Longer tenure is associated with lower churn risk.",
    "n_failed_6m": "More failed recharges are associated with higher churn risk.",
}
for feature, reading in readings.items():
    transformed_name = f"num__{feature}"
    i = list(lr_feature_names).index(transformed_name)
    print(f"{transformed_name}: {lr_coefficients[i]:+.3f} — {reading}")

# The existing `selected` dict was chosen using validation cost above.
selected_pipeline = selected["model"]
selected_threshold = float(selected["threshold"])

# Save the pipeline with the chosen threshold attached; a plain Pipeline.predict()
# would otherwise use its default decision rule instead of the cost-based threshold.
selected_pipeline.churn_threshold_ = selected_threshold
outputs = Path("outputs")
outputs.mkdir(exist_ok=True)
model_path = outputs / "churn_model.joblib"
joblib.dump(selected_pipeline, model_path)

# Predict once with the selected model, then check the saved model reproduces it.
def predict_at_cost_threshold(model, rows):
    classifier = model.named_steps["model"]
    churn_index = list(classifier.classes_).index(1)
    probabilities = model.predict_proba(rows)[:, churn_index]
    predictions = (probabilities >= model.churn_threshold_).astype(int)
    return probabilities, predictions

original_probability, original_prediction = predict_at_cost_threshold(
    selected_pipeline, xts
)
reloaded_pipeline = joblib.load(model_path)
reloaded_probability, reloaded_prediction = predict_at_cost_threshold(
    reloaded_pipeline, xts
)
assert np.array_equal(original_prediction, reloaded_prediction)
print("Reloaded model reproduces test predictions exactly:",
      np.array_equal(original_prediction, reloaded_prediction))

# (c) `churned` here is the selected model's predicted class (0=stay, 1=churn).
test_scores = pd.DataFrame({
    "subscriber_id": subscriber_features.loc[
        xts.index, "subscriber_id"
    ].to_numpy(),
    "churn_probability": original_probability,
    "churned": original_prediction,
})
test_scores.to_csv(outputs / "test_scores.csv", index=False)
assert len(test_scores) == 480
print("Saved test score rows:", len(test_scores))