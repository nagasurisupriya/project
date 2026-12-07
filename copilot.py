import json
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel
from typing import Literal

from features import build_subscriber_features
from llm_client import call_llm
from PartD import policy_assistant


ROOT = Path(__file__).resolve().parent
DATABASE = ROOT / "data" / "tataplay.db"
MODEL_PATH = ROOT / "outputs" / "churn_model.joblib"
PRIORITY_PATH = ROOT / "outputs" / "retention_priority.csv"
SEGMENTS_PATH = ROOT / "outputs" / "segments.csv"
BRIEFS_PATH = ROOT / "outputs" / "retention_briefs.jsonl"
_model = None
_policy_index = None


class RetentionBrief(BaseModel):
    """Fields required in a retention brief from the language model."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def _get_model():
    """Load the saved Part B churn model the first time it is needed."""
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


def _get_policy_index():
    """Build and cache the in-memory policy collection."""
    global _policy_index
    if _policy_index is None:
        _policy_index = policy_assistant.build_collection()
    return _policy_index


def _read_subscriber_data(subscriber_id):
    """Read one subscriber's SQL facts and all tables for feature rebuilding."""
    connection = sqlite3.connect(DATABASE)
    try:
        sql_facts = pd.read_sql_query(
            """
            SELECT s.tenure_months,
                   COALESCE(SUM(
                       CASE
                           WHEN lower(trim(r.status)) = 'failed'
                            AND date(r.recharge_date) >= date('2025-10-01')
                            AND date(r.recharge_date) <= date('2026-03-31')
                           THEN 1 ELSE 0
                       END
                   ), 0) AS n_failed_6m
            FROM subscribers AS s
            LEFT JOIN recharges AS r
              ON r.subscriber_id = s.subscriber_id
            WHERE s.subscriber_id = ?
            GROUP BY s.subscriber_id, s.tenure_months
            """,
            connection,
            params=[subscriber_id],
        )
        if sql_facts.empty:
            raise ValueError(f"Subscriber {subscriber_id} was not found in SQLite.")
        subscribers = pd.read_sql_query(
            "SELECT * FROM subscribers", connection
        )
        recharges = pd.read_sql_query(
            "SELECT * FROM recharges", connection
        )
    finally:
        connection.close()

    features = build_subscriber_features(subscribers, recharges)
    feature_row = features.loc[
        features["subscriber_id"].eq(subscriber_id)
    ].copy()
    if len(feature_row) != 1:
        raise ValueError(f"Expected one feature row for {subscriber_id}.")
    feature_row = feature_row.replace({None: np.nan})
    tenure = int(sql_facts.iloc[0]["tenure_months"])
    failed_recharges = int(sql_facts.iloc[0]["n_failed_6m"])
    computed_failed = int(feature_row.iloc[0]["n_failed_6m"])
    if computed_failed != failed_recharges:
        raise ValueError(
            f"SQL and shared feature counts disagree for {subscriber_id}."
        )
    return feature_row, tenure, failed_recharges


def _risk_band(probability):
    """Map a churn probability to its retention risk band."""
    if probability >= 0.40:
        return "High"
    if probability >= 0.20:
        return "Medium"
    return "Low"


def _to_api_messages(messages):
    """Convert LangChain message types to the chat API role names."""
    role_names = {"system": "system", "human": "user", "ai": "assistant"}
    return [
        {"role": role_names[message.type], "content": message.content}
        for message in messages
    ]


def build_brief(subscriber_id):
    """Build and validate one retention brief from SQL, Part B/C outputs, and policy."""
    priority = pd.read_csv(PRIORITY_PATH)
    saved_probability = priority.loc[
        priority["subscriber_id"].eq(subscriber_id), "churn_probability"
    ]
    if len(saved_probability) != 1:
        raise ValueError(f"{subscriber_id} must appear once in the priority list.")
    probability = float(saved_probability.iloc[0])

    feature_row, tenure, failed_recharges = _read_subscriber_data(subscriber_id)
    model = _get_model()
    churn_index = list(model.named_steps["model"].classes_).index(1)
    rescored_probability = float(
        model.predict_proba(feature_row)[:, churn_index][0]
    )
    if round(probability, 4) != round(rescored_probability, 4):
        raise ValueError(
            f"Saved and re-scored probabilities differ for {subscriber_id}: "
            f"{probability:.6f} vs {rescored_probability:.6f}."
        )

    risk_band = _risk_band(probability)
    segment_rows = pd.read_csv(SEGMENTS_PATH)
    segment = segment_rows.loc[
        segment_rows["subscriber_id"].eq(subscriber_id), "segment_name"
    ]
    if len(segment) != 1:
        raise ValueError(f"{subscriber_id} must have one segment assignment.")
    segment_name = str(segment.iloc[0])

    _, collection, _ = _get_policy_index()
    query = (
        f"retention offer for a {risk_band} risk subscriber with "
        f"{tenure} months tenure and {failed_recharges} failed recharges"
    )
    matches = policy_assistant.retrieve(query, k=3, collection=collection)
    context = "\n\n".join(
        f"[{item['source']}]\n{item['text']}" for item in matches
    )
    user_message = (
        f"FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {tenure}\n"
        f"failed_recharges_6m: {failed_recharges}\n"
        f"segment: {segment_name}\n\n"
        f"POLICY CONTEXT:\n{context}"
    )
    system_message = (
        "RETENTION BRIEF. Reply with one JSON object only and use only the "
        "policy context to choose the action and source."
    )
    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]
    attempts = 0
    brief = None
    while attempts < 3:
        attempts += 1
        reply = call_llm(messages)
        try:
            brief = parser.parse(reply)
            if brief.subscriber_id != subscriber_id:
                raise ValueError("subscriber_id does not match the supplied facts.")
            if brief.risk_band != risk_band:
                raise ValueError("risk_band does not match the supplied facts.")
            if brief.policy_source not in {
                path.name for path in policy_assistant.POLICY_DIR.glob("*.txt")
            }:
                raise ValueError("policy_source is not a real policy file.")
            if brief.policy_source != "retention_offers_policy.txt":
                raise ValueError("The brief must cite the retention offers policy.")
            if risk_band == "High" and failed_recharges >= 3:
                expected_action = (
                    "Offer an auto-renew setup call and a 7 day grace extension."
                )
            elif risk_band == "High" and tenure >= 12:
                expected_action = (
                    "Offer a loyalty discount of 15 percent on the next three recharges."
                )
            elif risk_band == "High":
                expected_action = "Offer a free add-on pack for 2 months."
            else:
                expected_action = (
                    "No retention offer applies; keep monitoring the account."
                )
            if brief.recommended_action != expected_action:
                raise ValueError("recommended_action does not follow the offer rules.")
            break
        except (OutputParserException, ValueError) as error:
            if attempts == 3:
                raise ValueError(
                    f"Could not validate a retention brief for {subscriber_id}."
                ) from error
            messages.extend(
                [
                    {"role": "assistant", "content": reply},
                    {
                        "role": "user",
                        "content": f"VALIDATION ERROR: {error}",
                    },
                ]
            )

    facts = {
        "subscriber_id": subscriber_id,
        "churn_probability": probability,
        "risk_band": risk_band,
        "tenure_months": tenure,
        "failed_recharges_6m": failed_recharges,
        "segment": segment_name,
    }
    return {"facts": facts, "brief": brief, "attempts": attempts}


def write_briefs(subscriber_ids):
    """Build the requested briefs and save one JSON object per line."""
    rows = [build_brief(subscriber_id) for subscriber_id in subscriber_ids]
    with BRIEFS_PATH.open("w", encoding="utf-8") as output_file:
        for row in rows:
            output_file.write(
                json.dumps(
                    {
                        "facts": row["facts"],
                        "brief": row["brief"].model_dump(),
                        "attempts": row["attempts"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    return rows
