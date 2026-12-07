import json
import re
import sys
import warnings
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mock_llm
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from typing import Literal

from copilot import write_briefs
from llm_client import call_llm, get_retry_stats, reset_retry_stats
from PartD import policy_assistant


DATA = ROOT / "data" / "raw"
OUTPUTS = ROOT / "outputs"
LABELS = ["billing", "signal", "plan_change", "cancellation"]


class TicketRecord(BaseModel):
    """Fields extracted from an incoming support ticket."""

    subscriber_id: str | None = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def api_messages(prompt_value):
    """Convert LangChain messages to the chat API message format."""
    roles = {"system": "system", "human": "user", "ai": "assistant"}
    return [
        {"role": roles[message.type], "content": message.content}
        for message in prompt_value.to_messages()
    ]


def run_client_examples():
    """Run the four offline client demonstrations and return their results."""
    messages = [{"role": "user", "content": "Hello."}]

    mock_llm.reset()
    no_auth = mock_llm.post(
        mock_llm.URL,
        headers={"Content-Type": "application/json"},
        json={"model": "openai/gpt-4o-mini", "messages": messages},
    ).status_code

    mock_llm.reset()
    wrong_url = mock_llm.post(
        mock_llm.URL + "/wrong",
        headers={
            "Authorization": "Bearer offline-token",
            "Content-Type": "application/json",
        },
        json={"model": "openai/gpt-4o-mini", "messages": messages},
    ).status_code

    mock_llm.reset()
    reset_retry_stats()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        short_reply = call_llm(messages, max_tokens=3)
    length_note = any("max_tokens" in str(item.message) for item in caught)

    mock_llm.reset()
    alone = call_llm([{"role": "user", "content": "What is my name?"}])

    mock_llm.reset()
    with_history = call_llm(
        [
            {"role": "user", "content": "My name is Asha."},
            {"role": "assistant", "content": "Nice to meet you, Asha."},
            {"role": "user", "content": "What is my name?"},
        ]
    )

    original_post = mock_llm.post
    statuses = []

    def counted_post(*args, **kwargs):
        """Record response status codes while preserving the mock response."""
        response = original_post(*args, **kwargs)
        statuses.append(response.status_code)
        return response

    mock_llm.post = counted_post
    try:
        mock_llm.reset()
        reset_retry_stats()
        for _ in range(30):
            call_llm([{"role": "user", "content": "Say hello."}])
    finally:
        mock_llm.post = original_post

    return {
        "no_auth_status": no_auth,
        "wrong_url_status": wrong_url,
        "short_reply": short_reply,
        "length_note": length_note,
        "name_alone": alone,
        "name_with_history": with_history,
        "rate_limited": statuses.count(429),
        "post_calls": len(statuses),
        "recovered": get_retry_stats(),
    }


def make_classifier_chain(system_prompt):
    """Build one LangChain ticket-classification chain."""
    prompt = ChatPromptTemplate.from_messages(
        [("system", system_prompt), ("human", "{ticket}")]
    )

    def classify(prompt_value):
        """Call the chat API with the classifier prompt messages."""
        return call_llm(api_messages(prompt_value))

    return prompt | classify | StrOutputParser()


def run_classification():
    """Compare weak, zero-shot, and few-shot prompts on readable tickets."""
    tickets = pd.read_csv(DATA / "tickets.csv")
    tickets = tickets.loc[tickets["text"].astype(str).str.strip().ne("...")].copy()
    examples = pd.read_csv(DATA / "few_shot_examples.csv")

    weak_prompt = "TICKET CLASSIFIER. Classify the ticket."
    strong_prompt = (
        "TICKET CLASSIFIER\n"
        "You are a support-ticket classifier. Classify the customer's ticket.\n"
        "The only allowed labels are billing, signal, plan_change, cancellation.\n"
        "Respond with only the label. Do not create new labels."
    )
    example_lines = []
    for row in examples.itertuples(index=False):
        example_lines.append(f"Ticket: {row.text}\nLabel: {row.label}")
    few_shot_prompt = (
        strong_prompt + "\nExamples:\n" + "\n".join(example_lines)
    )

    prompt_results = {}
    predictions = {}
    for name, system_prompt in [
        ("weak", weak_prompt),
        ("zero_shot", strong_prompt),
        ("few_shot", few_shot_prompt),
    ]:
        mock_llm.reset()
        reset_retry_stats()
        chain = make_classifier_chain(system_prompt)
        outputs = [
            chain.invoke({"ticket": text})
            for text in tickets["text"].tolist()
        ]
        valid = sum(output in LABELS for output in outputs)
        correct = sum(
            output == expected
            for output, expected in zip(outputs, tickets["true_category"])
        )
        prompt_results[name] = {
            "valid": valid,
            "correct": correct,
            "accuracy": correct / len(tickets),
            "rate_limits": get_retry_stats(),
        }
        predictions[name] = outputs

    classification_output = pd.DataFrame(
        {
            "ticket_id": tickets["ticket_id"],
            "true_category": tickets["true_category"],
            "zero_shot": predictions["zero_shot"],
            "few_shot": predictions["few_shot"],
        }
    )
    classification_output.to_csv(
        OUTPUTS / "ticket_classification.csv", index=False
    )
    wrong = tickets.loc[
        np.array(predictions["few_shot"]) != tickets["true_category"].to_numpy()
    ].copy()
    wrong["few_shot"] = np.array(predictions["few_shot"])[
        np.array(predictions["few_shot"])
        != tickets["true_category"].to_numpy()
    ]
    return prompt_results, wrong


def run_extraction():
    """Extract all tickets with two repair attempts and save JSONL results."""
    tickets = pd.read_csv(DATA / "tickets.csv")
    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "TICKET EXTRACTOR\nExtract the ticket fields. "
                "{format_instructions}",
            ),
            ("human", "{ticket}"),
        ]
    ).partial(format_instructions=parser.get_format_instructions())
    last_reply = []

    def extract(prompt_value):
        """Return the raw model text so the parser can validate it."""
        reply = call_llm(api_messages(prompt_value))
        last_reply.append(reply)
        return reply

    chain = prompt | extract | parser
    mock_llm.reset()
    reset_retry_stats()
    output_rows = []
    first_failures = Counter()
    statuses = Counter()
    refund_count = 0
    null_subscriber_count = 0

    for row in tickets.itertuples(index=False):
        ticket_text = str(row.text)
        last_reply.clear()
        attempts = 1
        try:
            record = chain.invoke({"ticket": ticket_text})
        except OutputParserException as first_error:
            first_reply = last_reply[-1]
            try:
                first_data = json.loads(first_reply)
                first_failures["valid_json_schema_error"] += 1
                if first_data.get("urgency", 0) not in range(1, 6):
                    first_failures["urgency_out_of_range"] += 1
                elif first_data.get("category") not in {
                    "billing",
                    "signal",
                    "plan_change",
                    "cancellation",
                    "other",
                }:
                    first_failures["invalid_category"] += 1
            except json.JSONDecodeError:
                first_failures["invalid_json"] += 1
                if ticket_text.strip() == "...":
                    first_failures["unreadable_ticket"] += 1
                else:
                    first_failures["chatty_prose"] += 1
            messages = [
                {
                    "role": "system",
                    "content": (
                        "TICKET EXTRACTOR\nExtract the ticket fields. "
                        + parser.get_format_instructions()
                    ),
                },
                {"role": "user", "content": ticket_text},
            ]
            bad_reply = first_reply
            record = None
            error = first_error
            for _ in range(2):
                attempts += 1
                messages.extend(
                    [
                        {"role": "assistant", "content": bad_reply},
                        {
                            "role": "user",
                            "content": f"VALIDATION ERROR: {error}",
                        },
                    ]
                )
                bad_reply = call_llm(messages)
                try:
                    record = parser.parse(bad_reply)
                    break
                except OutputParserException as retry_error:
                    error = retry_error

        if record is None:
            status = "manual_review"
            record_data = None
        else:
            status = "valid"
            record_data = record.model_dump()
            refund_count += int(record.wants_refund)
            null_subscriber_count += int(record.subscriber_id is None)
        statuses[status] += 1
        output_rows.append(
            {
                "ticket_id": row.ticket_id,
                "status": status,
                "attempts": attempts,
                "record": record_data,
            }
        )

    with (OUTPUTS / "ticket_extractions.jsonl").open(
        "w", encoding="utf-8"
    ) as output_file:
        for row in output_rows:
            output_file.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "statuses": statuses,
        "first_failures": first_failures,
        "rate_limits": get_retry_stats(),
        "refund_count": refund_count,
        "null_subscriber_count": null_subscriber_count,
        "first_attempt_valid": sum(
            row["status"] == "valid" and row["attempts"] == 1
            for row in output_rows
        ),
        "valid_after_retry": sum(
            row["status"] == "valid" and row["attempts"] > 1
            for row in output_rows
        ),
        "output_rows": output_rows,
    }


def policy_words(text):
    """Return lower-case alphabetic words excluding the mock stop words."""
    return set(re.findall(r"[a-z]+", text.lower())) - mock_llm.STOP


def keyword_baseline(question, policy_texts):
    """Choose the policy file with the largest shared-word count."""
    question_words = policy_words(question)
    counts = {
        source: len(question_words & policy_words(text))
        for source, text in policy_texts.items()
    }
    best = min(counts, key=lambda source: (-counts[source], source))
    return best, counts[best]


def fact_in_text(fact, text):
    """Check for a policy fact while ignoring line-break differences."""
    if not fact or not isinstance(fact, str):
        return False
    clean_fact = re.sub(r"\s+", " ", fact).strip().lower()
    clean_text = re.sub(r"\s+", " ", text).strip().lower()
    return clean_fact in clean_text


def run_retrieval():
    """Evaluate the policy search, grounded replies, and smaller chunks."""
    eval_rows = pd.read_csv(DATA / "policy_eval.csv").fillna("")
    policy_texts = {
        path.name: path.read_text(encoding="utf-8")
        for path in sorted(policy_assistant.POLICY_DIR.glob("*.txt"))
    }
    client, collection, chunks = policy_assistant.build_collection(
        size=400, overlap=60
    )
    chunk_counts = Counter(item["source"] for item in chunks)
    retrieval_rows = []
    answerable_similarities = []
    unanswerable_similarities = []
    keyword_correct = 0
    mock_llm.reset()
    reset_retry_stats()

    for row in eval_rows.itertuples(index=False):
        question = row.question
        expected_file = row.expected_file
        expected_fact = row.expected_fact
        matches = policy_assistant.retrieve(
            question, k=3, collection=collection
        )
        top1 = matches[0]
        hit_at_3 = bool(expected_file) and any(
            item["source"] == expected_file for item in matches
        )
        baseline_source, _ = keyword_baseline(question, policy_texts)
        if expected_file and baseline_source == expected_file:
            keyword_correct += 1
        if expected_file:
            answerable_similarities.append(top1["similarity"])
        else:
            unanswerable_similarities.append(top1["similarity"])
        retrieval_rows.append(
            {
                "question": question,
                "expected_file": expected_file,
                "top1_source": top1["source"],
                "top1_similarity": top1["similarity"],
                "hit_at_3": hit_at_3,
                "expected_fact": expected_fact,
                "matches": matches,
            }
        )

    threshold = (
        min(answerable_similarities) + max(unanswerable_similarities)
    ) / 2
    output_rows = []
    grounded_correct = 0
    fallback_count = 0
    ungrounded_answers = []
    for row in retrieval_rows:
        result = policy_assistant.answer(
            row["question"], threshold=threshold, collection=collection
        )
        if row["expected_file"]:
            grounded_correct += int(
                fact_in_text(row["expected_fact"], result["answer"])
            )
        else:
            fallback_count += int(
                result["answer"]
                == "I don't have enough information to answer that."
            )

        ungrounded = call_llm(
            [
                {
                    "role": "system",
                    "content": "POLICY ASSISTANT. Answer the question.",
                },
                {
                    "role": "user",
                    "content": f"QUESTION:\n{row['question']}",
                },
            ]
        )
        ungrounded_answers.append(ungrounded)
        output_rows.append(
            {
                "question": row["question"],
                "expected_file": row["expected_file"],
                "top1_source": row["top1_source"],
                "top1_similarity": row["top1_similarity"],
                "hit_at_3": row["hit_at_3"],
                "grounded_answer": result["answer"],
                "ungrounded_answer": ungrounded,
            }
        )

    pd.DataFrame(output_rows).to_csv(OUTPUTS / "rag_eval.csv", index=False)
    answerable_rows = [
        row for row in retrieval_rows if row["expected_file"]
    ]
    top1_hits = sum(
        row["top1_source"] == row["expected_file"]
        for row in answerable_rows
    )
    top3_hits = sum(row["hit_at_3"] for row in answerable_rows)
    closest_unknown = max(
        (row for row in retrieval_rows if not row["expected_file"]),
        key=lambda row: row["top1_similarity"],
    )

    small_client, small_collection, small_chunks = (
        policy_assistant.build_collection(size=200, overlap=30)
    )
    small_fact_hits = 0
    small_answer_hits = 0
    for row in answerable_rows:
        matches = policy_assistant.retrieve(
            row["question"], k=3, collection=small_collection
        )
        small_fact_hits += int(
            fact_in_text(
                row["expected_fact"],
                "\n".join(item["text"] for item in matches),
            )
        )
        result = policy_assistant.answer(
            row["question"],
            threshold=threshold,
            collection=small_collection,
        )
        small_answer_hits += int(
            fact_in_text(row["expected_fact"], result["answer"])
        )

    return {
        "chunk_counts": chunk_counts,
        "chunk_total": len(chunks),
        "retrieval_rows": retrieval_rows,
        "output_rows": output_rows,
        "answerable_range": (
            min(answerable_similarities),
            max(answerable_similarities),
        ),
        "unanswerable_range": (
            min(unanswerable_similarities),
            max(unanswerable_similarities),
        ),
        "threshold": threshold,
        "margin": min(answerable_similarities) - max(unanswerable_similarities),
        "top3_hits": top3_hits,
        "top1_hits": top1_hits,
        "keyword_correct": keyword_correct,
        "grounded_correct": grounded_correct,
        "fallback_count": fallback_count,
        "ungrounded_answers": ungrounded_answers,
        "closest_unknown": closest_unknown,
        "small_chunk_count": len(small_chunks),
        "small_fact_hits": small_fact_hits,
        "small_answer_hits": small_answer_hits,
        "embedding_model": "SentenceTransformer all-MiniLM-L6-v2",
    }


def run_retention_briefs():
    """Build briefs for every subscriber in the Part C priority list."""
    priority = pd.read_csv(OUTPUTS / "retention_priority.csv")
    mock_llm.reset()
    reset_retry_stats()
    rows = write_briefs(priority["subscriber_id"].tolist())
    bands = Counter(row["facts"]["risk_band"] for row in rows)
    actions = Counter(
        row["brief"].recommended_action for row in rows
    )
    return {
        "rows": rows,
        "bands": bands,
        "actions": actions,
        "rate_limits": get_retry_stats(),
    }


def main():
    """Run Part D and write its evaluation outputs."""
    OUTPUTS.mkdir(exist_ok=True)
    run_client_examples()
    classifier, _ = run_classification()
    extraction = run_extraction()
    rag = run_retrieval()
    briefs = run_retention_briefs()
    print("Part D run finished.")
    print(
        "Classifier accuracy:",
        {
            name: f"{result['correct']}/146"
            for name, result in classifier.items()
        },
    )
    print(
        "Extraction:",
        dict(extraction["statuses"]),
        "first failures:",
        dict(extraction["first_failures"]),
    )
    print(
        "Retrieval:",
        rag["top3_hits"],
        "top-3 hits;",
        rag["top1_hits"],
        "top-1 hits;",
        "threshold",
        round(rag["threshold"], 3),
    )
    print("Briefs:", len(briefs["rows"]), "valid")


if __name__ == "__main__":
    main()
