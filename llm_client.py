import os
import time
import warnings

import requests

import mock_llm


BASE_DELAY = 0.05
MAX_RETRIES = 3
LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"
_rate_limits_recovered = 0


def reset_retry_stats():
    """Reset the number of rate-limited requests recovered by this client."""
    global _rate_limits_recovered
    _rate_limits_recovered = 0


def get_retry_stats():
    """Return the number of rate-limited requests that were recovered."""
    return _rate_limits_recovered


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Send chat messages to the offline mock or the configured live endpoint."""
    global _rate_limits_recovered
    live = os.getenv("LLM_MODE", "").lower() == "live"
    if live:
        key = os.getenv("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError(
                "LLM_MODE=live requires the OPENROUTER_API_KEY environment variable."
            )
        url = LIVE_URL
        post = requests.post
        token = key
    else:
        url = mock_llm.URL
        post = mock_llm.post
        token = "offline-token"

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    response = post(url, headers=headers, json=payload)
    for retry_number in range(MAX_RETRIES + 1):
        if response.status_code != 429:
            break
        if retry_number == MAX_RETRIES:
            raise RuntimeError("The chat API stayed rate limited after 3 retries.")
        time.sleep(BASE_DELAY * (2**retry_number))
        response = post(url, headers=headers, json=payload)
    if response.status_code != 200:
        try:
            detail = response.json().get("error", {}).get("message", response.text)
        except (AttributeError, ValueError):
            detail = response.text
        raise RuntimeError(
            f"Chat API request failed with status {response.status_code}: {detail}"
        )

    if retry_number:
        _rate_limits_recovered += retry_number
    body = response.json()
    choice = body["choices"][0]
    if choice.get("finish_reason") == "length":
        warnings.warn(
            "The chat response reached max_tokens and may be incomplete.",
            RuntimeWarning,
            stacklevel=2,
        )
    return choice["message"]["content"]
