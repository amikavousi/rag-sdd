from __future__ import annotations

import pytest
from google.genai import errors as genai_errors

from models import gemini
from models.interfaces import ProviderError


def _rate_limit_error(retry_delay: str = "17s", message_delay: str = "17.77s") -> genai_errors.ClientError:
    payload = {
        "error": {
            "code": 429,
            "status": "RESOURCE_EXHAUSTED",
            "message": f"Quota exceeded. Please retry in {message_delay}.",
            "details": [
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_delay},
            ],
        }
    }
    return genai_errors.ClientError(429, payload)


def test_call_with_retry_honors_server_retry_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    slept: list[float] = []
    monkeypatch.setattr(gemini.time, "sleep", slept.append)

    attempts = 0

    def flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise _rate_limit_error(retry_delay="17s", message_delay="17.77s")
        return "ok"

    assert gemini._call_with_retry(flaky) == "ok"
    assert attempts == 2
    assert slept == [pytest.approx(18.77)]


def test_call_with_retry_fails_fast_when_delay_exceeds_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    slept: list[float] = []
    monkeypatch.setattr(gemini.time, "sleep", slept.append)

    with pytest.raises(ProviderError):
        gemini._call_with_retry(
            lambda: (_ for _ in ()).throw(_rate_limit_error(retry_delay="3600s", message_delay="3600s"))
        )
    assert slept == []
