"""Shared fakes so tests never touch the network or the real dataset download."""

from types import SimpleNamespace

import httpx2
import openai
import pandas as pd
import pytest

from llm_classifier_eval import llm_runner

_REQ = httpx2.Request("POST", "https://example.test/v1/chat/completions")


def api_error(cls, status: int):
    """Build an openai status error (RateLimitError, PermissionDeniedError, ...)."""
    return cls(f"HTTP {status}", response=httpx2.Response(status, request=_REQ), body=None)


def connection_error():
    return openai.APIConnectionError(request=_REQ)


def completion(content: str, prompt_tokens: int = 10, completion_tokens: int = 2):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


class FakeClient:
    """Mimics client.chat.completions.create(); replays a script of results.

    Each script item is either a response object to return or an exception to raise.
    """

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls += 1
        self.last_kwargs = kwargs
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def no_sleep(monkeypatch):
    """Record backoff/pacing sleeps instead of actually sleeping."""
    sleeps = []
    monkeypatch.setattr(llm_runner.time, "sleep", sleeps.append)
    return sleeps


@pytest.fixture
def test_df():
    return pd.DataFrame(
        {
            "text": ["mac scsi drive", "windows gpf", "clutch slips", "migraine"],
            "label": ["hardware_support", "os_software", "automotive", "medical_info"],
        }
    )
