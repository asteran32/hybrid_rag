"""Replay identical successful model requests and save actual usage for experiments."""

import fcntl
import hashlib
import json
import logging
from contextlib import contextmanager
from pathlib import Path
from time import sleep
from unittest.mock import patch

from enterprise_agent.evaluation.runner import write_report
from enterprise_agent.generation import chat

log = logging.getLogger(__name__)
BILLING_CODES = {
    "credit_balance_exhausted",
    "insufficient_quota",
    "billing_hard_limit_reached",
    "billing_not_active",
}


class ModelResponseMissing(Exception):
    """An identical paid response is unavailable for this offline replay."""


@contextmanager
def cached_chat(directory: Path, *, allow_new=True):
    from openai.types.chat import ChatCompletion

    send = chat.request_completion
    if allow_new:
        directory.mkdir(parents=True, exist_ok=True)

    def invoke(model, payload, **options):
        # Preserve passage order, which affects the serialized model input.
        encoded = json.dumps([model, payload, options["limits"], options["base_url"]])
        key = hashlib.sha256(encoded.encode()).hexdigest()
        saved = directory / f"{key}.json"
        if not allow_new:
            # Reports are atomically replaced; replay needs only read access to the cache.
            if saved.is_file():
                return ChatCompletion.model_validate_json(saved.read_bytes())
            raise ModelResponseMissing(key)
        with saved.with_suffix(".lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            if saved.exists():
                return ChatCompletion.model_validate_json(saved.read_bytes())
            for attempt in range(5):
                try:
                    response = send(model, payload, **options)
                    break
                except chat.GenerationUnavailable as exc:
                    error = exc.__context__
                    code = getattr(error, "code", None)
                    status = getattr(error, "status_code", None)
                    if code in BILLING_CODES:
                        raise RuntimeError(f"OpenAI billing limit ({code})") from None
                    headers = getattr(getattr(error, "response", None), "headers", {})
                    if status == 429:
                        limits = {
                            k: v
                            for k, v in headers.items()
                            if k.startswith("x-ratelimit-") or k == "retry-after"
                        }
                        log.warning(
                            "OpenAI returned 429, code=%s, limits=%s", code, limits
                        )
                    if attempt == 4 or not (
                        status in {408, 409, 429} or (status and status >= 500)
                    ):
                        raise
                    try:
                        delay = float(headers.get("retry-after", 0))
                    except (TypeError, ValueError):
                        delay = 0
                    sleep(min(60, max(delay, 2 ** (attempt + 1))))
            if response.model != model or response.usage is None:
                raise RuntimeError("unexpected answer model snapshot or missing usage")
            write_report(saved, response.model_dump())
            return response

    with patch.object(chat, "request_completion", invoke):
        yield
