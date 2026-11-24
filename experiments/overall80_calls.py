"""Replay identical successful model requests and save actual usage for experiments."""

import fcntl
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from enterprise_agent.evaluation.runner import write_report
from enterprise_agent.generation import chat


@contextmanager
def cached_chat(directory: Path):
    from openai.types.chat import ChatCompletion

    send = chat.request_completion
    directory.mkdir(parents=True, exist_ok=True)

    def invoke(model, payload, **options):
        # Preserve passage order, which affects the serialized model input.
        encoded = json.dumps([model, payload, options["limits"], options["base_url"]])
        key = hashlib.sha256(encoded.encode()).hexdigest()
        saved = directory / f"{key}.json"
        with saved.with_suffix(".lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            if saved.exists():
                return ChatCompletion.model_validate_json(saved.read_bytes())
            response = send(model, payload, **options)
            if response.model != model or response.usage is None:
                raise RuntimeError("unexpected answer model snapshot or missing usage")
            write_report(saved, response.model_dump())
            return response

    with patch.object(chat, "request_completion", invoke):
        yield
