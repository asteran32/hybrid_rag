import json
import os
from typing import TYPE_CHECKING, TypeVar
from urllib.parse import urlsplit

from pydantic import BaseModel, ValidationError

from enterprise_agent.generation.contracts import (
    AnswerDraft,
    DraftClaim,
    Generation,
    GenerationInfo,
    GenerationIssue,
    RepairDraft,
    RepairGeneration,
)
from enterprise_agent.generation.prompt import (
    PROMPT_VERSION,
    REPAIR_PROMPT,
    REPAIR_VERSION,
    SYSTEM_PROMPT,
)

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletion

MAX_OUTPUT_TOKENS = 1200


class GenerationUnavailable(RuntimeError):
    """Configuration, transport, or provider failure. No answer was produced."""


def generate(question: str, passages: dict[str, str]) -> Generation:
    return read_generation(*_completion(answer_payload(question, passages)))


def detailed_payload(question: str, passages: dict[str, str]) -> dict:
    payload = answer_payload(question, passages)
    payload["messages"][0]["content"] += """
First identify all requested entities, conditions, dates, numbers with their units,
and list items. For each requested aspect inspect every relevant record. Compose a
standalone answer that gives the decision or result and the specific supporting facts
that explain it, including the actual values, actors, scope, exceptions and time window
when supported. For a list, preserve each supported member. For a change, give the earlier
and later state and their dates. Use short, independently verifiable claims and original
source terminology. Cite all necessary passages, grouping a list only when the source lists
the items together. The title identifies the record; cite a passage containing the fact.
Do not fill missing facets with guesses. Do not include this internal checklist."""
    return payload


def generate_detailed(question: str, passages: dict[str, str]) -> Generation:
    outcome, info = _read(
        *_completion(detailed_payload(question, passages)),
        AnswerDraft,
        "grounded-facets-v1",
    )
    return Generation(outcome=outcome, info=info)


def repair_claims(
    question: str, claims: dict[int, DraftClaim], passages: dict[str, str]
) -> RepairGeneration:
    return read_repair(*_completion(repair_payload(question, claims, passages)))


def _completion(payload: dict) -> tuple["ChatCompletion", str, str]:
    provider = os.getenv("ANSWER_PROVIDER") or "local"
    model = (os.getenv("ANSWER_MODEL") or "").strip()
    if provider == "local":
        base_url = os.getenv("ANSWER_BASE_URL") or "http://127.0.0.1:8080/v1"
        url = urlsplit(base_url)
        if url.scheme not in {"http", "https"} or url.hostname not in {
            "localhost",
            "127.0.0.1",
            "::1",
        }:
            raise GenerationUnavailable(
                "ANSWER_PROVIDER=local requires a loopback ANSWER_BASE_URL"
            )
        model = model or "local-model"
        api_key = "local"
    elif provider == "openai":
        base_url = "https://api.openai.com/v1"
        api_key = os.getenv("OPENAI_API_KEY")
        if not model or not api_key:
            raise GenerationUnavailable(
                "configure ANSWER_MODEL and OPENAI_API_KEY for OpenAI generation"
            )
    else:
        raise GenerationUnavailable("ANSWER_PROVIDER must be local or openai")
    # llama.cpp implements the legacy Chat Completions token-limit parameter.
    limits = (
        {"max_tokens": MAX_OUTPUT_TOKENS, "temperature": 0}
        if provider == "local"
        else {"max_completion_tokens": MAX_OUTPUT_TOKENS}
    )
    response = request_completion(
        model,
        payload,
        base_url=base_url,
        api_key=api_key,
        limits=limits,
        timeout=90.0,
    )
    return response, provider, model


def structured_payload(name: str, system: str, data: dict, schema: dict) -> dict:
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": name, "strict": True, "schema": schema},
        },
    }


def answer_payload(question: str, passages: dict[str, str]) -> dict:
    schema = AnswerDraft.model_json_schema()
    schema["$defs"]["PassageRef"]["enum"] = list(passages)
    return structured_payload(
        "grounded_answer",
        SYSTEM_PROMPT,
        {"question": question, "passages": passages},
        schema,
    )


def repair_payload(
    question: str, claims: dict[int, DraftClaim], passages: dict[str, str]
) -> dict:
    return structured_payload(
        "repair_claims",
        REPAIR_PROMPT,
        {
            "question": question,
            "claims": [
                {
                    "parent": index,
                    "text": claim.text,
                    "labels": [r.root for r in claim.citations],
                }
                for index, claim in claims.items()
            ],
            "passages": passages,
        },
        RepairDraft.model_json_schema(),
    )


def request_completion(
    model: str,
    payload: dict,
    *,
    base_url: str,
    api_key: str,
    limits: dict,
    timeout: float,
) -> "ChatCompletion":
    try:
        from openai import APIError, OpenAI
    except ImportError as exc:
        raise GenerationUnavailable(
            "install the answer dependencies with uv sync --extra answer"
        ) from exc

    try:
        with OpenAI(
            base_url=base_url, api_key=api_key, max_retries=0, timeout=timeout
        ) as client:
            return client.chat.completions.create(model=model, **payload, **limits)
    except APIError as exc:
        status = getattr(exc, "status_code", None)
        raise GenerationUnavailable(
            f"answer provider failed ({type(exc).__name__}, status={status})"
        ) from None


def read_generation(
    response: "ChatCompletion", provider: str, model: str
) -> Generation:
    outcome, info = _read(response, provider, model, AnswerDraft, PROMPT_VERSION)
    return Generation(outcome=outcome, info=info)


def read_repair(
    response: "ChatCompletion", provider: str, model: str
) -> RepairGeneration:
    outcome, info = _read(response, provider, model, RepairDraft, REPAIR_VERSION)
    return RepairGeneration(outcome=outcome, info=info)


T = TypeVar("T", bound=BaseModel)


def _read(
    response: "ChatCompletion", provider: str, model: str, schema: type[T], version: str
) -> tuple[T | GenerationIssue, GenerationInfo]:
    info = GenerationInfo(
        provider=provider,
        model=response.model or model,
        prompt_version=version,
        input_tokens=response.usage.prompt_tokens if response.usage else None,
        output_tokens=response.usage.completion_tokens if response.usage else None,
    )
    if not response.choices:
        return "invalid_model_output", info
    choice = response.choices[0]
    if choice.message.refusal or choice.finish_reason == "content_filter":
        return "model_refusal", info
    if (
        choice.finish_reason == "length"
        or (info.output_tokens or 0) > MAX_OUTPUT_TOKENS
    ):
        return "output_limit", info
    if choice.finish_reason != "stop" or not choice.message.content:
        return "invalid_model_output", info
    try:
        draft = schema.model_validate_json(choice.message.content)
    except ValidationError:
        return "invalid_model_output", info
    return draft, info
