import json
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, TypeVar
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
    from anthropic.types import Message
    from openai.types.chat import ChatCompletion

MAX_OUTPUT_TOKENS = 1200
DEFAULT_ANTHROPIC_MODEL = "claude-haiku-5-5"
NO_CREDENTIALS = (
    "no Anthropic credentials: run `ant auth login` or set ANTHROPIC_API_KEY"
)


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


def _completion(payload: dict) -> tuple["ChatCompletion | Message", str, str]:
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
    elif provider == "anthropic":
        model = model or DEFAULT_ANTHROPIC_MODEL
        response = request_message(
            model, payload, max_tokens=MAX_OUTPUT_TOKENS, timeout=90.0
        )
        return response, provider, model
    else:
        raise GenerationUnavailable("ANSWER_PROVIDER must be local or anthropic")
    # llama.cpp implements the legacy Chat Completions token-limit parameter.
    response = request_completion(
        model,
        payload,
        base_url=base_url,
        api_key=api_key,
        limits={"max_tokens": MAX_OUTPUT_TOKENS, "temperature": 0},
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


def request_message(
    model: str, payload: dict, *, max_tokens: int, timeout: float
) -> "Message":
    """Send a structured_payload() request to the Anthropic Messages API."""
    try:
        import anthropic
    except ImportError as exc:
        raise GenerationUnavailable(
            "install the answer dependencies with uv sync --extra answer"
        ) from exc

    system, *messages = payload["messages"]
    schema = payload["response_format"]["json_schema"]["schema"]
    try:
        # Credentials resolve from ANTHROPIC_API_KEY or an `ant auth login` profile.
        with anthropic.Anthropic(max_retries=0, timeout=timeout) as client:
            return client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system["content"],
                messages=messages,
                # The output limits leave no room for reasoning tokens.
                thinking={"type": "disabled"},
                output_config={
                    "format": {
                        "type": "json_schema",
                        # Moves unsupported constraints (e.g. maxItems) into
                        # descriptions; responses are still validated by Pydantic.
                        "schema": anthropic.transform_schema(schema),
                    }
                },
            )
    except anthropic.APIStatusError as exc:
        raise GenerationUnavailable(
            f"answer provider failed ({type(exc).__name__}, status={exc.status_code})"
        ) from None
    except anthropic.CredentialsError:
        raise GenerationUnavailable(NO_CREDENTIALS) from None
    except anthropic.AnthropicError as exc:
        raise GenerationUnavailable(
            f"answer provider failed ({type(exc).__name__}, status=None)"
        ) from None
    except TypeError as exc:
        # The SDK raises TypeError when no credential source resolves.
        if "authentication" not in str(exc):
            raise
        raise GenerationUnavailable(NO_CREDENTIALS) from None


@dataclass(frozen=True)
class Completion:
    """Provider-neutral view of one structured completion."""

    model: str | None
    text: str | None
    stop: Literal["stop", "length", "refusal", "other"]
    input_tokens: int | None
    output_tokens: int | None


def normalize(response: "ChatCompletion | Message") -> Completion:
    if hasattr(response, "choices"):  # OpenAI-compatible Chat Completions
        usage = response.usage
        tokens = (
            (usage.prompt_tokens, usage.completion_tokens) if usage else (None, None)
        )
        if not response.choices:
            return Completion(response.model, None, "other", *tokens)
        choice = response.choices[0]
        if choice.message.refusal or choice.finish_reason == "content_filter":
            stop = "refusal"
        else:
            stop = {"stop": "stop", "length": "length"}.get(
                choice.finish_reason, "other"
            )
        return Completion(response.model, choice.message.content, stop, *tokens)
    usage = response.usage
    text = "".join(b.text for b in response.content if b.type == "text")
    return Completion(
        response.model,
        text or None,
        {"end_turn": "stop", "max_tokens": "length", "refusal": "refusal"}.get(
            response.stop_reason, "other"
        ),
        usage.input_tokens if usage else None,
        usage.output_tokens if usage else None,
    )


def read_generation(
    response: "ChatCompletion | Message", provider: str, model: str
) -> Generation:
    outcome, info = _read(response, provider, model, AnswerDraft, PROMPT_VERSION)
    return Generation(outcome=outcome, info=info)


def read_repair(
    response: "ChatCompletion | Message", provider: str, model: str
) -> RepairGeneration:
    outcome, info = _read(response, provider, model, RepairDraft, REPAIR_VERSION)
    return RepairGeneration(outcome=outcome, info=info)


T = TypeVar("T", bound=BaseModel)


def _read(
    response: "ChatCompletion | Message",
    provider: str,
    model: str,
    schema: type[T],
    version: str,
) -> tuple[T | GenerationIssue, GenerationInfo]:
    completion = normalize(response)
    info = GenerationInfo(
        provider=provider,
        model=completion.model or model,
        prompt_version=version,
        input_tokens=completion.input_tokens,
        output_tokens=completion.output_tokens,
    )
    if completion.stop == "refusal":
        return "model_refusal", info
    if completion.stop == "length" or (info.output_tokens or 0) > MAX_OUTPUT_TOKENS:
        return "output_limit", info
    if completion.stop != "stop" or not completion.text:
        return "invalid_model_output", info
    try:
        draft = schema.model_validate_json(completion.text)
    except ValidationError:
        return "invalid_model_output", info
    return draft, info
