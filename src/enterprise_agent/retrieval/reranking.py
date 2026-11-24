"""Local cross-encoder scores for a question and candidate source passages."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from onnxruntime import InferenceSession
    from tokenizers import Tokenizer

MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
ScorePassages = Callable[[str, list[str]], list[float]]


class RerankingUnavailable(RuntimeError):
    pass


@lru_cache(maxsize=1)
def _load() -> tuple[Tokenizer, InferenceSession]:
    import onnxruntime as ort
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer

    root = Path(
        snapshot_download(
            MODEL,
            revision=REVISION,
            allow_patterns=["tokenizer.json", "onnx/model.onnx"],
        )
    )
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=512)
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("[PAD]"), pad_token="[PAD]")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(root / "onnx/model.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    return tokenizer, session


def score_passages(question: str, passages: list[str]) -> list[float]:
    """Return one relevance logit per passage in the caller's original order."""
    if not passages:
        return []
    try:
        import numpy as np

        tokenizer, session = _load()
        fields = {
            "input_ids": "ids",
            "attention_mask": "attention_mask",
            "token_type_ids": "type_ids",
        }
        indices = sorted(range(len(passages)), key=lambda i: len(passages[i]))
        scores = [0.0] * len(indices)
        for start in range(0, len(indices), 16):
            batch = indices[start : start + 16]
            encoded = tokenizer.encode_batch([(question, passages[i]) for i in batch])
            inputs = {
                node.name: np.asarray(
                    [getattr(e, fields[node.name]) for e in encoded], dtype=np.int64
                )
                for node in session.get_inputs()
            }
            logits = session.run(None, inputs)[0].reshape(-1)
            if not np.isfinite(logits).all():
                raise ValueError("nonfinite passage score")
            for index, score in zip(batch, logits, strict=True):
                scores[index] = float(score)
        return scores
    except Exception as exc:
        raise RerankingUnavailable(
            f"local passage reranker unavailable ({type(exc).__name__}); install the answer extra and cache {MODEL}@{REVISION}"
        ) from exc
