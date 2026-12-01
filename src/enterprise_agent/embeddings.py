import math
import os
import re
from pathlib import Path
from typing import Literal, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

MODEL2VEC_MODEL = "minishlab/potion-base-8M"
MODEL2VEC_REVISION = "bf8b056651a2c21b8d2565580b8569da283cab23"
QWEN3_MODEL = "onnx-community/Qwen3-Embedding-0.6B-ONNX"
QWEN3_REVISION = "c25a394dd583836952667c12f008335071b3f43d"
QWEN3_DIMENSIONS = 1024
QWEN3_QUERY_INSTRUCTION = (
    "Given a web search query, retrieve relevant passages that answer the query"
)
DEFAULT_PROVIDER = "qwen3"
DEFAULT_MODEL = QWEN3_MODEL
DEFAULT_REVISION = QWEN3_REVISION
DEFAULT_DIMENSIONS = QWEN3_DIMENSIONS
BGE_MODEL = "Xenova/bge-m3"
BGE_REVISION = "4de13258303883538bd53b696b452bf8099f0858"


class ModelSpec(BaseModel):
    model_config = ConfigDict(frozen=True)
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    dimensions: int = Field(gt=0, le=16000)
    revision: str | None = None
    passage_input: Literal["body", "title_body"] = "body"

    @model_serializer(mode="wrap")
    def serialize(self, handler) -> dict:
        data = handler(self)
        if self.passage_input == "body":
            data.pop(
                "passage_input", None
            )  # Existing body-only indexes keep their keys.
        return data

    def passage(self, title: str | None, content: str) -> str:
        return (
            f"{title}\n{content}"
            if self.passage_input == "title_body" and title
            else content
        )

    def query(self, text: str) -> str:
        if self.provider == "qwen3":
            return f"Instruct: {QWEN3_QUERY_INSTRUCTION}\nQuery:{text}"
        return text

    @property
    def key(self) -> str:
        return self.model_dump_json()

    @model_validator(mode="after")
    def check_configuration(self) -> Self:
        if self.provider == "bge" and (self.model, self.revision, self.dimensions) != (
            BGE_MODEL,
            BGE_REVISION,
            1024,
        ):
            raise ValueError(
                "the BGE adapter uses the pinned 1024-dimensional BGE-M3 ONNX graph"
            )
        if self.provider in {"model2vec", "qwen3"} and not re.fullmatch(
            "[a-f0-9]{40}", self.revision or ""
        ):
            raise ValueError(
                "configure the local model's EMBEDDING_REVISION (Hub commit hash)"
            )
        if (
            self.provider == "qwen3"
            and self.model == QWEN3_MODEL
            and self.dimensions > QWEN3_DIMENSIONS
        ):
            raise ValueError(
                f"{QWEN3_MODEL} supports at most {QWEN3_DIMENSIONS} dimensions"
            )
        if self.provider == "openai":
            if self.revision:
                raise ValueError("unset EMBEDDING_REVISION for OpenAI")
            maximum = {
                "text-embedding-3-small": 1536,
                "text-embedding-3-large": 3072,
            }.get(self.model)
            if maximum and self.dimensions > maximum:
                raise ValueError(f"{self.model} supports at most {maximum} dimensions")
            if self.model == "text-embedding-ada-002" and self.dimensions != 1536:
                raise ValueError("text-embedding-ada-002 requires 1536 dimensions")
        return self


class Embedder(Protocol):
    spec: ModelSpec

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def checked_vectors(provider: Embedder, texts: list[str]) -> list[list[float]]:
    vectors = provider.embed(texts)
    if len(vectors) != len(texts):
        raise ValueError("embedding provider returned the wrong number of vectors")
    for vector in vectors:
        if len(vector) != provider.spec.dimensions:
            raise ValueError(
                f"expected {provider.spec.dimensions} embedding dimensions, got {len(vector)}"
            )
        if not all(math.isfinite(x) for x in vector) or not any(vector):
            raise ValueError("cosine search requires finite nonzero embeddings")
    return vectors


class LocalEmbeddings:
    def __init__(self, spec: ModelSpec):
        from huggingface_hub import snapshot_download
        from model2vec import StaticModel

        self.spec = spec
        path = snapshot_download(
            spec.model,
            revision=spec.revision,
            allow_patterns=["*.json", "model.safetensors"],
        )
        self.model = StaticModel.from_pretrained(path)
        if self.model.dim != spec.dimensions:
            raise ValueError(
                f"model has {self.model.dim} dimensions; configured {spec.dimensions}"
            )

    def embed_array(self, texts: list[str]):
        return self.model.encode(texts, use_multiprocessing=False)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.embed_array(texts).tolist()


class OpenAIEmbeddings:
    def __init__(self, spec: ModelSpec):
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("set OPENAI_API_KEY to use OpenAI embeddings")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ValueError("install the adapter with uv sync --extra openai") from exc
        self.spec = spec
        self.client = OpenAI(max_retries=0, timeout=60.0)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors, _ = self.embed_with_usage(texts)
        return vectors

    def embed_with_usage(
        self, texts: list[str], *, timeout: float | None = None
    ) -> tuple[list[list[float]], int | None]:
        from openai import APIError

        kwargs = (
            {}
            if self.spec.model == "text-embedding-ada-002"
            else {"dimensions": self.spec.dimensions}
        )
        if timeout is not None:
            kwargs["timeout"] = timeout
        try:
            response = self.client.embeddings.create(
                model=self.spec.model, input=texts, **kwargs
            )
        except APIError as exc:
            status = getattr(exc, "status_code", None)
            raise ValueError(
                f"OpenAI embedding request failed ({type(exc).__name__}, status={status})"
            ) from None
        ordered = sorted(response.data, key=lambda item: item.index)
        if [item.index for item in ordered] != list(range(len(texts))):
            raise ValueError("OpenAI returned inconsistent embedding indices")
        usage = getattr(response, "usage", None)
        return [
            item.embedding for item in ordered
        ], usage.prompt_tokens if usage else None


class BGEEmbeddings:
    def __init__(self, spec: ModelSpec):
        import onnxruntime as ort
        from huggingface_hub import snapshot_download
        from tokenizers import Tokenizer

        files = ["tokenizer.json", "onnx/sentence_transformers_int8.onnx"]
        local = os.getenv("BGE_MODEL_DIR")
        root = (
            Path(local)
            if local
            else Path(
                snapshot_download(
                    spec.model, revision=spec.revision, allow_patterns=files
                )
            )
        )
        graph = root / Path(files[1]).name if local else root / files[1]
        if local:
            from hashlib import file_digest

            for path, expected in (
                (
                    graph,
                    "e5b42096865cef734247dd8c7a44e35d305b70ba0c3736758065e1cad50f6453",
                ),
                (
                    root / files[0],
                    "6710678b12670bc442b99edc952c4d996ae309a7020c1fa0096dd245c2faf790",
                ),
            ):
                with path.open("rb") as f:
                    if file_digest(f, "sha256").hexdigest() != expected:
                        raise ValueError("BGE weights differ from the pinned revision")
        self.spec = spec
        self.tokenizer = Tokenizer.from_file(str(root / files[0]))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(
            pad_id=self.tokenizer.token_to_id("<pad>"), pad_token="<pad>"
        )
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        self.session = ort.InferenceSession(
            str(graph), options, providers=["CPUExecutionProvider"]
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        import numpy as np

        result = []
        for start in range(0, len(texts), 6):
            encoded = self.tokenizer.encode_batch(texts[start : start + 6])
            inputs = {
                "input_ids": np.asarray([e.ids for e in encoded], dtype=np.int64),
                "attention_mask": np.asarray(
                    [e.attention_mask for e in encoded], dtype=np.int64
                ),
            }
            output = self.session.run(None, inputs)[0]
            if output.ndim == 3:
                output = output[:, 0, :]
            result.extend(
                (
                    output
                    / np.maximum(np.linalg.norm(output, axis=1, keepdims=True), 1e-12)
                ).tolist()
            )
        return result


class Qwen3Embeddings:
    def __init__(self, spec: ModelSpec):
        try:
            import numpy as np
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise ValueError(
                "install the answer extra with uv sync --extra answer to use Qwen3 embeddings"
            ) from exc
        from huggingface_hub import snapshot_download

        files = ["tokenizer.json", "onnx/model_int8.onnx"]
        local = os.getenv("QWEN3_MODEL_DIR")
        root = (
            Path(local)
            if local
            else Path(
                snapshot_download(
                    spec.model, revision=spec.revision, allow_patterns=files
                )
            )
        )
        graph = (
            root / Path(files[1]).name
            if local and (root / Path(files[1]).name).exists()
            else root / files[1]
        )
        self.spec = spec
        self.tokenizer = Tokenizer.from_file(str(root / files[0]))
        self.tokenizer.enable_truncation(max_length=512)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        self.session = ort.InferenceSession(
            str(graph), options, providers=["CPUExecutionProvider"]
        )
        input_specs = self.session.get_inputs()
        self._has_position_ids = any(inp.name == "position_ids" for inp in input_specs)
        self._empty_kv = {
            inp.name: np.zeros(
                (1, int(inp.shape[1]), 0, int(inp.shape[3])),
                dtype=np.float16 if inp.type == "tensor(float16)" else np.float32,
            )
            for inp in input_specs
            if inp.name.startswith("past_key_values.")
        }
        outputs = self.session.get_outputs()
        self._output_name = (
            "last_hidden_state"
            if any(out.name == "last_hidden_state" for out in outputs)
            else outputs[0].name
        )
        hidden_dim = next(
            (out.shape[-1] for out in outputs if out.name == self._output_name), None
        )
        if isinstance(hidden_dim, int) and spec.dimensions > hidden_dim:
            raise ValueError(
                f"model has {hidden_dim} dimensions; configured {spec.dimensions}"
            )

    def embed_array(self, texts: list[str]):
        import numpy as np

        dims = self.spec.dimensions
        if not texts:
            return np.empty((0, dims), dtype=np.float32)
        # Encode one sequence at a time so INT8 dynamic activation scales are independent of batch neighbors.
        vectors = np.empty((len(texts), dims), dtype=np.float32)
        for index, text in enumerate(texts):
            encoded = self.tokenizer.encode(text)
            input_ids = np.asarray([encoded.ids], dtype=np.int64)
            attention_mask = np.asarray([encoded.attention_mask], dtype=np.int64)
            inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
            if self._has_position_ids:
                inputs["position_ids"] = np.arange(len(encoded.ids), dtype=np.int64)[
                    None, :
                ]
            if self._empty_kv:
                inputs.update(self._empty_kv)
            output = self.session.run([self._output_name], inputs)[0]
            pooled = output[0, -1, :dims] if output.ndim == 3 else output[0, :dims]
            vec = np.asarray(pooled, dtype=np.float32)
            vectors[index] = vec / max(float(np.linalg.norm(vec)), 1e-12)
        return vectors

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.embed_array(texts).tolist()


def configured_embedder(
    *, default_input: Literal["body", "title_body"] = "body"
) -> Embedder:
    name = os.getenv("EMBEDDING_PROVIDER", DEFAULT_PROVIDER)
    if name not in {"qwen3", "openai", "model2vec", "bge"}:
        raise ValueError(f"unknown embedding provider: {name}")
    passage_input = os.getenv("EMBEDDING_INPUT") or default_input
    if name == "bge":
        return BGEEmbeddings(
            ModelSpec(
                provider=name,
                model=BGE_MODEL,
                revision=BGE_REVISION,
                dimensions=1024,
                passage_input=passage_input,
            )
        )
    if name == "qwen3":
        model = os.getenv("EMBEDDING_MODEL") or QWEN3_MODEL
        revision = os.getenv("EMBEDDING_REVISION") or (
            QWEN3_REVISION if model == QWEN3_MODEL else None
        )
        spec = ModelSpec(
            provider=name,
            model=model,
            revision=revision,
            dimensions=int(os.getenv("EMBEDDING_DIMENSIONS") or QWEN3_DIMENSIONS),
            passage_input=passage_input,
        )
        return Qwen3Embeddings(spec)
    local = name == "model2vec"
    model = os.getenv("EMBEDDING_MODEL") or (
        MODEL2VEC_MODEL if local else "text-embedding-3-small"
    )
    revision = os.getenv("EMBEDDING_REVISION") or (
        MODEL2VEC_REVISION if local and model == MODEL2VEC_MODEL else None
    )
    spec = ModelSpec(
        provider=name,
        model=model,
        revision=revision,
        dimensions=int(os.getenv("EMBEDDING_DIMENSIONS") or (256 if local else 1536)),
        passage_input=passage_input,
    )
    return LocalEmbeddings(spec) if local else OpenAIEmbeddings(spec)
