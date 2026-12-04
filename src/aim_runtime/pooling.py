# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""How aim-runtime validates, warms up and benchmarks each vLLM pooling modality.

A profile declares its pooling task as a ``metadata.features`` token. Each task
maps to one :class:`PoolingEndpoint` here, which the harness checks, the warmup and
the benchmark client all read.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, TypeGuard

from aim_common.object_model import Modality
from aim_runtime.evaluation.config import (
    POOLING_TASK_LETTUCEDETECT,
    POOLING_TASK_MMLU_PRO_CATEGORY,
    POOLING_TASK_REFERENCE,
    POOLING_TASK_STSB,
)

#: Judges a response body against the request that produced it. Returns a detail
#: line on success and raises ``ValueError`` with the reason otherwise.
ResponseValidator = Callable[[Mapping[str, Any], Mapping[str, Any]], str]


@dataclass(frozen=True)
class PoolingEndpoint:
    """The requests aim-runtime sends to one pooling modality and how it judges them."""

    #: Name of the validation check.
    check: str
    #: What the check verifies, as ``list-checks`` prints it.
    description: str
    #: Endpoint the warmup and the validation check call.
    path: str
    #: Request body for the warmup and the check, without ``model``.
    request: Mapping[str, Any]
    validate: ResponseValidator
    #: ``vllm bench serve --backend`` for this modality.
    bench_backend: str
    #: ``vllm bench serve --endpoint``; differs from ``path`` where the backend constrains the URL.
    bench_endpoint: str
    #: Dataset that replaces the generation ``random`` dataset, when the modality needs other inputs.
    bench_dataset: str | None = None
    #: Pooling evaluation tasks run when the settings name none; the first is the headline score.
    eval_tasks: tuple[str, ...] = ()

    def payload(self, model_id: str) -> dict[str, Any]:
        return {"model": model_id, **self.request}


def _count(value: Any) -> int:
    return len(value) if isinstance(value, list) else 0


def _numeric_vector(value: Any) -> TypeGuard[list[int | float]]:
    return isinstance(value, list) and bool(value) and all(isinstance(item, (int, float)) for item in value)


def _validate_embeddings(request: Mapping[str, Any], body: Mapping[str, Any]) -> str:
    inputs = request["input"]
    if body.get("object") != "list":
        raise ValueError("Response object must be 'list'")
    data = body.get("data")
    if not isinstance(data, list) or len(data) != len(inputs):
        raise ValueError(f"Expected {len(inputs)} embeddings, got {_count(data)}")

    dimensions: set[int] = set()
    for index, item in enumerate(data):
        embedding = item.get("embedding") if isinstance(item, dict) else None
        if not _numeric_vector(embedding):
            raise ValueError(f"Response data[{index}].embedding is not a non-empty numeric vector")
        dimensions.add(len(embedding))
    if len(dimensions) != 1:
        raise ValueError(f"Embedding dimensions differ across inputs: {sorted(dimensions)}")
    return f"OpenAI-compatible, returned {len(data)} vectors of dimension {dimensions.pop()}"


def _validate_classify(request: Mapping[str, Any], body: Mapping[str, Any]) -> str:
    inputs = request["input"]
    data = body.get("data")
    if not isinstance(data, list) or len(data) != len(inputs):
        raise ValueError(f"Expected {len(inputs)} classifications, got {_count(data)}")

    item = data[0] if isinstance(data[0], dict) else {}
    probs = item.get("probs")
    if not _numeric_vector(probs):
        raise ValueError("Response data[0].probs is not a non-empty numeric vector")
    detail = f"Returned {len(probs)} class probabilities"
    label = item.get("label")
    if isinstance(label, str) and label:
        detail += f", label {label!r}"
    return detail


def _validate_rerank(request: Mapping[str, Any], body: Mapping[str, Any]) -> str:
    documents = request["documents"]
    results = body.get("results")
    if not isinstance(results, list) or len(results) != len(documents):
        raise ValueError(f"Expected {len(documents)} scores, got {_count(results)}")

    seen: set[int] = set()
    for index, item in enumerate(results):
        if not isinstance(item, dict) or not isinstance(item.get("relevance_score"), (int, float)):
            raise ValueError(f"Response results[{index}].relevance_score is missing")
        doc_index = item.get("index")
        if not isinstance(doc_index, int) or not 0 <= doc_index < len(documents):
            raise ValueError(f"Response results[{index}].index is out of range")
        seen.add(doc_index)
    if seen != set(range(len(documents))):
        raise ValueError(f"Rerank results do not cover every document: {sorted(seen)}")
    return f"Returned relevance scores for {len(results)} documents"


def _validate_token_classify(request: Mapping[str, Any], body: Mapping[str, Any]) -> str:
    inputs = request["input"]
    data = body.get("data")
    if not isinstance(data, list) or len(data) != len(inputs) or not isinstance(data[0], dict):
        raise ValueError(f"Expected {len(inputs)} pooling result, got {_count(data)}")

    tokens = data[0].get("data")
    if not isinstance(tokens, list) or not tokens or not all(_numeric_vector(token) for token in tokens):
        raise ValueError("Response data[0].data is not a list of class-probability vectors")
    return f"Returned class probabilities for {len(tokens)} tokens ({len(tokens[0])} classes)"


POOLING_ENDPOINTS: dict[Modality, PoolingEndpoint] = {
    Modality.EMBED: PoolingEndpoint(
        check="embeddings_endpoint",
        description="/v1/embeddings is OpenAI-compatible",
        path="/v1/embeddings",
        request={
            "input": ["The library opens in the morning.", "The library is open early."],
            "encoding_format": "float",
        },
        validate=_validate_embeddings,
        bench_backend="openai-embeddings",
        bench_endpoint="/v1/embeddings",
        eval_tasks=(POOLING_TASK_STSB, POOLING_TASK_REFERENCE),
    ),
    Modality.CLASSIFY: PoolingEndpoint(
        check="classify_endpoint",
        description="/classify returns class probabilities",
        path="/classify",
        request={"input": ["Why do bond prices fall when interest rates rise?"]},
        validate=_validate_classify,
        # The vllm-pooling backend only accepts URLs ending in "pooling", and
        # /pooling serves the model's classify task.
        bench_backend="vllm-pooling",
        bench_endpoint="/pooling",
        eval_tasks=(POOLING_TASK_MMLU_PRO_CATEGORY, POOLING_TASK_REFERENCE),
    ),
    Modality.RERANK: PoolingEndpoint(
        check="rerank_endpoint",
        description="/v1/rerank returns relevance scores",
        path="/v1/rerank",
        request={
            "query": "How do I reset my password?",
            "documents": [
                "Select Forgot password on the sign-in page to receive a reset link.",
                "Your monthly invoice is available in the billing dashboard.",
            ],
        },
        validate=_validate_rerank,
        bench_backend="vllm-rerank",
        bench_endpoint="/v1/rerank",
        # A reranker needs query/document pairs, which only its own random dataset produces.
        bench_dataset="random-rerank",
        # No reference reproduces a custom cross-encoder head generically.
        eval_tasks=(),
    ),
    Modality.TOKEN_CLASSIFY: PoolingEndpoint(
        check="token_classify_endpoint",
        description="/pooling returns per-token class probabilities",
        path="/pooling",
        request={"input": ["The museum opens at 10:00 on Tuesday."], "task": "token_classify"},
        validate=_validate_token_classify,
        bench_backend="vllm-pooling",
        bench_endpoint="/pooling",
        eval_tasks=(POOLING_TASK_LETTUCEDETECT, POOLING_TASK_REFERENCE),
    ),
}
