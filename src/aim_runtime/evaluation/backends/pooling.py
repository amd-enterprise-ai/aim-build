# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""
Evaluation for vLLM pooling models: embeddings, sequence and token classifiers.

lm-eval drives a completions endpoint, which a pooling server does not serve, so
these models are scored here, in-process, against the served endpoint. Two kinds
of task, both reported as :class:`~aim_runtime.evaluation.results.TaskScore`:

* **Task accuracy** on a public dataset, comparable across runs and with a model
  card: STSBenchmark for embeddings, MMLU-Pro subject categories for a classifier
  with those labels, LettuceDetect for hallucination token classification.
* **Reference agreement** (:data:`POOLING_TASK_REFERENCE`): the served outputs
  against an HF Transformers FP32 model with eager attention, on fixed inputs sent
  as token IDs so only the numerics differ. It needs no dataset and catches what a
  task score can hide, such as a rope-scaling parameter the server ignores.

The reference loads beside the served model on the same device, which suits
encoder-sized models; ``backend_args`` can move it to the CPU, and its
``reference_threshold`` fails the reference task when agreement falls below it.
"""

from __future__ import annotations

import ast
import difflib
import json
import logging
import math
import random
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aim_common.object_model import Modality
from aim_runtime.evaluation.backends.base import BackendInfo, EvaluationBackend, RawRun
from aim_runtime.evaluation.config import (
    BACKEND_ARG_TRUST_REMOTE_CODE,
    BACKEND_POOLING,
    POOLING_DOCUMENT_FILENAME,
    POOLING_REFERENCE_MAX_TOKENS,
    POOLING_REQUEST_BATCH_SIZE,
    POOLING_SAMPLE_SEED,
    POOLING_TASK_LETTUCEDETECT,
    POOLING_TASK_MMLU_PRO_CATEGORY,
    POOLING_TASK_REFERENCE,
    POOLING_TASK_STSB,
    POOLING_TOKEN_THRESHOLD,
)
from aim_runtime.evaluation.results import TaskScore
from aim_runtime.evaluation.settings import EvaluationSettings
from aim_runtime.harness.service_checks import ServiceError, request_json
from aim_runtime.pooling import POOLING_ENDPOINTS

logger = logging.getLogger(__name__)

POOLING_TASKS = frozenset(
    {POOLING_TASK_REFERENCE, POOLING_TASK_STSB, POOLING_TASK_MMLU_PRO_CATEGORY, POOLING_TASK_LETTUCEDETECT}
)

#: Short multilingual requests and a paragraph repeated into long inputs.
REFERENCE_SENTENCES = (
    "How do I reset my password?",
    "Kuinka voin vaihtaa salasanani verkkopankissa?",
    "Wie kann ich mein Passwort zurücksetzen, wenn ich keinen Zugriff auf meine E-Mail habe?",
    "¿Cuál es la capital de Australia y cuántos habitantes tiene?",
    "如何在Linux上查看GPU的使用情况？",
    "The mitochondria is the powerhouse of the cell, producing ATP through oxidative phosphorylation.",
    "Write a Python function that merges two sorted lists in linear time.",
    "What were the main causes of the 2008 financial crisis, and how did central banks respond?",
)
REFERENCE_PARAGRAPH = (
    "The Helsinki city council approved a new public transport plan on Tuesday. The plan adds "
    "three tram lines, extends the metro to the eastern suburbs and introduces night buses on "
    "weekends. Construction is expected to start next spring and finish within six years. The "
    "total budget is 2.4 billion euros, of which the state will cover thirty percent. "
)
REFERENCE_LONG_LENGTHS = (512, 2048, 8000)
REFERENCE_PAIRS = (
    ("User request: When does construction start?\n\n" + REFERENCE_PARAGRAPH, "Construction starts next spring."),
    (
        "User request: How much will the state pay?\n\n" + REFERENCE_PARAGRAPH,
        "The state will cover the full budget of 5 billion euros.",
    ),
    (
        "User request: Summarize the plan.\n\n" + REFERENCE_PARAGRAPH * 40,
        "The plan adds three tram lines and a metro extension, and night buses run every day.",
    ),
)

STSB_DATASET = "mteb/stsbenchmark-sts"
MMLU_PRO_DATASET = "TIGER-Lab/MMLU-Pro"
MMLU_PRO_CATEGORIES = frozenset(
    {
        "biology",
        "business",
        "chemistry",
        "computer science",
        "economics",
        "engineering",
        "health",
        "history",
        "law",
        "math",
        "other",
        "philosophy",
        "physics",
        "psychology",
    }
)
POOLING_RETRY_BACKOFF_CAP_SECONDS = 30
LETTUCEDETECT_DATASETS = ("KRLabsOrg/lettucedetect-prose-hallucination", "KRLabsOrg/lettucedetect-code-hallucination")


def pooling_tasks(kind: Modality, configured: Sequence[str]) -> tuple[str, ...]:
    """The tasks to run: the configured pooling tasks, else the modality's defaults.

    Settings shared with lm-eval runs name tasks such as gsm8k, which mean nothing
    to a pooling model, so names outside :data:`POOLING_TASKS` are ignored. Each one
    is logged, as a warning when it looks like a misspelled pooling task.
    """
    for task in configured:
        if task in POOLING_TASKS:
            continue
        close = difflib.get_close_matches(task, sorted(POOLING_TASKS), n=1)
        if close:
            logger.warning("Ignoring evaluation task %r, which is not a pooling task: did you mean %r?", task, close[0])
        else:
            logger.info("Ignoring evaluation task %r, which is not a pooling task", task)
    selected = tuple(task for task in configured if task in POOLING_TASKS)
    endpoint = POOLING_ENDPOINTS.get(kind)
    return selected or (endpoint.eval_tasks if endpoint else ())


def pooling_evaluation(
    settings: EvaluationSettings,
    kind: Modality,
    engine_args: object,
    *,
    reference_model: str,
) -> tuple[EvaluationSettings, "PoolingBackend"]:
    """Settings and backend for a pooling profile, which lm-eval cannot drive.

    Tasks named for lm-eval (the shipped gsm8k default, or CI's) are replaced by
    the modality's pooling tasks unless pooling tasks were asked for. The
    reference loads ``reference_model``, the profile's ``model_id``: the served
    name is an alias.
    """
    from aim_common.engine_args import ENGINE_ARG_TRUST_REMOTE_CODE, engine_arg_value, engine_flag_enabled

    try:
        max_model_len = int(engine_arg_value(engine_args, "max-model-len"))
    except (TypeError, ValueError):
        max_model_len = None
    trust_remote_code = settings.backend_args.get(BACKEND_ARG_TRUST_REMOTE_CODE)
    if trust_remote_code is None:
        trust_remote_code = engine_flag_enabled(engine_args, ENGINE_ARG_TRUST_REMOTE_CODE)
    backend = PoolingBackend(
        kind,
        reference_model=reference_model,
        max_model_len=max_model_len if max_model_len and max_model_len > 0 else None,
        trust_remote_code=bool(trust_remote_code),
    )
    settings = settings.model_copy(update={"backend": BACKEND_POOLING, "tasks": pooling_tasks(kind, settings.tasks)})
    return settings, backend


@dataclass
class _TaskOutcome:
    task: str
    dataset: str = ""
    metric: str = ""
    value: float | None = None
    num_samples: int = 0
    num_samples_available: int | None = None
    extra_metrics: dict[str, float] = field(default_factory=dict)
    skipped: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {key: value for key, value in self.__dict__.items() if value not in (None, {}, "")}


class PoolingBackend(EvaluationBackend):
    """Scores a served pooling model on public datasets and against a reference."""

    name = BACKEND_POOLING

    def __init__(
        self,
        kind: Modality,
        reference_model: str,
        *,
        max_model_len: int | None = None,
        trust_remote_code: bool = False,
    ) -> None:
        """
        Args:
            kind: Pooling modality of the served profile.
            reference_model: HF model id the reference and tokenizer load, which is
                the profile's ``model_id`` rather than the served name.
            max_model_len: The served limit; longer task inputs are truncated to it.
            trust_remote_code: Whether the reference may run code shipped with the model.
        """
        self.kind = Modality(kind)
        self.reference_model = reference_model
        self.max_model_len = max_model_len
        self.trust_remote_code = trust_remote_code

    def probe(self) -> BackendInfo:
        # torch is not among them: only the reference task needs it, and that task
        # is skipped without it (CI's evaluation runner installs no torch).
        missing = []
        for module in ("transformers", "datasets"):
            try:
                __import__(module)
            except ImportError:
                missing.append(module)
        if not pooling_tasks(self.kind, ()):
            return BackendInfo(name=self.name, available=False, detail=f"no pooling evaluation for {self.kind.value!r}")
        if missing:
            return BackendInfo(name=self.name, available=False, detail=f"missing modules: {', '.join(missing)}")
        import transformers

        return BackendInfo(name=self.name, available=True, version=f"transformers {transformers.__version__}")

    def run(self, settings: EvaluationSettings, *, env: Mapping[str, str], output_dir: Path) -> RawRun:
        client = _PoolingClient(settings)
        runners: dict[str, Callable[[_PoolingClient, EvaluationSettings], _TaskOutcome]] = {
            POOLING_TASK_REFERENCE: self._reference,
            POOLING_TASK_STSB: self._stsb,
            POOLING_TASK_MMLU_PRO_CATEGORY: self._mmlu_pro_category,
            POOLING_TASK_LETTUCEDETECT: self._lettucedetect,
        }
        outcomes = []
        for task in settings.tasks:
            logger.info("Pooling evaluation: %s", task)
            try:
                outcome = runners[task](client, settings)
            except Exception as error:
                logger.exception("Pooling task %s failed", task)
                outcome = _TaskOutcome(task=task, error=f"{type(error).__name__}: {error}")
            outcomes.append(outcome)

        document = {
            "backend": self.name,
            "kind": self.kind.value,
            "reference_model": self.reference_model,
            "tasks": [outcome.to_dict() for outcome in outcomes],
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / POOLING_DOCUMENT_FILENAME
        path.write_text(json.dumps(document, indent=2), encoding="utf-8")

        errors = [f"{outcome.task}: {outcome.error}" for outcome in outcomes if outcome.error]
        return RawRun(document=document, artifacts=(path,), failure_reason="; ".join(errors) or None)

    def parse(self, raw: RawRun) -> list[TaskScore]:
        outcomes = (_TaskOutcome(**task) for task in (raw.document or {}).get("tasks", []))
        return [
            TaskScore(
                task=outcome.task,
                dataset=outcome.dataset,
                metric=outcome.metric,
                value=outcome.value,
                num_samples=outcome.num_samples,
                num_samples_available=outcome.num_samples_available,
                higher_is_better=True,
                modality=self.modality,
                extra_metrics=outcome.extra_metrics,
                diagnostic=outcome.task == POOLING_TASK_REFERENCE,
            )
            for outcome in outcomes
            if outcome.value is not None
        ]

    # ------------------------------------------------------------------ #
    # Tasks
    # ------------------------------------------------------------------ #

    def _stsb(self, client: _PoolingClient, settings: EvaluationSettings) -> _TaskOutcome:
        outcome = _TaskOutcome(task=POOLING_TASK_STSB, dataset=f"{STSB_DATASET}/test", metric="cosine_spearman")
        if self.kind is not Modality.EMBED:
            outcome.skipped = f"needs an embedding model, not {self.kind}"
            return outcome
        rows = _load_rows(STSB_DATASET, "test")
        outcome.num_samples_available = len(rows)
        rows = _sample(rows, settings.limit)
        sentences = sorted({row["sentence1"] for row in rows} | {row["sentence2"] for row in rows})
        vectors = dict(zip(sentences, client.embed(sentences), strict=True))
        predicted = [_cosine(vectors[row["sentence1"]], vectors[row["sentence2"]]) for row in rows]
        outcome.value = spearman(predicted, [float(row["score"]) for row in rows])
        outcome.num_samples = len(rows)
        return outcome

    def _mmlu_pro_category(self, client: _PoolingClient, settings: EvaluationSettings) -> _TaskOutcome:
        outcome = _TaskOutcome(
            task=POOLING_TASK_MMLU_PRO_CATEGORY, dataset=f"{MMLU_PRO_DATASET}/test", metric="accuracy"
        )
        if self.kind is not Modality.CLASSIFY:
            outcome.skipped = f"needs a sequence classifier, not {self.kind}"
            return outcome
        labels = set(self._label_names().values())
        if labels != MMLU_PRO_CATEGORIES:
            outcome.skipped = f"model labels {sorted(labels)} are not MMLU-Pro's categories"
            return outcome
        rows = _load_rows(MMLU_PRO_DATASET, "test")
        outcome.num_samples_available = len(rows)
        rows = _sample(rows, settings.limit)
        predicted = client.classify([row["question"] for row in rows])
        gold = [row["category"] for row in rows]
        outcome.value = sum(p == g for p, g in zip(predicted, gold, strict=True)) / len(rows)
        outcome.extra_metrics = {"macro_f1": macro_f1(predicted, gold)}
        outcome.num_samples = len(rows)
        return outcome

    def _lettucedetect(self, client: _PoolingClient, settings: EvaluationSettings) -> _TaskOutcome:
        outcome = _TaskOutcome(
            task=POOLING_TASK_LETTUCEDETECT,
            dataset="+".join(f"{name}/test" for name in LETTUCEDETECT_DATASETS),
            metric="span_f1",
        )
        if self.kind is not Modality.TOKEN_CLASSIFY:
            outcome.skipped = f"needs a token classifier, not {self.kind}"
            return outcome
        rows = [row for name in LETTUCEDETECT_DATASETS for row in _load_rows(name, "test")]
        outcome.num_samples_available = len(rows)
        rows = _sample(rows, settings.limit)
        tokenizer = self._tokenizer()
        hallucinated = self._label_index("hallucinated", default=1)
        threshold = float(settings.backend_args.get("token_threshold", POOLING_TOKEN_THRESHOLD))

        encodings = [
            tokenizer(
                row["prompt"],
                row["answer"],
                truncation="only_first",
                max_length=self.max_model_len or POOLING_REFERENCE_MAX_TOKENS,
                return_offsets_mapping=True,
            )
            for row in rows
        ]
        probabilities = client.token_classify([encoding["input_ids"] for encoding in encodings])

        predicted_spans, gold_spans = [], []
        for row, encoding, token_probs in zip(rows, encodings, probabilities, strict=True):
            sequence_ids = encoding.sequence_ids()
            predicted: set[int] = set()
            for token, (start, end) in enumerate(encoding["offset_mapping"]):
                if sequence_ids[token] == 1 and token_probs[token][hallucinated] > threshold:
                    predicted.update(range(start, end))
            predicted_spans.append(predicted)
            gold_spans.append(_gold_characters(row["labels"]))

        scores = span_scores(predicted_spans, gold_spans)
        outcome.value = scores.pop("span_f1")
        outcome.extra_metrics = scores
        outcome.num_samples = len(rows)
        return outcome

    def _reference(self, client: _PoolingClient, settings: EvaluationSettings) -> _TaskOutcome:
        """Reference agreement; below ``backend_args.reference_threshold``, when set, the task fails."""
        outcome = self._reference_agreement(client, settings)
        threshold = settings.backend_args.get("reference_threshold")
        if threshold is not None and outcome.value is not None and outcome.value < float(threshold):
            outcome.error = f"{outcome.metric} {outcome.value:.4f} is below reference_threshold {float(threshold):g}"
        return outcome

    def _reference_agreement(self, client: _PoolingClient, settings: EvaluationSettings) -> _TaskOutcome:
        outcome = _TaskOutcome(task=POOLING_TASK_REFERENCE, dataset="fixed:aim-pooling-reference")
        inputs = self._reference_inputs(settings)
        try:
            reference = self._reference_outputs(inputs, settings)
        except ModuleNotFoundError as error:
            if error.name != "torch":
                raise
            outcome.skipped = "the HF reference needs torch, which this environment lacks"
            logger.warning("Reference check skipped: %s", outcome.skipped)
            return outcome
        outcome.num_samples = outcome.num_samples_available = len(inputs)

        if self.kind is Modality.EMBED:
            served = client.embed(inputs)
            cosines = [_cosine(got, ref) for got, ref in zip(served, reference, strict=True)]
            outcome.metric, outcome.value = "min_cosine", min(cosines)
            outcome.extra_metrics = {"mean_cosine": sum(cosines) / len(cosines)}
            return outcome

        if self.kind is Modality.CLASSIFY:
            probabilities = client.classify_probabilities(inputs)
            agree = [_argmax(got) == _argmax(ref) for got, ref in zip(probabilities, reference, strict=True)]
            outcome.metric, outcome.value = "argmax_agreement", sum(agree) / len(agree)
            outcome.extra_metrics = {"max_abs_prob_diff": _max_abs_diff(probabilities, reference)}
            return outcome

        token_probabilities = client.token_classify(inputs)
        agreement = [
            sum(_argmax(g) == _argmax(r) for g, r in zip(got, ref, strict=True)) / len(ref)
            for got, ref in zip(token_probabilities, reference, strict=True)
        ]
        outcome.metric, outcome.value = "min_token_label_agreement", min(agreement)
        outcome.extra_metrics = {"max_abs_prob_diff": _max_abs_diff(token_probabilities, reference)}
        return outcome

    # ------------------------------------------------------------------ #
    # Reference model
    # ------------------------------------------------------------------ #

    def _tokenizer(self) -> Any:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(self.reference_model, trust_remote_code=self.trust_remote_code)

    def _hf_config(self) -> Any:
        from transformers import AutoConfig

        return AutoConfig.from_pretrained(self.reference_model, trust_remote_code=self.trust_remote_code)

    def _label_names(self) -> dict[int, str]:
        return {int(index): str(label) for index, label in (self._hf_config().id2label or {}).items()}

    def _label_index(self, name: str, default: int) -> int:
        for index, label in self._label_names().items():
            if label.lower() == name:
                return index
        return default

    def _reference_inputs(self, settings: EvaluationSettings) -> list[list[int]]:
        """Fixed inputs as token IDs, capped at the reference and served limits."""
        tokenizer = self._tokenizer()
        cap = min(
            int(settings.backend_args.get("reference_max_tokens", POOLING_REFERENCE_MAX_TOKENS)),
            self.max_model_len or POOLING_REFERENCE_MAX_TOKENS,
        )
        if self.kind is Modality.TOKEN_CLASSIFY:
            return [
                tokenizer(prompt, answer, truncation="only_first", max_length=cap)["input_ids"]
                for prompt, answer in REFERENCE_PAIRS
            ]
        inputs = [tokenizer(text)["input_ids"] for text in REFERENCE_SENTENCES]
        prefix, suffix = _special_token_frame(tokenizer)
        body = tokenizer(REFERENCE_PARAGRAPH * 200, add_special_tokens=False)["input_ids"]
        for length in REFERENCE_LONG_LENGTHS:
            length = min(length, cap)
            inputs.append(prefix + body[: length - len(prefix) - len(suffix)] + suffix)
        return inputs

    def _reference_outputs(self, inputs: Sequence[Sequence[int]], settings: EvaluationSettings) -> list[Any]:
        import torch
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoModelForTokenClassification

        device = settings.backend_args.get("reference_device") or ("cuda" if torch.cuda.is_available() else "cpu")
        model_class = {
            Modality.EMBED: AutoModel,
            Modality.CLASSIFY: AutoModelForSequenceClassification,
            Modality.TOKEN_CLASSIFY: AutoModelForTokenClassification,
        }[self.kind]
        config = self._hf_config()
        if hasattr(config, "reference_compile"):
            config.reference_compile = False
        model = model_class.from_pretrained(
            self.reference_model,
            config=config,
            torch_dtype=torch.float32,
            attn_implementation="eager",
            trust_remote_code=self.trust_remote_code,
        )
        model = model.to(device).eval()
        mode, normalize = self._sentence_pooling() if self.kind is Modality.EMBED else ("", False)
        outputs: list[Any] = []
        try:
            with torch.no_grad():
                for ids in inputs:
                    input_ids = torch.tensor([list(ids)], device=device)
                    result = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids))
                    if self.kind is Modality.EMBED:
                        outputs.append(_pool(result.last_hidden_state[0], mode, normalize).tolist())
                    elif config.num_labels == 1:
                        outputs.append(torch.sigmoid(result.logits[0].float()).tolist())
                    else:
                        outputs.append(torch.softmax(result.logits[0].float(), dim=-1).tolist())
        finally:
            del model
            if device != "cpu":
                torch.cuda.empty_cache()
        return outputs

    def _sentence_pooling(self) -> tuple[str, bool]:
        """Pooling mode and normalization from the model's sentence-transformers config."""
        from huggingface_hub import hf_hub_download

        def read(filename: str) -> Any:
            return json.loads(Path(hf_hub_download(self.reference_model, filename)).read_text(encoding="utf-8"))

        try:
            modules = read("modules.json")
            pooling_path = next(m["path"] for m in modules if m["type"].endswith("Pooling"))
            pooling = read(f"{pooling_path}/config.json")
        except Exception as error:
            raise ValueError(f"{self.reference_model} has no sentence-transformers pooling config: {error}") from error
        mode = next(
            (
                name
                for name in ("cls_token", "mean_tokens", "max_tokens", "lasttoken")
                if pooling.get(f"pooling_mode_{name}")
            ),
            None,
        )
        if mode is None:
            raise ValueError(f"unsupported pooling config: {pooling}")
        return mode, any(m["type"].endswith("Normalize") for m in modules)


class _PoolingClient:
    """Concurrent requests to the served pooling endpoints."""

    def __init__(self, settings: EvaluationSettings) -> None:
        self.settings = settings

    def embed(self, inputs: Sequence[Any]) -> list[list[float]]:
        def call(batch: Sequence[Any]) -> list[list[float]]:
            body = self._post("/v1/embeddings", {"input": list(batch)})
            return [item["embedding"] for item in sorted(body["data"], key=lambda item: item["index"])]

        return self._batched(inputs, call)

    def classify(self, texts: Sequence[str]) -> list[str]:
        def call(batch: Sequence[str]) -> list[str]:
            return [item["label"] for item in self._post("/classify", {"input": list(batch)})["data"]]

        return self._batched(texts, call)

    def classify_probabilities(self, inputs: Sequence[Any]) -> list[list[float]]:
        def call(batch: Sequence[Any]) -> list[list[float]]:
            return [item["data"] for item in self._post("/pooling", {"input": list(batch)})["data"]]

        return self._batched(inputs, call)

    def token_classify(self, inputs: Sequence[Sequence[int]]) -> list[list[list[float]]]:
        def call(ids: Sequence[int]) -> list[list[float]]:
            body = self._post("/pooling", {"input": list(ids), "task": "token_classify"})
            return body["data"][0]["data"]

        with ThreadPoolExecutor(max_workers=self.settings.concurrency) as pool:
            return list(pool.map(call, inputs))

    def _batched(self, items: Sequence[Any], call: Callable[[Sequence[Any]], list[Any]]) -> list[Any]:
        batches = [items[i : i + POOLING_REQUEST_BATCH_SIZE] for i in range(0, len(items), POOLING_REQUEST_BATCH_SIZE)]
        with ThreadPoolExecutor(max_workers=self.settings.concurrency) as pool:
            return [item for batch in pool.map(call, batches) for item in batch]

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.settings.service_url}{path}"
        payload = {"model": self.settings.model, **payload}
        for attempt in range(self.settings.max_retries + 1):
            try:
                return request_json(url, payload, timeout=self.settings.request_timeout_seconds)
            except ServiceError:
                if attempt == self.settings.max_retries:
                    raise
                time.sleep(min(2**attempt, POOLING_RETRY_BACKOFF_CAP_SECONDS))
        raise AssertionError("unreachable")


# --------------------------------------------------------------------------- #
# Data and metrics
# --------------------------------------------------------------------------- #


def _load_rows(name: str, split: str) -> list[dict[str, Any]]:
    from datasets import load_dataset

    return list(load_dataset(name, split=split))


def _sample(rows: list[dict[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    """A seeded shuffle before the cap, since these datasets are stored grouped by label."""
    if not limit or limit >= len(rows):
        return rows
    return random.Random(POOLING_SAMPLE_SEED).sample(rows, limit)


def _gold_characters(labels: Any) -> set[int]:
    """Answer character offsets inside the labelled hallucination spans."""
    spans = ast.literal_eval(labels) if isinstance(labels, str) else labels
    return {offset for span in spans or () for offset in range(int(span["start"]), int(span["end"]))}


def _special_token_frame(tokenizer: Any) -> tuple[list[int], list[int]]:
    """Special tokens the tokenizer adds around a single sequence."""
    framed = tokenizer("hello world")["input_ids"]
    inner = tokenizer("hello world", add_special_tokens=False)["input_ids"]
    for start in range(len(framed) - len(inner) + 1):
        if framed[start : start + len(inner)] == inner:
            return framed[:start], framed[start + len(inner) :]
    raise ValueError("cannot locate the tokenizer's special-token frame")


def _pool(hidden: Any, mode: str, normalize: bool) -> Any:
    import torch

    if mode == "cls_token":
        vector = hidden[0]
    elif mode == "mean_tokens":
        vector = hidden.mean(dim=0)
    elif mode == "max_tokens":
        vector = hidden.max(dim=0).values
    else:
        vector = hidden[-1]
    return torch.nn.functional.normalize(vector, dim=-1) if normalize else vector


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    norm = math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))
    return dot / norm if norm else 0.0


def _argmax(values: Sequence[float]) -> int:
    return max(range(len(values)), key=values.__getitem__)


def _flatten(value: Any) -> Iterable[float]:
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _flatten(item)
    else:
        yield float(value)


def _max_abs_diff(served: Sequence[Any], reference: Sequence[Any]) -> float:
    return max(
        abs(a - b)
        for got, ref in zip(served, reference, strict=True)
        for a, b in zip(_flatten(got), _flatten(ref), strict=True)
    )


def _ranks(values: Sequence[float]) -> list[float]:
    """Ranks starting at 1, ties sharing their average rank."""
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        for position in range(start, end + 1):
            ranks[order[position]] = (start + end) / 2 + 1
        start = end + 1
    return ranks


def spearman(left: Sequence[float], right: Sequence[float]) -> float:
    """Spearman rank correlation, ties averaged."""
    x, y = _ranks(left), _ranks(right)
    mean_x, mean_y = sum(x) / len(x), sum(y) / len(y)
    covariance = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y, strict=True))
    spread = math.sqrt(sum((a - mean_x) ** 2 for a in x) * sum((b - mean_y) ** 2 for b in y))
    return covariance / spread if spread else 0.0


def macro_f1(predicted: Sequence[str], gold: Sequence[str]) -> float:
    """Unweighted mean F1 over every label in the gold or the predicted labels."""
    scores = []
    for label in sorted(set(gold) | set(predicted)):
        tp = sum(p == label and g == label for p, g in zip(predicted, gold, strict=True))
        fp = sum(p == label and g != label for p, g in zip(predicted, gold, strict=True))
        fn = sum(p != label and g == label for p, g in zip(predicted, gold, strict=True))
        scores.append(_f1(tp, fp, fn))
    return sum(scores) / len(scores)


def span_scores(predicted: Sequence[set[int]], gold: Sequence[set[int]]) -> dict[str, float]:
    """Character-overlap span precision/recall/F1, micro over answers, and example F1.

    Example F1 treats an answer as positive when it has any hallucinated character,
    which is how the LettuceDetect and Vela Halu cards report it.
    """
    overlap = sum(len(p & g) for p, g in zip(predicted, gold, strict=True))
    predicted_chars, gold_chars = sum(map(len, predicted)), sum(map(len, gold))
    tp = sum(bool(p) and bool(g) for p, g in zip(predicted, gold, strict=True))
    fp = sum(bool(p) and not g for p, g in zip(predicted, gold, strict=True))
    fn = sum(not p and bool(g) for p, g in zip(predicted, gold, strict=True))
    return {
        "span_f1": _f1(overlap, predicted_chars - overlap, gold_chars - overlap),
        "span_precision": overlap / predicted_chars if predicted_chars else 0.0,
        "span_recall": overlap / gold_chars if gold_chars else 0.0,
        "example_f1": _f1(tp, fp, fn),
    }


def _f1(tp: int, fp: int, fn: int) -> float:
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0
