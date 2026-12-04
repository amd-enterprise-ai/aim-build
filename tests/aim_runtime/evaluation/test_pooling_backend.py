# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""
Tests for the pooling evaluation backend.

The served endpoint, the datasets, the tokenizer and the reference model are all
faked: these tests cover task selection, the metric arithmetic, and how task
outcomes become a results document and task scores.
"""

import math
import sys
from types import SimpleNamespace

import pytest

from aim_runtime.evaluation.backends import pooling
from aim_runtime.evaluation.backends.pooling import (
    PoolingBackend,
    _gold_characters,
    _PoolingClient,
    macro_f1,
    pooling_tasks,
    span_scores,
    spearman,
)
from aim_runtime.evaluation.settings import EvaluationSettings


@pytest.fixture
def settings(tmp_path):
    def build(*tasks, **fields):
        return EvaluationSettings(
            model="served", service_url="http://svc:8000", output_dir=tmp_path, tasks=tasks or ("gsm8k",), **fields
        )

    return build


class CharTokenizer:
    """One token per character, with [CLS]/[SEP] frames, like a pair tokenizer."""

    CLS, SEP = 1, 2

    def __call__(self, text, text_pair=None, **kwargs):
        ids, offsets, sequence = [self.CLS], [(0, 0)], [None]
        for index, part in enumerate((text, text_pair) if text_pair is not None else (text,)):
            ids += [ord(char) for char in part] + [self.SEP]
            offsets += [(i, i + 1) for i in range(len(part))] + [(0, 0)]
            sequence += [index] * len(part) + [None]
        return _Encoding({"input_ids": ids, "offset_mapping": offsets}, sequence)


class _Encoding(dict):
    def __init__(self, values, sequence):
        super().__init__(values)
        self._sequence = sequence

    def sequence_ids(self):
        return self._sequence


# --------------------------------------------------------------------------- #
# Task selection and metrics
# --------------------------------------------------------------------------- #


def test_lm_eval_tasks_are_replaced_by_the_modality_defaults():
    assert pooling_tasks("embed", ("gsm8k",)) == ("stsb", "reference")
    assert pooling_tasks("token-classify", ()) == ("lettucedetect", "reference")


def test_configured_pooling_tasks_are_kept_in_order():
    assert pooling_tasks("classify", ("reference", "gsm8k", "mmlu_pro_category")) == ("reference", "mmlu_pro_category")


def test_rerank_has_no_default_tasks():
    assert pooling_tasks("rerank", ("gsm8k",)) == ()


def test_a_misspelled_pooling_task_is_warned_about(caplog):
    with caplog.at_level("INFO", logger="aim_runtime.evaluation.backends.pooling"):
        assert pooling_tasks("embed", ("stbs", "gsm8k")) == ("stsb", "reference")

    levels = {record.getMessage(): record.levelname for record in caplog.records}
    assert levels["Ignoring evaluation task 'stbs', which is not a pooling task: did you mean 'stsb'?"] == "WARNING"
    assert levels["Ignoring evaluation task 'gsm8k', which is not a pooling task"] == "INFO"


def test_spearman_is_one_for_a_monotone_relation_and_averages_ties():
    assert spearman([1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 400.0]) == pytest.approx(1.0)
    assert spearman([1.0, 1.0, 2.0], [1.0, 2.0, 3.0]) == pytest.approx(math.sqrt(3) / 2)


def test_macro_f1_averages_per_label_f1():
    assert macro_f1(["a", "a", "b", "b"], ["a", "b", "b", "b"]) == pytest.approx((2 / 3 + 0.8) / 2)


def test_macro_f1_counts_a_label_only_the_predictions_use():
    assert macro_f1(["law", "math"], ["law", "law"]) == pytest.approx((2 / 3 + 0.0) / 2)


def test_span_scores_count_character_overlap_and_examples():
    scores = span_scores([{0, 1, 2, 3}, set(), {5}], [{2, 3, 4, 5}, set(), set()])

    assert scores["span_precision"] == pytest.approx(2 / 5)
    assert scores["span_recall"] == pytest.approx(2 / 4)
    assert scores["span_f1"] == pytest.approx(2 * 2 / (2 * 2 + 3 + 2))
    assert scores["example_f1"] == pytest.approx(2 / 3)


def test_gold_characters_accept_the_dataset_repr_and_parsed_lists():
    repr_labels = "[{'category': 'contradiction', 'end': 5, 'label': 'contradiction', 'start': 2}]"

    assert _gold_characters(repr_labels) == {2, 3, 4}
    assert _gold_characters([{"start": 0, "end": 2}]) == {0, 1}
    assert _gold_characters("[]") == set()


# --------------------------------------------------------------------------- #
# Tasks through run() and parse()
# --------------------------------------------------------------------------- #


def run(backend, settings, monkeypatch, rows=None, **client):
    if rows is not None:
        monkeypatch.setattr(pooling, "_load_rows", lambda name, split: rows[name])
    for method, fake in client.items():
        monkeypatch.setattr(_PoolingClient, method, fake)
    raw = backend.run(settings, env={}, output_dir=settings.output_dir)
    return raw, backend.parse(raw)


def test_stsb_correlates_served_cosines_with_gold_scores(settings, monkeypatch):
    rows = {pooling.STSB_DATASET: [{"sentence1": f"a{s}", "sentence2": f"b{s}", "score": s} for s in (0, 2, 5)]}

    def embed(self, sentences):
        # b{s} turns away from a{s} as the gold similarity s falls.
        return [
            [1.0, 0.0] if t[0] == "a" else [math.cos(1 - int(t[1:]) / 5), math.sin(1 - int(t[1:]) / 5)]
            for t in sentences
        ]

    raw, scores = run(PoolingBackend("embed", "org/emb"), settings("stsb"), monkeypatch, rows, embed=embed)

    assert raw.failure_reason is None
    assert (scores[0].task, scores[0].metric, scores[0].modality) == ("stsb", "cosine_spearman", "text")
    assert not scores[0].diagnostic
    assert scores[0].value == pytest.approx(1.0)
    assert scores[0].num_samples == scores[0].num_samples_available == 3


def test_stsb_limit_scores_a_seeded_sample_not_the_head_of_the_split(settings, monkeypatch):
    split = [{"sentence1": f"a{i}", "sentence2": f"b{i}", "score": i % 5} for i in range(40)]
    embedded = []

    def embed(self, sentences):
        embedded.extend(sentences)
        return [[1.0, float(len(t))] for t in sentences]

    raw, _ = run(
        PoolingBackend("embed", "org/emb"),
        settings("stsb", limit=5),
        monkeypatch,
        {pooling.STSB_DATASET: split},
        embed=embed,
    )

    sampled = pooling._sample(split, 5)
    assert sampled != split[:5]
    assert set(embedded) == {row["sentence1"] for row in sampled} | {row["sentence2"] for row in sampled}
    assert (raw.document["tasks"][0]["num_samples"], raw.document["tasks"][0]["num_samples_available"]) == (5, 40)


def test_mmlu_pro_is_skipped_for_a_classifier_with_other_labels(settings, monkeypatch):
    monkeypatch.setattr(PoolingBackend, "_label_names", lambda self: {0: "positive", 1: "negative"})

    def no_download(name, split):
        raise AssertionError("the labels are checked before the dataset is downloaded")

    monkeypatch.setattr(pooling, "_load_rows", no_download)

    raw, scores = run(PoolingBackend("classify", "org/cls"), settings("mmlu_pro_category"), monkeypatch)

    assert raw.failure_reason is None
    assert scores == []
    assert "not MMLU-Pro's categories" in raw.document["tasks"][0]["skipped"]


def test_mmlu_pro_scores_accuracy_and_macro_f1(settings, monkeypatch):
    rows = {
        pooling.MMLU_PRO_DATASET: [
            {"question": "q1", "category": "law"},
            {"question": "q2", "category": "math"},
            {"question": "q3", "category": "math"},
            {"question": "q4", "category": "law"},
        ]
    }
    monkeypatch.setattr(
        PoolingBackend, "_label_names", lambda self: dict(enumerate(sorted(pooling.MMLU_PRO_CATEGORIES)))
    )

    def classify(self, texts):
        return ["law", "math", "law", "law"]

    _, scores = run(
        PoolingBackend("classify", "org/cls"), settings("mmlu_pro_category"), monkeypatch, rows, classify=classify
    )

    assert scores[0].value == pytest.approx(0.75)
    assert scores[0].extra_metrics["macro_f1"] == pytest.approx((0.8 + 2 / 3) / 2)


def test_lettucedetect_maps_flagged_answer_tokens_to_character_spans(settings, monkeypatch):
    answer = "Paris is in Spain."
    rows = {
        name: ([{"prompt": "ctx", "answer": answer, "labels": "[{'start': 12, 'end': 17}]"}] if index == 0 else [])
        for index, name in enumerate(pooling.LETTUCEDETECT_DATASETS)
    }
    monkeypatch.setattr(PoolingBackend, "_tokenizer", lambda self: CharTokenizer())
    monkeypatch.setattr(PoolingBackend, "_label_names", lambda self: {0: "supported", 1: "hallucinated"})
    # [CLS] + "ctx" + [SEP] put answer character i at token 5 + i; "Spain" is characters 12-16.
    flagged = range(5 + 12, 5 + 17)

    def token_classify(self, inputs):
        return [[[0.1, 0.9] if token in flagged else [0.9, 0.1] for token in range(len(ids))] for ids in inputs]

    _, scores = run(
        PoolingBackend("token-classify", "org/halu", max_model_len=8192),
        settings("lettucedetect"),
        monkeypatch,
        rows,
        token_classify=token_classify,
    )

    assert scores[0].metric == "span_f1"
    assert scores[0].value == pytest.approx(1.0)
    assert scores[0].extra_metrics["example_f1"] == pytest.approx(1.0)


def test_reference_reports_the_worst_cosine(settings, monkeypatch):
    monkeypatch.setattr(PoolingBackend, "_reference_inputs", lambda self, s: [[1, 2], [3]])
    monkeypatch.setattr(PoolingBackend, "_reference_outputs", lambda self, inputs, s: [[1.0, 0.0], [1.0, 0.0]])

    def embed(self, inputs):
        return [[1.0, 0.0], [0.6, 0.8]]

    _, scores = run(PoolingBackend("embed", "org/emb"), settings("reference"), monkeypatch, embed=embed)

    assert (scores[0].metric, scores[0].value) == ("min_cosine", pytest.approx(0.6))
    assert scores[0].extra_metrics["mean_cosine"] == pytest.approx(0.8)
    assert scores[0].diagnostic, "agreement with the reference is never the headline accuracy"


def test_reference_token_agreement_and_probability_gap(settings, monkeypatch):
    monkeypatch.setattr(PoolingBackend, "_reference_inputs", lambda self, s: [[1, 2]])
    monkeypatch.setattr(PoolingBackend, "_reference_outputs", lambda self, inputs, s: [[[0.9, 0.1], [0.2, 0.8]]])

    def token_classify(self, inputs):
        return [[[0.8, 0.2], [0.6, 0.4]]]

    _, scores = run(
        PoolingBackend("token-classify", "org/halu"), settings("reference"), monkeypatch, token_classify=token_classify
    )

    assert (scores[0].metric, scores[0].value) == ("min_token_label_agreement", pytest.approx(0.5))
    assert scores[0].extra_metrics["max_abs_prob_diff"] == pytest.approx(0.4)


@pytest.mark.parametrize(("threshold", "failure"), [(None, None), (0.5, None), (0.9, "below reference_threshold 0.9")])
def test_reference_fails_only_below_its_threshold(settings, monkeypatch, threshold, failure):
    monkeypatch.setattr(PoolingBackend, "_reference_inputs", lambda self, s: [[1, 2], [3]])
    monkeypatch.setattr(PoolingBackend, "_reference_outputs", lambda self, inputs, s: [[1.0, 0.0], [1.0, 0.0]])
    backend_args = {} if threshold is None else {"reference_threshold": threshold}

    raw, scores = run(
        PoolingBackend("embed", "org/emb"),
        settings("reference", backend_args=backend_args),
        monkeypatch,
        embed=lambda self, inputs: [[1.0, 0.0], [0.6, 0.8]],
    )

    assert scores[0].value == pytest.approx(0.6), "the score is recorded either way"
    if failure is None:
        assert raw.failure_reason is None
    else:
        assert failure in raw.failure_reason


def test_requests_back_off_between_retries(settings, monkeypatch):
    calls, sleeps = [], []

    def flaky(url, payload, timeout):
        calls.append(url)
        if len(calls) < 3:
            raise pooling.ServiceError("busy")
        return {"ok": True}

    monkeypatch.setattr(pooling, "request_json", flaky)
    monkeypatch.setattr(pooling.time, "sleep", sleeps.append)

    assert _PoolingClient(settings("stsb", max_retries=3))._post("/v1/embeddings", {}) == {"ok": True}
    assert sleeps == [1, 2]


def test_a_failing_task_fails_the_run_and_keeps_the_other_scores(settings, monkeypatch):
    monkeypatch.setattr(PoolingBackend, "_reference_inputs", lambda self, s: [[1]])
    monkeypatch.setattr(PoolingBackend, "_reference_outputs", lambda self, inputs, s: [[1.0, 0.0]])

    def broken(name, split):
        raise ConnectionError("hub unreachable")

    monkeypatch.setattr(pooling, "_load_rows", broken)

    raw, scores = run(
        PoolingBackend("embed", "org/emb"),
        settings("stsb", "reference"),
        monkeypatch,
        embed=lambda self, inputs: [[1.0, 0.0]],
    )

    assert "stsb: ConnectionError: hub unreachable" in raw.failure_reason
    assert [score.task for score in scores] == ["reference"]
    assert (settings().output_dir / "pooling_results.json").exists()


def test_without_torch_the_reference_is_skipped_and_the_run_still_passes(settings, monkeypatch, caplog):
    """CI's evaluation runner has transformers and datasets but no torch."""
    monkeypatch.setattr(PoolingBackend, "_reference_inputs", lambda self, s: [[1]])

    def no_torch(self, inputs, s):
        raise ModuleNotFoundError("No module named 'torch'", name="torch")

    monkeypatch.setattr(PoolingBackend, "_reference_outputs", no_torch)

    with caplog.at_level("WARNING", logger="aim_runtime.evaluation.backends.pooling"):
        raw, scores = run(PoolingBackend("embed", "org/emb"), settings("reference"), monkeypatch)

    assert raw.failure_reason is None
    assert scores == []
    assert "torch" in raw.document["tasks"][0]["skipped"]
    assert any("Reference check skipped" in r.getMessage() for r in caplog.records), "the skip is visible in CI"


def test_probe_needs_no_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(__version__="5.0.0"))
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "torch", None)

    assert PoolingBackend("embed", "org/emb").probe().available


def test_probe_rejects_a_modality_it_cannot_evaluate():
    info = PoolingBackend("rerank", "org/rr").probe()

    assert not info.available
    assert "rerank" in info.detail


@pytest.mark.parametrize(("backend_args", "expected"), [({}, True), ({"trust_remote_code": False}, False)])
def test_pooling_evaluation_honours_the_resolved_trust_setting(settings, backend_args, expected):
    resolved = settings("gsm8k").model_copy(update={"backend_args": backend_args})

    _, backend = pooling.pooling_evaluation(
        resolved, "embed", {"runner": "pooling", "trust-remote-code": None}, reference_model="org/emb"
    )

    assert backend.trust_remote_code is expected


def test_pooling_evaluation_swaps_in_the_backend_and_the_modality_tasks(settings):
    engine_args = {"runner": "pooling", "pooler-config": {"task": "token_classify"}, "max-model-len": 8192}

    resolved, backend = pooling.pooling_evaluation(
        settings("gsm8k"), "token-classify", engine_args, reference_model="org/halu"
    )

    assert resolved.backend == "pooling"
    assert resolved.tasks == ("lettucedetect", "reference")
    assert (backend.kind, backend.reference_model, backend.max_model_len) == ("token-classify", "org/halu", 8192)
