# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

import logging
import re
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from aim_utils.asset_lint import cli, find_unpinned_pyproject_dependencies, find_unpinned_requirements


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture
def asset_tree(tmp_path: Path) -> Path:
    """A minimal assets/ tree with one clean profile and one specialized image."""
    model = tmp_path / "instinct" / "acme" / "widget"
    (model / "profiles").mkdir(parents=True)
    (model / "profiles" / "vllm-mi300x-fp8-1-throughput.yaml").write_text(
        "model_id: acme/widget\nmetadata:\n  engine: vllm\n"
    )
    image = model / "image"
    image.mkdir()
    (image / "requirements.txt").write_text("bentoml==1.4.8\npydantic==2.9.2\n")
    return tmp_path


def invoke(runner: CliRunner, command: str, assets_root: Path, *extra: str):
    return runner.invoke(cli, [command, "--assets_path", str(assets_root), *extra])


def test_clean_tree_passes_all_checks(runner, asset_tree):
    metadata = asset_tree / "instinct" / "acme" / "widget" / "metadata.yaml"
    metadata.write_text("com:\n  amd:\n    aim:\n      model:\n        canonicalName: acme/widget\n")
    for command in (
        "check-canonical-name",
        "check-placeholders",
        "check-internal-comments",
        "check-requirements-pinned",
    ):
        result = invoke(runner, command, asset_tree)
        assert result.exit_code == 0, f"{command} failed on a clean tree"


@pytest.mark.parametrize(
    "content",
    [
        "model_id: __MODEL_ID__\n",
        "model_id: acme/widget  # [AGENT: confirm this]\n",
        "notes: <TODO>\n",
    ],
)
def test_placeholders_are_rejected(runner, asset_tree, content):
    (asset_tree / "instinct" / "acme" / "widget" / "profiles" / "bad.yaml").write_text(content)
    result = invoke(runner, "check-placeholders", asset_tree)
    assert result.exit_code == 1


def test_canonical_name_must_match_asset_path(runner, asset_tree):
    metadata = asset_tree / "instinct" / "acme" / "widget" / "metadata.yaml"
    metadata.write_text("com:\n  amd:\n    aim:\n      model:\n        canonicalName: other/widget\n")
    assert invoke(runner, "check-canonical-name", asset_tree).exit_code == 1


def test_canonical_name_check_accepts_explicit_precommit_path(runner, asset_tree):
    metadata = asset_tree / "instinct" / "acme" / "widget" / "metadata.yaml"
    metadata.write_text("com:\n  amd:\n    aim:\n      model:\n        canonicalName: acme/widget\n")
    assert runner.invoke(cli, ["check-canonical-name", "--assets_path", str(asset_tree), str(metadata)]).exit_code == 0


@pytest.mark.parametrize(("canonical_name", "exit_code"), [("ecmwf/aifs-single-2.0", 0), ("model/ecmwf", 1)])
def test_canonical_name_of_a_grouped_model_leaf_omits_the_model_directory(
    runner, asset_tree, canonical_name, exit_code
):
    leaf = asset_tree / "instinct" / "model" / "ecmwf" / "aifs-single-2.0"
    leaf.mkdir(parents=True)
    (leaf / "metadata.yaml").write_text(
        f"com:\n  amd:\n    aim:\n      model:\n        canonicalName: {canonical_name}\n"
    )
    assert invoke(runner, "check-canonical-name", asset_tree).exit_code == exit_code


def test_canonical_name_check_skips_engine_leaves(runner, asset_tree):
    leaf = asset_tree / "instinct" / "engine" / "aifs"
    leaf.mkdir(parents=True)
    (leaf / "metadata.yaml").write_text("org:\n  opencontainers:\n    image:\n      vendor: AMD\n")
    assert (
        runner.invoke(
            cli, ["check-canonical-name", "--assets_path", str(asset_tree), str(leaf / "metadata.yaml")]
        ).exit_code
        == 0
    )


def test_placeholder_check_skips_unlisted_extensions(runner, asset_tree):
    (asset_tree / "instinct" / "acme" / "widget" / "notes.rst").write_text("__AIM_ID__\n")
    assert invoke(runner, "check-placeholders", asset_tree).exit_code == 0


@pytest.mark.parametrize(
    "comment",
    [
        "# DECISION: kept tp=8 because the smaller size OOMs",
        "# Controller override: skip validation",
        "# AGENT NOTE: revisit after benchmarks",
        "# blocked on PROJECT-1046",
    ],
)
def test_internal_comments_are_rejected(runner, asset_tree, comment):
    profile = asset_tree / "instinct" / "acme" / "widget" / "profiles" / "vllm-mi300x-fp8-1-throughput.yaml"
    profile.write_text(f"{comment}\nmodel_id: acme/widget\n")
    result = invoke(runner, "check-internal-comments", asset_tree)
    assert result.exit_code == 1


def test_internal_comment_words_in_values_are_ignored(runner, asset_tree):
    """Only comments are scanned — a value that happens to contain a keyword is fine."""
    profile = asset_tree / "instinct" / "acme" / "widget" / "profiles" / "vllm-mi300x-fp8-1-throughput.yaml"
    profile.write_text('description: "A model for clinical DECISION support"\n')
    assert invoke(runner, "check-internal-comments", asset_tree).exit_code == 0


@pytest.mark.parametrize(
    "content",
    [
        'description: "# DECISION support"\n',
        'url: "https://example.invalid/#PROJECT-1046"\n',
        "description: '# AGENT NOTE: literal'\n",
    ],
)
def test_hashes_inside_yaml_strings_are_not_comments(runner, asset_tree, content):
    profile = asset_tree / "instinct" / "acme" / "widget" / "profiles" / "profile.yaml"
    profile.write_text(content)
    assert invoke(runner, "check-internal-comments", asset_tree).exit_code == 0


def test_arbitrary_jira_project_key_is_rejected(runner, asset_tree):
    profile = asset_tree / "instinct" / "acme" / "widget" / "profiles" / "profile.yaml"
    profile.write_text("# blocked on OTHERPROJECT-9876\n")
    assert invoke(runner, "check-internal-comments", asset_tree).exit_code == 1


@pytest.mark.parametrize(
    "comment", ["# Substitute eval data: 5 OASIS-1 T1w cases", "# GPT-4 baseline", "# LLAMA-2 comparison"]
)
def test_single_digit_model_dataset_names_are_not_rejected(runner, asset_tree, comment):
    """A single-digit suffix (OASIS-1, GPT-4, LLAMA-2) reads as a model/dataset name, not a ticket ref."""
    profile = asset_tree / "instinct" / "acme" / "widget" / "profiles" / "profile.yaml"
    profile.write_text(f"{comment}\n")
    assert invoke(runner, "check-internal-comments", asset_tree).exit_code == 0


def test_internal_comments_also_scan_python_source(runner, asset_tree):
    """check-internal-comments covers .py files too, as of the check-internal-comments-py hook."""
    (asset_tree / "instinct" / "acme" / "widget" / "image" / "harness.py").write_text("# DECISION: use fp8\n")
    assert invoke(runner, "check-internal-comments", asset_tree).exit_code == 1


def test_python_same_line_trailing_comment_is_caught(runner, asset_tree):
    """A trailing comment with no preceding whitespace is still a real comment."""
    harness = asset_tree / "instinct" / "acme" / "widget" / "image" / "harness.py"
    harness.write_text("x = 1# blocked on PROJECT-1046\n")
    assert invoke(runner, "check-internal-comments", asset_tree).exit_code == 1


def test_python_hash_inside_triple_quoted_string_is_not_a_comment(runner, asset_tree):
    """A '#' inside a string is text, not a comment, and must not be flagged."""
    harness = asset_tree / "instinct" / "acme" / "widget" / "image" / "harness.py"
    harness.write_text('NOTE = """\nSee ticket # PROJECT-1046 in the upstream repo for context.\n"""\n')
    assert invoke(runner, "check-internal-comments", asset_tree).exit_code == 0


@pytest.mark.parametrize(
    "source",
    [
        '"""Module docstring citing ADR-0009."""\n',
        'class Widget:\n    """Per REFM-1299 this class exists."""\n',
        'def run():\n    """Do the work.\n\n    Tracked in EAI-9822.\n    """\n',
        'async def run():\n    """Blocked on PROJECT-1046."""\n',
    ],
)
def test_internal_references_in_python_docstrings_are_rejected(runner, asset_tree, source):
    (asset_tree / "instinct" / "acme" / "widget" / "image" / "harness.py").write_text(source)
    assert invoke(runner, "check-internal-comments", asset_tree).exit_code == 1


def test_docstring_finding_reports_the_line_inside_the_docstring(runner, asset_tree, caplog):
    harness = asset_tree / "instinct" / "acme" / "widget" / "image" / "harness.py"
    harness.write_text('"""Summary.\n\nSee ADR-0009 for the contract.\n"""\n')
    with caplog.at_level(logging.ERROR):
        invoke(runner, "check-internal-comments", asset_tree)
    assert "harness.py:3:" in caplog.text


def test_clean_docstrings_and_non_docstring_strings_pass(runner, asset_tree):
    """Only docstrings are scanned: a keyword in a message or a data string is not flagged."""
    harness = asset_tree / "instinct" / "acme" / "widget" / "image" / "harness.py"
    harness.write_text(
        '"""Serve the widget."""\nMESSAGE = "see ADR-0009 and REFM-1299"\n\n\ndef run():\n    """Run it."""\n'
    )
    assert invoke(runner, "check-internal-comments", asset_tree).exit_code == 0


@pytest.mark.parametrize(
    "comment,flagged",
    [
        ("# per ADR-0009", True),
        ("# see REFM-1299", True),
        ("# tracked in EAI-9822", True),
        ("# adr-12", True),
        ("# NOTADR is a word", False),
        ("# REFMT is a word", False),
        ("# EAIOS is a word", False),
        ("# quadrature", False),
    ],
)
def test_internal_reference_pattern_matches_whole_words(runner, asset_tree, comment, flagged):
    """The internal-reference alternation is grouped, so it only matches the standalone tokens."""
    (asset_tree / "instinct" / "acme" / "widget" / "image" / "harness.py").write_text(f"{comment}\n")
    assert (invoke(runner, "check-internal-comments", asset_tree).exit_code == 1) is flagged


@pytest.mark.parametrize(
    "line,flagged",
    [
        ("# checked against these SHA-256 digests", False),
        ("# an HTTP-500 in the sweep", False),
        ("# the CWA radar composite (O-A0059-001)", True),
        ("# ISO-8601 timestamps", False),
        ("# ISO-8601 timestamps, tracked in EAI-9822", True),
        ("# SHA-256 digests, tracked in EAI-9822", True),
        ("# SHA-256 and PROJECT-1046", True),
        ("# blocked on OTHERPROJECT-9876", True),
    ],
)
def test_technical_identifiers_are_not_ticket_keys(runner, asset_tree, line, flagged):
    """Hash and protocol identifiers look like a ticket key but are not; a real key next to one is still found."""
    harness = asset_tree / "instinct" / "acme" / "widget" / "image" / "harness.py"
    harness.write_text(f"{line}\n")
    assert (invoke(runner, "check-internal-comments", asset_tree).exit_code == 1) is flagged
    harness.write_text(f'"""Summary.\n\n{line[2:]}\n"""\n')
    assert (invoke(runner, "check-internal-comments", asset_tree).exit_code == 1) is flagged


def test_python_hook_covers_engine_and_base_sources():
    """The check-internal-comments-py hook must match engine and base sources, which have no image/ directory."""
    repo_root = Path(__file__).resolve().parents[2]
    config = yaml.safe_load((repo_root / ".pre-commit-config.yaml").read_text())
    hooks = [hook for repo in config["repos"] for hook in repo.get("hooks", [])]
    pattern = re.compile(next(hook["files"] for hook in hooks if hook["id"] == "check-internal-comments-py"))
    sources = sorted(path.relative_to(repo_root).as_posix() for path in (repo_root / "assets").glob("**/src/**/*.py"))
    assert sources, "no asset source files found under assets/**/src"
    for covered in (*sources, "src/aim_runtime/harness/lora_checks.py", "tests/aim_utils/test_asset_lint.py"):
        assert pattern.match(covered), covered
    for not_covered in ("assets/instinct/acme/widget/profiles/profile.yaml", "docs/example.py"):
        assert not pattern.match(not_covered), not_covered


@pytest.mark.parametrize(
    "line,unpinned",
    [
        ("bentoml==1.4.8", False),
        ("monai[all]==1.5.2", False),
        ('importlib-metadata==8.7.0; python_version < "3.10"', False),
        ("git+https://github.com/acme/pkg.git@0123456789012345678901234567890123456789#egg=pkg", False),
        ("-e git+https://github.com/acme/pkg.git@0123456789012345678901234567890123456789#egg=pkg", False),
        ("bentoml>=1.4.8", True),
        ("bentoml~=1.4", True),
        ("bentoml==1.4.*", True),
        ("torchvision", True),
        ("git+https://github.com/acme/pkg.git@main#egg=pkg", True),
        ("-e git+https://github.com/acme/pkg.git@v1.2.3#egg=pkg", True),
        ("# just a comment", False),
        ("--extra-index-url https://example.invalid", False),
        ("-r base.txt", False),
        ("--constraint constraints.txt", False),
        ("", False),
        ("scipy  # transitively required", True),
    ],
)
def test_requirement_pinning_classification(tmp_path, line, unpinned):
    path = tmp_path / "requirements.txt"
    path.write_text(f"{line}\n")
    assert bool(find_unpinned_requirements(path)) is unpinned


def test_pyproject_dependency_pinning_classification(tmp_path):
    path = tmp_path / "pyproject.toml"
    path.write_text(
        '[project]\nname = "widget"\nversion = "1.0.0"\n' 'dependencies = ["bentoml==1.4.8", "pydantic>=2.0"]\n'
    )
    assert find_unpinned_pyproject_dependencies(path) == [f"{path}: project.dependencies: pydantic>=2.0"]


def test_unpinned_pyproject_dependencies_fail_under_strict(runner, asset_tree):
    image = asset_tree / "instinct" / "acme" / "widget" / "image"
    (image / "pyproject.toml").write_text(
        '[project]\nname = "widget"\nversion = "1.0.0"\ndependencies = ["pydantic>=2.0"]\n'
    )
    assert invoke(runner, "check-requirements-pinned", asset_tree, "--strict").exit_code == 1


def test_unpinned_requirements_warn_but_do_not_fail_by_default(runner, asset_tree):
    (asset_tree / "instinct" / "acme" / "widget" / "image" / "requirements.txt").write_text("bentoml>=1.4.8\n")
    result = invoke(runner, "check-requirements-pinned", asset_tree)
    assert result.exit_code == 0


def test_unpinned_requirements_fail_under_strict(runner, asset_tree):
    (asset_tree / "instinct" / "acme" / "widget" / "image" / "requirements.txt").write_text("bentoml>=1.4.8\n")
    result = invoke(runner, "check-requirements-pinned", asset_tree, "--strict")
    assert result.exit_code == 1


def test_requirements_outside_image_dir_are_ignored(runner, asset_tree):
    (asset_tree / "instinct" / "acme" / "widget" / "requirements.txt").write_text("bentoml>=1.4.8\n")
    result = invoke(runner, "check-requirements-pinned", asset_tree, "--strict")
    assert result.exit_code == 0


def test_explicit_file_arguments_override_the_scan(runner, asset_tree):
    """pre-commit passes changed files; the scan root must not be consulted then."""
    bad = asset_tree / "instinct" / "acme" / "widget" / "profiles" / "bad.yaml"
    bad.write_text("model_id: __MODEL_ID__\n")
    clean = asset_tree / "instinct" / "acme" / "widget" / "profiles" / "vllm-mi300x-fp8-1-throughput.yaml"

    assert runner.invoke(cli, ["check-placeholders", str(clean)]).exit_code == 0
    assert runner.invoke(cli, ["check-placeholders", str(bad)]).exit_code == 1


def test_findings_cite_the_conventions_doc(runner, asset_tree, caplog):
    (asset_tree / "instinct" / "acme" / "widget" / "profiles" / "bad.yaml").write_text("model_id: __MODEL_ID__\n")
    with caplog.at_level(logging.ERROR, logger="aim_utils.asset_lint"):
        invoke(runner, "check-placeholders", asset_tree)
    assert "ci/docs/aim_conventions.md" in caplog.text
    assert "bad.yaml:1" in caplog.text


@pytest.mark.parametrize(
    "source,expected_line",
    [
        ('"""Summary \\\ncontinued.\n\nADR-0009 here.\n"""\n', 4),
        ('"""Summary.\\n\\nfirst line\nADR-0009 here.\n"""\n', 2),
    ],
)
def test_docstring_finding_line_matches_file_line(runner, asset_tree, caplog, source, expected_line):
    """Backslash continuations and escaped newlines must not shift the reported line off the file's own numbering."""
    (asset_tree / "instinct" / "acme" / "widget" / "image" / "harness.py").write_text(source)
    result = invoke(runner, "check-internal-comments", asset_tree)
    assert result.exit_code == 1
    assert f"harness.py:{expected_line}:" in caplog.text
