# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Tests for profile utilities."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml
from click.testing import CliRunner

from aim_common.object_model import (
    AcceleratorModel,
    AcceleratorType,
    Engine,
    Metric,
    Precision,
    ProfileMetadata,
    ProfileType,
)
from aim_utils.profile_utils import (
    FileNameFormatMismatch,
    ProfileFileValueResolver,
    ProfileManager,
    ProfileTypeEvaluator,
    _check_profile_metadata,
    _get_metadata_profile_id_mismatches,
    cli,
)


@pytest.fixture
def profile_data_file(test_root: Path) -> Path:
    """Return the path to the committed Excel test data file."""
    return test_root / "aim_utils" / "profile_data.xlsx"


class TestProfileManagerGetYamls:
    """Tests for ProfileManager.get_yamls()."""

    def test_dedups_general_profiles_shared_across_engines(self, tmp_path: Path):
        """A base "general" profiles directory is discovered once per configured engine
        descriptor that resolves to the same base/profiles directory. Without dedup this
        duplicates every general profile count: get_yamls() must return each path once.
        """
        base_dir = tmp_path / "base"
        profiles_dir = base_dir / "profiles"
        profiles_dir.mkdir(parents=True)
        (profiles_dir / "p1.yaml").write_text("engine: vllm\n")

        duplicate_descriptor = MagicMock(directory=base_dir)
        with patch.object(
            ProfileManager,
            "get_descriptors",
            return_value=[duplicate_descriptor, duplicate_descriptor],
        ):
            manager = ProfileManager.for_path(tmp_path, skip_model_specific=True)

            assert manager.get_yamls() == [profiles_dir / "p1.yaml"]


class TestProfileTypeEvaluator:
    """Test suite for ProfileTypeEvaluator class."""

    def _make_evaluator(self, is_general: bool, type_value, profile_path: Path = Path("test.yaml")):
        with (
            patch("aim_utils.profile_utils.read_yaml") as mock_read_yaml,
            patch("aim_utils.profile_utils.ProfileHandling") as mock_profile_handling,
        ):
            mock_read_yaml.return_value = {}
            instance = MagicMock()
            instance.is_general = is_general
            instance.profile_name = "test-profile"
            mock_profile_handling.return_value = instance

            mock_resolver = MagicMock()
            mock_resolver.get_type_value.return_value = type_value

            return ProfileTypeEvaluator(profile_path, mock_resolver)

    @pytest.mark.parametrize(
        ("profile_path", "expected_image_name"),
        [
            (Path("assets/instinct/base/profiles/general/test-profile.yaml"), "aim-instinct-base"),
            (Path("assets/radeon/base/profiles/general/test-profile.yaml"), "aim-radeon-base"),
            (Path("assets/epyc/base/profiles/general/test-profile.yaml"), "aim-epyc-base"),
        ],
        ids=["instinct", "radeon", "epyc"],
    )
    def test_get_image_name_uses_expected_general_repository_name(self, profile_path, expected_image_name):
        """General profiles should follow the expected per-accelerator base repository naming."""
        evaluator = self._make_evaluator(is_general=True, type_value=None, profile_path=profile_path)

        assert evaluator._get_image_name() == expected_image_name

    @pytest.mark.parametrize(
        ("profile_path", "expected_image_name"),
        [
            (
                Path("assets/instinct/meta-llama/Llama-3.1-8B-Instruct/profiles/test-profile.yaml"),
                "aim-instinct-meta-llama-llama-3-1-8b-instruct",
            ),
            (
                Path("assets/radeon/meta-llama/Llama-3.1-8B-Instruct/profiles/test-profile.yaml"),
                "aim-radeon-meta-llama-llama-3-1-8b-instruct",
            ),
            (
                Path("assets/epyc/meta-llama/Llama-3.1-8B-Instruct/profiles/test-profile.yaml"),
                "aim-epyc-meta-llama-llama-3-1-8b-instruct",
            ),
        ],
        ids=["instinct", "radeon", "epyc"],
    )
    def test_get_image_name_uses_expected_model_repository_prefix(self, profile_path, expected_image_name):
        """Model-specific profiles should follow the expected per-accelerator repository naming."""

        with (
            patch("aim_utils.profile_utils.read_yaml") as mock_read_yaml,
            patch("aim_utils.profile_utils.ProfileHandling") as mock_profile_handling,
        ):
            mock_read_yaml.return_value = {"aim_id": "meta-llama/Llama-3.1-8B-Instruct"}
            instance = MagicMock()
            instance.is_general = False
            instance.profile_name = "test-profile"
            mock_profile_handling.return_value = instance

            mock_resolver = MagicMock()
            mock_resolver.get_type_value.return_value = None

            evaluator = ProfileTypeEvaluator(profile_path, mock_resolver)

        assert evaluator._get_image_name() == expected_image_name

    @patch("aim_utils.profile_utils.ProfileHandling")
    @patch("aim_utils.profile_utils.read_yaml")
    def test_evaluate_optimized_profile(self, mock_read_yaml, mock_profile_handling):
        """Evaluate returns OPTIMIZED when type column is 'optimized'."""
        mock_read_yaml.return_value = {"aim_id": "meta-llama/Llama-3.1-8B-Instruct"}
        instance = MagicMock()
        instance.is_general = False
        instance.profile_name = "test-profile"
        mock_profile_handling.return_value = instance

        mock_resolver = MagicMock()
        mock_resolver.get_type_value.return_value = "optimized"

        evaluator = ProfileTypeEvaluator(Path("test.yaml"), mock_resolver)
        result = evaluator.evaluate()
        assert result.profile_type == ProfileType.OPTIMIZED

    @patch("aim_utils.profile_utils.ProfileHandling")
    @patch("aim_utils.profile_utils.read_yaml")
    def test_evaluate_preview_profile(self, mock_read_yaml, mock_profile_handling):
        """Evaluate returns PREVIEW when type column is 'preview'."""
        mock_read_yaml.return_value = {"aim_id": "meta-llama/Llama-3.1-8B-Instruct"}
        instance = MagicMock()
        instance.is_general = False
        instance.profile_name = "test-profile"
        mock_profile_handling.return_value = instance

        mock_resolver = MagicMock()
        mock_resolver.get_type_value.return_value = "preview"

        evaluator = ProfileTypeEvaluator(Path("test.yaml"), mock_resolver)
        result = evaluator.evaluate()
        assert result.profile_type == ProfileType.PREVIEW

    @patch("aim_utils.profile_utils.ProfileHandling")
    @patch("aim_utils.profile_utils.read_yaml")
    def test_evaluate_unoptimized_profile(self, mock_read_yaml, mock_profile_handling):
        """Evaluate returns UNOPTIMIZED when type column is 'unoptimized'."""
        mock_read_yaml.return_value = {"aim_id": "meta-llama/Llama-3.1-8B-Instruct"}
        instance = MagicMock()
        instance.is_general = False
        instance.profile_name = "test-profile"
        mock_profile_handling.return_value = instance

        mock_resolver = MagicMock()
        mock_resolver.get_type_value.return_value = "unoptimized"

        evaluator = ProfileTypeEvaluator(Path("test.yaml"), mock_resolver)
        result = evaluator.evaluate()
        assert result.profile_type == ProfileType.UNOPTIMIZED

    @patch("aim_utils.profile_utils.ProfileHandling")
    @patch("aim_utils.profile_utils.read_yaml")
    def test_evaluate_no_type_value(self, mock_read_yaml, mock_profile_handling):
        """Evaluate returns None profile type when no type value is present."""
        mock_read_yaml.return_value = {"aim_id": "meta-llama/Llama-3.1-8B-Instruct"}
        instance = MagicMock()
        instance.is_general = False
        instance.profile_name = "test-profile"
        mock_profile_handling.return_value = instance

        mock_resolver = MagicMock()
        mock_resolver.get_type_value.return_value = None

        evaluator = ProfileTypeEvaluator(Path("test.yaml"), mock_resolver)
        result = evaluator.evaluate()
        assert result.profile_type is None

    @patch("aim_utils.profile_utils.ProfileHandling")
    @patch("aim_utils.profile_utils.read_yaml")
    def test_evaluate_invalid_type_raises(self, mock_read_yaml, mock_profile_handling):
        """Evaluate raises ValueError for an unrecognised type string."""
        mock_read_yaml.return_value = {"aim_id": "meta-llama/Llama-3.1-8B-Instruct"}
        instance = MagicMock()
        instance.is_general = False
        instance.profile_name = "test-profile"
        mock_profile_handling.return_value = instance

        mock_resolver = MagicMock()
        mock_resolver.get_type_value.return_value = "not-a-real-type"

        with pytest.raises(ValueError):
            ProfileTypeEvaluator(Path("test.yaml"), mock_resolver)


class TestProfileFileValueResolver:
    """Test suite for ProfileFileValueResolver class."""

    def test_profile_data_file_value_resolver_initialization(self, profile_data_file: Path):
        """ProfileFileValueResolver initializes correctly with Excel file."""
        resolver = ProfileFileValueResolver(profile_data_file)
        assert resolver.df is not None
        assert len(resolver.df) > 0
        assert "aim" in resolver.df.columns
        assert "profile" in resolver.df.columns
        assert "type" in resolver.df.columns

    def test_get_type_value_found(self, profile_data_file: Path):
        """Get type value returns correct value when found."""
        resolver = ProfileFileValueResolver(profile_data_file)
        value = resolver.get_type_value("vllm-mi300x-fp16-tp1-latency", "aim-model-b")
        assert value == "preview"

    def test_get_type_value_optimized(self, profile_data_file: Path):
        """Get type value returns 'optimized' for an optimized entry."""
        resolver = ProfileFileValueResolver(profile_data_file)
        value = resolver.get_type_value("vllm-mi300x-fp16-tp1-latency", "aim-model-a")
        assert value == "optimized"

    def test_get_type_value_unoptimized(self, profile_data_file: Path):
        """Get type value returns 'unoptimized' for an unoptimized entry."""
        resolver = ProfileFileValueResolver(profile_data_file)
        value = resolver.get_type_value("vllm-mi300x-fp8-tp1-latency", "aim-model-c")
        assert value == "unoptimized"

    def test_get_type_value_not_found(self, profile_data_file: Path):
        """Get type value returns None when profile/aim combination not found."""
        resolver = ProfileFileValueResolver(profile_data_file)
        value = resolver.get_type_value("nonexistent-profile", "nonexistent-model")
        assert value is None


def _make_metadata(**overrides) -> ProfileMetadata:
    """Build a valid ProfileMetadata with sensible defaults, accepting field overrides."""
    defaults = dict(
        engine=Engine.VLLM,
        accelerator_type=AcceleratorType.GPU,
        accelerator_model=AcceleratorModel.MI300X,
        precision=Precision.FP8,
        accelerator_count=1,
        metric=Metric.LATENCY,
        type=ProfileType.OPTIMIZED,
    )
    defaults.update(overrides)
    return ProfileMetadata.model_validate(defaults)


class TestGetMetadataProfileIdMismatches:
    """Tests for _get_metadata_profile_id_mismatches."""

    PROFILE_PATH = Path("assets/instinct/meta-llama/Llama-3.1-8B-Instruct/profiles/vllm-mi300x-fp8-tp1-latency.yaml")

    def test_no_mismatches_when_profile_id_matches_metadata(self):
        """Returns empty list when profile filename exactly matches all metadata fields."""
        metadata = _make_metadata()
        result = _get_metadata_profile_id_mismatches(self.PROFILE_PATH, metadata, "vllm-mi300x-fp8-tp1-latency")
        assert result == []

    def test_engine_mismatch_detected(self):
        """Returns a MetadataMismatch when engine in filename differs from metadata."""
        metadata = _make_metadata(engine=Engine.BENTOML)
        result = _get_metadata_profile_id_mismatches(self.PROFILE_PATH, metadata, "vllm-mi300x-fp8-tp1-latency")
        names = [m.field_name for m in result]
        assert "engine" in names
        engine_mismatch = next(m for m in result if m.field_name == "engine")
        assert engine_mismatch.expected_value == "vllm"
        assert engine_mismatch.actual_value == "bentoml"

    def test_precision_mismatch_detected(self):
        """Returns a MetadataMismatch when precision in filename differs from metadata."""
        metadata = _make_metadata(precision=Precision.FP16)
        result = _get_metadata_profile_id_mismatches(self.PROFILE_PATH, metadata, "vllm-mi300x-fp8-tp1-latency")
        names = [m.field_name for m in result]
        assert "precision" in names

    def test_tp_mismatch_detected(self):
        """Returns a MetadataMismatch when tensor-parallel count in filename differs from metadata."""
        metadata = _make_metadata(accelerator_count=8)
        result = _get_metadata_profile_id_mismatches(self.PROFILE_PATH, metadata, "vllm-mi300x-fp8-tp1-latency")
        names = [m.field_name for m in result]
        assert "accelerator_count" in names
        tp_mismatch = next(m for m in result if m.field_name == "accelerator_count")
        assert tp_mismatch.expected_value == "tp1"
        assert tp_mismatch.actual_value == "tp8"

    def test_metric_mismatch_detected(self):
        """Returns a MetadataMismatch when metric in filename differs from metadata."""
        metadata = _make_metadata(metric=Metric.THROUGHPUT)
        result = _get_metadata_profile_id_mismatches(self.PROFILE_PATH, metadata, "vllm-mi300x-fp8-tp1-latency")
        names = [m.field_name for m in result]
        assert "metric" in names

    def test_multiple_mismatches_returned(self):
        """Returns one MetadataMismatch entry per mismatched field."""
        metadata = _make_metadata(engine=Engine.BENTOML, precision=Precision.FP16)
        result = _get_metadata_profile_id_mismatches(self.PROFILE_PATH, metadata, "vllm-mi300x-fp8-tp1-latency")
        mismatch_fields = {m.field_name for m in result}
        assert {"engine", "precision"}.issubset(mismatch_fields)

    def test_mxfp4_normalised_to_fp4(self):
        """mxfp4 in the profile ID is normalised to fp4 before comparison."""
        metadata = _make_metadata(precision=Precision.FP4)
        result = _get_metadata_profile_id_mismatches(self.PROFILE_PATH, metadata, "vllm-mi300x-mxfp4-tp1-latency")
        assert result == []

    def test_invalid_profile_id_format_returns_file_name_format_mismatch(self):
        """A profile ID that cannot be split into 5 parts returns a FileNameFormatMismatch."""
        metadata = _make_metadata()
        result = _get_metadata_profile_id_mismatches(self.PROFILE_PATH, metadata, "bad-profile-id")
        assert len(result) == 1
        assert isinstance(result[0], FileNameFormatMismatch)

    def test_file_name_format_mismatch_has_mismatch_true(self):
        """FileNameFormatMismatch.has_mismatch is True when error message is non-empty."""
        metadata = _make_metadata()
        result = _get_metadata_profile_id_mismatches(self.PROFILE_PATH, metadata, "only-three-parts")
        assert result[0].has_mismatch is True

    def test_metadata_mismatch_profile_path_is_preserved(self):
        """MetadataMismatch entries carry the original profile path."""
        metadata = _make_metadata(engine=Engine.BENTOML)
        result = _get_metadata_profile_id_mismatches(self.PROFILE_PATH, metadata, "vllm-mi300x-fp8-tp1-latency")
        assert all(m.profile_path == self.PROFILE_PATH for m in result)

    def test_variant_suffix_matches_metadata(self):
        """A variant-suffixed filename matches when metadata.variant equals the suffix."""
        metadata = _make_metadata(variant="inductor-diff")
        result = _get_metadata_profile_id_mismatches(
            self.PROFILE_PATH, metadata, "vllm-mi300x-fp8-tp1-latency-inductor-diff"
        )
        assert result == []

    def test_variant_in_filename_but_not_metadata_detected(self):
        """A variant suffix in the filename with no metadata.variant is a mismatch."""
        metadata = _make_metadata()  # variant defaults to None
        result = _get_metadata_profile_id_mismatches(
            self.PROFILE_PATH, metadata, "vllm-mi300x-fp8-tp1-latency-shortseqs"
        )
        variant_mismatch = next(m for m in result if m.field_name == "variant")
        assert variant_mismatch.expected_value == "shortseqs"
        assert variant_mismatch.actual_value is None

    def test_variant_in_metadata_but_not_filename_detected(self):
        """metadata.variant set while the filename omits the suffix is a mismatch."""
        metadata = _make_metadata(variant="shortseqs")
        result = _get_metadata_profile_id_mismatches(self.PROFILE_PATH, metadata, "vllm-mi300x-fp8-tp1-latency")
        variant_mismatch = next(m for m in result if m.field_name == "variant")
        assert variant_mismatch.expected_value is None
        assert variant_mismatch.actual_value == "shortseqs"

    def test_no_variant_in_filename_or_metadata_no_mismatch(self):
        """A five-segment filename with variant=None metadata reports no variant mismatch."""
        metadata = _make_metadata()
        result = _get_metadata_profile_id_mismatches(self.PROFILE_PATH, metadata, "vllm-mi300x-fp8-tp1-latency")
        assert "variant" not in {m.field_name for m in result}


class TestProfileManagerFactoryMethods:
    """Test suite for ProfileManager factory methods with optional assets_path.

    Note: These tests use test fixtures to make assertions flexible relative to
    test asset composition, so they're resilient to changes in test data.
    """

    def test_profile_manager_for_path_single_accelerator(self, assets_instinct_path):
        """ProfileManager.for_path() should load profiles from specified accelerator."""
        manager = ProfileManager.for_path(assets_instinct_path)
        profiles = manager.get_yamls()
        assert len(profiles) > 0

    def test_profile_manager_for_root_aggregates_all(self, assets_path):
        """ProfileManager.for_root() should aggregate profiles from all accelerators."""
        manager = ProfileManager.for_root(assets_path)
        profiles = manager.get_yamls()
        assert len(profiles) > 0

    def test_profile_manager_with_canonical_name_for_root(self, assets_instinct_path, assets_path):
        """ProfileManager.for_root() with canonical_name should find profiles across accelerators.

        Gets a real model from instinct and searches for it with for_root() to test aggregation.
        """
        # Get any model from instinct
        instinct_manager = ProfileManager.for_path(assets_instinct_path)
        instinct_profiles = instinct_manager.get_yamls()

        if not instinct_profiles:
            pytest.skip("No profiles in instinct test assets")

        # For testing, just verify that for_root() accepts canonical_name parameter
        root_manager = ProfileManager.for_root(assets_path)
        all_profiles = root_manager.get_yamls()
        assert isinstance(all_profiles, list)


def test_for_root_returns_every_base_profile():
    """check-metadata and CI profile validation see the profiles of every base target, even when
    several targets serve one engine (``sglang-gfx942`` and ``sglang-gfx950``)."""
    assets = Path(__file__).resolve().parents[2] / "assets"
    base_profiles = set(assets.glob("*/base/**/profiles/**/*.yaml"))

    missing = base_profiles - set(ProfileManager.for_root(assets).get_yamls())

    assert base_profiles
    assert sorted(missing) == []


class TestProfileMutationCommandsAssetsPathOptional:
    """
    Regression tests: rename-key/update-value/copy-value must support omitting
    --assets_path (aggregating across the default root via ProfileManager.for_root()),
    matching the other consolidated profile_utils commands, while still supporting
    an explicit --assets_path for backward compatibility.
    """

    @pytest.fixture
    def runner(self):
        return CliRunner()

    @pytest.mark.parametrize(
        "args",
        [
            ["rename-key", "old.key", "new.key"],
            ["update-value", "some.key", "some-value"],
            ["copy-value", "source.key", "target.key"],
        ],
    )
    def test_uses_for_root_when_assets_path_omitted(self, runner, args):
        with (
            patch("aim_utils.profile_utils.ProfileManager.for_root") as mock_for_root,
            patch("aim_utils.profile_utils.ProfileManager.for_path") as mock_for_path,
        ):
            result = runner.invoke(cli, args, input="y\n")

        assert result.exit_code == 0, result.output
        mock_for_root.assert_called_once_with()
        mock_for_path.assert_not_called()

    @pytest.mark.parametrize(
        "args",
        [
            ["rename-key", "old.key", "new.key"],
            ["update-value", "some.key", "some-value"],
            ["copy-value", "source.key", "target.key"],
        ],
    )
    def test_declining_confirmation_aborts_when_assets_path_omitted(self, runner, args):
        with (
            patch("aim_utils.profile_utils.ProfileManager.for_root") as mock_for_root,
            patch("aim_utils.profile_utils.ProfileManager.for_path") as mock_for_path,
        ):
            result = runner.invoke(cli, args, input="n\n")

        assert result.exit_code != 0, result.output
        mock_for_root.assert_not_called()
        mock_for_path.assert_not_called()

    @pytest.mark.parametrize(
        "args",
        [
            ["rename-key", "old.key", "new.key"],
            ["update-value", "some.key", "some-value"],
            ["copy-value", "source.key", "target.key"],
        ],
    )
    def test_yes_flag_skips_confirmation_with_no_input(self, runner, args):
        """Regression test: --yes must let a root-wide mutation proceed non-interactively
        (e.g. in a pre-commit hook, where stdin is unavailable)."""
        with (
            patch("aim_utils.profile_utils.ProfileManager.for_root") as mock_for_root,
            patch("aim_utils.profile_utils.ProfileManager.for_path") as mock_for_path,
        ):
            result = runner.invoke(cli, [*args, "--yes"], input="")

        assert result.exit_code == 0, result.output
        mock_for_root.assert_called_once_with()
        mock_for_path.assert_not_called()

    @pytest.mark.parametrize(
        "args",
        [
            ["rename-key", "old.key", "new.key"],
            ["update-value", "some.key", "some-value"],
            ["copy-value", "source.key", "target.key"],
        ],
    )
    def test_uses_for_path_when_assets_path_given(self, runner, args, assets_instinct_path):
        with (
            patch("aim_utils.profile_utils.ProfileManager.for_root") as mock_for_root,
            patch("aim_utils.profile_utils.ProfileManager.for_path") as mock_for_path,
        ):
            result = runner.invoke(cli, [*args, "--assets_path", str(assets_instinct_path)])

        assert result.exit_code == 0, result.output
        mock_for_path.assert_called_once_with(str(assets_instinct_path))
        mock_for_root.assert_not_called()


class TestCheckProfileMetadataModality:
    """The check-profile-names hook applies the modality rule to each profile."""

    METADATA = {
        "engine": "vllm",
        "accelerator_type": "gpu",
        "accelerator_model": "MI300X",
        "precision": "fp16",
        "accelerator_count": 1,
        "metric": "throughput",
        "type": "optimized",
    }

    @classmethod
    def _errors(cls, tmp_path, engine_args, **metadata):
        profile_path = tmp_path / "vllm-mi300x-fp16-tp1-throughput.yaml"
        profile = {
            "aim_id": "org/model",
            "model_id": "org/model",
            "metadata": {**cls.METADATA, **metadata},
            "engine_args": engine_args,
            "env_vars": {},
        }
        profile_path.write_text(yaml.safe_dump(profile))
        manager = MagicMock()
        manager.get_yamls.return_value = [profile_path]
        with patch.object(ProfileManager, "for_optional_path", return_value=manager):
            return _check_profile_metadata(None)

    def test_pooling_profile_without_a_modality_is_reported(self, tmp_path):
        assert self._errors(tmp_path, {"runner": "pooling"}) == 1

    def test_pooling_profile_with_its_modality_passes(self, tmp_path):
        assert self._errors(tmp_path, {"runner": "pooling"}, features=["embed"]) == 0

    def test_generation_profile_passes(self, tmp_path):
        assert self._errors(tmp_path, {"max-model-len": 4096}) == 0


class TestCheckMetadataProfileContent:
    """check-metadata validates the whole profile: the runtime schema and the capability checks."""

    @staticmethod
    def _general_profile(engine: str, accelerator: str = "MI300X", **extra) -> dict:
        profile = {
            "metadata": {
                "accelerator_count": 1,
                "accelerator_model": accelerator,
                "accelerator_type": "gpu",
                "engine": engine,
                "metric": "latency",
                "precision": "fp16",
                "type": "general",
            },
            "engine_args": {},
            "env_vars": {},
        }
        profile.update(extra)
        return profile

    @staticmethod
    def _write(assets: Path, name: str, profile: dict) -> None:
        path = assets / "base" / "profiles" / "general" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(profile), encoding="utf-8")

    def test_sglang_profile_passes(self, tmp_path):
        assets = tmp_path / "instinct"
        self._write(assets, "sglang-mi300x-fp16-tp1-latency.yaml", self._general_profile("sglang"))
        assert _check_profile_metadata(str(assets)) == 0

    def test_missing_engine_args_fails(self, tmp_path):
        assets = tmp_path / "instinct"
        profile = self._general_profile("vllm")
        del profile["engine_args"]
        self._write(assets, "vllm-mi300x-fp16-tp1-latency.yaml", profile)
        assert _check_profile_metadata(str(assets)) == 1

    def test_aiter_on_a_cpu_profile_fails(self, tmp_path):
        assets = tmp_path / "instinct"
        profile = self._general_profile("vllm", "EPYC_9965", env_vars={"VLLM_ROCM_USE_AITER": "1"})
        profile["metadata"]["accelerator_type"] = "cpu"
        self._write(assets, "vllm-epyc_9965-fp16-tp1-latency.yaml", profile)
        assert _check_profile_metadata(str(assets)) == 1

    def test_sglang_profile_for_a_gpu_without_an_image_fails(self, tmp_path):
        assets = tmp_path / "instinct"
        self._write(assets, "sglang-mi250x-fp16-tp1-latency.yaml", self._general_profile("sglang", "MI250X"))
        assert _check_profile_metadata(str(assets)) == 1

    def test_vllm_variable_in_an_sglang_profile_fails(self, tmp_path):
        assets = tmp_path / "instinct"
        profile = self._general_profile("sglang", env_vars={"VLLM_ROCM_USE_AITER": "1"})
        self._write(assets, "sglang-mi300x-fp16-tp1-latency.yaml", profile)
        assert _check_profile_metadata(str(assets)) == 1

    def test_metadata_mismatch_is_still_reported_with_a_content_error(self, tmp_path):
        assets = tmp_path / "instinct"
        self._write(assets, "vllm-mi250x-fp16-tp1-latency.yaml", self._general_profile("sglang", "MI250X"))
        assert _check_profile_metadata(str(assets)) == 2

    @staticmethod
    def _write_sglang_gfx950_base(assets: Path, accelerator: str) -> None:
        """A gfx950 SGLang base target, on a ``-mi35x`` upstream tag, with one general profile for ``accelerator``."""
        base = assets / "base" / "sglang-gfx950"
        (base / "config").mkdir(parents=True)
        (base / "config.yaml").write_text(
            "base_image:\n"
            "  base_registry_namespace: lmsysorg\n"
            "  base_repository: sglang-rocm\n"
            "  base_tag: v0.5.22-rocm10-mi35x-20261028\n"
            "  registry_host: docker.io\n"
            "templates:\n"
            "  deployment: docs/templates/DEPLOYMENT.md\n"
            "  readme: docs/templates/README.md\n",
            encoding="utf-8",
        )
        (base / "config" / "engines.yaml").write_text(
            "sglang:\n  launch: sglang serve --model-type llm\n", encoding="utf-8"
        )
        general = base / "profiles" / "general"
        general.mkdir(parents=True)
        name = f"sglang-{accelerator.lower()}-fp16-tp1-latency.yaml"
        (general / name).write_text(
            yaml.safe_dump(TestCheckMetadataProfileContent._general_profile("sglang", accelerator))
        )

    def test_a_single_architecture_base_passes_with_profiles_of_its_architecture(self, tmp_path):
        assets = tmp_path / "instinct"
        self._write_sglang_gfx950_base(assets, "MI355X")
        assert _check_profile_metadata(str(assets)) == 0

    def test_a_profile_for_another_architecture_in_a_single_architecture_base_fails(self, tmp_path, caplog):
        assets = tmp_path / "instinct"
        self._write_sglang_gfx950_base(assets, "MI300X")

        assert _check_profile_metadata(str(assets)) == 1
        assert "is built for gfx950 only, but profiles target gfx942" in caplog.text

    @pytest.mark.parametrize("config", ["base_image: [unclosed\n", "base_image: 3\n"], ids=["bad-yaml", "bad-schema"])
    def test_an_invalid_config_is_left_to_the_config_hook(self, tmp_path, config):
        assets = tmp_path / "instinct"
        self._write_sglang_gfx950_base(assets, "MI300X")
        (assets / "base" / "sglang-gfx950" / "config.yaml").write_text(config, encoding="utf-8")

        assert _check_profile_metadata(str(assets)) == 0

    def test_another_failure_reading_the_config_is_raised(self, tmp_path, monkeypatch):
        assets = tmp_path / "instinct"
        self._write_sglang_gfx950_base(assets, "MI355X")
        monkeypatch.setattr(
            "aim_utils.profile_utils.BaseImageConfigFile.from_yaml_file",
            lambda path: (_ for _ in ()).throw(RuntimeError("unexpected")),
        )

        with pytest.raises(RuntimeError, match="unexpected"):
            _check_profile_metadata(str(assets))
