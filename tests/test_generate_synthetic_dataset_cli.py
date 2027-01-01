"""Tests for the synthetic dataset generation CLI script."""

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "generate_synthetic_dataset.py"


def _load_cli():
    """Load the CLI script as an importable module."""
    spec = importlib.util.spec_from_file_location("generate_synthetic_dataset_cli", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def cli(monkeypatch):
    """Provide a CLI runner with generation mocked and arguments captured."""
    module = _load_cli()
    captured = {}

    def fake_generate(**kwargs):
        captured.clear()
        captured.update(kwargs)

    monkeypatch.setattr(module, "generate_synthetic_dataset", fake_generate)

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["generate_synthetic_dataset.py", *args])
        module.main()
        return captured.copy()

    return run


@pytest.mark.unit
def test_temporal_flag_defaults_to_false(cli, capsys) -> None:
    """The temporal flag is false and reported as disabled by default."""
    result = cli("--impressions", "1000", "--users", "100", "--ads", "50")

    assert result["enable_temporal_effects"] is False
    assert "Temporal effects: disabled" in capsys.readouterr().out


@pytest.mark.unit
def test_temporal_flag_enables_temporal_effects(cli, capsys) -> None:
    """The flag is passed to generation and reported as enabled."""
    result = cli(
        "--impressions",
        "1000",
        "--users",
        "100",
        "--ads",
        "50",
        "--enable-temporal-effects",
    )

    assert result["enable_temporal_effects"] is True
    assert "Temporal effects: enabled" in capsys.readouterr().out


@pytest.mark.unit
def test_static_default_output_directory(cli) -> None:
    """Without the flag, the default output directory is the static directory."""
    result = cli("--impressions", "1000", "--users", "100", "--ads", "50")

    assert Path(result["output_dir"]) == Path("data/raw/synthetic")


@pytest.mark.unit
def test_temporal_default_output_directory(cli) -> None:
    """With the flag and no --output, the temporal default directory is used."""
    result = cli(
        "--impressions",
        "1000",
        "--users",
        "100",
        "--ads",
        "50",
        "--enable-temporal-effects",
    )

    assert Path(result["output_dir"]) == Path("data/raw/synthetic_temporal")
    assert Path(result["output_dir"]) != Path("data/raw/synthetic")


@pytest.mark.unit
def test_explicit_output_overrides_defaults(cli) -> None:
    """An explicit --output overrides both the static and temporal defaults."""
    static_result = cli(
        "--impressions",
        "1000",
        "--users",
        "100",
        "--ads",
        "50",
        "--output",
        "custom/static_out",
    )
    temporal_result = cli(
        "--impressions",
        "1000",
        "--users",
        "100",
        "--ads",
        "50",
        "--enable-temporal-effects",
        "--output",
        "custom/temporal_out",
    )

    assert Path(static_result["output_dir"]) == Path("custom/static_out")
    assert Path(temporal_result["output_dir"]) == Path("custom/temporal_out")


@pytest.mark.unit
def test_existing_cli_defaults_without_new_flag(cli) -> None:
    """Existing default generation arguments stay unchanged without the flag."""
    result = cli()

    assert result == {
        "output_dir": "data/raw/synthetic",
        "n_impressions": 100_000,
        "n_users": 10_000,
        "n_ads": 5_000,
        "target_ctr": 0.05,
        "random_seed": 42,
        "enable_temporal_effects": False,
    }


@pytest.mark.unit
def test_temporal_default_does_not_overwrite_static_dataset(monkeypatch, tmp_path) -> None:
    """Temporal default generation leaves the static dataset directory untouched."""
    monkeypatch.chdir(tmp_path)
    module = _load_cli()
    static_dir = tmp_path / "data" / "raw" / "synthetic"
    static_dir.mkdir(parents=True)
    sentinel = static_dir / "raw_sample.csv"
    sentinel.write_text("static dataset must stay", encoding="utf-8")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_synthetic_dataset.py",
            "--impressions",
            "100",
            "--users",
            "10",
            "--ads",
            "5",
            "--enable-temporal-effects",
        ],
    )
    module.main()

    temporal_dir = tmp_path / "data" / "raw" / "synthetic_temporal"
    assert sentinel.read_text(encoding="utf-8") == "static dataset must stay"
    assert not (static_dir / "user_profile.csv").exists()
    assert not (static_dir / "ad_feature.csv").exists()
    for name in ("raw_sample.csv", "user_profile.csv", "ad_feature.csv"):
        assert (temporal_dir / name).exists()
