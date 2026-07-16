"""Tests for lab.py's pure functions and the run pipeline. No API key needed."""

import json
import re

import pytest

import lab
from lab import RunConfig, RunResult, expand_sweep, needs_confirmation, new_run_id


def make_result(config: RunConfig) -> RunResult:
    """Stand-in for call_model: deterministic, no network."""
    return lab._result_from(
        config,
        response=f"fake answer for {config.variable}",
        reasoning="fake reasoning",
        usage={"input_tokens": 10, "output_tokens": 20, "thinking_tokens": 5},
        latency_ms=123,
    )


def test_run_id_format_and_uniqueness():
    ids = {new_run_id() for _ in range(50)}
    assert len(ids) == 50
    assert all(re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{4}", i) for i in ids)


def test_save_run_roundtrips_every_field(tmp_path, monkeypatch):
    monkeypatch.setattr(lab, "EXPERIMENTS_DIR", tmp_path)
    result = make_result(RunConfig(experiment="t", user_prompt="hi"))
    path = lab.save_run(result)
    saved = json.loads(path.read_text(encoding="utf-8"))
    for field in ("run_id", "experiment", "provider", "model", "system_prompt",
                  "user_prompt", "params", "variable", "repeat", "response",
                  "reasoning", "usage", "latency_ms", "timestamp", "notes"):
        assert field in saved
    assert saved["response"] == result.response
    assert saved["usage"] == result.usage


def test_expand_sweep_counts_and_variables():
    base = RunConfig(experiment="t", user_prompt="hi")
    configs = expand_sweep(base, "temperature", ["0.0", "0.5", "1.0"], repeats=2)
    assert len(configs) == 6
    assert configs[0].variable == {"name": "temperature", "value": 0.0}
    assert configs[0].params["temperature"] == 0.0  # parsed to float, not str
    assert [c.repeat for c in configs[:2]] == [1, 2]
    assert base.params == {}  # base config never mutated


def test_expand_sweep_model_goes_on_config_not_params():
    base = RunConfig(experiment="t", user_prompt="hi")
    configs = expand_sweep(base, "model", ["gemini-2.5-pro"], repeats=1)
    assert configs[0].model == "gemini-2.5-pro"
    assert "model" not in configs[0].params


def test_no_sweep_yields_single_run():
    configs = expand_sweep(RunConfig(experiment="t", user_prompt="hi"), None, [], repeats=1)
    assert len(configs) == 1
    assert configs[0].variable is None


def test_confirmation_threshold():
    assert not needs_confirmation(5)
    assert needs_confirmation(6)


def test_load_env_parses_and_never_overrides(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# comment\n\nGEMINI_API_KEY="abc123"\nALREADY=file\n', encoding="utf-8")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("ALREADY", "environment")
    lab.load_env(env)
    import os
    assert os.environ["GEMINI_API_KEY"] == "abc123"
    assert os.environ["ALREADY"] == "environment"


def test_missing_key_fails_loud(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="GEMINI_API_KEY"):
        lab.get_api_key("gemini")


def test_sweep_writes_one_file_per_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(lab, "EXPERIMENTS_DIR", tmp_path)
    monkeypatch.setattr(lab, "call_model", make_result)
    lab.main(["run", "--experiment", "sweep-test", "--prompt", "hi",
              "--sweep", "temperature", "0.0", "0.5", "1.0"])
    files = sorted((tmp_path / "sweep-test").glob("*.json"))
    assert len(files) == 3
    temps = sorted(json.loads(f.read_text(encoding="utf-8"))["variable"]["value"] for f in files)
    assert temps == [0.0, 0.5, 1.0]
    assert "sweep-test" in capsys.readouterr().out  # comparison table printed


def test_unknown_sweep_param_rejected():
    with pytest.raises(SystemExit, match="cannot sweep"):
        lab.main(["run", "--experiment", "t", "--prompt", "hi", "--sweep", "bogus", "1"])
