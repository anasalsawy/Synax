"""The one GPU validation script runs end to end. On a tiny random model, so it
shows only that every stage executes and reports; none of its numbers mean
anything."""
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("fastapi")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

import validate_unified  # noqa: E402
import threading  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import transformers  # noqa: E402
from test_cognition import ByteTokenizer  # noqa: E402


def tiny(_name):
    torch.manual_seed(3)
    cfg = transformers.Qwen3Config(vocab_size=257, hidden_size=16, intermediate_size=32, num_hidden_layers=8,
                                   num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                                   max_position_embeddings=32768, attn_implementation="eager")
    return SimpleNamespace(shared=transformers.Qwen3ForCausalLM(cfg).eval(), forward_lock=threading.Lock(),
                           device=torch.device("cpu"), tokenizer=ByteTokenizer(), model_name="tiny")


@pytest.mark.timeout(1500)
def test_every_stage_of_the_validation_runs_and_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(validate_unified, "HFBundle", tiny)
    monkeypatch.setattr(sys, "argv", ["validate_unified.py", "--model", "tiny", "--out", str(tmp_path), "--quick",
                                      "--train-minutes", "0.05"])
    validate_unified.main()
    report = json.loads((tmp_path / "report.json").read_text())
    failed = {k: v.get("error", "")[-900:] for k, v in report["stages"].items() if not v["ok"]}
    assert not failed, failed
    assert set(report["stages"]) == {"train", "detectors", "vectors", *validate_unified.STAGES}
    assert (tmp_path / "unified.pt").exists()
