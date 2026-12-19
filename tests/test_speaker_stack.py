# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sample-local speaker defaults, and explicit batch selection."""

from __future__ import annotations

from pathlib import Path
from runpy import run_path

import pytest
import yaml
from xr_ai_model_server_stack import _stack
from xr_ai_models import load_models_config
from xr_ai_voicegate import load_voice_gate_config

_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("sample", [
    "simple-vlm-example", "conversation-example", "lab-instrument-monitoring", "tea-making-sample", "xr-render-demo",
])
def test_sample_stack_matches_required_worker_speech(sample, tmp_path):
    base = _ROOT / "agent-samples" / sample
    project = base / "model-servers"
    servers = run_path(str(project / "main.py"))["_SERVERS"]
    configs = _stack._configs(project, servers, None)
    processes = _stack._processes(project, servers, configs, tmp_path)
    speaker = next(p for p in processes if p.name == "speaker_stt")
    assert speaker.port == 8102 and speaker.launch_mode == "own"
    assert speaker.command == "speaker_stt"
    assert "stt_server" not in configs
    cfg = yaml.safe_load(Path(speaker.config).read_text())
    assert cfg["host"] == "127.0.0.1"
    assert Path(cfg["model_cache"]) == (_ROOT / "models").resolve()
    model_file = "models.local.json" if sample == "tea-making-sample" else "models.json"
    assert "stt" not in load_models_config(base / "yaml" / model_file).entries
    for gate_file in (base / "yaml").glob("voice_gate*.yaml"):
        gate = load_voice_gate_config(gate_file)
        assert gate._speaker.backend == "required"
        assert gate._speaker.base_url == f"http://{cfg['host']}:{cfg['port']}"


def test_explicit_batch_selection_remains_independent(tmp_path):
    (tmp_path / "yaml").mkdir()
    (tmp_path / "yaml/custom.yaml").write_text("stt_server: {}\n")
    servers = ((_ROOT / "services/stt-server", "stt_server"),)
    configs = _stack._configs(tmp_path, servers, "custom")
    assert configs["stt_server"]["port"] == 8103
    assert "speaker_stt" not in configs
    process, = _stack._processes(tmp_path, servers, configs, tmp_path)
    assert process.command == "stt_server" and process.launch_mode == "own"
