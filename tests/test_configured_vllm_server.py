# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the configured vLLM command using real Conversation profiles."""

import os
import runpy
import sys
from pathlib import Path

import pytest
import yaml
from _helpers_model_servers import inspect_model_launch, profile_names

_ROOT = Path(__file__).resolve().parents[1]
_CONVERSATION = _ROOT / "agent-samples/conversation-example/model-servers"
_SERVICE = _ROOT / "services/vllm-server/vllm_server/__main__.py"


@pytest.mark.parametrize("profile", profile_names(_CONVERSATION))
@pytest.mark.parametrize(
    ("gpu_major", "image_override"),
    [(10, None), (12, None), (12, "example/vllm:custom")],
)
def test_conversation_models_forward_native_vllm_args(profile, gpu_major, image_override, tmp_path, monkeypatch):
    launched = []
    ready_file = tmp_path / "ready"
    monkeypatch.setattr("xr_ai_vllm.serve", lambda **kwargs: launched.append(kwargs))
    monkeypatch.setattr("xr_ai_vllm.gpu_compute_major", lambda: gpu_major)
    monkeypatch.setattr("xr_ai_logging.setup_logging", lambda *_a, **_kw: None)
    for key in ("CUDA_VISIBLE_DEVICES", "HF_HOME", "TRANSFORMERS_CACHE", "HF_XET_HIGH_PERFORMANCE"):
        monkeypatch.delenv(key, raising=False)

    def inspect(processes):
        for process in processes:
            if not isinstance(process.command, tuple):
                continue
            settings = yaml.safe_load(process.config.read_text())
            settings["model_cache"] = str(tmp_path / "models")
            if image_override:
                settings["vllm_image"] = image_override
            process.config.write_text(yaml.safe_dump(settings))
            assert os.access(process.command[0], os.X_OK)
            monkeypatch.setattr(sys, "argv", [
                str(_SERVICE), *process.command[1:],
                "--config", str(process.config), "--ready-file", str(ready_file),
            ])
            runpy.run_path(str(_SERVICE), run_name="__main__")
            spec = launched[-1]
            assert spec["backend"] == "docker"
            hardware_args = settings.get("default_image_args_by_compute_major", {})
            expected = [] if image_override else hardware_args.get(gpu_major, [])
            assert spec["extra_serve_args"] == [*expected, *settings["vllm_args"]]
            assert spec["cuda_visible_devices"] == settings.get("cuda_visible_devices")
            assert spec["spark_uma"] == (profile == "spark_128G")
            assert spec["ready_file"] == ready_file

    inspect_model_launch(_CONVERSATION, profile, monkeypatch, inspect)

    omni, cosmos = launched
    assert omni["port"] == 8108
    assert cosmos["port"] == 8100
    assert omni["container_name"] != cosmos["container_name"]
    quantization = "FP8" if profile == "dual_48G_ada" else "NVFP4"
    assert omni["model"] == f"nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-{quantization}"
    assert cosmos["model"] == "nvidia/Cosmos3-Nano"
    assert "--served-model-name=llm" in omni["extra_serve_args"]
    assert "--served-model-name=vlm" in cosmos["extra_serve_args"]
    use_triton = profile != "dual_48G_ada" and gpu_major == 12 and image_override is None
    assert ("--attention-backend=TRITON_ATTN" in cosmos["extra_serve_args"]) == use_triton
    assert ("--mm-encoder-attn-backend=TRITON_ATTN" in cosmos["extra_serve_args"]) == use_triton
    assert '--hf-overrides={"architectures":["Cosmos3ForConditionalGeneration"]}' in cosmos["extra_serve_args"]


@pytest.mark.parametrize("flag", ["--port=9000", "--ho=127.0.0.1", "--config=other.yaml", "other-model"])
def test_service_rejects_managed_or_positional_arguments(flag, tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "service.yaml"
    cfg.write_text(yaml.safe_dump({"model": "vendor/model", "port": 8100, "vllm_args": [flag]}))
    monkeypatch.setattr("xr_ai_vllm.serve", lambda **_: pytest.fail("must validate before starting vLLM"))
    monkeypatch.setattr(sys, "argv", [str(_SERVICE), "--config", str(cfg)])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(_SERVICE), run_name="__main__")
    assert exc.value.code == 2
    diagnostic = "managed by the service" if flag.startswith("--") else "must use --flag or --flag=value"
    assert diagnostic in capsys.readouterr().err
