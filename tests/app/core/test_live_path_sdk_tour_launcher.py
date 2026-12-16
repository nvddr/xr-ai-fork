# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The SDK tour launcher runs each of the twelve samples with its own project and the shared voice gate.

It reads every sample's ``pyproject.toml`` and ``app.yaml``, so it lands with the last of them."""

from __future__ import annotations

from _sample_files import REPO

TOUR = REPO / "app-samples" / "sdk-tour"


def test_the_sdk_tour_launcher_runs_each_samples_app_with_its_own_project_and_the_shared_gate() -> None:
    import importlib.util  # noqa: PLC0415
    import tomllib  # noqa: PLC0415

    spec = importlib.util.spec_from_file_location("sdk_tour_launch", TOUR / "launch.py")
    assert spec is not None and spec.loader is not None
    launch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch)
    assert len(launch.SAMPLES) == 12
    assert launch.sample_dir("07") == launch.sample_dir("07-delegate-a2a/") == "07-delegate-a2a"
    assert launch.sample_dir("99") is None
    for sample in launch.SAMPLES:
        stack = launch.processes(sample)
        assert [p.name for p in stack][0] == "hub" and stack[-1].name == "app"
        app = stack[-1]
        scripts = tomllib.loads((TOUR / sample / "pyproject.toml").read_text())["project"]["scripts"]
        assert scripts == {app.command: "app:app.run"}  # the launcher's name for it, run by the sample's own uv
        assert (app.project, app.config) == (sample, f"{sample}/app.yaml")
        config = (TOUR / sample / "app.yaml").read_text()
        assert "profile: ../models.json" in config and "voice_gate_yaml: ../yaml/voice_gate.yaml" in config
    assert [p.name for p in launch.processes("07-delegate-a2a")] == ["hub", "research_agent", "app"]
    assert [p.name for p in launch.processes("01-hello-voice", capture=True)] == ["hub", "capture", "app"]
