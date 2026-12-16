# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The model-server launchers of the app-sample groups (``app-samples/<group>/model-servers``).

``run_model_stack`` resolves ``services/`` from ``base.parents[2]`` and needs each placement file to name exactly the
services it starts; nothing else runs the launchers in tests, so these checks read what they would load.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
SAMPLES = REPO / "app-samples"
GPU_PROFILES = {"dual_48G_ada", "blackwell_96G", "spark_128G"}
# A group's launcher has its placement files beside it (yaml/); a sample not grouped yet has its own launcher.
GROUP_LAUNCHERS = sorted(p for p in SAMPLES.glob("*/model-servers/main.py") if (p.parent / "yaml").is_dir())


def _launcher(path: Path):
    spec = importlib.util.spec_from_file_location(f"app_samples_model_servers_{path.parents[1].name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _body(path: Path) -> dict:
    data = yaml.safe_load(path.read_text())
    assert isinstance(data, dict), path
    return data


def test_there_is_a_group() -> None:
    assert GROUP_LAUNCHERS


@pytest.mark.parametrize("path", GROUP_LAUNCHERS, ids=lambda p: p.parents[1].name)
def test_a_group_launcher_starts_exactly_the_services_of_its_placement_files(path: Path) -> None:
    launcher = _launcher(path)
    base = launcher._BASE
    assert base == path.parent and base.parents[2] == REPO  # where run_model_stack finds services/
    placements = {p.stem: p for p in (base / "yaml").glob("*.yaml")}
    assert set(placements) == GPU_PROFILES
    for placement in placements.values():
        assert list(_body(placement)) == list(launcher._SERVICES), placement  # exactly, in launch order


@pytest.mark.parametrize("path", GROUP_LAUNCHERS, ids=lambda p: p.parents[1].name)
def test_a_groups_samples_use_the_group_launcher_only(path: Path) -> None:
    group = path.parents[1]
    agent_servers = re.compile(r"agent-samples\W+[\w-]+\W+model-servers")
    for sample in (p.parent for p in group.glob("*/app.py")):
        assert not (sample / "model-servers").exists(), sample
    for file in group.rglob("*"):
        if file.suffix in {".py", ".md", ".toml", ".yaml", ".json"} and not {".venv", "__pycache__"} & set(file.parts):
            assert not agent_servers.search(file.read_text(errors="replace")), file


def test_a_service_has_the_same_settings_in_every_group_and_agent_sample() -> None:
    for profile in GPU_PROFILES:
        seen: dict[str, tuple[Path, object]] = {}
        files = [
            *SAMPLES.glob(f"*/model-servers/yaml/{profile}.yaml"),
            *(REPO / "agent-samples").glob(f"*/model-servers/yaml/{profile}.yaml"),
        ]
        for path in files:
            for service, settings in _body(path).items():
                first = seen.setdefault(service, (path, settings))
                assert settings == first[1], f"{service}: {path} differs from {first[0]}"
