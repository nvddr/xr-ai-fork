# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The lab-instruments sample keeps the lab-instrument-monitoring agent sample's files and prompts."""

from __future__ import annotations

from _sample_files import REPO, same_but_the_recordings_folder


def test_the_lab_instruments_sample_carries_its_agent_samples_files_and_prompts_unchanged() -> None:
    agent_sample = REPO / "agent-samples" / "lab-instrument-monitoring"
    sample = REPO / "app-samples" / "lab-instruments"
    for name in ("models.json", "voice_gate.yaml", "device_map.yaml"):
        assert (sample / "yaml" / name).read_bytes() == (agent_sample / "yaml" / name).read_bytes()
    capture = "yaml/media_capture.yaml"
    same_but_the_recordings_folder(sample / capture, agent_sample / capture, "xr-ai-app-lab-instruments")
    prompts = sorted((sample / "prompts").glob("*.txt"))
    assert len(prompts) == 4
    for prompt in prompts:
        original = agent_sample / "worker" / "lab_instrument_monitoring_worker" / "prompts" / prompt.name
        assert prompt.read_bytes() == original.read_bytes()
