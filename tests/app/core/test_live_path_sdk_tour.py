# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The SDK tour keeps the conversation-example agent sample's hub, voice and capture files."""

from __future__ import annotations

from _sample_files import REPO, same_but_the_recordings_folder

TOUR = REPO / "app-samples" / "sdk-tour"


def test_the_sdk_tour_group_carries_the_conversation_agent_samples_hub_and_voice_files() -> None:
    agent_sample = REPO / "agent-samples" / "conversation-example" / "yaml"
    assert (TOUR / "yaml" / "voice_gate.yaml").read_bytes() == (agent_sample / "voice_gate.yaml").read_bytes()
    capture = "media_capture.yaml"
    same_but_the_recordings_folder(TOUR / "yaml" / capture, agent_sample / capture, "xr-ai-app-sdk-tour")
    hub = (TOUR / "yaml" / "device_io_hub.yaml").read_text()
    assert hub == (agent_sample / "device_io_hub.yaml").read_text()  # the same depth as the agent sample's
    assert (TOUR / "yaml" / "../../../client-samples/web").resolve() == REPO / "client-samples" / "web"
