# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Launch the speech, language, and vision model servers for the sample.

This entry point selects batch STT, acknowledgement TTS, an LLM, and the captioning
VLM. Capture uses STT, TTS, and the VLM; the LLM is available but is not called
by the capture worker. Guide mode uses all four services for guidance and verification.
Batch STT accepts narration without speaker enrollment. The shared model-stack
launcher combines server defaults with this directory's GPU-profile YAML and
handles startup, readiness, and explicit shutdown independently of the worker.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from xr_ai_model_server_stack import run_model_stack

_BASE = Path(__file__).resolve().parent
_PROJECTS = _BASE.parents[2] / "services"
_SERVERS = (
    (_PROJECTS / "stt-server", "stt_server"),
    (_PROJECTS / "pocket-tts", "pocket_tts_server"),
    (_PROJECTS / "nemotron-omni-llm", "nemotron_omni_llm_server"),
    (_PROJECTS / "vlm-server", "vlm_server"),
)


def run() -> None:
    """Run the sample's model servers in the foreground."""
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="Keep this terminal open. Press Ctrl+C to stop all launched models.",
    )
    parser.add_argument(
        "--gpu-profile", metavar="NAME",
        help="Select a hardware profile for the foreground model servers.",
    )
    args = parser.parse_args()
    try:
        run_model_stack(_BASE, _SERVERS, gpu_profile=args.gpu_profile)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    run()
