# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checks shared by the tests that compare an app sample's files with its agent sample's."""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def same_but_the_recordings_folder(copy: Path, original: Path, folder: str) -> None:
    """``copy`` is the agent sample's ``media_capture.yaml`` with one line changed: its own recordings folder."""
    text = original.read_text()
    old = next(line for line in text.splitlines() if line.startswith("out_dir: "))
    assert text.count(old) == 1
    assert copy.read_text() == text.replace(old, f"out_dir: ~/.local/share/xr-ai/captures/{folder}")
    assert copy.read_text() != text
