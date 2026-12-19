# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Foreground lifecycle for the pip-installed vLLM CLI."""
from __future__ import annotations

import logging
import subprocess
from pathlib import Path

from . import _lifecycle

log = logging.getLogger(__name__)


def _stop_child(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2)


def run(
    *,
    log_prefix: str,
    vllm_argv: list[str],
    host: str,
    port: int,
    ready_file: Path | None,
) -> None:
    health_url = _lifecycle.health_url(host, port)
    executable = vllm_argv[0]
    with _lifecycle.shutdown_signals() as shutdown:
        _lifecycle.require_free_port(host, port)
        shutdown.check()
        print(
            f"[{log_prefix}] Launching vLLM (pip)  http://{host}:{port}/v1",
            flush=True,
        )
        try:
            proc = subprocess.Popen(vllm_argv)
        except OSError as exc:
            log.error(
                "could not start pip vLLM executable %s for %s: %s",
                executable,
                health_url,
                exc,
            )
            raise

        try:
            try:
                _lifecycle.wait_until_healthy(
                    health_url,
                    is_alive=lambda: proc.poll() is None,
                    shutdown=shutdown,
                )
            except _lifecycle.BackendExited:
                log.error(
                    "pip vLLM executable %s exited before readiness at %s (rc=%s)",
                    executable,
                    health_url,
                    proc.poll(),
                )
                raise

            shutdown.check()
            log.info("Ready  →  http://localhost:%d/v1", port)
            with _lifecycle.ready_marker(ready_file):
                while proc.poll() is None:
                    shutdown.wait(0.2)
                shutdown.check()
                if proc.returncode:
                    raise SystemExit(proc.returncode)
        finally:
            _stop_child(proc)
