# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serve a model using native vLLM arguments in a managed Docker container."""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

from _xr_ai_service_config import load_overlay, require_strings
from xr_ai_logging import setup_logging
from xr_ai_vllm import DEFAULT_IMAGE, gpu_compute_major, parse_config_bool, resolve_model_cache, serve, setup_hf_env

_INSTANCE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*")
_OPTION = re.compile(r"--[a-z][a-z0-9-]*")
_MANAGED_OPTIONS = {"--config", "--host", "--model", "--port"}


def _validate_vllm_args(arguments: object) -> None:
    if not isinstance(arguments, list) or any(not isinstance(arg, str) for arg in arguments):
        raise ValueError("vLLM arguments must be a list of strings")
    for arg in arguments:
        option, separator, value = arg.partition("=")
        if not _OPTION.fullmatch(option) or (separator and not value):
            raise ValueError("vLLM arguments must use --flag or --flag=value")
        if any(managed.startswith(option) for managed in _MANAGED_OPTIONS):
            raise ValueError(f"{option} is managed by the service")
        if "--revision".startswith(option) and option != "--revision":
            raise ValueError("spell out --revision so the cache resolver can read it")


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--instance", default="vllm")
    parser.add_argument("--ready-file", type=Path)
    args = parser.parse_args()

    try:
        cfg, directory = load_overlay(__file__, args.config, package_name=__package__)
        if not {"model", "port"} <= cfg.keys():
            raise ValueError("model and port are required")
        require_strings(cfg, "model", "vllm_image")
        if not _INSTANCE.fullmatch(args.instance):
            raise ValueError("instance must be a valid Docker name component")
        vllm_args = cfg["vllm_args"]
        hardware_args = cfg["default_image_args_by_compute_major"]
        if not isinstance(hardware_args, dict) or any(type(major) is not int or major < 1 for major in hardware_args):
            raise ValueError("default_image_args_by_compute_major must map positive integers to argument lists")
        for arguments in (vllm_args, *hardware_args.values()):
            _validate_vllm_args(arguments)
        spark_uma = parse_config_bool(cfg["spark_uma"], "spark_uma")
    except ValueError as exc:
        parser.error(str(exc))

    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
    port = int(cfg["port"])
    identity = f"{args.instance}-{port}"
    setup_logging(identity)
    model_cache = resolve_model_cache(cfg, directory, default="~/.cache/xr-ai/models")
    cuda_devices = setup_hf_env(cfg, model_cache)
    if hardware_args and cfg["vllm_image"] == DEFAULT_IMAGE:
        vllm_args = [*hardware_args.get(gpu_compute_major(), []), *vllm_args]
    if sum(arg.partition("=")[0] == "--revision" for arg in vllm_args) > 1:
        parser.error("specify --revision once so cache resolution and vLLM use the same revision")
    serve(
        backend="docker",
        image=cfg["vllm_image"],
        container_name=f"xr-ai-vllm-{identity}",
        log_prefix=identity,
        model=cfg["model"],
        extra_serve_args=vllm_args,
        host=cfg["host"],
        port=port,
        model_cache=model_cache,
        hf_token=os.environ.get("HF_TOKEN") or None,
        cuda_visible_devices=cuda_devices,
        ready_file=args.ready_file,
        spark_uma=spark_uma,
    )


if __name__ == "__main__":
    run()
