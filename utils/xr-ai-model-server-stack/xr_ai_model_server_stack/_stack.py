# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compose sample configs and delegate lifecycle to existing server utilities."""
from __future__ import annotations

import shutil
import tempfile
from importlib.machinery import PathFinder
from importlib.resources import as_file, files
from importlib.util import module_from_spec
from pathlib import Path

import yaml
from xr_ai_launcher import Process, detect_gpu_config, require_credentials, run_stack
from xr_ai_logging import setup_logging


def _defaults(project: Path, command: str) -> dict:
    # Read the same package uv will launch without importing its inference
    # dependencies or adding its project to the orchestrator's sys.path.
    spec = PathFinder.find_spec(command, [str(project)])
    if spec is None or spec.submodule_search_locations is None:
        raise ValueError(f"cannot find package {command} in {project}")
    with as_file(files(module_from_spec(spec)).joinpath("default.yaml")) as path:
        config = _read_yaml(path)
        cache = config.get("model_cache")
        if isinstance(cache, str) and cache:
            config["model_cache"] = str((path.parent / cache).resolve())
    return config


def _read_yaml(path: Path) -> dict:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"{path}: could not read YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    return data


def _configs(base: Path, servers: tuple[tuple[Path, str], ...], profile: str | None) -> dict[str, dict]:
    commands = [command for _, command in servers]
    if len(commands) != len(set(commands)) or not all(command.isidentifier() for command in commands):
        raise ValueError("model server commands must be distinct Python package names")
    overrides_path = base / "yaml" / f"{profile}.yaml"
    overrides = {}
    if profile is not None:
        profiles = {path.stem for path in (base / "yaml").glob("*.yaml")}
        if profile not in profiles:
            raise ValueError(f"unknown GPU profile {profile!r}; available: {', '.join(sorted(profiles))}")
        overrides = _read_yaml(overrides_path)
        if set(overrides) != set(commands):
            raise ValueError(f"{overrides_path}: must contain exactly these servers: {', '.join(commands)}")
    configs = {}
    for project, command in servers:
        config = _defaults(base / project, command)
        override = overrides.get(command, {})
        if not isinstance(override, dict):
            raise ValueError(f"{overrides_path}: {command} must be a mapping")
        config.update(override)
        cache_value = config.get("model_cache")
        if not isinstance(cache_value, str) or not cache_value:
            raise ValueError(f"{command}: model_cache must be a non-empty path")
        if "model_cache" in override:
            config["model_cache"] = str((overrides_path.parent / cache_value).resolve())
        port = config.get("port")
        if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
            raise ValueError(f"{command}: port must be an integer between 1 and 65535")
        configs[command] = config
    if len({config["port"] for config in configs.values()}) != len(configs):
        raise ValueError("model services must use distinct ports")
    return configs


def _processes(
    base: Path, servers: tuple[tuple[Path, str], ...], configs: dict[str, dict], directory: Path,
) -> list[Process]:
    processes = []
    for project, command in servers:
        config = configs[command]
        path = directory / f"{command}.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        path.chmod(0o600)
        processes.append(Process(
            command, base / project, command, config=path, port=config["port"],
        ))
    return processes


def run_model_stack(
    base: Path,
    servers: tuple[tuple[Path, str], ...],
    *,
    gpu_profile: str | None = None,
) -> None:
    """Run the local inference stack in the foreground until interrupted.

    ``base`` is the sample's model-server project directory. ``servers`` lists
    pairs of uv project paths and entry-point commands in launch order.
    Relative project paths resolve against ``base``. Each command must name
    its Python package, which supplies ``default.yaml``. The selected
    ``base/yaml/<gpu_profile>.yaml`` must contain exactly one override mapping
    per command. Overrides replace whole top-level settings.

    ``gpu_profile`` selects a checked-in profile by filename stem; ``None``
    detects the hardware automatically. Startup requires ``HF_TOKEN``.
    Each server signals readiness before the next starts. Keep this process
    running while starting or restarting the sample separately. SIGINT,
    SIGTERM or a service failure shuts down all servers started by this run.
    Leave independently operated endpoints out of ``servers``.

    Raises:
        ValueError: The selected profile or server configuration is invalid.
        RuntimeError: GPU inventory fails.
        SystemExit: Credentials are absent or a server exits unexpectedly.
    """
    base = base.resolve()
    log_file = setup_logging("orchestrator", namespace=f"{base.parent.name}-models")
    configs = _configs(base, servers, gpu_profile or detect_gpu_config())
    require_credentials("HF_TOKEN")
    directory = tempfile.mkdtemp(prefix="model-configs-", dir=log_file.parent)
    try:
        processes = _processes(base, servers, configs, Path(directory))
        run_stack(processes, base)
    except BaseException:
        # Keep failure-summary Config paths usable, without retaining inline HF credentials.
        for command, config in configs.items():
            path = Path(directory) / f"{command}.yaml"
            if path.exists() and config.get("hf_token"):
                path.write_text(yaml.safe_dump({**config, "hf_token": ""}, sort_keys=False), encoding="utf-8")
        raise
    else:
        shutil.rmtree(directory)
