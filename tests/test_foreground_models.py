# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the model preset with two real services and no inference dependencies."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(sys.platform != "linux", reason="Linux process groups"),
]

_SUPERVISOR = """
from pathlib import Path
from xr_ai_launcher import _stack as launcher
from xr_ai_model_server_stack import _stack as models

base = Path.cwd()
launcher.shutil.which = lambda _: None
launcher.load_credentials = lambda: None
models.require_credentials = lambda *_: None
models.setup_logging = lambda *_a, **_kw: base / "test.log"
models.run_model_stack(base, ((base, "one"), (base, "two")), gpu_profile="cpu")
"""

_SERVICE = """
import argparse
import os
import signal
from pathlib import Path
import yaml

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=Path, required=True)
parser.add_argument("--ready-file", type=Path, required=True)
args = parser.parse_args()
config = yaml.safe_load(args.config.read_text())
name = config["name"]
assert config["port"] == (9021 if name == "one" else 9022)
if name == "two":
    assert Path("one.started").exists()
Path(name + ".started").write_text(str(os.getpid()))
if name == "two" and os.environ["TRIGGER"] == "startup":
    raise SystemExit(7)
def stop(*_args):
    Path(name + ".stopped").touch()
    raise SystemExit(0)
signal.signal(signal.SIGTERM, stop)
args.ready_file.touch()
while True:
    signal.pause()
"""


@pytest.mark.parametrize("trigger", ["SIGTERM", "SIGINT", "startup", "runtime"])
def test_model_stack_owns_only_its_foreground_services(tmp_path, trigger):
    for name, port in [("one", 9021), ("two", 9022)]:
        package = tmp_path / name
        package.mkdir()
        (package / "__init__.py").touch()
        (package / "__main__.py").write_text(_SERVICE)
        (package / "default.yaml").write_text(f"name: {name}\nport: {port}\nmodel_cache: cache\n")
    (tmp_path / "yaml").mkdir()
    (tmp_path / "yaml/cpu.yaml").write_text("one: {}\ntwo: {}\n")
    env = os.environ | {"PYTHONPATH": os.pathsep.join(sys.path), "TRIGGER": trigger}
    output = tmp_path / "log"
    with output.open("w") as log, subprocess.Popen(
        [sys.executable, "-c", _SUPERVISOR], env=env, cwd=tmp_path, stderr=log, stdout=log,
    ) as launcher:
        try:
            if trigger != "startup":
                deadline = time.monotonic() + 10
                while "All processes ready" not in output.read_text():
                    assert launcher.poll() is None and time.monotonic() < deadline, output.read_text()
                    time.sleep(0.02)
                assert launcher.poll() is None
                if trigger == "runtime":
                    os.kill(int((tmp_path / "two.started").read_text()), signal.SIGTERM)
                else:
                    launcher.send_signal(getattr(signal, trigger))
            expected = {"startup": 7, "runtime": 1}.get(trigger, 0)
            assert launcher.wait(timeout=10) == expected, output.read_text()
            assert (tmp_path / "one.stopped").exists()
            assert (tmp_path / "two.stopped").exists() == (trigger != "startup")
            for name in ("one", "two"):
                with pytest.raises(ProcessLookupError):
                    os.kill(int((tmp_path / f"{name}.started").read_text()), 0)
        finally:
            if launcher.poll() is None:
                launcher.terminate()
                launcher.wait(timeout=10)


@pytest.mark.parametrize("leader_exits_early", [False, True])
def test_shutdown_reaps_group_even_if_leader_exits_before_worker(tmp_path, monkeypatch, leader_exits_early):
    from xr_ai_launcher import _stack

    # A wrapper can exit before its worker, even before shutdown begins.
    code = """
import os, signal, sys
from pathlib import Path
if os.fork() == 0:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    Path("worker").write_text(str(os.getpid()))
    while True:
        signal.pause()
if sys.argv[1] == "False":
    signal.pause()
"""
    monkeypatch.setattr(_stack, "_STOP_TIMEOUT", 0.1)
    with subprocess.Popen([sys.executable, "-c", code, str(leader_exits_early)],
                          cwd=tmp_path, start_new_session=True) as leader:
        group = _stack._ProcessGroup(leader)
        try:
            deadline = time.monotonic() + 5
            while not (tmp_path / "worker").exists() or (leader_exits_early and group.poll() is None):
                assert time.monotonic() < deadline
                time.sleep(0.02)
            _stack._shutdown({"service": group})
            assert leader.returncode is not None
            worker_pid = (tmp_path / "worker").read_text()
            stat = Path("/proc") / worker_pid / "stat"
            try:
                assert stat.read_bytes().rsplit(b")", 1)[1].split()[0] == b"Z"
            except FileNotFoundError:
                pass  # The orphan has already been reaped.
        finally:
            if leader.returncode is None:
                os.killpg(leader.pid, signal.SIGKILL)
