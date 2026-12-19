# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Track the dedicated process group created for one launcher command."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path


class _ProcessGroup:
    """Observe the leader's exit independently of the last worker's exit."""

    def __init__(self, leader: subprocess.Popen):
        self.leader = leader
        self.pid = leader.pid  # start_new_session=True makes this the group ID.
        self.returncode: int | None = None
        self._observation = threading.Lock()

    def poll(self) -> int | None:
        # Reaping uv immediately would lose the identity of the group we own.
        # On Linux, retain its PID until shutdown has drained the whole group.
        if sys.platform != "linux":
            self.returncode = self.leader.poll()
        else:
            # A health request can poll concurrently with supervisor cleanup.
            # Publish the observed exit before allowing any caller to reap.
            with self._observation:
                if self.returncode is None:
                    status = os.waitid(os.P_PID, self.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
                    if status is not None:
                        self.returncode = status.si_status if status.si_code == os.CLD_EXITED else -status.si_status
        return self.returncode

    def running(self) -> bool:
        if self.poll() is None:
            return True
        if self.leader.returncode is not None:
            return False
        # Zombies cannot hold a socket or receive a signal. Only reap the
        # leader once there are no live members left to signal in this group.
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                if os.getpgid(int(entry.name)) != self.pid:
                    continue
                # The parenthesized comm field can contain spaces and ')'.
                fields = (entry / "stat").read_bytes().rsplit(b")", 1)[1].split()
            except (OSError, IndexError):
                continue  # Processes may disappear during enumeration.
            if fields[0] != b"Z" and int(fields[2]) == self.pid:
                return True
        self.leader.wait()
        return False

    def wait(self, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while self.running():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(self.leader.args, timeout)
            time.sleep(min(remaining, 0.05))
