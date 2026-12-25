"""Docker CLI boundary. Never import or run a submission on the host."""

import json
import os
import select
import shutil
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

from leadshift import PROJECT_ROOT

DOCKER = shutil.which("docker") or str(Path.home() / ".docker/bin/docker")
BOOT = PROJECT_ROOT / "sandbox"


def docker(*args):
    return subprocess.check_output([DOCKER, *args], text=True, timeout=30).strip()


def image_id():
    return docker("image", "inspect", "--format", "{{.Id}}", "eeg-pilot")


def verify(info, mounts):
    h = info["HostConfig"]
    cfg = info["Config"]
    actual = {
        m["Destination"]: m["Source"] for m in info["Mounts"] if m["Type"] == "bind" and not m["RW"]
    }
    if not (
        actual == mounts
        and all(
            m["Type"] == "bind"
            and not m["RW"]
            or m["Type"] == "tmpfs"
            and m["Destination"] == "/tmp"
            for m in info["Mounts"]
        )
        and h["NetworkMode"] == "none"
        and h["ReadonlyRootfs"]
        and not h["Privileged"]
        and h["Tmpfs"] == {"/tmp": "rw,noexec,nosuid,size=128m,mode=1777"}
        and h["LogConfig"]["Type"] == "none"
        and h["MemorySwap"] == h["Memory"]
        and h["Memory"] == 2 * 1024**3
        and h["NanoCpus"] == 10**9
        and h["PidsLimit"] == 64
        and h["CapDrop"] == ["ALL"]
        and "no-new-privileges" in h["SecurityOpt"]
        and cfg["User"] == "65534:65534"
        and all(
            e.split("=")[0]
            in {
                "PATH",
                "LANG",
                "GPG_KEY",
                "PYTHON_VERSION",
                "PYTHON_SHA256",
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "PYTHONHASHSEED",
            }
            for e in cfg["Env"]
        )
    ):
        raise RuntimeError("Unexpected Docker configuration")


@contextmanager
def container(image, folder, arm, work=False):
    if arm not in ("A", "B", "C"):
        raise ValueError("Unknown arm")
    mounts = {"/data/common": str(folder / "common")}
    if arm != "A":
        mounts["/data/extra"] = str(folder / "extra")
    if work and arm == "C":
        mounts["/geometry.py"] = str(BOOT / "geometry.py")
    binds = [
        arg
        for target, path in mounts.items()
        for arg in ("--mount", f"type=bind,src={path},dst={target},readonly")
    ]
    cid = docker(
        "create",
        "-i",
        "--network",
        "none",
        "--read-only",
        "--user",
        "65534:65534",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=128m,mode=1777",
        "--memory",
        "2g",
        "--memory-swap",
        "2g",
        "--cpus",
        "1",
        "--pids-limit",
        "64",
        "--log-driver",
        "none",
        "-e",
        "OPENBLAS_NUM_THREADS=1",
        "-e",
        "OMP_NUM_THREADS=1",
        "-e",
        "PYTHONHASHSEED=123",
        *binds,
        image,
        "python",
        "-B",
        "-u",
        "-c",
        (BOOT / "runner.py").read_text(),
        "work" if work else "score",
    )
    proc = None
    try:
        verify(json.loads(docker("inspect", cid))[0], mounts)
        proc = subprocess.Popen(
            [DOCKER, "start", "-ai", cid],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )

        def check_exit():
            # A lost Docker attachment is retryable. A crashed worker is a candidate failure.
            state = json.loads(docker("inspect", cid))[0]["State"]
            if (
                state["Status"] != "exited"
                or state["Error"]
                or state["ExitCode"] in (125, 126, 127)
            ):
                raise OSError("Docker failed to start or lost its connection to the worker")

        def exchange(payload=b"", limit=128, timeout=45):
            deadline = time.monotonic() + timeout
            data = bytearray()
            payload = memoryview(payload)
            while True:
                r, w, _ = select.select(
                    [proc.stdout],
                    [proc.stdin] if payload else [],
                    [],
                    max(0, deadline - time.monotonic()),
                )
                if not (r or w) or time.monotonic() > deadline:
                    raise TimeoutError("Container timeout")
                if w:
                    try:
                        payload = payload[os.write(proc.stdin.fileno(), payload[:4096]) :]
                    except BrokenPipeError:
                        check_exit()
                        raise
                if r:
                    chunk = os.read(proc.stdout.fileno(), 4096)
                    if not chunk:
                        check_exit()
                        raise RuntimeError("Container exited without a valid response")
                    data.extend(chunk)
                    if len(data) > limit:
                        raise ValueError("Response too large")
                    if b"\n" in data:
                        if payload or data.count(b"\n") != 1 or not data.endswith(b"\n"):
                            raise ValueError("Invalid response framing")
                        return data.decode().strip()

        yield exchange
    finally:
        try:
            docker("rm", "-f", cid)
        finally:
            if proc:
                proc.kill()
                proc.wait()
                proc.stdin.close()
                proc.stdout.close()
