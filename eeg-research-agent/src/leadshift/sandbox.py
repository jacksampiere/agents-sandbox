"""Docker CLI boundary. Never import or run a submission on the host."""

import json
import os
import select
import shutil
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from leadshift import PROJECT_ROOT, runio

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
def container(image, folder, arm, work=False, *, fold=False):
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
    runner = (BOOT / "runner.py").read_text()
    if fold:
        if work:
            raise ValueError("Fold replay cannot be a workbench")
        runner = (
            runner.split('if __name__ == "__main__":')[0]
            + (BOOT / "fold.py").read_text()
            + "\nfold(wire, subjects, record)"
        )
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
        runner,
        "work" if work else "score",
    )
    proc = None
    try:
        verify(json.loads(docker("inspect", cid))[0], mounts)
        proc = subprocess.Popen(
            [DOCKER, "start", "-ai", cid],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE if fold else subprocess.DEVNULL,
            bufsize=0,
        )

        readers = [proc.stdout]
        if fold:
            readers.append(proc.stderr)
        tail = bytearray()

        def check_exit():
            # Fold supervisor exits 65 for invalid submissions, 70 for setup, 1 on a supervisor exception.
            state = json.loads(docker("inspect", cid))[0]["State"]
            if (
                state["Status"] != "exited"
                or state["Error"]
                or state["ExitCode"] in (125, 126, 127)
                or (fold and state["ExitCode"] in (1, 70))
            ):
                raise OSError(f"Docker or worker setup failure (exit {state['ExitCode']})")

        def exchange(payload=b"", limit=128, timeout=45):
            tail.clear()
            deadline = time.monotonic() + timeout
            data = bytearray()
            payload = memoryview(payload)
            while True:
                r, w, _ = select.select(
                    readers,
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
                if proc.stderr in r:
                    diagnostic = os.read(proc.stderr.fileno(), 4096)
                    if not diagnostic:
                        readers.remove(proc.stderr)
                    tail.extend(diagnostic)
                    del tail[:-4096]
                if proc.stdout in r:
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

        try:
            yield exchange
        except Exception as exc:
            if fold:
                # Never put candidate stderr in the agent trace, public archive or tool result.
                with tempfile.NamedTemporaryFile(
                    dir=runio.RUNS_ROOT,
                    prefix="worker-" + runio.new_run_id(arm) + "-",
                    suffix=".log",
                    delete=False,
                ) as log:
                    log.write(
                        f"{arm} {type(exc).__name__}: {exc} ({exc.__cause__})\n".encode()[:512]
                    )
                    log.write(tail)
                exc.add_note(f"Private worker log: {log.name}")
            raise
    finally:
        try:
            docker("rm", "-f", cid)
        finally:
            if proc:
                proc.kill()
                proc.wait()
                proc.stdin.close()
                proc.stdout.close()
                if proc.stderr is not None:
                    proc.stderr.close()
