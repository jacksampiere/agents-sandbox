"""Linux-only fold worker, appended to the unchanged pilot bootstrap inside Docker.

Only the trusted supervisor forks. It stores inert fitted bytes, never reads test data
and never executes submissions or unpickles state. Children have no writable files,
process creation, networking or IPC beyond their designated result descriptor.
"""

import contextlib
import ctypes as ct
import io
import json
import math
import os
import pickle
import random
import struct
import sys

import numpy as np


def restrict():
    # libseccomp resolves syscall numbers for the image architecture. Fail closed.
    lib = ct.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ct.c_void_p
    ctx = ct.c_void_p(lib.seccomp_init(0x00050001))  # SCMP_ACT_ERRNO(EPERM)
    if not ctx:
        raise RuntimeError("Cannot initialize seccomp")
    allow = 0x7FFF0000
    calls = """read readv write writev close lseek pread64 fstat newfstatat statx
        getdents64 readlink readlinkat access faccessat faccessat2 getcwd
        mmap mprotect munmap mremap madvise brk futex sched_getaffinity
        rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack getrandom
        getpid gettid getppid getuid geteuid getgid getegid uname sysinfo
        clock_gettime gettimeofday getrusage times exit exit_group"""
    for name in calls.split():
        number = lib.seccomp_syscall_resolve_name(name.encode())
        if number >= 0 and lib.seccomp_rule_add(ctx, allow, number, 0):
            raise RuntimeError(name)

    # Allow imports from the read-only runtime. Block writable opens even in /tmp.
    class Comparison(ct.Structure):
        _fields_ = [
            ("arg", ct.c_uint),
            ("op", ct.c_uint),
            ("mask", ct.c_uint64),
            ("value", ct.c_uint64),
        ]

    flags = os.O_ACCMODE | os.O_CREAT | os.O_TRUNC | os.O_APPEND
    readonly = Comparison(2, 7, flags, 0)  # SCMP_CMP_MASKED_EQ
    openat = lib.seccomp_syscall_resolve_name(b"openat")
    if lib.seccomp_rule_add_array(ctx, allow, openat, 1, ct.byref(readonly)) or lib.seccomp_load(
        ctx
    ):
        raise RuntimeError("Could not restrict worker")
    lib.seccomp_release(ctx)


def candidate(code):
    # Python reseeds its global generator after fork. Start both workers identically.
    random.seed(123)
    np.random.seed(123)
    scope = {"__name__": "submission"}
    exec(code, scope)  # noqa: S102 - disposable sandbox child only
    return scope


def wait(pid):
    status = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
    if status:
        print(f"Worker exit status {status}", file=sys.stderr)
        sys.exit(70 if status == 70 else 65)


@contextlib.contextmanager
def setup():
    # Failures in trusted input loading or sandbox setup stop the batch.
    try:
        yield
    except Exception as exc:  # noqa: BLE001 - boundary before candidate execution
        print(f"Worker setup failed: {exc!r}", file=sys.stderr)
        sys.exit(70)


def prediction(pid, reader):
    # Only a successful child can supply a result. No worker stdout reaches the host.
    with os.fdopen(reader, "rb") as stream:
        raw = stream.read(9)
    wait(pid)
    if len(raw) != 8 or not math.isfinite(value := struct.unpack("!d", raw)[0]):
        print("Expected one finite worker result", file=sys.stderr)
        sys.exit(65)
    return value


def fold(wire, subjects, record):
    # PR_SET_DUMPABLE=0 denies children access to supervisor memory and /proc/.../fd.
    if ct.CDLL(None).prctl(4, 0, 0, 0, 0):
        raise RuntimeError("Cannot protect supervisor")
    code = json.loads(wire.readline())
    # Warm common imports once before forking single-threaded workers.
    if "scipy" in code:
        import scipy.signal
        import scipy.stats  # noqa: F401
    if "pandas" in code:
        import pandas  # noqa: F401
    r, w = os.pipe()
    fit_pid = os.fork()
    if not fit_pid:
        os.close(r)
        os.close(0)
        os.dup2(w, 1)
        os.close(w)
        with contextlib.redirect_stdout(sys.stderr):
            with setup():
                training = list(subjects())
                restrict()
            state = candidate(code)["fit"](training)
            pickle.dump(state, sys.__stdout__.buffer, protocol=5)
        os._exit(0)
    os.close(w)
    with os.fdopen(r, "rb") as stream:
        frozen = stream.read(128 * 1024**2 + 1)
    wait(fit_pid)
    if not frozen or len(frozen) > 128 * 1024**2:
        print("Invalid fit size", file=sys.stderr)
        sys.exit(65)
    print("ready", flush=True)
    while True:
        r, w = os.pipe()
        pid = os.fork()
        if pid:
            os.close(w)
            print(json.dumps(prediction(pid, r), allow_nan=False), flush=True)
            continue
        os.close(r)
        os.dup2(2, 1)
        with setup():
            pair = []
            for lead, sizes in json.loads(wire.readline()):
                pair.append(record(lead, [io.BytesIO(wire.read(n)) for n in sizes]))
            os.close(0)
            restrict()
        with contextlib.redirect_stdout(sys.stderr):
            predict = candidate(code)["predict"]
            value = float(predict(pickle.loads(frozen), *pair))
        os.write(w, struct.pack("!d", value))
        os._exit(0)
