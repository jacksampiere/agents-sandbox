"""Only this bootstrap and explicitly selected arrays enter the container."""

import contextlib
import io
import json
import random
import sys
import traceback
from pathlib import Path

import numpy as np

random.seed(123)
np.random.seed(123)
wire = sys.stdin.buffer


def record(lead, files):
    result = {"lead": lead}
    for file in files:
        with np.load(file, allow_pickle=False) as arrays:
            result.update(arrays)
    return result


def subjects():
    for folder in sorted(Path("/data/common").iterdir()):

        def load(name, lead, folder=folder):
            paths = [folder / f"{name}_{lead}.npz"]
            if Path("/data/extra").exists():
                paths.append(Path("/data/extra") / folder.name / paths[0].name)
            return record(lead, paths)

        yield {
            name: {lead: load(name, lead) for lead in "FP"} for name in ("control", "intervention")
        }


class Output(io.StringIO):
    def write(self, text):
        return super().write(text[: max(0, 4001 - self.tell())])


def workbench():
    scope = {"subjects": list(subjects()), "np": np}
    if Path("/geometry.py").exists():
        sys.path.insert(0, "/")
    print("ready", flush=True)
    for line in wire:
        capture = Output()
        with contextlib.redirect_stdout(capture), contextlib.redirect_stderr(capture):
            try:
                exec(json.loads(line), scope)  # noqa: S102 - isolated Docker worker only
            except Exception:  # noqa: BLE001 - return workbench exceptions
                traceback.print_exc(limit=4)
        result = capture.getvalue()
        print(json.dumps(result[:4000] + ("[truncated]" if len(result) > 4000 else "")), flush=True)


def replay():
    scope = {}
    with contextlib.redirect_stdout(sys.stderr):
        exec(json.loads(wire.readline()), scope)  # noqa: S102 - isolated Docker worker only
        state = scope["fit"](list(subjects()))
    print("ready", flush=True)
    pair = []
    for lead, sizes in json.loads(wire.readline()):
        pair.append(record(lead, [io.BytesIO(wire.read(n)) for n in sizes]))
    with contextlib.redirect_stdout(sys.stderr):
        value = scope["predict"](state, *pair)
    print(json.dumps(float(value), allow_nan=False), flush=True)


if __name__ == "__main__":
    (workbench if sys.argv[1] == "work" else replay)()
