"""collect.py OUT.jsonl LOG [LOG ...] -- the result lines of the domain-decomposition harness, one JSON record each.

Reads the lines dd.py, cap_dd.py and the job scripts print (``DD``, ``DDPROF``, ``HALO``, ``MODE``, ``CAP``,
``CAPSEARCH``, ``MEMREP``, ``OPS``) from job logs and writes ``{"job", "log", "kind", "data"}`` per line (``data`` the
parsed JSON, or ``{"raw": text}`` for a line a job script had cut short). A marker can follow other ranks' output on
the same line (NCCL_DEBUG), so it is looked for anywhere in the line. The job id is the last ``-<digits>`` of the log's
file name (or of its directory, for per-case logs)."""
import json
import re
import sys
from pathlib import Path

KINDS = ("DDPROF", "CAPSEARCH", "MEMREP", "HALO", "MODE", "CAP", "DD")
MARK = re.compile(r"(?<![A-Za-z])(" + "|".join(KINDS) + r") (\{.*)$")


def parse(text, repair=True):
    # Some job scripts cut the DD line before its "imbalance" field.
    suffixes = ("", "}", "}}") if repair else ("",)
    for extra in suffixes:
        try:
            return json.loads(text + extra)
        except json.JSONDecodeError:
            continue
    return {"raw": text}


def job_of(path):
    for part in (path.stem, path.parent.name):
        m = re.search(r"-(\d{5,})(?:\D|$)", part)
        if m:
            return m.group(1)
    return None


def records(path):
    """Stream a collected archive or an original job log, retaining the source of each row."""
    path = Path(path)
    job = job_of(path)
    with path.open(errors="replace") as f:
        for line in f:
            if path.suffix == ".jsonl":
                if line.strip():
                    rec = json.loads(line)
                    if not isinstance(rec, dict):
                        raise ValueError(f"{path} needs a JSON object per line")
                    yield rec
            elif line.startswith("OPS "):
                yield dict(job=job, log=path.name, kind="OPS", data={"raw": line[4:].rstrip("\r\n")})
            else:
                m = MARK.search(line)
                if m:
                    yield dict(job=job, log=path.name, kind=m.group(1), data=parse(m.group(2), repair=m.group(1) == "DD"))


def main(out, logs):
    inputs = sorted({Path(p) for p in logs})
    if Path(out).exists() and any(log.samefile(out) for log in inputs):
        raise ValueError("choose an output distinct from the source logs")
    n = 0
    with open(out, "w") as f:
        for log in inputs:
            for rec in records(log):
                f.write(json.dumps(rec, sort_keys=True) + "\n")
                n += 1
    print(f"{n} records from {len(inputs)} logs -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
