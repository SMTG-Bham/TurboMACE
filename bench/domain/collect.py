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


def parse(text):
    for extra in ("", "}", "}}"):  # job scripts cut the DD line before its "imbalance" field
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


def main(out, logs):
    n = 0
    with open(out, "w") as f:
        for log in sorted({Path(p) for p in logs}):
            job = job_of(log)
            for line in log.read_text(errors="replace").splitlines():
                if line.startswith("OPS "):
                    rec = dict(job=job, log=log.name, kind="OPS", data={"raw": line[4:]})
                else:
                    m = MARK.search(line)
                    if not m:
                        continue
                    rec = dict(job=job, log=log.name, kind=m.group(1), data=parse(m.group(2)))
                f.write(json.dumps(rec, sort_keys=True) + "\n")
                n += 1
    print(f"{n} records from {len(set(logs))} logs -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
