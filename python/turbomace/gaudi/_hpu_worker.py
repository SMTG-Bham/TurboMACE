"""A MultiHPU worker process: ``python -m turbomace.gaudi._hpu_worker <socket fd> <card> [cpu,cpu,...]`` (see
multi.py). The CPU share is applied before anything else is imported, so every thread pool sizes itself to it."""

import os
import sys

if __name__ == "__main__":
    if len(sys.argv) > 3 and sys.argv[3]:
        os.sched_setaffinity(0, {int(c) for c in sys.argv[3].split(",")})
    from multiprocessing.connection import Connection

    from turbomace.gaudi.multi import _worker

    conn = Connection(int(sys.argv[1]))
    try:
        program, kwargs = conn.recv()
    except EOFError:
        sys.exit(0)
    _worker(conn, int(sys.argv[2]), program, kwargs)
