"""A MultiHPU worker process: ``python -m turbomace.gaudi._hpu_worker <socket fd> <card>`` (see multi.py)."""

import sys
from multiprocessing.connection import Connection

from turbomace.gaudi.multi import _worker

if __name__ == "__main__":
    conn = Connection(int(sys.argv[1]))
    try:
        program, kwargs = conn.recv()
    except EOFError:
        sys.exit(0)
    _worker(conn, int(sys.argv[2]), program, kwargs)
