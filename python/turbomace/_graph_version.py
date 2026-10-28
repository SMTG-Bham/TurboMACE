"""One process-wide source of neighbour-graph versions.

An engine reuses its cached graph metadata (atom ordering by element, edge CSR) while the caller passes the same
positive ``version`` for same-sized systems. Every front end that builds graphs itself (the ASE calculator's Verlet
skin, the torch-sim model, user code through :func:`next_graph_version`) must therefore draw versions from this one
counter: with a counter per front end, two of them driving the same model could present the same version for
different topologies and be handed each other's stale graph.
"""

import itertools

_counter = itertools.count(1)


def next_graph_version() -> int:
    """Return a graph version that no other caller in this process has used (thread-safe)."""
    return next(_counter)
