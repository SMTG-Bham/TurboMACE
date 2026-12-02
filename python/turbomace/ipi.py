"""i-PI socket client backed by TurboMACE (#145).

i-PI (https://ipi-code.org) runs the path-integral (and other) dynamics and asks clients for energy, forces and
virial over a socket, one configuration per request. :func:`serve` answers those requests with a TurboMACE model,
through ASE's implementation of i-PI's documented socket protocol (``ase.calculators.socketio.SocketClient``) and
:class:`~turbomace.ase.TurboMACECalculator`. That makes i-PI's features that :mod:`turbomace.pimd` does not have
(NPT barostats, PIGLET and other GLE thermostats, PIGS, replica exchange) available with TurboMACE forces.

Every request is one configuration: one bead of one replica. Several clients on the same i-PI socket share the
beads between them (i-PI sends each request to a free client), but each is still one small force call, so
:func:`turbomace.pimd.pimd`, which evaluates every bead of every walker in one batched call, is much faster on a
GPU. The measured gap is in ``docs/guide/pimd.md``.

Command line::

    turbomace-ipi --model model.tmace --structure init.xyz --unix driver     # i-PI <ffsocket mode='unix'>
    turbomace-ipi --model model.tmace --structure init.xyz --port 31415      # i-PI <ffsocket mode='inet'>

``--structure`` gives the species in i-PI's atom order (any ASE-readable file, for example i-PI's ``init.xyz``);
positions and the cell come from i-PI with every request.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

__all__ = ["ClientStats", "serve"]


@dataclass
class ClientStats:
    """What :func:`serve` did: ``requests`` force evaluations in ``seconds`` of wall time (from the first request)."""

    requests: int
    seconds: float


def serve(model, atoms, unixsocket=None, host: str = "localhost", port=None, timeout=None, log=None,
          virial=None, stress=None, device=None, precision=None, radial=None, spline_tol=None, dispersion=None,
          elements=None, spline_mem_budget=None, num_threads=None, head=None) -> ClientStats:
    """Answer an i-PI server's force requests with ``model`` until it sends EXIT.

    Parameters
    ----------
    model : TurboMACE or path
        The potential (a loaded model, or a ``.tmace`` path loaded with the load options below: CPU fp64 by
        default).
    atoms : ase.Atoms
        The species in i-PI's atom order; positions and cell are replaced by each request's.
    unixsocket : str, optional
        The name of i-PI's UNIX socket (``<address>`` of ``<ffsocket mode='unix'>``; i-PI creates
        ``/tmp/ipi_<name>``). Otherwise ``host`` and ``port`` (``mode='inet'``).
    timeout : float, optional
        Seconds to wait for each message (default: no limit).
    log : file, optional
        ASE's socket log.
    virial : bool, optional
        The older name of ``stress``, kept as an alias; a value that differs from ``stress`` raises ``ValueError``.
    stress : bool, optional
        Compute the stress and send i-PI the virial derived from it (default: when ``atoms`` is periodic), the
        name ``compute(stress=)`` uses (#477). i-PI needs it for constant pressure and for its pressure estimators.
    device, precision, radial, spline_tol, dispersion, elements, spline_mem_budget, num_threads, head : optional
        Options of :func:`turbomace.load` for a model given as a path (#474; ``head`` picks one head of a multi-head
        file, #549; ``precision`` defaults to ``"fp32"``
        on Metal, ``"fp64"`` elsewhere). With a loaded model an option that differs from its configuration raises
        ``ValueError``, and with another potential any option does (the ASE calculator's rule).

    Returns
    -------
    ClientStats
    """
    from ase.calculators.socketio import SocketClient

    from .ase import TurboMACECalculator
    from .model import resolve_potential

    if (unixsocket is None) == (port is None):
        raise ValueError("give either unixsocket or port")
    if stress is not None and virial is not None and bool(stress) != bool(virial):
        raise ValueError(f"stress={stress!r} and virial={virial!r} disagree: virial is the older name of stress, "
                         "give one of them")
    if stress is None:
        stress = virial
    tm = resolve_potential(model, "turbomace.ipi.serve", device=device, precision=precision, radial=radial,
                           spline_tol=spline_tol, dispersion=dispersion, elements=elements,
                           spline_mem_budget=spline_mem_budget, num_threads=num_threads, head=head)  # the ASE calculator's
    a = atoms.copy()
    a.calc = TurboMACECalculator(tm)
    use_stress = bool(a.pbc.all()) if stress is None else bool(stress)
    client = SocketClient(host=host, port=port, unixsocket=unixsocket, timeout=timeout, log=log)
    n, t0 = 0, None
    try:
        for _ in client.irun(a, use_stress=use_stress):
            if t0 is None:
                t0 = time.perf_counter()
            n += 1
    finally:
        client.close()
    return ClientStats(requests=n, seconds=0.0 if t0 is None else time.perf_counter() - t0)


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(prog="turbomace-ipi", description="Serve an i-PI socket with TurboMACE forces.")
    p.add_argument("--model", required=True, help="a .tmace model")
    p.add_argument("--structure", required=True, help="species in i-PI's atom order (e.g. i-PI's init.xyz)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--unix", help="i-PI's UNIX socket name (<address> of <ffsocket mode='unix'>)")
    g.add_argument("--port", type=int, help="i-PI's TCP port (<ffsocket mode='inet'>)")
    p.add_argument("--host", default="localhost")
    p.add_argument("--device", default="cpu", help="cpu or cuda (default cpu)")
    p.add_argument("--precision", default="fp64", choices=["fp64", "fp32"])
    p.add_argument("--timeout", type=float, default=None)
    args = p.parse_args(argv)

    from ase.io import read

    import turbomace

    model = turbomace.load(args.model, device=args.device, precision=args.precision)
    stats = serve(model, read(args.structure), unixsocket=args.unix, host=args.host, port=args.port,
                  timeout=args.timeout)
    rate = stats.requests / stats.seconds if stats.seconds else 0.0
    print(f"turbomace-ipi: {stats.requests} requests in {stats.seconds:.6f} s ({rate:.1f} per second)")


if __name__ == "__main__":
    main()
