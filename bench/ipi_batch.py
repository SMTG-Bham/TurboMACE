"""Serve several i-PI sockets in one benchmark process with a shared model or GPU pool.

i-PI supplies one bead per request. Each socket has its own ASE client and a
single outstanding request. Only the main thread enters the model. It can
flush a partial batch even when some sockets have no work.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import Future
from dataclasses import dataclass
import json
from queue import Empty, Queue
import threading
import time

import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.socketio import SocketClient
from ase.parallel import DummyMPI
from ase.stress import full_3x3_to_voigt_6_stress

_TIMEOUT = 120.


@dataclass
class _Request:
    atoms: object
    reply: Future
    start: float


class _Calculator(Calculator):
    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def __init__(self, queue):
        super().__init__()
        self.queue = queue

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        reply = Future()
        self.queue.put(_Request(self.atoms, reply, time.perf_counter()))
        self.results = reply.result(timeout=_TIMEOUT)


def _socket(queue, index, address, atoms, stress):
    try:
        structure = atoms.copy()
        structure.calc = _Calculator(queue)
        client = SocketClient(unixsocket=address, comm=DummyMPI(), timeout=_TIMEOUT)
        first, requests = None, 0
        try:
            for _ in client.irun(structure, use_stress=stress):
                if first is None:
                    first = time.perf_counter()
                requests += 1
        finally:
            client.close()
        queue.put((index, requests, time.perf_counter() - first if first is not None else 0.))
    except BaseException as error:
        queue.put(error)


def _compute(model, structures, stress):
    """Split the flat forces in input order and return ASE energies and stresses."""
    result = model.compute(structures, forces=True, stress=stress)
    sizes = [len(a) for a in structures]
    shapes = {"energy": (len(sizes),), "forces": (sum(sizes), 3)}
    if stress:
        shapes["stress"] = (len(sizes), 3, 3)
    for key, shape in shapes.items():
        if np.shape(result[key]) != shape or not np.isfinite(result[key]).all():
            raise ValueError(f"invalid {key} in i-PI batch")
    rows, start = [], 0
    for i, size in enumerate(sizes):
        energy = float(result["energy"][i])
        row = dict(energy=energy, free_energy=energy, forces=result["forces"][start:start + size].copy())
        if stress:
            row["stress"] = full_3x3_to_voigt_6_stress(result["stress"][i])
        rows.append(row)
        start += size
    return rows


def _drive(queue, model, clients, wait, stress):
    """Flush on a full batch or a deadline measured from the oldest request."""
    counts, seconds = [0] * clients, [0.] * clients
    remaining, pending = clients, []
    batches = Counter()
    start = end = None
    while remaining:
        timeout = max(0., pending[0].start + wait - time.perf_counter()) if pending else _TIMEOUT
        try:
            item = queue.get(timeout=timeout)
        except Empty:
            if not pending:
                raise TimeoutError("no i-PI socket activity for 120 seconds") from None
        else:
            if isinstance(item, BaseException):
                raise item
            if isinstance(item, _Request):
                pending.append(item)
                if start is None:
                    start = item.start
            else:
                i, count, duration = item
                counts[i], seconds[i] = count, duration
                remaining -= 1
            if len(pending) < remaining or not pending:
                continue
        rows = _compute(model, [r.atoms for r in pending], stress)
        batches[len(rows)] += 1
        for request, row in zip(pending, rows, strict=True):
            request.reply.set_result(row)
        end = time.perf_counter()
        pending.clear()
    if not batches:
        raise RuntimeError("the i-PI server sent no force requests")
    return {"client_requests": counts, "client_seconds": seconds, "batch_sizes": dict(sorted(batches.items())),
            "service_s": end - start, "computed_beads": sum(k * n for k, n in batches.items())}


def serve(model, atoms, clients, address, wait_ms):
    """Return statistics of the socket service, excluding model loading and shutdown."""
    if clients < 1 or not np.isfinite(wait_ms) or wait_ms < 0:
        raise ValueError("clients must be positive and batch wait finite and non-negative")
    queue = Queue()
    stress = bool(atoms.pbc.all())
    # This is a dedicated subprocess. A broken client or model must let the
    # process exit even if another socket is still waiting for a message.
    threads = [threading.Thread(target=_socket, args=(queue, i, address, atoms, stress), daemon=True)
               for i in range(clients)]
    for thread in threads:
        thread.start()
    result = _drive(queue, model, clients, wait_ms * .001, stress)
    for thread in threads:
        thread.join()
    return result


def main(argv=None):
    from ase.io import read
    from bench.pimd import engine_device_bytes
    from bench.suite import _peak_rss_bytes
    from turbomace import load
    from turbomace.multi_gpu import MultiGPU

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--structure", required=True)
    parser.add_argument("--unix", required=True)
    parser.add_argument("--precision", choices=["fp32", "fp64"], required=True)
    parser.add_argument("--devices", nargs="+", required=True)
    parser.add_argument("--clients", type=int, required=True)
    parser.add_argument("--wait-ms", type=float, required=True)
    args = parser.parse_args(argv)
    if len(args.devices) == 1:
        model = load(args.model, device=args.devices[0], precision=args.precision)
        models = [model]
    else:
        model = MultiGPU.load(args.model, devices=args.devices, precision=args.precision)
        models = model.models
    atoms = read(args.structure)
    # Keep lazy initialisation in the full wall time, outside the service
    # interval used to project production costs.
    started = time.perf_counter()
    _compute(model, [atoms] * args.clients, bool(atoms.pbc.all()))
    warmup = time.perf_counter() - started
    result = serve(model, atoms, args.clients, args.unix, args.wait_ms)
    result.update(warmup_force_s=warmup, process_peak_rss_bytes=_peak_rss_bytes(),
                  engine_device_bytes={m.device: engine_device_bytes(m) for m in models})
    print("turbomace-ipi-batch:", json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
