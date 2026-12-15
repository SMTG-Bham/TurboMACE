"""PLUMED kernel interface shared by the classical and path-integral drivers."""

import os
import re
import sys
from pathlib import Path

import numpy as np

PLUMED_TESTED = "2.10.2"
PLUMED_EV_KJMOL = 96.48530749925792  # kJ/mol per eV in PLUMED's UNITS ENERGY=eV


def plumed_kernel():
    """Path of the PLUMED kernel library: ``PLUMED_KERNEL``, else ``<sys.prefix>/lib/libplumedKernel.*``."""
    env = os.environ.get("PLUMED_KERNEL")
    if env:
        return env
    for ext in ("so", "dylib"):
        p = Path(sys.prefix) / "lib" / f"libplumedKernel.{ext}"
        if p.exists():
            return str(p)
    return None


def _kernel_version(log_path):
    text = Path(log_path).read_text(errors="replace") if Path(log_path).exists() else ""
    m = re.search(r"Version:\s*([0-9][0-9A-Za-z.\-]*)", text)
    return m.group(1) if m else None


def _binding_version():
    try:
        from importlib.metadata import version

        return version("plumed")
    except Exception:  # noqa: BLE001 - only recorded
        return None


class _Context:
    """One walker's PLUMED kernel and its persistent host buffers (C-contiguous float64)."""

    def __init__(self, natoms, masses, cell, kt, timestep_fs, input_path, log_path, restart, kernel_path,
                 communicators=None):
        try:
            from plumed import Plumed
        except ImportError as exc:
            raise ImportError("install the PLUMED Python binding or select a native backend") from exc

        self.natoms = int(natoms)
        self.positions = np.zeros((self.natoms, 3))
        self.masses = np.ascontiguousarray(masses, dtype=np.float64)
        self.cell = None if cell is None else np.ascontiguousarray(cell, dtype=np.float64)
        self.forces = np.zeros((self.natoms, 3))
        self.virial = np.zeros((3, 3))
        self.bias = np.zeros(1)
        self.need = np.zeros(1, dtype=np.intc)
        self.charges = None
        self.potential = np.zeros(1)
        self.stop = np.zeros(1, dtype=np.intc)
        self.kernel = Plumed(kernel=kernel_path) if kernel_path else Plumed()
        try:
            api = np.zeros(1, dtype=np.intc)
            self.kernel.cmd("getApiVersion", api)
            if api[0] < 4:
                raise RuntimeError(f"PLUMED API {api[0]} is too old (4 or later is needed)")
            self.kernel.cmd("setMDEngine", "turbomace")
            if communicators is not None:
                intra, inter = communicators
                self.kernel.cmd("GREX setMPIFIntercomm", inter)
                self.kernel.cmd("GREX setMPIFIntracomm", intra)
                self.kernel.cmd("GREX init")
                self.kernel.cmd("setMPIFComm", intra)
            self.kernel.cmd("setMDLengthUnits", 0.1)
            self.kernel.cmd("setMDEnergyUnits", PLUMED_EV_KJMOL)
            self.kernel.cmd("setMDTimeUnits", 0.001)
            self.kernel.cmd("setMDMassUnits", 1.0)
            self.kernel.cmd("setMDChargeUnits", 1.0)
            self.kernel.cmd("setNatoms", self.natoms)
            self.kernel.cmd("setTimestep", float(timestep_fs))
            self.kernel.cmd("setKbT", float(kt))
            self.kernel.cmd("setRestart", int(bool(restart)))
            self.kernel.cmd("setLogFile", str(log_path))
            self.kernel.cmd("setPlumedDat", str(input_path))
            self.kernel.cmd("init")
            self.kernel.cmd("setStopFlag", self.stop)
            self.api = int(api[0])
        except Exception:
            self.kernel.finalize()
            raise
        self.closed = False

    def calc(self, step, positions, checkpoint):
        self.positions[...] = positions
        self.forces.fill(0.0)
        self.virial.fill(0.0)
        k = self.kernel
        k.cmd("setStep", int(step))
        k.cmd("setPositions", self.positions)
        k.cmd("setMasses", self.masses)
        if self.charges is not None:
            k.cmd("setCharges", self.charges)
        if self.cell is not None:
            k.cmd("setBox", self.cell)
        k.cmd("setForces", self.forces)
        k.cmd("setVirial", self.virial)
        if checkpoint:
            k.cmd("doCheckPoint", 1)
        k.cmd("prepareCalc")
        k.cmd("isEnergyNeeded", self.need)
        if self.need[0]:
            return None
        return self.perform()

    def perform(self):
        k = self.kernel
        k.cmd("performCalcNoUpdate")
        k.cmd("getBias", self.bias)
        return float(self.bias[0])

    def update(self):
        self.kernel.cmd("update")

    def close(self):
        if not self.closed:
            self.kernel.finalize()
            self.closed = True


class PythonBatch:
    """Reference implementation. Keep the objects passed to PLUMED alive through update."""

    def __init__(self, kernel):
        self.kernel = kernel
        self.contexts = []
        self.communicators = None

    def set_replicas(self, intra, inter):
        self.communicators = (np.array([intra], dtype=np.intc), np.array([inter], dtype=np.intc))

    def exchange_delta(self, partner, current, trial):
        k = self.contexts[0].kernel
        k.cmd("GREX savePositions")
        k.cmd("GREX setPartner", partner)
        k.cmd("GREX cacheLocalUNow", np.array([current]))
        k.cmd("GREX cacheLocalUSwap", np.array([trial]))
        k.cmd("GREX calculate")
        local, foreign = np.empty(1), np.empty(1)
        k.cmd("GREX getLocalDeltaBias", local)
        k.cmd("GREX getForeignDeltaBias", foreign)
        return float(local[0] + foreign[0])

    def add(self, wid, path, log, masses, pbc, kt, dt, restart, flush):
        try:
            ctx = _Context(len(masses), masses, np.eye(3) if pbc else None, kt, dt, path, log, restart, self.kernel,
                           self.communicators)
        except ImportError:
            raise
        except Exception as exc:
            raise RuntimeError(f"PLUMED walker {wid} ({path}): {exc}") from exc
        ctx.label = f"PLUMED walker {wid} ({path})"
        ctx.flush = flush
        self.contexts.append(ctx)
        return ctx.api

    def set_charges(self, index, charges):
        self.contexts[index].charges = charges.copy()

    def calculate(self, step, pos, cells, checkpoint, energy, forces, strain):
        deferred = False
        a = 0
        for w, ctx in enumerate(self.contexts):
            b = a + ctx.natoms
            if ctx.cell is not None:
                ctx.cell[...] = cells[w]
            try:
                value = ctx.calc(step, pos[a:b], checkpoint or ctx.flush)
            except Exception as exc:
                raise RuntimeError(f"{ctx.label} at step {step}: {exc}") from exc
            if value is None:
                deferred = True
            else:
                energy[w] = value
                forces[a:b] = ctx.forces
                strain[w] = ctx.virial
            a = b
        return deferred

    def complete(self, potential, model_force, model_strain, energy, forces, strain):
        a = 0
        for w, ctx in enumerate(self.contexts):
            b = a + ctx.natoms
            if ctx.need[0]:
                ctx.potential[0] = potential[w]
                ctx.forces[:] = model_force[a:b]
                ctx.virial[:] = model_strain[w]
                try:
                    ctx.kernel.cmd("setEnergy", ctx.potential)
                    energy[w] = ctx.perform()
                except Exception as exc:
                    raise RuntimeError(f"{ctx.label} ENERGY: {exc}") from exc
                forces[a:b] = ctx.forces - model_force[a:b]
                strain[w] = ctx.virial - model_strain[w]
            a = b

    def commit(self):
        for ctx in self.contexts:
            try:
                ctx.update()
            except Exception as exc:
                raise RuntimeError(f"{ctx.label} update: {exc}") from exc
        return any(ctx.stop[0] for ctx in self.contexts)

    def drop(self, indices):
        for i in reversed(indices):
            self.contexts.pop(i).close()

    def pop(self):
        result = PythonBatch(self.kernel)
        result.contexts.append(self.contexts.pop())
        return result

    def close(self):
        for ctx in self.contexts:
            ctx.close()
        self.contexts.clear()


class CudaTransfer:
    """One in-flight geometry, with a host worker and device-local copy stream.

    A model retry can reuse evaluation of the same geometry. PLUMED update
    stays with the integrator on the caller thread after acceptance.
    """

    def __init__(self, positions, n, periodic):
        from concurrent.futures import ThreadPoolExecutor

        import torch

        self.device = positions.device
        self.stream = torch.cuda.Stream(device=self.device)
        self.ready = torch.cuda.Event()
        self.consumed = torch.cuda.Event()
        self.pos = torch.empty(positions.shape, dtype=torch.float64, pin_memory=True)
        self.cells = torch.empty((n if periodic else 0, 3, 3), dtype=torch.float64, pin_memory=True)
        self.host = torch.empty(10*n + self.pos.numel(), dtype=torch.float64, pin_memory=True)
        self.output = tuple(x.numpy() for x in self.views(self.host))
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="plumed")
        self.future = None
        self.sent = False
        self.have_cell = False

    def views(self, flat):
        n = (flat.numel() - self.pos.numel()) // 10
        return flat[:n], flat[n:n+self.pos.numel()].view_as(self.pos), flat[-9*n:].view(n, 3, 3)

    def start(self, batch, step, positions, cells, checkpoint, moving):
        import torch

        if self.future is not None:
            raise RuntimeError("a PLUMED geometry is already pending")
        self.step = step
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            self.pos.copy_(positions.detach(), non_blocking=True)
            positions.record_stream(self.stream)
            if self.cells.numel() and (moving or not self.have_cell):
                self.cells.copy_(cells.detach(), non_blocking=True)
                cells.record_stream(self.stream)
                self.have_cell = True
            self.ready.record(self.stream)
        self.future = self.pool.submit(self._calculate, batch, step, checkpoint)

    def _calculate(self, batch, step, checkpoint):
        self.ready.synchronize()
        if self.sent:
            self.consumed.synchronize()  # host result buffer is no longer in use by the previous H2D
        return batch.calculate(step, self.pos.numpy(), self.cells.numpy(), checkpoint, *self.output)

    def wait(self, step):
        if step != self.step or self.future is None:
            raise RuntimeError("PLUMED transfer belongs to a different step")
        work, self.future = self.future, None
        return work.result()

    def send(self):
        import torch

        device_data = self.host.to(device=self.device, non_blocking=True)
        self.consumed.record(torch.cuda.current_stream(self.device))
        self.sent = True
        return self.views(device_data)

    def close(self):
        self.pool.shutdown(wait=True)
        self.stream.synchronize()
        if self.sent:
            self.consumed.synchronize()
        if self.future is not None:
            self.wait(self.step)
