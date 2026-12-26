"""Device-resident sampling biases. Energies in eV, temperatures in K."""

from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from ase.units import kB
from ..cv import bind_many
from .bias import NativeBias


def _paths(paths):
    if paths is None:
        return None
    return tuple(
        Path(p) for p in ([paths] if isinstance(paths, (str, Path)) else paths)
    )


class SamplingBias(NativeBias):
    """One history per structure. Only small counters enter the MD snapshot ring."""

    def __init__(self, temperature, pace, capacity, colvar, records, walkers=None):
        self.walkers = None if walkers is None else tuple(walkers)
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be positive")
        if not all(isinstance(n, int) and n > 0 for n in (pace, capacity)):
            raise ValueError("pace and capacity must be positive integers")
        self.kt = kB * temperature
        self.pace, self.capacity = pace, capacity
        self.paths, self.records = _paths(colvar), _paths(records)
        self.rows = {}
        self.velocities = {}
        self.terms = ()
        self.extra = {}

    @property
    def state_tags(self):
        return dict.fromkeys(["energy", "count", *self.fields, *self.extra], "sys")

    def signature(self):
        return (
            type(self).__name__,
            self.kt,
            self.pace,
            self.capacity,
            self.parameters,
            self.walkers,
        )

    def state_dict(self):
        return deepcopy((self.signature(), self.rows, self.velocities))

    def load_state_dict(self, state):
        signature, rows, velocities = deepcopy(state)
        if signature != self.signature():
            raise ValueError("incompatible sampling bias restart")
        self.rows = rows
        self.velocities = velocities

    def initial_velocity(self, index, atoms, velocity):
        # Multiplying by the mass for ASE and then dividing can change the
        # last bit. Use the exact endpoint only when the momenta still match.
        old = self.velocities.get(index)
        if old is not None and old.shape == velocity.shape and np.array_equal(
            old * atoms.get_masses()[:, None], atoms.get_momenta()
        ):
            return old.copy()
        return velocity

    def check_count(self, n):
        labels = tuple(range(n)) if self.walkers is None else self.walkers
        if len(labels) != n or any(not isinstance(i, (int, str)) for i in labels):
            raise ValueError("provide one integer or string walker group per structure")
        groups = {}
        for i, label in enumerate(labels):
            groups.setdefault(label, []).append(i)
        self.groups = list(groups.values())
        self.group_of = {i: g for g, group in enumerate(self.groups) for i in group}
        paths = (*self.paths,) if self.paths is not None else ()
        if self.paths is not None and len(paths) != n:
            raise ValueError("one COLVAR per structure required")
        if self.records is not None:
            if len(self.records) != len(self.groups):
                raise ValueError("one history path per walker group required")
            paths += self.records
        if len({p.resolve() for p in paths}) != len(paths):
            raise ValueError("bias outputs need distinct paths")

    def start(self, n, first, last, timestep):
        self.check_count(n)
        if last // self.pace * max(map(len, self.groups)) > self.capacity:
            raise ValueError("increase sampling capacity for this run")
        if not first:
            self.rows.clear()
            self.velocities.clear()
        elif set(self.rows) != set(range(n)) or any(r[0] != first for r in self.rows.values()):
            raise ValueError("bias history does not match first_step")
        self.timestep = timestep
        for i, (step, row, *records) in self.rows.items():
            if row.get("_dt", timestep) != timestep:
                raise ValueError("sampling restart requires the same timestep")
            self._check_history(i, step, row, *records)

    def _check_history(self, index, step, row, records):
        width = len(self.columns) + getattr(self, "hidden", 0)
        if records.ndim != 2 or records.shape[1] != width or len(records) > self.capacity:
            raise ValueError(f"invalid sampling history shape at step {step}")
        if not np.isfinite(records).all() or row["energy"] != row[self.label + ".bias"]:
            raise ValueError(f"inconsistent sampling history at step {step}")
        times = records[:, 0]
        if np.any((times <= 0) | (times > step) | (times % self.pace != 0)) or np.any(np.diff(times) < 0):
            raise ValueError(f"invalid deposition steps in sampling history at step {step}")
        # A shared history can have one simultaneous contribution per original
        # walker. Dropping walkers can reduce, but never increase, that limit.
        size = len(self.groups[self.group_of[index]])
        repeated = np.flatnonzero(times[size:] == times[:-size])
        if len(repeated):
            raise RuntimeError(f"repeated bias deposition at step {int(times[repeated[0]])}")
        if len(records) != row["count"]:
            raise ValueError(f"inconsistent sampling history count at step {step}")

    def _check_endpoint(self, b, energy):
        # Compare *after* the last deposit, independently of the saved kick
        # from *before* it. Older state dicts and internal retries may lack it.
        tolerance = 1e-10 if energy.dtype == torch.float64 else 1e-5
        for item, value in zip(b.items, energy.detach().cpu().numpy()):
            saved = self.rows[item.index][1].get("_after")
            if saved is not None and (
                not np.isfinite(value) or not np.isclose(value, saved, rtol=tolerance, atol=tolerance)
            ):
                raise RuntimeError(
                    f"restarted bias energy differs at step {b.step} for structure {item.index} "
                    f"({value:.12g} eV against {saved:.12g} eV)"
                )

    def init_state(self, b):
        state = {
            k: b.pos.new_zeros((b.S, *self.extra.get(k, ()))) for k in self.state_tags
        }
        for j, it in enumerate(b.items):
            if it.index in self.rows:
                row = self.rows[it.index][1]
                for key in state:
                    state[key][j].copy_(torch.as_tensor(row[key], device=b.pos.device))
        return state

    def bind(self, b):
        return self.binding(self, b)

    def write(self, index):
        if self.records is None:
            return
        data = self.rows[index][2][:, : len(self.columns)].copy()
        data[:, 0] *= self.timestep
        metadata = self.format_records(data)
        for name, cv in zip(self.names, self.cvs):
            if cv.periodic:
                metadata["min_" + name] = "-pi"
                metadata["max_" + name] = "pi"
        header = ["FIELDS " + " ".join(self.columns)]
        header.extend(f"SET {key} {value}" for key, value in metadata.items())
        np.savetxt(
            self.records[self.group_of[index]],
            data,
            comments="#! ",
            header="\n".join(header),
        )


class History:
    def __init__(self, spec, b):
        self.spec = spec
        # Each survivor owns a replica. Deposits always visit the group's original order.
        indices = {it.index: j for j, it in enumerate(b.items)}
        members = [
            [indices[i] for i in spec.groups[spec.group_of[it.index]] if i in indices]
            for it in b.items
        ]
        self.walker_slots = []
        if max(map(len, members)) > 1:
            for k in range(max(map(len, members))):
                source = torch.tensor(
                    [row[k] if k < len(row) else 0 for row in members],
                    device=b.pos.device,
                )
                present = torch.tensor(
                    [k < len(row) for row in members], device=b.pos.device
                )
                self.walker_slots.append((source, present))
        self.data = b.pos.new_zeros(
            (b.S, spec.capacity, len(spec.columns) + getattr(spec, "hidden", 0))
        )
        self.slots = torch.arange(spec.capacity, device=b.pos.device)
        for j, it in enumerate(b.items):
            if it.index in spec.rows:
                rows = spec.rows[it.index][2]
                self.data[j, : len(rows)].copy_(
                    torch.as_tensor(rows, device=b.pos.device)
                )

    def contributions(self, due, *values):
        if not self.walker_slots:
            yield due, values
            return
        for source, present in self.walker_slots:
            yield present & due[source], tuple(v[source] for v in values)

    def save(self, b, *, endpoint=True):
        state = b.comp_state[-1]
        if endpoint:
            after = self.energy(b.pos, b.cell, b.step + 1).detach().cpu().numpy()
        for j, it in enumerate(b.items):
            row = {k: v[j].detach().cpu().numpy().copy() for k, v in state.items()}
            records = self.data[j, : int(row["count"])].detach().cpu().numpy().copy()
            if endpoint:
                row["_after"], row["_dt"] = after[j], self.spec.timestep
                self.spec._check_history(it.index, b.step, row, records)
            self.spec.rows[it.index] = b.step, row, records

    def append(self, state, row, due):
        # Writes beyond the restored count are invisible after speculative rollback.
        count = state["count"]
        index = (
            count.long()
            .clamp_max(self.spec.capacity - 1)[:, None, None]
            .expand(-1, 1, row.shape[1])
        )
        old = self.data.gather(1, index)
        self.data.scatter_(1, index, torch.where(due[:, None, None], row[:, None], old))
        count.add_(due)

    def due(self, step, state):
        n = step if torch.is_tensor(step) else state["count"].new_full((), step)
        return (n > 0) & (n % self.spec.pace == 0)


# PLUMED shifts truncated Gaussians to zero at cutoff and rescales the peak.
TAIL = float(np.exp(-6.25))


class Hills(History):
    skip_deposit = False

    def __init__(self, spec, b):
        super().__init__(spec, b)
        self.evaluate = bind_many(
            spec.cvs, b.offsets, b.cell, np.stack([it.pbc for it in b.items])
        )
        self.width = b.pos.new_tensor(spec.sigma)
        self.periodic = torch.tensor(
            [cv.periodic for cv in spec.cvs], device=b.pos.device
        )
        self.grid = None if spec.grid is None else b.pos.new_tensor(spec.grid)
        self.batch = b

    def displacement(self, x):
        return torch.where(
            self.periodic, (x + torch.pi).remainder(2 * torch.pi) - torch.pi, x
        )

    def potential(self, x, state, step):
        d = self.displacement(
            x[:, :, None] - self.data[:, None, :, 1 : 1 + x.shape[-1]]
        )
        scaled = d / self.width
        half = 0.5 * scaled.square().sum(-1)
        active = (self.slots < state["count"][:, None]) & (self.data[:, :, 0] < step)
        amplitude = torch.where(
            active[:, None] & (half < 6.25), self.data[:, None, :, -2] / (1 - TAIL), 0.0
        )
        h = amplitude * torch.exp(-half)
        return (h - amplitude * TAIL).sum(-1), -(
            h[..., None] * scaled / self.width
        ).sum(-2)

    def energy(self, pos, cell, step):
        x = self.evaluate(pos, cell)[0]
        return self.potential(x[:, None], self.batch.comp_state[-1], step)[0][:, 0]

    def readout(self, b, energy, forces, strain):
        """Use the committed hills, including any deposited on the final step."""
        x, grad, tensor = self.evaluate(b.pos, b.cell)
        v, derivative = self.potential(x[:, None], b.comp_state[-1], b.step + 1)
        self._add(b, v[:, 0], derivative[:, 0], grad, tensor, energy, forces, strain)
        return v[:, 0]

    @staticmethod
    def _add(b, v, derivative, grad, tensor, energy, forces, strain):
        energy.add_(v)
        forces.sub_((derivative[b.system, :, None] * grad).sum(1))
        if strain is not None:
            w = (derivative[:, :, None, None] * tensor).sum(1)
            strain.add_((w + w.transpose(1, 2)) * 0.5)

    def apply(self, b, step, energy, forces, strain, *, initial=False, defer=False):
        state = b.comp_state[-1]
        x, grad, tensor = self.evaluate(b.pos, b.cell)
        v, derivative = self.potential(x[:, None], state, step)
        v, derivative = v[:, 0], derivative[:, 0]
        if initial and self.spec.rows and b.step:
            after = v if "last_slope" in state else self.potential(x[:, None], state, b.step + 1)[0][:, 0]
            self.spec._check_endpoint(b, after)
        if "last_slope" in state:
            if initial and b.step:
                v, derivative = state["energy"].clone(), state["last_slope"].clone()
            else:
                state["last_slope"].copy_(derivative)
        for key, val in zip(self.spec.names, x.T):
            state[key].copy_(val)
        state["energy"].copy_(v)
        state[self.spec.label + ".bias"].copy_(v)
        self._add(b, v, derivative, grad, tensor, energy, forces, strain)
        if not initial:
            self.pending = (state, step, x, v, energy.isfinite())
            if not defer:
                self.commit()

    def commit(self):
        state, step, x, v, valid = self.pending
        s = self.spec
        if self.skip_deposit or (isinstance(step, int) and step % s.pace):
            if self.grid is not None:
                state["metad.rbias"].copy_(v - state["metad.rct"])
            return
        h = s.height * torch.exp(-v / (s.kt * (s.gamma - 1)))
        row = torch.cat(
            (
                (torch.ones_like(v) * step)[:, None],
                x,
                self.width.expand_as(x),
                h[:, None],
                torch.full_like(v[:, None], s.gamma),
            ),
            1,
        )
        due = self.due(step, state) & valid
        for take, (record,) in self.contributions(due, row):
            self.append(state, record, take)
        if self.grid is not None:
            values = self.potential(
                self.grid[None].expand(len(x), -1, -1), state, step + 1
            )[0]
            a = values / (s.kt * (s.gamma - 1))
            rct = s.kt * ((a * s.gamma).logsumexp(1) - a.logsumexp(1))
            old = state["metad.rct"]
            old.copy_(torch.where(due, rct, old))
            state["metad.rbias"].copy_(v - old)


class Metadynamics(SamplingBias):
    """Well-tempered direct Gaussian sum. Supply quadrature points [points, dims] for c(t)."""

    binding = Hills
    label = "metad"

    def __init__(
        self,
        cv,
        sigma,
        height,
        temperature,
        biasfactor,
        pace,
        *,
        capacity=1024,
        hills=None,
        colvar=None,
        grid=None,
        walkers=None,
    ):
        super().__init__(temperature, pace, capacity, colvar, hills, walkers)
        self.cvs = tuple(cv) if isinstance(cv, (list, tuple)) else (cv,)
        self.sigma = tuple(np.atleast_1d(sigma).astype(float))
        self.height, self.gamma = height, biasfactor
        if (
            not self.cvs
            or len(self.cvs) != len(self.sigma)
            or min(self.sigma) <= 0
            or height <= 0
            or biasfactor <= 1
            or not np.isfinite([*self.sigma, height, biasfactor]).all()
        ):
            raise ValueError(
                "positive width per CV, positive height and biasfactor > 1 required"
            )
        self.names = [
            "cv" if len(self.cvs) == 1 else f"cv{i}" for i in range(len(self.cvs))
        ]
        self.fields = [*self.names, "metad.bias"]
        self.grid = (
            None
            if grid is None
            else np.asarray(grid, dtype=float).reshape(-1, len(self.cvs))
        )
        if grid is not None:
            if not len(self.grid) or not np.isfinite(self.grid).all():
                raise ValueError("invalid quadrature grid")
            self.fields.extend(["metad.rct", "metad.rbias"])
        self.columns = [
            "time",
            *self.names,
            *["sigma_" + k for k in self.names],
            "height",
            "biasf",
        ]
        self.parameters = (
            [cv.to_dict() for cv in self.cvs],
            self.sigma,
            height,
            biasfactor,
            None if grid is None else self.grid.tolist(),
        )

    def format_records(self, data):
        # PLUMED stores the negative free-energy increment, not the applied height.
        data[:, -2] *= self.gamma / (self.gamma - 1)
        return dict(multivariate="false", kerneltype="stretched-gaussian")

    def free_energy(self, bias):
        return -self.gamma / (self.gamma - 1) * bias
