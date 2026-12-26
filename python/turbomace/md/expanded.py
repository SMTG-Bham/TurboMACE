"""OPES expanded ensembles in eV, angstrom, K and GPa."""

from functools import lru_cache
from itertools import product

import numpy as np
import torch
from ase.units import GPa, kB

from .sampling import SamplingBias


def _estimate(bounds, values):
    """PLUMED ExpansionCVs half-width of relative effective sample size."""

    def width(side):
        shifted = values - (values.min() if side > 0 else values.max())

        def residual(x):
            w = np.exp(-x * shifted)
            return w.sum() ** 2 / np.dot(w, w) / len(w) - 0.5

        a, fa, b, fb = 0.0, 0.5, side, residual(side)
        if fb >= 0:
            return 0.0
        for _ in range(1000):
            x = (a * fb - b * fa) / (fb - fa)
            fx = residual(x)
            if abs(fx) <= 1e-4:
                return abs(x)
            if fx > 0:
                a, fa = x, fx
            else:
                b, fb = x, fx
        raise ValueError("could not estimate expansion spacing")

    left, right = map(width, bounds)
    spacing = left + right if left and right else 2 * (left + right)
    return max(2, int(np.ceil(abs(bounds[1] - bounds[0]) / spacing))) if spacing else 2


def _axis(values, limits, steps, thermal):
    if (values is None) == (limits is None):
        raise ValueError("provide either explicit points or a range per axis")
    points = tuple(map(float, values if limits is None else limits))
    if not points or not np.isfinite(points).all() or (thermal and min(points) <= 0):
        raise ValueError("finite points and positive temperatures required")
    if limits is not None:
        if len(points) != 2 or points[0] >= points[1]:
            raise ValueError("expected an increasing pair of bounds")
        if steps is None:
            return points, True
        if not isinstance(steps, int) or steps < 2:
            raise ValueError("at least two steps required")
        points = tuple((np.geomspace if thermal else np.linspace)(*points, steps))
    elif steps is not None or len(set(points)) != len(points):
        raise ValueError("use distinct explicit points without a step count")
    return points, False


class MultiThermal:
    """Reference temperature and explicit or geometrically spaced target temperatures."""

    pressure = 0.0
    pressures = (0.0,)
    auto_p = False
    baric = False

    def __init__(
        self,
        temperature,
        temperatures=None,
        *,
        temperature_range=None,
        temperature_steps=None,
    ):
        self.temperature = temperature
        self.temperatures, self.auto_t = _axis(
            temperatures, temperature_range, temperature_steps, True
        )

    def grid(self, observations):
        u, volume = observations.T
        ts, ps = self.temperatures, self.pressures
        beta = 1 / (kB * self.temperature)
        if self.auto_t:
            n = _estimate(
                1 / (kB * np.array(ts)) - beta, u + self.pressure * GPa * volume
            )
            ts = np.geomspace(*ts, n)
        if self.auto_p:
            n = _estimate((np.array(ps) - self.pressure) * GPa * beta, volume)
            ps = np.linspace(*ps, n)
        return np.array(list(product(ts, ps)))


class MultiThermalMultiBaric(MultiThermal):
    """Cartesian temperature-pressure expansion. All pressures are in GPa."""

    baric = True

    def __init__(
        self,
        temperature,
        pressure,
        temperatures=None,
        pressures=None,
        *,
        temperature_range=None,
        temperature_steps=None,
        pressure_range=None,
        pressure_steps=None,
    ):
        super().__init__(
            temperature,
            temperatures,
            temperature_range=temperature_range,
            temperature_steps=temperature_steps,
        )
        if not np.isfinite(pressure):
            raise ValueError("finite pressure required")
        self.pressure = pressure
        self.pressures, self.auto_p = _axis(
            pressures, pressure_range, pressure_steps, False
        )


class OPESExpanded(SamplingBias):
    """Independent OPES expanded ensembles, with observation_steps samples at pace intervals."""

    def __init__(
        self,
        expansion,
        pace,
        observation_steps=100,
        *,
        colvar=None,
        deltafs=None,
        max_states=128,
    ):
        if not isinstance(expansion, MultiThermal):
            raise TypeError("expected MultiThermal or MultiThermalMultiBaric")
        if not isinstance(observation_steps, int) or observation_steps < 1:
            raise ValueError("observation_steps must be a positive integer")
        e = self.expansion = expansion
        self.observations = observation_steps
        self.end = 0 if observation_steps == 1 else pace * observation_steps
        size = (
            max_states
            if e.auto_t or e.auto_p
            else len(e.temperatures) * len(e.pressures)
        )
        super().__init__(e.temperature, pace, size, colvar, deltafs)
        self.parameters = (vars(e).copy(), observation_steps)
        self.fields = ["U"] + (["Vol"] if e.baric else [])
        self.extra = {"df": (size,), "rct": (), "du": (), "dv": ()}

    def check_ensemble(self, ensemble, sched, ramps):
        e = self.expansion
        if ramps or any(s[0] != e.temperature for s in sched):
            raise ValueError("expanded sampling requires matching constant temperature")
        if e.baric and getattr(ensemble.barostat, "pressure", None) != e.pressure:
            raise ValueError(
                "multibaric sampling requires NPT at the reference pressure"
            )

    def start(self, n, first, last, timestep):
        # Capacity bounds the ladder, not the simulation duration.
        super().start(n, first, 0, timestep)
        self.nrows = max(1, (last - self.end) // self.pace + 1)

    def _check_history(self, index, step, row, records, grid, obs):
        count = step // self.pace if step < self.end else 1 + (step - self.end) // self.pace
        if row["count"] != count or (self.records is not None and len(grid) and len(records) != count):
            raise ValueError(f"inconsistent expanded history count at step {step}")
        if len(records):
            times = (self.end + np.arange(count) * self.pace) * self.timestep
            if len(records) != count or not np.allclose(records[:, 0], times, atol=0, rtol=1e-6):
                raise ValueError(f"invalid expanded deposition steps at step {step}")

    def bind(self, b):
        return _Expanded(self, b)

    def write(self, index):
        if self.records is None:
            return
        _, _, data, grid, _ = self.rows[index]
        labels = [
            f"DeltaF_{t:g}" + (f"_{p * GPa:g}" if self.expansion.baric else "")
            for t, p in grid
        ]
        np.savetxt(
            self.records[index],
            data,
            comments="#! ",
            header="FIELDS time rct " + " ".join(labels) + "\nSET print_stride 1",
        )

    def weights(self, log, temperature, pressure=None):
        """Normalized weights from an MD log or COLVAR path."""
        e = self.expansion
        if not isinstance(log, (dict, np.ndarray)):
            data = np.loadtxt(log, ndmin=2)
            log = dict(zip(["time", *self.fields, "bias"], data.T))
        if not min(e.temperatures) <= temperature <= max(e.temperatures):
            raise ValueError("temperature outside expansion")
        a = log["bias"] / self.kt - (1 / (kB * temperature) - 1 / self.kt) * log["U"]
        if e.baric:
            if pressure is None or not min(e.pressures) <= pressure <= max(e.pressures):
                raise ValueError("pressure required within expansion")
            a -= (
                GPa
                * (pressure / (kB * temperature) - e.pressure / self.kt)
                * log["Vol"]
            )
        elif pressure is not None:
            raise ValueError("pressure requires a multibaric expansion")
        w = np.exp(a - a.max())
        return w / w.sum()


def _append(buffer, count, values, due):
    # The snapshot owns the cursor. Speculative writes beyond it are invisible.
    index = (
        count.long()
        .clamp_max(buffer.size(1) - 1)[:, None, None]
        .expand(-1, 1, values.size(1))
    )
    old = buffer.gather(1, index)
    buffer.scatter_(1, index, torch.where(due[:, None, None], values[:, None], old))


@lru_cache(maxsize=1)
def _thermal_kernel():
    """Lazy optional CUDA specialization for small temperature ladders."""
    try:
        import triton
        import triton.language as tl
        from triton.language.extra.cuda import libdevice
    except ImportError:
        return None

    @triton.jit
    def softplus(x):
        return tl.maximum(x, 0.0) + libdevice.log1p(libdevice.exp(-tl.abs(x)))

    @triton.jit
    def thermal(
        U,
        A,
        DF,
        KT,
        LOG_N,
        V,
        DU,
        COUNT,
        RCT,
        STEP,
        END,
        PACE,
        N: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        # One program per walker. All lanes read the pre-deposition estimator.
        j = tl.program_id(0)
        i = tl.arange(0, BLOCK)
        idx = j * N + i
        kt = tl.load(KT)
        a = tl.load(A + idx, i < N, 0.0)
        df = tl.load(DF + idx, i < N, -float("inf"))
        logits = df / kt - a * tl.load(U + j)
        peak = tl.max(logits, 0)
        w = libdevice.exp(logits - peak)
        total = tl.sum(w, 0)
        bias = kt * (tl.load(LOG_N + j) - (peak + libdevice.log(total)))
        tl.store(V + j, bias)
        tl.store(DU + j, kt * tl.sum(w * a, 0) / total)

        count = tl.load(COUNT + j)
        if END + count * PACE == tl.load(STEP):
            rct = tl.load(RCT + j)
            arg = (bias - rct) / kt - libdevice.log(count)
            inc = softplus(arg)
            tl.store(DF + idx, df + kt * (inc - softplus(logits + arg)), i < N)
            tl.store(RCT + j, rct + kt * (inc - libdevice.log1p(1.0 / count)))
            tl.store(COUNT + j, count + 1)

    return thermal


class _Expanded:
    def __init__(self, spec, b):
        self.fused = None
        self.skip_deposit = False
        self.spec = spec
        self.observation_end = spec.end
        self.obs = b.pos.new_zeros((b.S, spec.observations, 2))
        self.grids = []
        self.records = None
        for j, it in enumerate(b.items):
            if it.index in spec.rows:
                _, _, _, grid, obs = spec.rows[it.index]
                if len(grid):
                    self.grids.append(grid)
                else:
                    self.obs[j, : len(obs)].copy_(b.pos.new_tensor(obs))
        if self.grids:
            self._prepare(b)
            if self.records is not None:
                for j, it in enumerate(b.items):
                    data = spec.rows[it.index][2]
                    self.records[j, : len(data), : data.shape[1]].copy_(
                        b.pos.new_tensor(data)
                    )

    def _prepare(self, b):
        s = self.spec
        self.observation_end = None
        self.obs = None
        n = max(map(len, self.grids))
        if n > s.capacity:
            raise ValueError(f"expanded ladder needs max_states >= {n}")
        coeff = np.zeros((3, b.S, n))
        for j, grid in enumerate(self.grids):
            t, p = grid.T
            beta = 1 / (kB * t)
            coeff[0, j, : len(t)] = beta - 1 / s.kt
            coeff[1, j, : len(t)] = GPa * (p * beta - s.expansion.pressure / s.kt)
            coeff[2, j, len(t) :] = -np.inf
        self.a, self.c, self.mask = b.pos.new_tensor(coeff)
        self.log_n = b.pos.new_tensor(np.log(list(map(len, self.grids))))
        if (
            b.pos.is_cuda
            and b.pos.dtype == torch.float64
            and not s.expansion.baric
            and s.records is None
            and n == s.capacity <= 128
            and all(len(grid) == n for grid in self.grids)
            and torch.version.cuda
            and torch.cuda.get_device_capability(b.pos.device)[0] >= 8
        ):
            self.fused = _thermal_kernel()
            if self.fused is not None:
                self.kt = b.pos.new_tensor(s.kt)
                self.step = b.pos.new_zeros((), dtype=torch.long)
                # The fused kernel branches on the device counter. One post
                # graph serves both ordinary and deposition steps.
                del self.skip_deposit
        if s.records is not None:
            self.records = b.pos.new_zeros((b.S, s.nrows, n + 2))

    def initialize(self, b):
        s = self.spec
        obs = self.obs
        self.grids = [s.expansion.grid(x) for x in obs.cpu().numpy()]
        self._prepare(b)
        state = b.comp_state[-1]
        reduced = (
            obs[:, :, 0, None] * self.a[:, None] + obs[:, :, 1, None] * self.c[:, None]
        )
        df = state["df"][:, : self.a.size(1)]
        df.copy_(s.kt * (np.log(s.observations) - (-reduced).logsumexp(1)))
        state["count"].fill_(1)
        if self.records is not None:
            self.records[:, 0, 0] = s.end * s.timestep
            self.records[:, 0, 2:] = df

    def _energy(self, state, u, volume):
        if self.obs is not None:
            return torch.zeros_like(u)
        logits = state["df"][:, : self.a.size(1)] / self.spec.kt - self.a * u[:, None] + self.mask
        if self.spec.expansion.baric:
            logits.sub_(self.c * volume[:, None])
        return self.spec.kt * (self.log_n - logits.logsumexp(1))

    def save(self, b, *, endpoint=True):
        if self.observation_end == b.step:
            self.initialize(b)
        if endpoint:
            state = b.comp_state[-1]
            after = self._energy(state, state["U"], state.get("Vol")).detach().cpu().numpy()
        for j, it in enumerate(b.items):
            row = {
                k: v[j].detach().cpu().numpy().copy()
                for k, v in b.comp_state[-1].items()
            }
            count = int(row["count"])
            grid = self.grids[j] if self.grids else np.empty((0, 2))
            obs = (
                self.obs[j, :count].cpu().numpy().copy()
                if self.obs is not None
                else None
            )
            data = (
                self.records[j, :count, : len(grid) + 2].cpu().numpy().copy()
                if self.records is not None
                else np.empty((0, len(grid) + 2))
            )
            if endpoint:
                row["_after"], row["_dt"] = after[j], self.spec.timestep
                self.spec._check_history(it.index, b.step, row, data, grid, obs)
            self.spec.rows[it.index] = b.step, row, data, grid, obs

    def _weights(self, df, u, volume):
        s = self.spec
        logits = df / s.kt - self.a * u[:, None] + self.mask
        if s.expansion.baric:
            logits.sub_(self.c * volume[:, None])
        z = logits.logsumexp(1)
        prob = (logits - z[:, None]).exp()
        du = s.kt * (prob * self.a).sum(1)
        dv = s.kt * (prob * self.c).sum(1) if s.expansion.baric else None
        return logits, s.kt * (self.log_n - z), du, dv

    @staticmethod
    def _add(b, energy, forces, strain, bias, du, dv):
        energy.add_(bias)
        scale = 1 + du
        forces.mul_(scale if scale.numel() == 1 else scale[b.system, None])
        if strain is not None:
            strain.mul_(scale[:, None, None])
            if dv is not None:
                strain.diagonal(dim1=1, dim2=2).add_((b.volume * dv)[:, None])

    def readout(self, b, energy, forces, strain):
        """Differentiate the committed weights at this geometry, without another observation."""
        if self.obs is not None:
            return torch.zeros_like(energy)
        df = b.comp_state[-1]["df"][:, : self.a.size(1)]
        _, bias, du, dv = self._weights(df, energy, b.volume)
        self._add(b, energy, forces, strain, bias, du, dv)
        return bias

    def apply(self, b, step, energy, forces, strain, *, initial=False):
        s = self.spec
        state = b.comp_state[-1]
        u = state["U"]
        if initial and s.rows and b.step:
            # A post-step barostat can change the cell after the last model
            # evaluation. Use the thermodynamic inputs saved with that kick.
            s._check_endpoint(b, self._energy(state, u, state.get("Vol")))
        u.copy_(energy)
        volume = b.volume
        if s.expansion.baric:
            state["Vol"].copy_(volume)
        if self.obs is not None:
            if not self.skip_deposit and (not initial or s.end == 0):
                count = state["count"]
                due = (count + 1) * s.pace == step if s.end else count == 0
                _append(self.obs, count, torch.stack((u, volume), 1), due)
                count.add_(due)
            return
        if not initial:
            self.update(state, step, u, volume)
        # A restart needs the derivatives applied *before* the last update.
        self._add(b, energy, forces, strain, state["energy"], state["du"], state.get("dv"))

    def update(self, state, step, u, volume):
        s = self.spec
        df = state["df"][:, : self.a.size(1)]
        if self.fused is not None:
            if isinstance(step, int):
                step = self.step.fill_(step)
            n = self.a.size(1)
            self.fused[(u.numel(),)](
                u,
                self.a,
                df,
                self.kt,
                self.log_n,
                state["energy"],
                state["du"],
                state["count"],
                state["rct"],
                step,
                s.end,
                s.pace,
                n,
                1 << (n - 1).bit_length(),
                num_warps=1,
            )
            return
        logits, value, du, dv = self._weights(df, u, volume)
        bias = state["energy"]
        bias.copy_(value)
        state["du"].copy_(du)
        if dv is not None:
            state["dv"].copy_(dv)

        if self.skip_deposit or (isinstance(step, int) and step % s.pace):
            return
        count, rct = state["count"], state["rct"]
        due = s.end + count * s.pace == step
        arg = (bias - rct) / s.kt - count.log()
        increment = torch.logaddexp(arg, torch.zeros_like(arg))
        delta = torch.logaddexp(logits + arg[:, None], torch.zeros_like(logits))
        df.add_(torch.where(due[:, None], s.kt * (increment[:, None] - delta), 0.0))
        rct.add_(
            torch.where(due, s.kt * (increment - torch.log1p(count.reciprocal())), 0.0)
        )
        if self.records is not None:
            time = (s.end + count * s.pace) * s.timestep
            _append(
                self.records,
                count,
                torch.cat((time[:, None], rct[:, None], df), 1),
                due,
            )
        count.add_(due)
