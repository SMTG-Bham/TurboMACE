"""Quantum thermal baths for classical MD (Dammak et al. 2009, Mangaud et al. 2019)."""

import math

import numpy as np
import torch
from ase import units

from .._validation import count, number
from . import integrators as integ
from .component import Stage, Thermostat

# Angular frequency per cm^-1 (rad/fs), and hbar (eV fs), using ASE's constants.
_WAVENUMBER = 2 * math.pi * units._c * 1e-13
_HBAR_FS = units._hbar * units.J * 1e15


class BathState(dict):
    """A rollback snapshot can share these tensors. Completed spectra and noise blocks are immutable.
    Velocity history is append-only inside a block; replay overwrites the discarded suffix. A new
    block allocates a fresh history so a snapshot never loses the prefix it can roll back to.
    """


class QTB(Thermostat):
    """Quantum thermal bath with scalar friction (fs^-1) and a noise cutoff (cm^-1).

    ``segment`` is the even number of MD steps per noise block. Its frequency spacing is
    1/(segment*timestep). The positive and negative frequencies have the same spectrum. The
    zero-frequency energy is kT and the zero-temperature spectrum includes zero-point energy.
    """

    stages = (Stage.MID,)
    params = ("friction", "cutoff", "segment")
    state_tags = {"noise": "atom"}
    adaptive = False

    def __init__(self, friction=0.002, cutoff=5000.0, segment=256):
        self.friction = number("friction", friction)
        self.cutoff = number("cutoff", cutoff)
        self.segment = count("segment", segment)
        if self.segment < 4 or self.segment % 2:
            raise ValueError("segment must be an even number of at least four MD steps")

    def init_state(self, st):
        if self.cutoff * _WAVENUMBER > math.pi / st.timestep:
            raise ValueError("QTB cutoff exceeds the Nyquist frequency for this timestep")
        if st.kt_schedule is not None:
            raise ValueError("QTB's stationary noise spectrum requires a constant target temperature")
        return BathState(noise=st.vel.new_zeros((len(st.mass), 3, self.segment)))

    def _spectrum(self, st):
        """Physical energy spectrum in eV on the positive FFT grid, [systems, frequencies]."""
        omega = 2 * math.pi * torch.fft.rfftfreq(self.segment, d=st.timestep, device=st.kt.device, dtype=st.kt.dtype)
        x = 0.5 * _HBAR_FS * omega[None, :]
        kt = st.kt[:, None]
        theta = torch.where(kt > 0, x / torch.tanh(x / kt), x)
        theta[:, 0] = st.kt
        return torch.where(omega <= self.cutoff * _WAVENUMBER, theta, 0.)

    def _noise(self, st):
        """Overlap-save FIR filtering of the *same* atom/time-keyed white noise across block edges."""
        length = self.segment
        if not len(st.keys):
            return st.vel.new_empty((0, 3, length))
        # Each block consumes the previous length-1 samples too. The discarded prefix contains
        # the circular-convolution wrap. A fixed filter therefore has no joins between blocks.
        times = torch.arange(-length, length, dtype=torch.int64, device=st.keys.device) + st.nstep
        keys = st.keys[:, None].expand(-1, 2 * length).reshape(-1)
        time = times.expand(len(st.keys), -1).reshape(-1)
        white = integ.hashed_normals(keys, time, integ.langevin_stream(st.seed)).reshape(-1, 2 * length, 3)
        white = white.transpose(1, 2)
        spectrum = st.cached(("qtb_spectrum", self.cutoff, length), lambda: self._spectrum(st))[st.system]
        if self.adaptive:
            spectrum = spectrum * st.cstate["coupling"]
        # Causal finite impulse response, centred at lag length/2. Its phase shift leaves the PSD unchanged.
        taps = torch.fft.irfft(spectrum.sqrt(), n=length).roll(length // 2, dims=-1)
        shaped = torch.fft.rfft(white) * torch.fft.rfft(taps, n=2 * length)[:, None, :]
        return torch.fft.irfft(shaped, n=2 * length)[..., length:].contiguous()

    def apply(self, st, stage):
        slot = (st.nstep - 1) % self.segment
        if slot == 0:
            st.cstate["noise"] = self._noise(st)
            if self.adaptive:
                st.cstate["velocity"] = torch.zeros_like(st.cstate["noise"])
        sample = st.cstate["noise"][:, :, slot]
        gd = self.friction * st.timestep
        # Centred friction discretization. For white noise of variance kT the velocity
        # variance is kT/m for any timestep.
        impulse = sample * (2 * gd * st.inv_mass[:, None]).sqrt()
        if self.adaptive:
            centre = st.vel.clone()
        st.vel.mul_((1 - gd / 2) / (1 + gd / 2)).add_(impulse, alpha=1 / (1 + gd / 2))
        if st.fix_com:
            st.remove_com_velocity()
        if self.adaptive:
            st.cstate["velocity"][:, :, slot] = (centre + st.vel) * (0.5 * st.mass.sqrt())[:, None]
            if slot == self.segment - 1:
                self._adapt(st)

    def restart_record(self, item, timestep, seed, fix_com):
        """Counter keys and saved spectral state of one single-device walker (also ASE trajectory serializable)."""
        return dict(thermostat=self.to_dict(), timestep=timestep, seed=seed, structure_id=item.sid,
                    step=item.steps_done, kt=item.kt, fix_com=bool(fix_com), numbers=item.numbers.copy(),
                    masses=item.masses.copy(), positions=item.positions.copy(),
                    velocities=item.velocities.copy(), bath=item.comp_state[0])

    def restore(self, item, atoms, timestep, seed, fix_com):
        record = atoms.info.get("turbomace_qtb")
        if (not isinstance(record, dict) or record.get("thermostat") != self.to_dict()
                or (record.get("step"), record.get("timestep"), record.get("seed"), record.get("structure_id"),
                    record.get("kt")) != (item.steps_done, timestep, seed, item.sid, item.kt)
                or record.get("fix_com") != bool(fix_com) or not np.array_equal(record.get("positions"), item.positions)
                or not np.array_equal(record.get("numbers"), item.numbers)
                or not np.array_equal(record.get("masses"), item.masses)):
            raise ValueError("QTB continuation needs matching saved bath, step, timestep, seed, structure id, "
                             "masses and temperature in the input atoms")
        data = record.get("bath")
        if not isinstance(data, dict) or set(data) != set(self.state_tags):
            raise ValueError("incomplete QTB checkpoint state")
        for name in self.state_tags:
            shape = ((len(atoms), 3, self.segment) if name in ("noise", "velocity") else
                     (len(atoms), self.segment // 2 + 1))
            if np.shape(data[name]) != shape:
                raise ValueError(f"QTB checkpoint {name} must have shape {shape}")
        velocity = np.asarray(record["velocities"])
        if not np.array_equal(atoms.get_momenta(), velocity * item.masses[:, None]):
            raise ValueError("QTB continuation needs the saved endpoint momenta")
        # ASE round-trips momenta through m*v. Restore the unrounded velocity as well.
        item.velocities = velocity.copy()
        item.comp_state = [data]


class AdaptiveQTB(QTB):
    """Adaptive random-force QTB (adQTB-r) with one spectral coupling per atom, averaged over x/y/z.

    The dissipative friction is constant. Each block updates the positive noise power multiplier
    so Re C_vR = m gamma_r C_vv. ``rate`` controls the maximum logarithmic update per block and
    ``memory`` the weight of earlier spectra in the exponentially averaged periodograms.
    """

    params = QTB.params + ("rate", "memory")
    state_tags = dict(QTB.state_tags, velocity="atom", coupling="atom", cross="atom", power="atom", residual="atom")
    adaptive = True

    def __init__(self, friction=0.002, cutoff=5000., segment=256, rate=0.03, memory=0.9):
        super().__init__(friction, cutoff, segment)
        self.rate = number("rate", rate, maximum=1.0)
        self.memory = number("memory", memory, positive=False, minimum=0., maximum=1., open_max=True)

    def init_state(self, st):
        data = super().init_state(st)
        shape = (len(st.mass), self.segment // 2 + 1)
        return BathState(data, velocity=torch.zeros_like(data["noise"]), coupling=st.vel.new_ones(shape),
                    cross=st.vel.new_zeros(shape), power=st.vel.new_zeros(shape),
                         residual=st.vel.new_full(shape, float("nan")))

    def _adapt(self, st):
        data = st.cstate
        if not len(st.mass):
            return
        window = st.cached(("qtb_window", self.segment),
                           lambda: torch.hann_window(self.segment, device=st.vel.device, dtype=st.vel.dtype))
        # u = sqrt(m) v and r = R/sqrt(m); the common FFT normalisation cancels in the residual.
        u = torch.fft.rfft(data["velocity"] * window)
        r = torch.fft.rfft(data["noise"] * window) * math.sqrt(2 * self.friction / st.timestep)
        data["cross"] = data["cross"].lerp((u.conj() * r).real.mean(1), 1 - self.memory)
        data["power"] = data["power"].lerp(u.abs().square().mean(1), 1 - self.memory)
        loss = self.friction * data["coupling"] * data["power"]
        # Dimensionless FDT imbalance. A positive value means too little energy at this frequency.
        denom = data["cross"].abs() + loss
        residual = torch.where(denom > 0, (data["cross"] - loss) / denom, 0.)
        active = torch.arange(self.segment // 2 + 1, device=st.vel.device) <= (
            self.cutoff * _WAVENUMBER * self.segment * st.timestep / (2 * math.pi))
        data["residual"] = torch.where(active, residual, 0.)
        data["coupling"] = (data["coupling"] * (self.rate * data["residual"]).exp()).clamp(0.01, 100.)

    def deviation(self, st):
        """RMS of per-atom, per-active-frequency dimensionless fluctuation-dissipation residuals, per system."""
        residual = st.comp_state[0]["residual"]
        bins = min(residual.shape[1], 1 + int(self.cutoff * _WAVENUMBER * self.segment * st.timestep / (2 * math.pi)))
        return st.sum(residual[:, :bins].square().mean(1) / st.n_per_atom).sqrt()
