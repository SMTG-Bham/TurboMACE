"""Quantum thermal baths for classical MD (Dammak et al. 2009, Mangaud et al. 2019)."""

import math

import torch

from .. import units
from .._validation import count, number
from . import integrators as integ
from .component import RestartableBath, Stage, Thermostat

# Exact SI speed of light (m/s) gives rad/fs per cm^-1. hbar is in eV fs.
_WAVENUMBER = 2 * math.pi * 299_792_458 * 1e-13
_HBAR_FS = units.hbar / units.fs


class BathState(dict):
    """A rollback snapshot can share these tensors. Completed spectra and noise blocks are immutable.
    Velocity history is append-only inside a block; replay overwrites the discarded suffix. A new
    block allocates a fresh history so a snapshot never loses the prefix it can roll back to.
    """


class QTB(RestartableBath, Thermostat):
    """Quantum thermal bath with scalar friction (fs^-1) and a noise cutoff (cm^-1).

    ``segment`` is the even number of MD steps per noise block. Its frequency spacing is
    1/(segment*timestep). The positive and negative frequencies have the same spectrum. The
    zero-frequency energy is kT and the zero-temperature spectrum includes zero-point energy.
    By default the noise amplitude rolls off over the last fifth of the band and the impulse
    response has a flat-centred cosine window. Set ``smooth=False`` for the former sharp cutoff,
    including when continuing a trajectory written before the smooth filter was introduced.
    """

    stages = (Stage.MID,)
    params = ("friction", "cutoff", "segment", "smooth")
    state_tags = {"noise": "atom"}
    adaptive = False
    restart_key = "turbomace_qtb"

    def __init__(self, friction=0.002, cutoff=5000.0, segment=256, *, smooth=True):
        if not isinstance(smooth, bool):
            raise ValueError("smooth must be True or False")
        self.smooth = smooth
        self.friction = number("friction", friction)
        self.cutoff = number("cutoff", cutoff)
        self.segment = count("segment", segment)
        if self.segment < 4 or self.segment % 2:
            raise ValueError("segment must be an even number of at least four MD steps")

    def _matches_bath(self, saved):
        # Old records omit the flag and contain noise from the sharp filter.
        return isinstance(saved, dict) and {"smooth": False, **saved} == self.to_dict()

    def _check_segment(self, timestep, temperatures):
        """Advise once on the host, before batching the structures."""
        import warnings
        from .._warn import TurboMACEWarning

        thermal = max((3 * _HBAR_FS / (units.kB * t) for t in temperatures if t > 0), default=0.)
        duration = max(256., thermal)
        if self.segment * timestep < duration:
            even = 2 * math.ceil(duration / (2 * timestep))
            warnings.warn(f"QTB segment spans only {self.segment * timestep:g} fs. Try segment={even} or longer "
                          f"({duration:g} fs) to resolve the low-frequency noise, and check convergence.",
                          TurboMACEWarning, stacklevel=3)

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
        limit = self.cutoff * _WAVENUMBER
        if self.smooth:
            # A quarter cosine in amplitude from 0.8 of the cutoff to the cutoff.
            angle = ((omega / limit - 0.8) * 5).clamp(0, 1) * (math.pi / 2)
            theta = theta * angle.cos().square()
        return torch.where(omega <= limit, theta, 0.)

    def _taps(self, st, spectrum):
        """Causal filter with an even impulse response about lag segment/2."""
        length = self.segment
        taps = torch.fft.irfft(spectrum.sqrt(), n=length).roll(length // 2, dims=-1)
        if self.smooth:
            def window():
                lag = torch.arange(length, device=taps.device, dtype=taps.dtype) - length // 2
                phase = (2 * lag.abs() / length - 0.5).clamp_min(0) * math.pi
                return phase.cos().square()

            taps = taps * st.cached(("qtb_taper", length), window)
        return taps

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
        key = ("qtb_spectrum", self.cutoff, length, self.smooth)
        spectrum = st.cached(key, lambda: self._spectrum(st))
        if self.adaptive:
            taps = self._taps(st, spectrum[st.system] * st.cstate["coupling"])
            response = torch.fft.rfft(taps, n=2 * length)
        else:
            # All atoms of a system share this fixed filter across blocks.
            response = st.cached(("qtb_response", key),
                                 lambda: torch.fft.rfft(self._taps(st, spectrum), n=2 * length))[st.system]
        shaped = torch.fft.rfft(white) * response[:, None, :]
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
        # A separate multiply and add, not add_(alpha=): torch's fused form rounds differently in its vector loop and
        # its scalar tail on arm64, so a structure's bits would depend on the batch it runs in.
        st.vel.mul_((1 - gd / 2) / (1 + gd / 2)).add_(impulse * (1 / (1 + gd / 2)))
        if st.fix_com:
            st.remove_com_velocity()
        if self.adaptive:
            st.cstate["velocity"][:, :, slot] = (centre + st.vel) * (0.5 * st.mass.sqrt())[:, None]
            if slot == self.segment - 1:
                self._adapt(st)

    def restart_shape(self, field, atoms):
        if field in ("noise", "velocity"):
            return atoms, 3, self.segment
        return atoms, self.segment // 2 + 1


def _element_groups(st):
    """One group per (structure, atomic number), rebuilt when atoms migrate."""
    from .._segsum import Segments

    if hasattr(st, "dom"):
        # The domains of a single structure may contain different elements
        # or no atoms at all. Use the same reduction slots on every rank.
        from ase.data import chemical_symbols

        return Segments(st.dom.atoms.numbers.long(), len(chemical_symbols))

    import numpy as np

    index, total = [], 0
    for item in st.items:
        elements, inverse = np.unique(item.numbers, return_inverse=True)
        index.append(inverse + total)
        total += len(elements)
    host = np.concatenate(index)
    return Segments.from_host(torch.as_tensor(host, dtype=torch.long, device=st.mass.device), host, total)


def _element_spectra(st, cross, power):
    """Pool the two periodograms before forming their ratio, keeping per-atom state."""
    plan = st.cached("qtb_elements", lambda: _element_groups(st))
    sums = plan.sum(torch.cat((cross, power, cross.new_ones((len(cross), 1))), dim=1))
    if hasattr(st, "dom"):
        st.comm.allreduce(sums)
    means = sums[:, :-1] / sums[:, -1:].clamp_min(1)
    return means[plan.index].chunk(2, dim=1)


class AdaptiveQTB(QTB):
    """Adaptive random-force QTB (adQTB-r) with spectral couplings averaged over x/y/z.

    The dissipative friction is constant. Each block updates the positive noise power multiplier
    so Re C_vR = m gamma_r C_vv. ``rate`` controls the maximum logarithmic update per block and
    ``memory`` the weight of earlier spectra in the exponentially averaged periodograms.
    By default each atom adapts separately. With ``group_by="element"``, average
    the velocity and cross spectra of atoms of the same element within a system
    before updating their shared coupling. Isotopes of one element then share
    a coupling, while separate systems always adapt independently.
    The cutoff and ``smooth`` option are the same as for :class:`QTB`.
    """

    params = QTB.params + ("rate", "memory", "group_by")
    state_tags = dict(QTB.state_tags, velocity="atom", coupling="atom", cross="atom", power="atom", residual="atom")
    adaptive = True

    def __init__(self, friction=0.002, cutoff=5000., segment=256, rate=0.03, memory=0.9, *, smooth=True,
                 group_by="atom"):
        super().__init__(friction, cutoff, segment, smooth=smooth)
        if group_by not in ("atom", "element"):
            raise ValueError("group_by must be 'atom' or 'element'")
        self.group_by = group_by
        self.rate = number("rate", rate, maximum=1.0)
        self.memory = number("memory", memory, positive=False, minimum=0., maximum=1., open_max=True)

    def to_dict(self):
        saved = super().to_dict()
        if self.group_by == "atom":
            # Domain restarts compare the serialised dictionaries verbatim.
            del saved["group_by"]
        return saved

    def init_state(self, st):
        data = super().init_state(st)
        shape = (len(st.mass), self.segment // 2 + 1)
        return BathState(data, velocity=torch.zeros_like(data["noise"]), coupling=st.vel.new_ones(shape),
                         cross=st.vel.new_zeros(shape), power=st.vel.new_zeros(shape),
                         residual=st.vel.new_full(shape, float("nan")))

    def restart_field_pending(self, field, step):
        return field == "residual" and step < self.segment

    def _adapt(self, st):
        data = st.cstate
        if not len(st.mass):
            if self.group_by == "element" and hasattr(st, "dom"):
                # Empty ranks skip the FFT but must join the same collective.
                _element_spectra(st, data["cross"], data["power"])
            return
        window = st.cached(("qtb_window", self.segment),
                           lambda: torch.hann_window(self.segment, device=st.vel.device, dtype=st.vel.dtype))
        # u = sqrt(m) v and r = R/sqrt(m); the common FFT normalisation cancels in the residual.
        u = torch.fft.rfft(data["velocity"] * window)
        r = torch.fft.rfft(data["noise"] * window) * math.sqrt(2 * self.friction / st.timestep)
        cross = (u.conj() * r).real.mean(1)
        power = u.abs().square().mean(1)
        if self.group_by == "element":
            cross, power = _element_spectra(st, cross, power)
        # Exponential averages written out: torch's lerp, like add_(alpha=), is batch-dependent on arm64.
        data["cross"] = data["cross"] + (cross - data["cross"]) * (1 - self.memory)
        data["power"] = data["power"] + (power - data["power"]) * (1 - self.memory)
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
