"""Export of the latent-charge stage of mace-torch's ``MACELES`` (latent Ewald summation, #544).

A ``MACELES`` is a ``ScaleShiftMACE`` with one extra readout per interaction layer, a copy of the energy readout that
predicts a latent charge per atom. The charges, ``q_i = les_output_scale * sum over layers of les_readout_l(h_i^l)``,
enter the Ewald-type energy of the ``les`` package (Cheng, npj Comput. Mater. 11, 80 (2025)): a sum over the
reciprocal vectors with ``|k| <= 2 pi / dl`` of Gaussian-smeared charges for a periodic cell, a direct sum of
Gaussian-smeared pairs for an open structure. The energy is added to the model's, outside the scale and shift.

The readouts are exported as in the rest of the exporter (linear maps probed on basis inputs). The constants of the
long-range term are read from the model's ``Les`` module (``sigma``, ``dl``) and, for the Coulomb constant, measured
on it: the energy of two unit charges far apart, a black-box calibration, so the exported number is the one the
installed ``les`` uses. ``les`` itself is used only here and in the tests, as an oracle; its code is not copied.

Only the monopole model is supported (the one MACELES-OFF uses). Dipoles, quadrupoles, induced charges and dipoles,
Born effective charges and the external field are refused by name.
"""

from __future__ import annotations

from typing import List

import numpy as np
import torch

from .mace_export import UnsupportedModelError

def coulomb_constant(les) -> float:
    """Measure the Coulomb constant (eV Angstrom) with an open pair of unit charges."""
    # At ten Gaussian widths erf(r / (sqrt(2) sigma)) rounds to one in double precision.
    r = max(40.0, 10.0 * float(les.sigma))
    with torch.no_grad():
        out = les(atomic_numbers=torch.ones(2, dtype=torch.long), latent_charges=torch.ones(2, dtype=torch.float64),
                  latent_dipoles=None, latent_quads=None, latent_alphas=None, latent_kappas=None,
                  positions=torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, r]], dtype=torch.float64),
                  cell=torch.zeros(1, 3, 3, dtype=torch.float64), batch=torch.zeros(2, dtype=torch.long),
                  compute_energy=True, compute_bec=False, bec_output_index=None, e_ext=None)
    return float(out["E_lr"].reshape(())) * r


class LesExporter:
    """Emit the latent-charge readouts and the long-range op of a MACELES model into ``exp.prog``."""

    def __init__(self, exp):
        self.exp = exp
        self.m = exp.model
        self.P = exp.prog
        m = self.m
        refused = []
        for name, label in (("use_dipoles", "latent dipoles (use_dipole)"), ("use_quads", "latent quadrupoles (use_quad)"),
                            ("use_induced_charges", "induced charges (use_induced_charge)"),
                            ("use_induced_dipoles", "induced dipoles (use_induced_dipole)"),
                            ("compute_bec", "Born effective charges (compute_bec)")):
            if getattr(m, name, False):
                refused.append(label)
        if getattr(m, "bec_output_index", None) is not None:
            refused.append("bec_output_index")
        les = m.les
        for name, label in (("use_atomwise", "atomwise LES"), ("use_fixed_atomic_charges", "fixed atomic charges"),
                            ("use_atomic_alpha", "atomic polarisabilities"),
                            ("use_epsilon_r_scaling", "dielectric scaling")):
            if getattr(les, name, False):
                refused.append(label)
        if not getattr(les, "remove_self_interaction", True):
            refused.append("remove_self_interaction=False")
        if refused:
            raise UnsupportedModelError("MACELES: " + ", ".join(refused) + " are not supported (monopole latent "
                                        "charges only, #544)")
        if len(m.les_readouts) != len(m.readouts):
            raise UnsupportedModelError("MACELES: the number of latent-charge readouts differs from the energy readouts")

    def emit(self, feats) -> List[str]:
        """Append the latent charges and the long-range energy; return the name of its per-atom term (unscaled)."""
        e, P, m = self.exp, self.P, self.m
        qs = None
        n_ro = len(m.readouts)
        for i, ro in enumerate(m.les_readouts):
            fh, f_irreps = feats[-1] if n_ro == 1 else feats[i]
            q = e.emit_readout(ro, fh, f_irreps, f"lq{i}")
            qs = q if qs is None else P.add_op("add", [qs, q], f"lqsum{i}", {})
        # Legacy checkpoints such as MACELES-OFF predate this coefficient. Their
        # public mace-torch forward pass uses the summed charge readouts directly.
        scale = float(getattr(m, "les_output_scale", 1.0))
        q = P.add_op("linear", [qs], "les_q", {"irreps_in": [[1, 0, 1]], "irreps_out": [[1, 0, 1]], "paths": [[0, 0]]},
                     {"w0": P.add_tensor("linear_w", np.full((1, 1), scale))})
        les = m.les
        consts = {"sigma": float(les.sigma), "dl": float(les.dl), "coulomb": coulomb_constant(les),
                  "output_scale": scale}
        P.add_op("lr_les", [q], "e_les", dict(consts))
        P.meta["les"] = dict(consts, charges="les_q")
        return ["e_les"]
