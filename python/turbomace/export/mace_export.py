"""Compile a mace-torch model into a TurboMACE op program.

Every linear map is recovered by *probing* the model's own modules on basis
inputs; constant buffers (coupling tensors, normalisation constants) are read
as stored. Nothing about e3nn's normalisation conventions is re-derived.
"""

from __future__ import annotations

import itertools
import logging
import os
import warnings
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .._warn import TurboMACEWarning
from ..embedding import _act as _np_act  # as the joint embedding evaluates them; KeyError if unknown
from ..program import Irreps, Program, block_offsets, irreps_dim
from ._symcon import compact_symcon

log = logging.getLogger(__name__)

SUPPORTED_MODELS = ("MACE", "ScaleShiftMACE", "PolarMACE", "MACELES", "MACEField")
RESIDUAL_BLOCKS = (
    "RealAgnosticResidualInteractionBlock",
    "RealAgnosticDensityResidualInteractionBlock",
)
PLAIN_BLOCKS = (
    "RealAgnosticInteractionBlock",
    "RealAgnosticDensityInteractionBlock",
)
DENSITY_BLOCKS = (
    "RealAgnosticDensityInteractionBlock",
    "RealAgnosticDensityResidualInteractionBlock",
)
NONLINEAR_BLOCKS = ("RealAgnosticResidualNonLinearInteractionBlock",)
ATT_BLOCKS = ("RealAgnosticAttResidualInteractionBlock",)


class UnsupportedModelError(ValueError):
    """Raised when a mace-torch model uses a feature that the exporter cannot represent."""


# ======================================================================== utils
def _irreps(ir) -> Irreps:
    return [[int(mul), int(irrep.l), int(irrep.p)] for mul, irrep in ir]


def _np(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().to(torch.float64).numpy()


def _probe_rows(module, irreps_in, irreps_out, n_el=None):
    """Return the probe row of each input coordinate, or None for the full identity.

    An equivariant linear map, also one selected by a 0e input, preserves
    (l, parity, m). Channels with those three labels need distinct rows,
    including the channels of repeated input blocks. Different labels can
    share rows as they never contribute to the same output coordinate.
    Rotate the row numbering with m to check each copy of the m=0 map.
    """
    if not type(module).__module__.startswith("e3nn."):
        return None
    from e3nn import o3

    cls = o3.Linear if n_el is None else o3.FullyConnectedTensorProduct
    if type(module) is not cls or getattr(module.forward, "__func__", None) is not cls.forward:
        return None
    if n_el is not None and _irreps(module.irreps_in2) != [[n_el, 0, 1]]:
        return None
    inputs = module.irreps_in if n_el is None else module.irreps_in1
    # A linear module can group adjacent copies of the same irrep that
    # the preceding convolution records in separate blocks.
    def layout(irreps):
        return [(l, p) for mul, l, p in irreps for _ in range(mul)]

    if (layout(_irreps(inputs)) != layout(irreps_in)
            or layout(_irreps(module.irreps_out)) != layout(irreps_out)):
        return None

    counts = defaultdict(int)
    rows = []
    for mul, l, p in irreps_in:
        first = counts[l, p]
        counts[l, p] += mul
        channels = first + np.arange(mul)[:, None]
        rows.append((channels + np.arange(2 * l + 1)).ravel())
    n = max(counts.values(), default=0)
    if not n or n + 1 >= irreps_dim(irreps_in):
        return None
    return np.concatenate(rows) % n


def _basis(D, rows):
    if rows is None:
        return torch.eye(D, dtype=torch.float64), None
    # Two simultaneous unit inputs are indistinguishable to a malformed
    # map that mixes their irreps. Check the recovered map on one more
    # input, giving every coordinate a different, reproducible value.
    mixed = np.random.default_rng(3).uniform(-1., 1., D) / np.sqrt(D)
    basis = torch.zeros(int(rows.max()) + 2, D, dtype=torch.float64)
    basis[rows, np.arange(D)] = 1.0
    basis[-1] = torch.from_numpy(mixed)
    return basis, (rows, mixed)


def _dense_to_paths(
    M: np.ndarray, irreps_in: Irreps, irreps_out: Irreps, tol: float = 1e-11, *, probes=None
) -> List[Tuple[int, int, np.ndarray]]:
    """Split a dense equivariant matrix (mul_ir layout) into per-block weights.

    Returns a list of (in_block, out_block, W[mul_in, mul_out]) and checks that
    the reconstruction reproduces ``M`` (i.e. that the map really is
    block-diagonal in irreps and acts as identity on the m index).
    With simultaneous probes, check the corresponding rows of the response.
    """
    oi, oo = block_offsets(irreps_in), block_offsets(irreps_out)
    if probes is None:
        probe_rows = np.arange(irreps_dim(irreps_in))
    else:
        probe_rows, mixed = probes
    paths = []
    recon = np.zeros_like(M)
    for bi, (mi, li, pi) in enumerate(irreps_in):
        for bo, (mo, lo, po) in enumerate(irreps_out):
            if (li, pi) != (lo, po):
                continue
            d = 2 * li + 1
            rows = oi[bi] + np.arange(mi) * d
            cols = oo[bo] + np.arange(mo) * d
            W = M[np.ix_(probe_rows[rows], cols)].copy()  # m = 0 component
            if np.abs(W).max(initial=0.0) == 0.0:
                continue
            paths.append((bi, bo, W))
            for m in range(d):
                recon[np.ix_(probe_rows[rows + m], cols + m)] = W
                if probes is not None:
                    recon[-1, cols + m] += np.einsum("i,ij->j", mixed[rows + m], W)
    err = np.abs(recon - M).max(initial=0.0)
    unit_response = M if probes is None else M[:-1]
    scale = max(np.abs(unit_response).max(initial=0.0), 1.0)
    if not np.isfinite(err) or err > tol * scale:
        raise RuntimeError(f"probed linear map is not irrep-block structured (err={err:.3e})")
    return paths


def _activation_spec(act_module) -> Dict:
    """Identify a (normalised) scalar activation by evaluating it."""
    x = torch.linspace(-3.0, 3.0, 61, dtype=torch.float64)
    with torch.no_grad():
        y = act_module(x)
    candidates = {
        "silu": torch.nn.functional.silu,
        "tanh": torch.tanh,
        "abs": torch.abs,
        "sigmoid": torch.sigmoid,
    }
    for name, f in candidates.items():
        base = f(x)
        mask = base.abs() > 1e-3
        cst = (y[mask] / base[mask]).mean()
        if torch.allclose(y, cst * base, rtol=1e-12, atol=1e-12):
            return {"fn": name, "cst": float(cst)}
    if torch.allclose(y, x, rtol=1e-12, atol=1e-12):
        return {"fn": "identity", "cst": 1.0}
    raise UnsupportedModelError(f"unrecognised activation {act_module!r}")


class Exporter:
    """Translate one mace-torch model into a :class:`~turbomace.program.Program`.

    The model is moved to the CPU, converted to float64, switched to eval mode and its parameters are frozen
    (this modifies the model object that is passed in). Use :func:`export_model` for the common case;
    call :meth:`export` to run the conversion. The ``emit_*`` methods are the building blocks
    used by :meth:`export` and append ops to ``self.prog``.

    Parameters
    ----------
    model : torch.nn.Module
        A mace-torch ``MACE``, ``ScaleShiftMACE``, ``MACELES`` (monopole latent charges) or ``PolarMACE``
        model.
    head : str, optional
        Head to export for a multihead model: a single-head program. If omitted (and ``heads`` too), every head is
        exported into one program (``heads="all"``) with the head named ``"Default"`` (case-insensitive), else
        the first, as its default head; a ``PolarMACE`` or ``MACELES`` exports that head alone, with a warning.
        Ignored for single-head models.
    polar_pair_repulsion : bool, optional
        For a ``PolarMACE`` trained with ``pair_repulsion=True``: whether the energy includes the ZBL pair
        repulsion, scaled with the interaction energy as in ``ScaleShiftMACE``. The default, ``False``, matches
        the energy used in training by mace-torch through 0.3.17 (ACEsuit/mace#1776). Set ``True`` for models
        trained with ACEsuit/mace#1799. A :class:`~turbomace.TurboMACEWarning` records the convention on export.
    heads : str or sequence of str, optional
        Several heads in one program: ``"all"`` or a list of head names. Each structure of a call is then
        evaluated with its own head (``atoms.info["head"]``, or ``features={"head": ...}``), and ``head`` (default
        as above, without the warning) is the head of structures that name none. With one head this is the
        ordinary single-head export. CPU only; not for ``PolarMACE`` or ``MACELES``.

    Attributes
    ----------
    model : torch.nn.Module
        The (converted) model.
    prog : Program
        The program under construction.
    head : str
        Name of the exported head (the default head of a multi-head program).
    heads : list of str
        All heads of the model.
    program_heads : list of int
        Indices (into ``heads``) of the heads in the program, in program order: one for a single-head export.

    Raises
    ------
    UnsupportedModelError
        If the model class is not ``MACE``, ``ScaleShiftMACE``, ``MACELES`` or ``PolarMACE``, a ``MACELES`` uses
        latent dipoles, quadrupoles, induced charges or dipoles, Born charges or another option of ``les`` than
        monopole charges, or several heads are asked of a ``PolarMACE`` or ``MACELES``.
    ValueError
        If ``head`` or one of ``heads`` is not one of the model's heads, ``head`` is not one of ``heads``, or
        ``polar_pair_repulsion`` is given for a model class other than ``PolarMACE``.
    """

    def __init__(self, model: torch.nn.Module, head: Optional[str] = None,
                 polar_pair_repulsion: Optional[bool] = None, heads=None):
        cls = type(model).__name__
        if cls not in SUPPORTED_MODELS:
            raise UnsupportedModelError(f"model class {cls} is not supported")
        if polar_pair_repulsion is not None and cls != "PolarMACE":
            raise ValueError(f"polar_pair_repulsion applies to PolarMACE only; a {cls} always includes its pair "
                             "repulsion, as in mace-torch")
        if polar_pair_repulsion is not None and not isinstance(polar_pair_repulsion, (bool, np.bool_)):
            raise TypeError("polar_pair_repulsion must be True, False or None")
        if cls == "MACEField":
            # several heads: the field blocks act on the shared node features (one block per layer for every
            # head), and the heads differ only in their readouts, E0 and scale/shift, which the exporter reads as for
            # other multi-head models
            if len(model.field_feats) != len(model.interactions) - 1:
                raise UnsupportedModelError("MACEField: only field blocks between the interaction layers (one fewer "
                                            "than the layers) are supported")
        self.polar_pair_repulsion = bool(polar_pair_repulsion)
        # a model on a GPU, or split between devices after a GPU checkpoint was loaded with
        # map_location="cpu" (e3nn's TorchScript modules keep their saved device), is probed on the CPU.
        self.model = model.to("cpu").double().eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.cls = cls
        self.prog = Program(meta={}, ops=[], tensors={})
        self.n_el = len(model.atomic_numbers)
        heads_all = list(getattr(model, "heads", ["Default"]) or ["Default"])
        chosen = None  # the heads of a multi-head program
        if heads is None and head is None and len(heads_all) > 1 and cls not in ("PolarMACE", "MACELES"):
            heads = "all"  # a multi-head model exports every head unless one is named
        if heads is not None:
            chosen = list(heads_all) if isinstance(heads, str) and heads == "all" else \
                [heads] if isinstance(heads, str) else list(heads)
            if not chosen or not all(isinstance(h, str) for h in chosen):
                raise ValueError("heads must be 'all' or a non-empty sequence of head names")
            for h in chosen:
                if h not in heads_all:
                    raise ValueError(f"head {h!r} not in {heads_all}")
            if len(set(chosen)) != len(chosen):
                raise ValueError(f"heads {chosen} name a head twice")
            if head is not None and head not in chosen:
                raise ValueError(f"head {head!r} (the default head) is not one of heads {chosen}")
        if head is None:
            pool = chosen or heads_all
            if len(pool) > 1:
                default = [h for h in pool if h.lower() == "default"]
                head = default[0] if default else pool[0]
                if chosen is None:
                    log.warning("multihead model: exporting head %r of %s", head, heads_all)
            else:
                head = pool[0]
        if head not in heads_all:
            raise ValueError(f"head {head!r} not in {heads_all}")
        if chosen is not None and len(chosen) > 1 and cls in ("PolarMACE", "MACELES"):
            raise UnsupportedModelError(f"several heads in one program are not supported for {cls}; "
                                        "export one head per file")
        self.heads = heads_all
        self.head = head
        self.head_idx = heads_all.index(head)
        self.n_heads = len(heads_all)
        self.program_heads = [heads_all.index(h) for h in chosen] if chosen and len(chosen) > 1 \
            else [self.head_idx]

    # ------------------------------------------------------------------ probes
    def probe_linear(self, fn, irreps_in: Irreps, irreps_out: Irreps):
        """Probe ``fn`` (a linear map, possibly with bias) on basis inputs."""
        D = irreps_dim(irreps_in)
        basis, probes = _basis(D, _probe_rows(fn, irreps_in, irreps_out))
        with torch.no_grad():
            zero = fn(torch.zeros(1, D, dtype=torch.float64))
            M = fn(basis) - zero
        bias = _np(zero[0])
        paths = _dense_to_paths(_np(M), irreps_in, irreps_out, probes=probes)
        return paths, bias

    def emit_linear(self, x: str, out: str, fn, irreps_in, irreps_out, scale=1.0,
                    col_select=None, record_in=None) -> str:
        """Append a ``linear`` op for the linear module ``fn`` and return its output name."""
        paths, bias = self.probe_linear(fn, irreps_in, irreps_out)
        if col_select is not None:  # restrict output irreps (head slicing)
            paths, bias, irreps_out = col_select(paths, bias, irreps_out)
        attrs = {"irreps_in": record_in or irreps_in, "irreps_out": irreps_out, "paths": []}
        params = {}
        for k, (bi, bo, W) in enumerate(paths):
            attrs["paths"].append([bi, bo])
            params[f"w{k}"] = self.prog.add_tensor("linear_w", W * scale)
        oo = block_offsets(irreps_out)
        bias_blocks = {}
        for bo, (mo, lo, _) in enumerate(irreps_out):
            b = bias[oo[bo]: oo[bo] + mo * (2 * lo + 1)]
            if np.abs(b).max(initial=0.0) > 0:
                if lo != 0:
                    raise RuntimeError("non-scalar bias in linear map")
                bias_blocks[bo] = b * scale
        if bias_blocks:
            attrs["bias_blocks"] = sorted(bias_blocks)
            for bo, b in bias_blocks.items():
                params[f"b{bo}"] = self.prog.add_tensor("linear_b", b)
        return self.prog.add_op("linear", [x], out, attrs, params)

    def emit_elem_linear(self, x: str, out: str, fctp, irreps_in, irreps_out,
                         n_el: int) -> str:
        """One-hot "selector" tensor product -> per-element linear map."""
        D = irreps_dim(irreps_in)
        basis, probes = _basis(D, _probe_rows(fctp, irreps_in, irreps_out, n_el))
        per_el = []
        for e in range(n_el):
            attrs = torch.zeros(len(basis), n_el, dtype=torch.float64)
            attrs[:, e] = 1.0
            with torch.no_grad():
                M = fctp(basis, attrs)
                z = fctp(torch.zeros(1, D, dtype=torch.float64), attrs[:1])
            if np.abs(_np(z)).max() > 0:
                raise RuntimeError("element linear map has a bias")
            per_el.append(_dense_to_paths(_np(M), irreps_in, irreps_out, probes=probes))
        keys = sorted({(bi, bo) for paths in per_el for bi, bo, _ in paths})
        attrs = {"irreps_in": irreps_in, "irreps_out": irreps_out, "paths": []}
        params = {}
        for k, (bi, bo) in enumerate(keys):
            mi, mo = irreps_in[bi][0], irreps_out[bo][0]
            W = np.zeros((n_el, mi, mo))
            for e, paths in enumerate(per_el):
                for pbi, pbo, w in paths:
                    if (pbi, pbo) == (bi, bo):
                        W[e] = w
            attrs["paths"].append([bi, bo])
            params[f"w{k}"] = self.prog.add_tensor("elem_linear_w", W)
        return self.prog.add_op("elem_linear", [x], out, attrs, params)

    # ------------------------------------------------------------------ radial
    def fcn_spec(self, fcn) -> List[Dict]:
        """Layers of a radial MLP as dicts {w [in,out], b?, ln?, act?}.

        Supports e3nn's FullyConnectedNet (normalised weights, no biases) and
        mace's RadialMLP (Linear+bias -> LayerNorm -> SiLU stacks). The result is
        checked against the module itself.
        """
        layers = []
        if type(fcn).__name__ == "RadialMLP":
            mods = list(fcn.net)
            i = 0
            while i < len(mods):
                lin = mods[i]
                assert isinstance(lin, torch.nn.Linear)
                L = {"w": _np(lin.weight).T.copy(), "act": None}
                if lin.bias is not None:
                    L["b"] = _np(lin.bias)
                i += 1
                if i < len(mods) and isinstance(mods[i], torch.nn.LayerNorm):
                    ln = mods[i]
                    L["ln"] = {"g": _np(ln.weight), "b": _np(ln.bias), "eps": float(ln.eps)}
                    i += 1
                if i < len(mods) and not isinstance(mods[i], torch.nn.Linear):
                    L["act"] = _activation_spec(mods[i])
                    i += 1
                layers.append(L)
        else:
            for layer in fcn:
                W = layer.weight.detach().to(torch.float64)
                h_in = W.shape[0]
                var_in = float(getattr(layer, "var_in", 1.0))
                var_out = float(getattr(layer, "var_out", 1.0))
                if layer.act is not None:
                    Weff = W / (h_in * var_in) ** 0.5
                    act = _activation_spec(layer.act)
                    act["cst"] *= var_out ** 0.5
                else:
                    Weff = W / (h_in * var_in / var_out) ** 0.5
                    act = None
                layers.append({"w": _np(Weff), "act": act})
        x = torch.randn(17, layers[0]["w"].shape[0], dtype=torch.float64)
        with torch.no_grad():
            ref = _np(fcn(x))
        if not np.allclose(_np_mlp(_np(x), layers), ref, rtol=1e-11, atol=1e-11):
            raise RuntimeError(f"radial MLP {type(fcn).__name__} layout not understood")
        return layers

    def emit_radial_basis(self):
        """Return the radial basis, cutoff and distance transform of the model as a dict."""
        re = self.model.radial_embedding
        bf = re.bessel_fn
        bname = type(bf).__name__
        if bname == "BesselBasis":
            basis = {"type": "bessel", "w": _np(bf.bessel_weights).tolist(),
                     "prefactor": float(bf.prefactor)}
        elif bname == "GaussianBasis":
            basis = {"type": "gaussian", "w": _np(bf.gaussian_weights).tolist(),
                     "coeff": float(bf.coeff)}
        elif bname == "ChebychevBasis":
            basis = {"type": "chebyshev", "n": int(bf.num_basis)}
        else:
            raise UnsupportedModelError(f"radial basis {bname} not supported")
        cutoff = {"p": int(re.cutoff_fn.p), "r_max": float(re.cutoff_fn.r_max)}
        transform = {"type": "none"}
        if hasattr(re, "distance_transform"):
            tname = type(re.distance_transform).__name__
            dt = re.distance_transform
            Z = [int(z) for z in self.model.atomic_numbers]
            radii = _np(dt.covalent_radii)[Z]
            if tname == "AgnesiTransform":
                transform = {"type": "agnesi", "q": float(dt.q), "p": float(dt.p),
                             "a": float(dt.a), "radii": radii.tolist()}
            elif tname == "SoftTransform":
                transform = {"type": "soft", "alpha": float(dt.alpha), "radii": radii.tolist()}
            else:
                raise UnsupportedModelError(f"distance transform {tname} not supported")
        apply_cutoff = bool(getattr(re, "apply_cutoff", True))
        return {"basis": basis, "cutoff": cutoff, "transform": transform,
                "apply_cutoff": apply_cutoff}

    def warn_cutoff_jump(self, radial: dict) -> None:
        """Warn when element embeddings enter the radial MLP while the envelope is folded into the radial features.

        With ``apply_cutoff=True`` the NonLinear and attention blocks append element embeddings to the
        radial features after the envelope, so the edge MLP output does not vanish at ``r_max`` and the energy
        steps when a pair crosses it (ACEsuit/mace#1784). The evaluation stays identical to mace-torch.
        """
        if not radial["apply_cutoff"]:
            return
        names = sorted({type(i).__name__ for i in self.model.interactions
                        if type(i).__name__ in NONLINEAR_BLOCKS + ATT_BLOCKS})
        if names:
            warnings.warn(
                f"interaction block(s) {', '.join(names)} with apply_cutoff=True: the element embeddings in the radial "
                "MLP input do not vanish at r_max, so the energy jumps when a pair crosses the cutoff (a step at "
                "neighbour-list changes in MD and relaxation; see ACEsuit/mace#1784). The model is exported "
                "unchanged, matching mace-torch; train with apply_cutoff=False to avoid the discontinuity",
                TurboMACEWarning, stacklevel=2)

    def include_pair_repulsion(self) -> bool:
        """Whether the exported energy includes the model's ZBL pair repulsion (scaled with the interaction energy).

        ``MACE`` and ``ScaleShiftMACE`` include it whenever the model has it, as mace-torch does. A ``PolarMACE``
        with pair repulsion follows ``polar_pair_repulsion`` and warns on export. Mace-torch through 0.3.17
        omits the term (ACEsuit/mace#1776). Training code with ACEsuit/mace#1799 includes it.
        """
        if not hasattr(self.model, "pair_repulsion"):
            return False
        if self.cls != "PolarMACE":
            return True
        if self.polar_pair_repulsion:
            msg = ("PolarMACE energy, forces and stress INCLUDE ZBL (polar_pair_repulsion=True), matching "
                   "training with ACEsuit/mace#1799. For models trained with mace-torch through 0.3.17 "
                   "(ACEsuit/mace#1776), export with polar_pair_repulsion=False.")
        else:
            msg = ("PolarMACE energy, forces and stress LEAVE OUT ZBL (polar_pair_repulsion=False, the "
                   "default), matching training with mace-torch through 0.3.17 (ACEsuit/mace#1776). For "
                   "models trained with ACEsuit/mace#1799, export with polar_pair_repulsion=True.")
        warnings.warn(msg, TurboMACEWarning, stacklevel=3)
        return self.polar_pair_repulsion

    # ------------------------------------------------------------------ field block (MACEField)
    def after_product(self, i: int, h: str, h_irreps: Irreps) -> str:
        """The node features that follow the product basis of layer ``i``: a MACEField's field block (when it has one
        there) acts on them before the readout and the next interaction layer, which both read the result."""
        if self.cls == "MACEField" and i < len(self.model.field_feats):
            return self.emit_field_block(i, h, h_irreps)
        return h

    def emit_field_block(self, i: int, h: str, h_irreps: Irreps) -> str:
        """The field-coupled block after interaction layer ``i`` of a ``MACEField``: ``h' = h - T(h, E)`` for the
        node features ``h`` and the system's uniform external field ``E`` (the mace-field model's
        ``field_linear[i](field_feats[i](h, E))``, bilinear in ``h`` and ``E``).

        The two modules' composite map is read by probing them (public API only) at the three unit fields. For hidden
        features of ``0e`` and ``1o`` blocks it has two paths, ``0e x 1o -> 1o`` and ``1o x 1o -> 0e``, each a channel
        mixing ``K`` times a fixed coupling to ``E``; they are lowered to ``dot_uvu`` / ``scale_uvu`` / ``linear`` ops
        of the engine. The reconstruction is checked against the module on random ``h`` and ``E``. Other layouts
        (features with ``l >= 2``, both parities, repeated irreps) go to :meth:`emit_field_block_tp`.
        """
        m, P = self.model, self.prog
        ff, fl = m.field_feats[i], m.field_linear[i]
        if _irreps(ff.irreps_in1) != h_irreps or _irreps(ff.irreps_in2) != [[1, 1, -1]] \
                or _irreps(fl.irreps_in) != _irreps(ff.irreps_out) or _irreps(fl.irreps_out) != h_irreps:
            raise UnsupportedModelError("MACEField: the field blocks' irreps are not 'features x 1o -> features'")
        blocks = {(l, p): b for b, (_, l, p) in enumerate(h_irreps)}
        if len(blocks) != len(h_irreps) or set(blocks) != {(0, 1), (1, -1)}:
            return self.emit_field_block_tp(i, h, h_irreps)
        bs, bv = blocks[(0, 1)], blocks[(1, -1)]
        ms, mv = h_irreps[bs][0], h_irreps[bv][0]
        D = irreps_dim(h_irreps)
        off = block_offsets(h_irreps)
        rs = off[bs] + np.arange(ms)  # scalar channels
        rv = off[bv] + np.arange(mv) * 3  # vector channels, component 0 (x)

        def comp(x, field):
            return _np(fl(ff(x, field)))

        with torch.no_grad():
            eye = torch.eye(D, dtype=torch.float64)
            X = []
            for mu in range(3):
                field = torch.zeros(D, 3, dtype=torch.float64)
                field[:, mu] = 1.0
                X.append(comp(eye, field))  # X[mu][a, b] = d out_b / d h_a at E = e_mu
        K01 = X[0][np.ix_(rs, rv)]  # [ms, mv]: 0e channel u -> 1o channel v, component x
        K10 = X[0][np.ix_(rv, rs)]  # [mv, ms]: 1o channel u (component x) -> 0e channel v
        pred = [np.zeros((D, D)) for _ in range(3)]
        for mu in range(3):
            pred[mu][np.ix_(rs, rv + mu)] = K01
            pred[mu][np.ix_(rv + mu, rs)] = K10
        err = max(np.abs(pred[mu] - X[mu]).max() for mu in range(3))
        if err > 1e-11 * max(np.abs(X[0]).max(), 1.0):
            raise UnsupportedModelError(f"MACEField: the field block of layer {i} is not of the supported form "
                                        f"(reconstruction error {err:.2e})")
        gen = torch.Generator().manual_seed(7)
        xr = torch.randn(5, D, dtype=torch.float64, generator=gen)
        fr = torch.randn(5, 3, dtype=torch.float64, generator=gen)
        with torch.no_grad():
            want = comp(xr, fr)
        got = sum(_np(fr)[:, mu, None] * (_np(xr) @ pred[mu]) for mu in range(3))
        if np.abs(got - want).max() > 1e-10 * max(np.abs(want).max(), 1.0):
            raise UnsupportedModelError(f"MACEField: the field block of layer {i} is not bilinear in (features, field)")
        if not getattr(self, "_field_input", False):
            P.add_op("field_input", [], "fld", {"irreps_out": [[1, 1, -1]]})
            self._field_input = True
        ones = lambda r, c: P.add_tensor("uvu_w", np.ones((r, c)))  # noqa: E731
        fb = P.add_op("linear", ["fld"], f"fldb{i}", {"irreps_in": [[1, 1, -1]], "irreps_out": [[mv, 1, -1]],
                                                     "paths": [[0, 0]]}, {"w0": P.add_tensor("linear_w", np.ones((1, mv)))})
        s0 = P.add_op("dot_uvu", [h, "fld"], f"fa{i}", {"irreps_in1": h_irreps, "irreps_in2": [[1, 1, -1]],
                                                       "irreps_out": [[mv, 0, 1]], "paths": [[bv, 0, 0]]},
                      {"w0": ones(1, mv)})
        s0 = P.add_op("linear", [s0], f"fb{i}", {"irreps_in": [[mv, 0, 1]], "irreps_out": h_irreps,
                                                 "paths": [[0, bs]]}, {"w0": P.add_tensor("linear_w", -K10)})
        s1 = P.add_op("scale_uvu", [fb, h], f"fc{i}", {"irreps_in1": [[mv, 1, -1]], "irreps_in2": h_irreps,
                                                      "irreps_out": h_irreps, "paths": [[0, bs, bv]]},
                      {"w0": P.add_tensor("uvu_w", -K01)})
        ha = P.add_op("add", [h, s0], f"ha{i}", {})
        return P.add_op("add", [ha, s1], f"hf{i}", {})

    def _field_probe(self, i: int, D: int):
        """``X[mu][a, b] = d out_b / d h_a`` of field block ``i`` at the unit field ``e_mu``, and the composite map."""
        m = self.model
        ff, fl = m.field_feats[i], m.field_linear[i]

        def comp(x, field):
            return _np(fl(ff(x, field)))

        with torch.no_grad():
            eye = torch.eye(D, dtype=torch.float64)
            X = []
            for mu in range(3):
                field = torch.zeros(D, 3, dtype=torch.float64)
                field[:, mu] = 1.0
                X.append(comp(eye, field))
        return np.stack(X), comp

    def emit_field_block_tp(self, i: int, h: str, h_irreps: Irreps) -> str:
        """The field block of layer ``i`` for hidden features other than one ``0e`` and one ``1o`` block (``l >= 2``,
        both parities, repeated irreps), lowered to one ``field_tp`` op and an ``add``.

        The probed map restricted to an input block ``i`` and an output block ``o`` is, for a tensor product with the
        ``1o`` field, a channel mixing times the one coupling of ``(l_i, 1, l_o)``: ``X[mu, (u, a), (w, b)] =
        K[u, w] C[a, mu, b]`` (rank one in ``(u, w) x (a, mu, b)``). ``K`` and ``C`` are its leading singular pair,
        with ``C`` of unit norm and its largest entry positive (a fixed sign for most couplings; where entries of equal
        magnitude tie, rounding may pick either, which ``K`` absorbs, so the results do not depend on it); the sign of
        the block (``h' = h - T``) goes into ``K``. The factorisation and the reconstruction on
        random features and fields are checked as for the ``0e`` / ``1o`` lowering."""
        P = self.prog
        D = irreps_dim(h_irreps)
        off = block_offsets(h_irreps)
        X, comp = self._field_probe(i, D)  # [3, D, D]
        scale = max(np.abs(X).max(), 1.0)
        paths, params, pred = [], {}, np.zeros_like(X)
        for bi, (mi, li, _) in enumerate(h_irreps):
            di = 2 * li + 1
            for bo, (mo, lo, _) in enumerate(h_irreps):
                do = 2 * lo + 1
                sub = X[:, off[bi]:off[bi] + mi * di, off[bo]:off[bo] + mo * do].reshape(3, mi, di, mo, do)
                if np.abs(sub).max() <= 1e-13 * scale:
                    continue
                A = sub.transpose(1, 3, 2, 0, 4).reshape(mi * mo, di * 3 * do)  # [(u, w), (a, mu, b)]
                U, s, Vt = np.linalg.svd(A, full_matrices=False)
                if len(s) > 1 and s[1] > 1e-11 * s[0]:
                    raise UnsupportedModelError(f"MACEField: the field block of layer {i} is not of the supported form "
                                                f"(path {bi} -> {bo} has rank > 1: {s[1] / s[0]:.2e})")
                c = Vt[0]
                sign = 1.0 if c[np.argmax(np.abs(c))] > 0 else -1.0
                C = (sign * c).reshape(di, 3, do)
                K = (sign * s[0] * U[:, 0]).reshape(mi, mo)
                k = len(paths)
                paths.append([bi, bo])
                params[f"w{k}"] = P.add_tensor("field_tp_w", -K)
                params[f"c{k}"] = P.add_tensor("field_tp_c", C)
                pred[:, off[bi]:off[bi] + mi * di, off[bo]:off[bo] + mo * do] = \
                    np.einsum("uw,amb->muawb", K, C).reshape(3, mi * di, mo * do)
        if not paths:
            raise UnsupportedModelError(f"MACEField: the field block of layer {i} couples nothing")
        err = np.abs(pred - X).max()
        if err > 1e-11 * scale:
            raise UnsupportedModelError(f"MACEField: the field block of layer {i} is not of the supported form "
                                        f"(reconstruction error {err:.2e})")
        gen = torch.Generator().manual_seed(7)
        xr = torch.randn(5, D, dtype=torch.float64, generator=gen)
        fr = torch.randn(5, 3, dtype=torch.float64, generator=gen)
        with torch.no_grad():
            want = comp(xr, fr)
        got = np.einsum("nm,mab,na->nb", _np(fr), pred, _np(xr))
        if np.abs(got - want).max() > 1e-10 * max(np.abs(want).max(), 1.0):
            raise UnsupportedModelError(f"MACEField: the field block of layer {i} is not bilinear in (features, field)")
        if not getattr(self, "_field_input", False):
            P.add_op("field_input", [], "fld", {"irreps_out": [[1, 1, -1]]})
            self._field_input = True
        t = P.add_op("field_tp", [h, "fld"], f"ft{i}", {"irreps_in": h_irreps, "irreps_out": h_irreps,
                                                       "paths": paths}, params)
        return P.add_op("add", [h, t], f"hf{i}", {})

    # ------------------------------------------------------------------ conv
    def emit_conv(self, h: str, out: str, tp, w: str, w_off: int, sh_lmax: int):
        """Append the ops of the convolution tensor product ``tp`` and return the output name."""
        irreps_in1 = _irreps(tp.irreps_in1)
        irreps_in2 = _irreps(tp.irreps_in2)
        irreps_out = _irreps(tp.irreps_out)
        o1, o2, oo = (block_offsets(irreps_in1), block_offsets(irreps_in2),
                      block_offsets(irreps_out))
        wnumel = tp.weight_numel
        instr = []
        params = {}
        woff = 0
        for k, ins in enumerate(tp.instructions):
            if ins.connection_mode != "uvu" or not ins.has_weight:
                raise UnsupportedModelError(f"conv instruction {ins} not supported")
            mul1, l1, _ = irreps_in1[ins.i_in1]
            mul2, l2, _ = irreps_in2[ins.i_in2]
            mulo, lo, _ = irreps_out[ins.i_out]
            assert mul2 == 1 and mulo == mul1
            d1, d2, do = 2 * l1 + 1, 2 * l2 + 1, 2 * lo + 1
            B = d1 * d2
            x = torch.zeros(B, irreps_dim(irreps_in1), dtype=torch.float64)
            y = torch.zeros(B, irreps_dim(irreps_in2), dtype=torch.float64)
            wt = torch.zeros(B, wnumel, dtype=torch.float64)
            for m1, m2 in itertools.product(range(d1), range(d2)):
                b = m1 * d2 + m2
                x[b, o1[ins.i_in1] + m1] = 1.0  # channel u = 0
                y[b, o2[ins.i_in2] + m2] = 1.0
            wt[:, woff] = 1.0
            with torch.no_grad():
                res = _np(tp(x, y, wt))
            cg = res[:, oo[ins.i_out]: oo[ins.i_out] + do].reshape(d1, d2, do)
            nz = np.argwhere(np.abs(cg) > 1e-14)
            entries = np.array(
                [[M, m1, m2] for m1, m2, M in nz], dtype=np.int32
            ).reshape(-1, 3)
            vals = np.array([cg[m1, m2, M] for m1, m2, M in nz])
            instr.append({
                "in_block": int(ins.i_in1), "sh_l": int(l2), "sh_off": int(o2[ins.i_in2]),
                "out_block": int(ins.i_out), "w_off": int(w_off + woff),
            })
            params[f"cg_idx{k}"] = self.prog.add_tensor("cg_idx", entries, np.int32)
            params[f"cg_val{k}"] = self.prog.add_tensor("cg_val", vals)
            woff += mul1
        assert woff == wnumel
        attrs = {"irreps_in": irreps_in1, "irreps_out": irreps_out,
                 "sh_lmax": sh_lmax, "instructions": instr}
        return self.prog.add_op("conv", [h, "Y", w], out, attrs, params)  # w: radial or edge_mlp

    # ------------------------------------------------------------------ product
    def emit_symcon(self, x: str, out: str, sc_mod, irreps_in: Irreps,
                    irreps_out: Irreps, agnostic: bool):
        """Symmetric contraction -> per-output-block sparse polynomial."""
        if type(sc_mod).__name__ != "SymmetricContraction":
            raise UnsupportedModelError(
                f"{type(sc_mod).__name__}: convert cuEquivariance models back to e3nn first"
            )
        C = irreps_in[0][0]
        assert all(m == C for m, _, _ in irreps_in)
        assert all(m == C for m, _, _ in irreps_out)
        n_comp = sum(2 * l + 1 for _, l, _ in irreps_in)
        blocks = []
        params = {}
        for b, contraction in enumerate(sc_mod.contractions):
            L = irreps_out[b][1]
            corr = contraction.correlation
            # weights for each nu: weights_max (nu = corr), weights[i] (nu = corr-1-i)
            W_by_nu = {corr: contraction.weights_max}
            for i, w in enumerate(contraction.weights):
                W_by_nu[corr - 1 - i] = w
            mono_index: Dict[Tuple[int, ...], int] = {}
            entries = defaultdict(float)  # (M, mono, k_global) -> value
            W_all = []
            k0 = 0
            for nu in range(1, corr + 1):
                U = _np(contraction.U_tensors(nu))
                if L == 0:
                    U = U[None]
                W = _np(W_by_nu[nu])  # [n_el, K, C]
                K = W.shape[1]
                assert U.shape[-1] == K and U.shape[1] == n_comp
                nz = np.argwhere(np.abs(U) > 0)
                for idx in nz:
                    M, comps, k = int(idx[0]), tuple(sorted(int(i) for i in idx[1:-1])), int(idx[-1])
                    mono = mono_index.setdefault(comps, len(mono_index))
                    entries[(M, mono, k0 + k)] += float(U[tuple(idx)])
                W_all.append(W)
                k0 += K
            W_all = np.concatenate(W_all, axis=1)  # [n_el, K_total, C]
            # drop numerically-zero symmetrised coefficients
            vmax = max((abs(v) for v in entries.values()), default=0.0)
            keep = [(k, v) for k, v in entries.items() if abs(v) > 1e-14 * vmax]
            # every monomial is built from its prefix: make sure all prefixes exist
            for t in list(mono_index):
                for d in range(1, len(t)):
                    mono_index.setdefault(t[:d], len(mono_index))
            monos = sorted(mono_index, key=lambda t: (len(t), t))
            remap = {mono_index[t]: i for i, t in enumerate(monos)}
            deg = max(len(t) for t in monos)
            mono_arr = -np.ones((len(monos), deg), dtype=np.int32)
            for i, t in enumerate(monos):
                mono_arr[i, : len(t)] = t
            ent = np.array([[M, remap[mo], k] for (M, mo, k), _ in keep], dtype=np.int32)
            val = np.array([v for _, v in keep])
            order = np.lexsort((ent[:, 2], ent[:, 0], ent[:, 1]))
            mono_arr, index, W_all, _, _ = compact_symcon(mono_arr, ent[order], W_all)
            params[f"mono{b}"] = self.prog.add_tensor("sc_mono", mono_arr, np.int32)
            params[f"uidx{b}"] = self.prog.add_tensor("sc_uidx", index, np.int32)
            params[f"uval{b}"] = self.prog.add_tensor("sc_uval", val[order])
            params[f"w{b}"] = self.prog.add_tensor("sc_w", W_all)
            blocks.append({"L": L, "correlation": corr, "n_mono": len(mono_arr)})
        attrs = {"irreps_in": irreps_in, "irreps_out": irreps_out, "blocks": blocks,
                 "n_comp": n_comp, "agnostic": agnostic}
        return self.prog.add_op("symcon", [x], out, attrs, params)

    # ------------------------------------------------------------------ main
    def export(self) -> Program:
        """Convert the model to a program.

        Returns
        -------
        Program
            Program with the model's ops, weights and metadata (including ``atomic_numbers``,
            ``r_max`` and ``sh_lmax``).

        Raises
        ------
        UnsupportedModelError
            If the model uses an unsupported radial basis, interaction block, readout,
            activation, tensor-product instruction or symmetric contraction implementation
            (for example cuEquivariance models, which must be converted back to e3nn first).
        """
        m = self.model
        P = self.prog
        Z = [int(z) for z in m.atomic_numbers]
        r_max = float(m.r_max)
        sh = m.spherical_harmonics
        sh_lmax = int(sh._lmax) if hasattr(sh, "_lmax") else int(max(sh.irreps_out.ls))
        if not getattr(sh, "normalize", True):
            raise UnsupportedModelError("unnormalised spherical harmonics")
        radial = self.emit_radial_basis()

        # E0, scale/shift for the selected head (a multi-head program: for each of its heads)
        # mace stores E0 as [n_el] or [n_heads, n_el] (it uses atleast_2d(.).T)
        e0_all = np.atleast_2d(_np(m.atomic_energies_fn.atomic_energies)).T
        s_all = t_all = None
        if self.cls in ("ScaleShiftMACE", "PolarMACE", "MACELES", "MACEField"):
            s_all = np.atleast_1d(_np(m.scale_shift.scale))
            t_all = np.atleast_1d(_np(m.scale_shift.shift))

        def head_offsets(hi):
            e0 = e0_all[:, hi if e0_all.shape[1] > 1 else 0].copy()
            scale, shift = 1.0, 0.0
            if s_all is not None:
                scale = float(s_all[hi] if s_all.size > 1 else s_all[0])
                shift = float(t_all[hi] if t_all.size > 1 else t_all[0])
            return e0, scale, shift

        multi = len(self.program_heads) > 1
        e0, scale, shift = head_offsets(self.head_idx)

        # node embedding (one-hot linear) -> element table
        emb_irreps = _irreps(m.node_embedding.linear.irreps_out)
        with torch.no_grad():
            table = _np(m.node_embedding(torch.eye(self.n_el, dtype=torch.float64)))
        embedding_meta = None
        unscaled = []
        if hasattr(m, "joint_embedding"):
            # node_feats += joint_embedding(per-system/per-node features): position
            # independent, evaluated by the python front-end into input "hx"
            embedding_meta = self.export_joint_embedding(m.joint_embedding, m.embedding_specs)
            P.add_op("embed", [], "h0e", {"irreps_out": emb_irreps},
                     {"table": P.add_tensor("embed", table)})
            P.add_op("node_input", [], "hx", {"irreps_out": emb_irreps, "slot": "joint_embedding"})
            P.add_op("add", ["h0e", "hx"], "h0", {})
            if hasattr(m, "embedding_readout"):  # energy added outside scale/shift
                if multi:
                    for j, (hi, sfx) in enumerate(self._head_suffixes()):
                        self.head_idx = hi
                        unscaled.append(self.emit_readout(m.embedding_readout, "h0", emb_irreps, "e_emb" + sfx))
                    self.head_idx = self.heads.index(self.head)
                else:
                    unscaled.append(self.emit_readout(m.embedding_readout, "h0", emb_irreps, "e_emb"))
        else:
            P.add_op("embed", [], "h0", {"irreps_out": emb_irreps},
                     {"table": P.add_tensor("embed", table)})

        # radial: all per-layer edge MLPs evaluated from one basis
        self.warn_cutoff_jump(radial)
        groups = []
        col = 0
        layer_cols = []
        for i, inter in enumerate(m.interactions):
            cname = type(inter).__name__
            if cname not in RESIDUAL_BLOCKS + PLAIN_BLOCKS + NONLINEAR_BLOCKS + ATT_BLOCKS:
                raise UnsupportedModelError(f"interaction block {cname} not supported")
            if cname in ATT_BLOCKS:  # feature-dependent radial weights: own edge_mlp op
                down_tab = self.att_species_down(i, inter, table)
                if down_tab is None:
                    layer_cols.append(None)
                    continue
                # first layer on the bare species embedding: the MLP input [basis(r), down[s], down[t]] depends
                # only on (r, Z_s, Z_t), so it is an element-pair radial function (splined like NonLinear's)
                tw = self.fcn_spec(inter.conv_tp_weights)
                ncol = tw[-1]["w"].shape[1]
                groups.append({"layers": tw, "post": "none", "col": col, "ncol": ncol,
                               "pair": (down_tab, down_tab)})
                layer_cols.append({"w": col})
                col += ncol
                continue
            pair = None
            if cname in NONLINEAR_BLOCKS:  # radial input = [basis, src_emb(Z_s), tgt_emb(Z_t)]
                eye = torch.eye(self.n_el, dtype=torch.float64)
                with torch.no_grad():
                    pair = (_np(inter.source_embedding(eye)), _np(inter.target_embedding(eye)))
            tw = self.fcn_spec(inter.conv_tp_weights)
            ncol = tw[-1]["w"].shape[1]
            groups.append({"layers": tw, "post": "none", "col": col, "ncol": ncol, "pair": pair})
            entry = {"w": col}
            col += ncol
            if cname in DENSITY_BLOCKS + NONLINEAR_BLOCKS:
                dl = self.fcn_spec(inter.density_fn)
                groups.append({"layers": dl, "post": "tanh_sq", "col": col, "ncol": 1,
                               "pair": pair})
                entry["density"] = col
                col += 1
            layer_cols.append(entry)
        rattrs = dict(radial)
        rattrs["groups"] = []
        rparams = {}
        for g, grp in enumerate(groups):
            rattrs["groups"].append({
                "post": grp["post"], "col": grp["col"], "ncol": grp["ncol"],
                "acts": [L["act"] for L in grp["layers"]],
                "bias": [("b" in L) for L in grp["layers"]],
                "ln_eps": [(L["ln"]["eps"] if "ln" in L else None) for L in grp["layers"]],
                "pair_inputs": grp["pair"] is not None,
            })
            for j, L in enumerate(grp["layers"]):
                rparams[f"g{g}_w{j}"] = P.add_tensor("radial_w", L["w"])
                if "b" in L:
                    rparams[f"g{g}_b{j}"] = P.add_tensor("radial_b", L["b"])
                if "ln" in L:
                    rparams[f"g{g}_lng{j}"] = P.add_tensor("radial_lng", L["ln"]["g"])
                    rparams[f"g{g}_lnb{j}"] = P.add_tensor("radial_lnb", L["ln"]["b"])
            if grp["pair"] is not None:
                rparams[f"g{g}_src"] = P.add_tensor("radial_src", grp["pair"][0])
                rparams[f"g{g}_tgt"] = P.add_tensor("radial_tgt", grp["pair"][1])
        rattrs["n_out"] = col
        if groups:
            P.add_op("radial", ["r"], "R", rattrs, rparams)

        zbl = self.include_pair_repulsion()
        if zbl:
            zb = m.pair_repulsion_fn
            P.add_op("zbl", ["r"], "e_zbl", {
                "c": _np(zb.c).tolist(), "p": int(zb.p),
                "a_exp": float(zb.a_exp), "a_prefactor": float(zb.a_prefactor),
                "radii": _np(zb.covalent_radii)[Z].tolist(), "Z": Z,
            })

        h = "h0"
        h_irreps = emb_irreps
        energy_terms = ["e_zbl"] if zbl else []
        feats = []
        for i, (inter, prod) in enumerate(zip(m.interactions, m.products)):
            cname = type(inter).__name__
            residual = cname in RESIDUAL_BLOCKS
            density = cname in DENSITY_BLOCKS
            node_irreps = _irreps(inter.node_feats_irreps)
            assert node_irreps == h_irreps, (node_irreps, h_irreps)
            if cname in ATT_BLOCKS:
                msg, target, sc = self.emit_att_block(i, inter, h, node_irreps, radial, sh_lmax,
                                                      pair_col=(layer_cols[i] or {}).get("w"))
                h, h_irreps = self.emit_product(i, prod, msg, target, sc)
                h = self.after_product(i, h, h_irreps)
                feats.append((h, h_irreps))
                continue
            if cname in NONLINEAR_BLOCKS:
                msg, target, sc = self.emit_nonlinear_block(i, inter, h, node_irreps,
                                                            layer_cols[i], sh_lmax)
                h, h_irreps = self.emit_product(i, prod, msg, target, sc)
                h = self.after_product(i, h, h_irreps)
                feats.append((h, h_irreps))
                continue
            sc = None
            if residual:
                sc = self.emit_elem_linear(
                    h, f"sc{i}", inter.skip_tp, node_irreps,
                    _irreps(inter.skip_tp.irreps_out), self.n_el)
            up_out = _irreps(inter.linear_up.irreps_out)
            up = self.emit_linear(h, f"up{i}", inter.linear_up, node_irreps, up_out)
            msg = self.emit_conv(up, f"conv{i}", inter.conv_tp, "R",
                                 layer_cols[i]["w"], sh_lmax)
            mid = _irreps(inter.conv_tp.irreps_out)
            target = _irreps(inter.linear.irreps_out)
            avg = float(inter.avg_num_neighbors)
            msg = self.emit_linear(msg, f"msg{i}", inter.linear, mid, target,
                                   scale=1.0 if density else 1.0 / avg)
            if density:
                P.add_op("edge_sum", ["R"], f"rho{i}", {"col": layer_cols[i]["density"]})
                msg = P.add_op("node_div", [msg, f"rho{i}"], f"msgd{i}", {"a": 1.0, "b": 1.0})
            if not residual:
                msg = self.emit_elem_linear(msg, f"msgs{i}", inter.skip_tp, target,
                                            _irreps(inter.skip_tp.irreps_out), self.n_el)
            h, h_irreps = self.emit_product(i, prod, msg, target, sc)
            h = self.after_product(i, h, h_irreps)
            feats.append((h, h_irreps))

        # readouts
        polar = None
        if self.cls == "PolarMACE":  # every layer through readouts[min(i, n - 1)] (mace's PolarMACE.forward)
            from .polar import PolarExporter

            polar = PolarExporter(self)
            n_ro = len(m.readouts)
            for i, (fh, f_irreps) in enumerate(feats):
                ro = m.readouts[-1 if n_ro == 1 else min(i, n_ro - 1)]
                energy_terms.append(self.emit_readout(ro, fh, f_irreps, f"e{i}"))
            unscaled += polar.emit(feats)
        elif multi:  # every head's readouts (each as a single-head export emits it), selected per atom
            shared = list(energy_terms)  # the pair repulsion, scaled with every head's readouts
            terms, e0s, scales, shifts = [], [], [], []
            for j, (hi, sfx) in enumerate(self._head_suffixes()):
                self.head_idx = hi
                head_terms = list(shared)
                for i, ro in enumerate(m.readouts):
                    fh, f_irreps = feats[-1] if len(m.readouts) == 1 else feats[i]
                    head_terms.append(self.emit_readout(ro, fh, f_irreps, f"e{i}" + sfx))
                terms.append(head_terms + unscaled[j: j + 1])
                he0, hscale, hshift = head_offsets(hi)
                e0s.append(he0)
                scales.append(hscale)
                shifts.append(hshift)
            self.head_idx = self.heads.index(self.head)
            P.add_op("node_input", [], "head_index", {"irreps_out": [[1, 0, 1]], "slot": "head"})
            # inputs: each head's terms in single-head order (scaled first), head after head, then the head index
            # of every atom; no scalar scale/shift, so a reader without heads fails instead of summing all heads
            P.add_op("energy", [t for ts in terms for t in ts] + ["head_index"], "E",
                     {"n_heads": len(terms), "n_scaled": len(shared) + len(m.readouts),
                      "scales": scales, "shifts": shifts},
                     {"e0": P.add_tensor("e0", np.stack(e0s))})
        else:
            for i, ro in enumerate(m.readouts):
                fh, f_irreps = feats[-1] if len(m.readouts) == 1 else feats[i]
                energy_terms.append(self.emit_readout(ro, fh, f_irreps, f"e{i}"))
            if self.cls == "MACELES":  # the latent charges and their Ewald energy, outside scale and shift
                from .les import LesExporter

                unscaled += LesExporter(self).emit(feats)

        if not multi:
            P.add_op("energy", energy_terms + unscaled, "E",
                     {"scale": scale, "shift": shift, "n_scaled": len(energy_terms)},
                     {"e0": P.add_tensor("e0", e0)})
        polar_meta = P.meta.get("polar")
        les_meta = P.meta.get("les")
        P.meta = {
            "model_class": self.cls,
            "atomic_numbers": Z,
            "r_max": r_max,
            "sh_lmax": sh_lmax,
            "head": self.head,
            "heads": self.heads,
            "num_interactions": len(m.interactions),
            "embedding": embedding_meta,
        }
        if self.cls == "MACEField":  # the program reads the system's external field (field_input op)
            P.meta["field"] = {"input": "fld", "units": "V/A"}
        if multi:  # heads selectable per structure; "head" is the default head
            P.meta["program_heads"] = [self.heads[hi] for hi in self.program_heads]
        if les_meta is not None:
            P.meta["les"] = les_meta
        if polar_meta is not None:
            P.meta["polar"] = polar_meta
            if hasattr(m, "pair_repulsion"):  # which of the two conventions the program follows
                P.meta["polar"]["pair_repulsion"] = "included" if zbl else "omitted"
            # PolarMACE evaluates the edge harmonics of (y, z, x) (graph_longrange's real-harmonic order), so its
            # l >= 1 features are in that frame: the engines do the same
            P.meta["sh_frame"] = "yzx"
        _flush_subnormal(P)
        return P

    def _head_suffixes(self):
        """(model head index, value-name suffix) of each head of a multi-head program, in program order."""
        return [(hi, f"_h{j}") for j, hi in enumerate(self.program_heads)]

    def export_joint_embedding(self, je, specs) -> Dict:
        """Weights of mace's GenericJointEmbedding (evaluated in python at run time)."""
        P = self.prog
        feats = []
        for name, spec in specs.items():
            f = {"name": name, "type": spec["type"], "per": spec["per"],
                 "offset": float(spec.get("offset", 0)), "emb_dim": int(spec["emb_dim"])}
            emb = je.embedders[name]
            if spec["type"] == "categorical":
                f["table"] = P.add_tensor("emb_table", _np(emb.weight))
            else:
                l1, act, l2 = emb[0], emb[1], emb[2]
                f["w1"] = P.add_tensor("emb_w", _np(l1.weight).T)
                f["w2"] = P.add_tensor("emb_w", _np(l2.weight).T)
                if l1.bias is not None:
                    f["b1"] = P.add_tensor("emb_b", _np(l1.bias))
                if l2.bias is not None:
                    f["b2"] = P.add_tensor("emb_b", _np(l2.bias))
                f["act"] = _activation_spec(act)
            feats.append(f)
        proj = je.project
        out = {"features": feats, "proj": P.add_tensor("emb_proj", _np(proj[0].weight).T),
               "proj_act": _activation_spec(proj[1])}
        return out

    def emit_product(self, i, prod, msg, target, sc):
        """Append the symmetric contraction, linear and skip connection of layer ``i``."""
        agnostic = bool(getattr(prod, "use_agnostic_product", False))
        sc_irreps_out = _irreps(prod.linear.irreps_in)
        pc = self.emit_symcon(msg, f"pc{i}", prod.symmetric_contractions, target,
                              sc_irreps_out, agnostic)
        hid = _irreps(prod.linear.irreps_out)
        hn = self.emit_linear(pc, f"pl{i}", prod.linear, sc_irreps_out, hid)
        if prod.use_sc and sc is not None:
            hn = self.prog.add_op("add", [hn, sc], f"h{i+1}", {})
        return hn, hid

    def emit_nonlinear_block(self, i, inter, h, node_irreps, cols, sh_lmax):
        """RealAgnosticResidualNonLinearInteractionBlock."""
        P = self.prog
        hid_out = _irreps(inter.skip_tp.irreps_out)
        sc = self.emit_linear(h, f"sc{i}", inter.skip_tp, node_irreps, hid_out)
        up_out = _irreps(inter.linear_up.irreps_out)
        up = self.emit_linear(h, f"up{i}", inter.linear_up, node_irreps, up_out)
        nonlin = _irreps(inter.linear_res.irreps_out)
        res = self.emit_linear(up, f"res{i}", inter.linear_res, up_out, nonlin)
        conv = self.emit_conv(up, f"conv{i}", inter.conv_tp, "R", cols["w"], sh_lmax)
        mid = _irreps(inter.conv_tp.irreps_out)
        m1 = self.emit_linear(conv, f"m1_{i}", inter.linear_1, mid, nonlin)
        P.add_op("edge_sum", ["R"], f"rho{i}", {"col": cols["density"]})
        m1 = P.add_op("node_div", [m1, f"rho{i}"], f"m1d_{i}",
                      {"a": float(inter.beta), "b": float(inter.alpha)})
        m = P.add_op("add", [m1, res], f"mres{i}", {})
        gated = self.emit_gate(inter.equivariant_nonlin, m, f"gate{i}", nonlin)
        target = _irreps(inter.linear_2.irreps_out)
        gate_out = _irreps(inter.equivariant_nonlin.irreps_out)
        msg = self.emit_linear(gated, f"msg{i}", inter.linear_2, gate_out, target)
        return msg, target, sc

    def att_species_down(self, i, inter, table):
        """linear_down of the first attention block per element, or None.

        When block ``i`` reads the bare species embedding (the first layer, no joint embedding),
        ``down[node]`` is a row of this ``[n_el, n_down]`` table, so the block's radial MLP is a function of
        (r, Z_s, Z_t) and can be splined as an element-pair radial (att). ``TM_ATT_PAIR=0`` at export
        time keeps the per-edge ``edge_mlp`` op instead (A/B).
        """
        if i != 0 or hasattr(self.model, "joint_embedding") or os.environ.get("TM_ATT_PAIR", "1") == "0":
            return None
        with torch.no_grad():
            down = inter.linear_down(torch.as_tensor(table, dtype=torch.float64))
        return _np(down).copy()

    def emit_att_block(self, i, inter, h, node_irreps, radial, sh_lmax, pair_col=None):
        """RealAgnosticAttResidualInteractionBlock.

        Radial weights = MLP([basis(r), down[sender], down[receiver]]) with
        down = linear_down(h). The first MLP layer is split into
        W_r basis(r) + (down W_s)[sender] + (down W_t)[receiver], so the node
        projections are ordinary linears and only the rest runs per edge.
        With ``pair_col`` (first layer, see ``att_species_down``) the weights are
        columns of the shared radial op "R" instead.
        """
        P = self.prog
        hid_out = _irreps(inter.skip_linear.irreps_out)
        sc = self.emit_linear(h, f"sc{i}", inter.skip_linear, node_irreps, hid_out)
        up_out = _irreps(inter.linear_up.irreps_out)
        up = self.emit_linear(h, f"up{i}", inter.linear_up, node_irreps, up_out)
        if pair_col is not None:
            conv = self.emit_conv(up, f"conv{i}", inter.conv_tp, "R", pair_col, sh_lmax)
            mid = _irreps(inter.conv_tp.irreps_out)
            target = _irreps(inter.linear.irreps_out)
            msg = self.emit_linear(conv, f"msg{i}", inter.linear, mid, target,
                                   scale=1.0 / float(inter.avg_num_neighbors))
            return msg, target, sc
        down_irreps = _irreps(inter.linear_down.irreps_out)
        down = self.emit_linear(h, f"down{i}", inter.linear_down, node_irreps, down_irreps)
        layers = self.fcn_spec(inter.conv_tp_weights)
        nb = len(radial["basis"]["w"]) if "w" in radial["basis"] else radial["basis"]["n"]
        nd = down_irreps[0][0]
        W1 = layers[0]["w"]
        assert W1.shape[0] == nb + 2 * nd
        hid = W1.shape[1]
        hid_irreps = [[hid, 0, 1]]
        a = P.add_op("linear", [down], f"att_src{i}",
                     {"irreps_in": down_irreps, "irreps_out": hid_irreps, "paths": [[0, 0]]},
                     {"w0": P.add_tensor("linear_w", W1[nb: nb + nd])})
        b = P.add_op("linear", [down], f"att_tgt{i}",
                     {"irreps_in": down_irreps, "irreps_out": hid_irreps, "paths": [[0, 0]]},
                     {"w0": P.add_tensor("linear_w", W1[nb + nd:])})
        attrs = dict(radial)
        attrs["acts"] = [L["act"] for L in layers]
        params = {"w_r": P.add_tensor("att_wr", W1[:nb])}
        for j, L in enumerate(layers[1:], start=1):
            params[f"w{j}"] = P.add_tensor("att_w", L["w"])
        attrs["n_out"] = int(layers[-1]["w"].shape[1])
        attrs["r_max"] = radial["cutoff"]["r_max"]
        R = P.add_op("edge_mlp", ["r", a, b], f"Ratt{i}", attrs, params)
        conv = self.emit_conv(up, f"conv{i}", inter.conv_tp, R, 0, sh_lmax)
        mid = _irreps(inter.conv_tp.irreps_out)
        target = _irreps(inter.linear.irreps_out)
        msg = self.emit_linear(conv, f"msg{i}", inter.linear, mid, target,
                               scale=1.0 / float(inter.avg_num_neighbors))
        return msg, target, sc

    def emit_gate(self, gate, x: str, out: str, irreps_in: Irreps) -> str:
        """Gated equivariant nonlinearity, specified and checked numerically."""
        irreps_out = _irreps(gate.irreps_out)
        if _irreps(gate.irreps_in) != irreps_in:
            raise UnsupportedModelError("gate input irreps mismatch")
        ns = sum(m for m, l, _ in irreps_out if l == 0)
        if len(irreps_in) == 1 and irreps_in == irreps_out and irreps_in[0][1] == 0:  # nothing gated: act
            xs = np.linspace(-3, 3, 61)
            with torch.no_grad():
                act = _fit_act(xs, _np(gate(torch.as_tensor(np.repeat(xs[:, None], ns, 1))))[:, 0])
            xr = np.random.default_rng(0).normal(size=(7, ns))
            with torch.no_grad():
                if not np.allclose(_np_act(xr, act), _np(gate(torch.as_tensor(xr))), rtol=1e-11, atol=1e-11):
                    raise RuntimeError("gate layout not understood")
            return self.prog.add_op("act", [x], out, act)
        assert irreps_in[0][1] == 0 and all(l > 0 for _, l, _ in irreps_in[1:])
        ng = irreps_in[0][0] - ns
        gated = []  # (in_block, out_block, gate offset)
        off = 0
        for bi in range(1, len(irreps_in)):
            gated.append([bi, bi if ns > 0 else bi - 1, off])
            off += irreps_in[bi][0]
        assert off == ng, "gates do not match gated irreps"
        D = irreps_dim(irreps_in)

        def probe(xin):
            with torch.no_grad():
                return _np(gate(torch.as_tensor(xin)))

        xs = np.linspace(-3, 3, 61)
        X = np.zeros((61, D))
        X[:, :ns] = xs[:, None]
        act_s = _fit_act(xs, probe(X)[:, 0]) if ns else {"fn": "identity", "cst": 1.0}
        X = np.zeros((61, D))
        X[:, ns] = xs  # first gate, multiplying the first gated irrep (m = 0)
        X[:, irreps_dim([irreps_in[0]])] = 1.0
        act_g = _fit_act(xs, probe(X)[:, block_offsets(irreps_out)[gated[0][1]]])
        attrs = {"irreps_in": irreps_in, "irreps_out": irreps_out, "n_scalars": ns,
                 "act_scalars": act_s, "act_gates": act_g, "gated": gated}
        # verify the specification against the module on random inputs
        xr = np.random.default_rng(0).normal(size=(7, D))
        if not np.allclose(_np_gate(xr, attrs), probe(xr), rtol=1e-11, atol=1e-11):
            raise RuntimeError("gate layout not understood")
        return self.prog.add_op("gate", [x], out, attrs)

    def emit_readout(self, ro, x: str, irreps_in: Irreps, out: str) -> str:
        """Append the ops of readout block ``ro`` for the exported head; return the output name."""
        P = self.prog
        name = type(ro).__name__
        nh, hi = self.n_heads, self.head_idx

        def pick_out_col(paths, bias, irreps_out):
            # keep only this head's scalar output channel
            new = [(bi, bo, W[:, hi: hi + 1]) for bi, bo, W in paths]
            return new, bias[hi: hi + 1], [[1, 0, 1]]

        if name == "LinearReadoutBlock":
            return self.emit_linear(x, out, ro.linear, irreps_in,
                                    _irreps(ro.linear.irreps_out), col_select=pick_out_col)
        if name not in ("NonLinearReadoutBlock", "NonLinearBiasReadoutBlock"):
            raise UnsupportedModelError(f"readout {name} not supported")
        hidden = _irreps(ro.linear_1.irreps_out)
        assert len(hidden) == 1 and hidden[0][1] == 0
        H = hidden[0][0]
        Hh = H // nh
        sel = slice(hi * Hh, (hi + 1) * Hh) if nh > 1 else slice(0, H)
        hid_irreps = [[sel.stop - sel.start, 0, 1]]

        def pick_hidden_cols(paths, bias, irreps_out):
            return [(bi, bo, W[:, sel]) for bi, bo, W in paths], bias[sel], hid_irreps

        def pick_hidden_both(paths, bias, irreps_out):
            return [(bi, bo, W[sel][:, sel]) for bi, bo, W in paths], bias[sel], hid_irreps

        def pick_rows_out(paths, bias, irreps_out):
            return [(bi, bo, W[sel][:, hi: hi + 1]) for bi, bo, W in paths], \
                bias[hi: hi + 1], [[1, 0, 1]]

        act = _activation_spec(ro.non_linearity.acts[0])
        a = self.emit_linear(x, out + "_l1", ro.linear_1, irreps_in, hidden,
                             col_select=pick_hidden_cols)
        a = P.add_op("act", [a], out + "_a1", act)
        if name == "NonLinearBiasReadoutBlock":
            a = self.emit_linear(a, out + "_lm", ro.linear_mid, hidden, hidden,
                                 col_select=pick_hidden_both, record_in=hid_irreps)
            a = P.add_op("act", [a], out + "_a2", act)
        return self.emit_linear(a, out, ro.linear_2, hidden,
                                _irreps(ro.linear_2.irreps_out), col_select=pick_rows_out,
                                record_in=hid_irreps)


def _np_mlp(h: np.ndarray, layers) -> np.ndarray:
    for L in layers:
        h = h @ L["w"]
        if "b" in L:
            h = h + L["b"]
        if "ln" in L:
            mu = h.mean(-1, keepdims=True)
            var = ((h - mu) ** 2).mean(-1, keepdims=True)
            h = (h - mu) / np.sqrt(var + L["ln"]["eps"]) * L["ln"]["g"] + L["ln"]["b"]
        if L["act"] is not None:
            h = _np_act(h, L["act"])
    return h


def _fit_act(x: np.ndarray, y: np.ndarray) -> Dict:
    class _F(torch.nn.Module):
        def forward(self, t):
            return torch.as_tensor(np.interp(t.numpy(), x, y))
    return _activation_spec(_F())


def _np_gate(x: np.ndarray, a: Dict) -> np.ndarray:
    """Gate in e3nn mul_ir layout (validation of the exported spec)."""
    ii, io = a["irreps_in"], a["irreps_out"]
    oi, oo = block_offsets(ii), block_offsets(io)
    ns = a["n_scalars"]
    y = np.zeros((x.shape[0], irreps_dim(io)))
    if ns:
        y[:, :ns] = _np_act(x[:, :ns], a["act_scalars"])
    gates = _np_act(x[:, ns: ii[0][0]], a["act_gates"])
    for bi, bo, goff in a["gated"]:
        mul, l, _ = ii[bi]
        d = 2 * l + 1
        blk = x[:, oi[bi]: oi[bi] + mul * d].reshape(-1, mul, d)
        g = gates[:, goff: goff + mul]
        y[:, oo[bo]: oo[bo] + mul * d] = (blk * g[:, :, None]).reshape(-1, mul * d)
    return y


def _flush_subnormal(prog: Program) -> int:
    """Set every float64 weight and float attribute of ``prog`` with ``0 < |x| <`` the smallest normal float64 to zero
    Models such as MACE-MPA-0 medium carry thousands of such values; x86 arithmetic on them takes a slow path.
    Every engine also sets the values that are subnormal in its own precision to zero when it loads a model, so for
    the engines this changes nothing; it keeps them out of new ``.tmace`` files. ``TM_FLUSH_SUBNORMAL=0`` (any value
    starting with ``0``, as in the engines) keeps them. Returns the number of values set to zero."""
    if os.environ.get("TM_FLUSH_SUBNORMAL", "").startswith("0"):
        return 0
    tiny = float(np.finfo(np.float64).tiny)
    n = 0
    for v in prog.tensors.values():
        if v.dtype == np.float64:
            sub = (v != 0) & (np.abs(v) < tiny)
            c = int(np.count_nonzero(sub))
            if c:
                v[sub] = 0.0
                n += c

    def walk(x):
        nonlocal n
        if isinstance(x, float):
            if x != 0 and abs(x) < tiny:
                n += 1
                return 0.0
            return x
        if isinstance(x, list):
            return [walk(y) for y in x]
        if isinstance(x, dict):
            return {k: walk(y) for k, y in x.items()}
        return x

    for op in prog.ops:
        op.attrs = walk(op.attrs)
    if n:
        log.info("export: %d float64-subnormal weight values set to zero", n)
    return n


def export_model(model, head: Optional[str] = None, polar_pair_repulsion: Optional[bool] = None,
                 heads=None) -> Program:
    """Compile a mace-torch model into a TurboMACE op program.

    Parameters
    ----------
    model : torch.nn.Module
        A ``MACE``, ``ScaleShiftMACE`` or ``PolarMACE`` model. It is moved to the CPU, converted to float64, set
        to eval mode and its parameters are frozen in place.
    head : str, optional
        Head to export for a multihead model, as a single-head program. Without ``head`` and ``heads`` every head
        goes into one program, with the head named ``"Default"`` if there is one, otherwise the first, as
        the default head (``PolarMACE``: that head alone, with a warning); choose a head on the GPU with
        ``turbomace.load(..., head=)``. With ``heads``: the default head of structures that name none.
    polar_pair_repulsion : bool, optional
        ``PolarMACE`` trained with ``pair_repulsion=True`` only: ``False`` (the default) leaves the ZBL pair
        repulsion out of the energy, matching mace-torch through 0.3.17 (ACEsuit/mace#1776). ``True`` includes
        it for a model trained with ACEsuit/mace#1799. Both warn. See :class:`Exporter`.
    heads : str or sequence of str, optional
        ``"all"`` or a list of head names: one program in which every structure of a batch is evaluated with its
        own head (``atoms.info["head"]``), each giving the same bits as the single-head export of that head on
        the CPU. Per-structure heads run on the CPU; ``turbomace.load(..., head=)`` reduces the program to
        one head on any device. See :class:`Exporter`.

    Returns
    -------
    Program
        Program that can be saved with :meth:`~turbomace.program.Program.save` and loaded
        with :func:`turbomace.load`.

    Raises
    ------
    UnsupportedModelError
        If the model or one of its components is not supported (a subclass of ``ValueError``).
    ValueError
        If ``head`` or a name in ``heads`` is not one of the model's heads, or ``polar_pair_repulsion`` is given for
        a model class other than ``PolarMACE``.
    """
    return Exporter(model, head, polar_pair_repulsion=polar_pair_repulsion, heads=heads).export()
