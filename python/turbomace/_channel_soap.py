"""SOAP on independent equivariant channel matrices."""

from __future__ import annotations

import math

import torch


def _axes(covariance):
    # Symmetric eigensolve, in decreasing order of the eigenvalues. Repeated eigenvalues
    # have no preferred basis. Save the axes themselves in the optimizer state.
    _, basis = torch.linalg.eigh(covariance)
    return basis.flip(-1)


def _initial(grad):
    k, m, n = grad.shape

    def identity(size):
        return torch.eye(size, dtype=grad.dtype, device=grad.device).repeat(k, 1, 1)

    return dict(step=torch.zeros(k, dtype=torch.int64, device=grad.device),
                first=torch.zeros_like(grad), second=torch.zeros_like(grad),
                left=grad.new_zeros(k, m, m), right=grad.new_zeros(k, n, n),
                u=identity(m), v=identity(n))


def _update(grad, state, group):
    b1, b2 = group["betas"]
    decay = group["covariance_decay"]
    # No reduction over the element index. A bad row must leave all its statistics unchanged.
    left = decay * state["left"] + (1 - decay) * (grad @ grad.mT)
    right = decay * state["right"] + (1 - decay) * (grad.mT @ grad)
    valid = torch.isfinite(left).all((-2, -1)) & torch.isfinite(right).all((-2, -1))
    mask = valid[:, None, None]
    grad = torch.where(mask, grad, 0.)
    state["left"].copy_(torch.where(mask, left, state["left"]))
    state["right"].copy_(torch.where(mask, right, state["right"]))
    refresh = (valid & (state["step"] % group["frequency"] == 0)).nonzero().flatten()
    u, v = state["u"], state["v"]
    first, second = state["first"], state["second"]
    if len(refresh):
        new_u, new_v = _axes(left[refresh]), _axes(right[refresh])
        # Transport a diagonal second moment to the new basis. Squared overlaps
        # give its new diagonal assuming uncorrelated entries in the old basis.
        a = new_u.mT @ u[refresh]
        b = v[refresh].mT @ new_v
        second[refresh] = a.square() @ second[refresh] @ b.square()
        u[refresh], v[refresh] = new_u, new_v
    state["step"].add_(valid)
    step = state["step"].clamp_min(1).to(grad.dtype)[:, None, None]
    # Store the first moment in channel coordinates. Its projection then follows
    # every basis change exactly, including rotations in degenerate eigenspaces.
    first.copy_(torch.where(mask, b1 * first + (1 - b1) * grad, first))
    projected = u.mT @ grad @ v
    second.copy_(torch.where(mask, b2 * second + (1 - b2) * projected.square(), second))
    mean = (u.mT @ first @ v) / (1 - b1 ** step)
    rms = (second / (1 - b2 ** step)).sqrt()
    direction = u @ (mean / (rms + group["eps"])) @ v.mT
    return torch.where(mask, direction, 0.), (~valid).sum()


class ChannelSOAP(torch.optim.Optimizer):
    """Adam in moving gradient covariance eigenbases, one pair per channel matrix.

    This variant of SOAP (Vyas et al., 2024, arXiv:2409.11321) uses a full symmetric
    eigensolve on the first valid step and every ``frequency`` valid steps thereafter.
    The first moment stays in channel coordinates. At each refresh, squared overlaps
    of the old and new axes rotate the diagonal approximation to the second moment.
    The first gradient both determines the initial axes and updates the parameters.

    Parameters
    ----------
    params : iterable
        Float32 or float64 matrices or element maps. For a map of shape ``(elements, m, n)``,
        the optional group entry ``rows`` selects element indices. Each selected row has
        independent moments, covariances, axes and a step counter.
    lr : float
        Learning rate. Tune this separately from Muon and Adam.
    betas : tuple
        Decays of Adam's first and second moments.
    eps : float
        Denominator stabilizer.
    covariance_decay : float
        Decay of the exponential averages of the left and right gradient products.
    frequency : int
        Number of updates between basis refreshes, per matrix.

    Notes
    -----
    A nonfinite gradient or covariance skips just that matrix. A parameter with no
    gradient is skipped. This is an eager optimizer. Eigensolves can synchronize
    the device. Use a matrix size limit in `hybrid_optimizer` to bound their cost.
    """

    def __init__(self, params, lr=1.e-4, betas=(.9, .999), eps=1.e-8, covariance_decay=.95, frequency=10):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, covariance_decay=covariance_decay,
                                      frequency=frequency, rows=None))
        for group in self.param_groups:
            if (not math.isfinite(group["lr"]) or group["lr"] < 0
                    or not math.isfinite(group["eps"]) or group["eps"] <= 0):
                raise ValueError("SOAP needs a finite nonnegative lr and a finite positive eps")
            if len(group["betas"]) != 2 or not all(0 <= b < 1 for b in (*group["betas"], group["covariance_decay"])):
                raise ValueError("SOAP betas and covariance_decay must be in [0, 1)")
            freq = group["frequency"]
            if isinstance(freq, bool) or not isinstance(freq, int) or freq < 1:
                raise ValueError("frequency must be a positive integer")
            if group["rows"] is not None:
                group["rows"] = list(group["rows"])
            for p in group["params"]:
                if p.ndim not in (2, 3) or p.dtype not in (torch.float32, torch.float64) or not p.numel():
                    raise ValueError("ChannelSOAP needs nonempty float32 or float64 matrices or element maps")
                rows = group["rows"]
                if rows is not None and (p.ndim != 3 or not rows or len(set(rows)) != len(rows)
                                         or any(isinstance(i, bool) or not isinstance(i, int)
                                                or not 0 <= i < len(p) for i in rows)):
                    raise ValueError("rows must select distinct indices of an element map")
        self._nonfinite = {}

    @property
    def nonfinite(self) -> int:
        """Total matrix updates skipped for nonfinite gradients or covariances."""
        return sum(int(v) for v in self._nonfinite.values())

    def load_state_dict(self, state_dict):
        if any("covariance_decay" not in g for g in state_dict["param_groups"]):
            raise ValueError("expected a ChannelSOAP optimizer state")
        super().load_state_dict(state_dict)
        # Optimizer checkpoints loaded with map_location='cpu' leave step tensors on
        # the host unless the optimizer explicitly moves them.
        for p, state in self.state.items():
            if "step" in state:
                state["step"] = state["step"].to(device=p.device, dtype=torch.int64)

    @torch.no_grad()
    def step(self, closure=None):
        """Update the active channel matrices and return the closure's loss, if any."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.is_cuda and torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("ChannelSOAP needs eager updates outside CUDA graph capture")
                if p.grad.is_sparse:
                    raise ValueError("ChannelSOAP requires dense gradients")
                g = p.grad[None] if p.ndim == 2 else p.grad
                rows = group["rows"]
                if rows is not None:
                    g = g[rows]
                state = self.state[p]
                if not state:
                    state.update(_initial(g))
                direction, bad = _update(g, state, group)
                self._nonfinite[p.device] = self._nonfinite.get(p.device, 0) + bad
                if rows is None:
                    p.add_(direction[0] if p.ndim == 2 else direction, alpha=-group["lr"])
                else:
                    p[rows] = p[rows] - group["lr"] * direction
        return loss
