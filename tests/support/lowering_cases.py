"""Small explicit lowering cases, independent of exporter and native lowering implementations."""

import numpy as np

from turbomace.program import Program


class Recorder:
    """Engine protocol stand-in shared by the reader, fuser, and frozen lowering contracts."""

    def __init__(self, n_values, n_elements, sh_lmax, r_max):
        self.head = dict(n_values=n_values, n_elements=n_elements, sh_lmax=sh_lmax, r_max=r_max)
        self.n_values = n_values
        self.options = None
        self.ops = []

    def set_options(self, *options):
        self.options = options

    def set_sh_frame(self, yzx):
        self.sh_yzx = yzx

    def add_op(self, kind, inputs, output, ints, reals):
        self.ops.append((kind, list(inputs), output, ints, reals))


def all_ops_program():
    p = Program(dict(atomic_numbers=[8, 1], sh_lmax=2, r_max=4.5), [], {})
    serial = 0

    def op(kind, inputs, output, attrs, **weights):
        nonlocal serial
        params = {}
        for role, value in weights.items():
            name = f"{serial}_{role}"
            p.tensors[name] = np.asarray(value)
            params[role] = name
        p.add_op(kind, inputs, output, attrs=attrs, params=params)
        serial += 1

    scalar = [[2, 0, 1]]
    gate_in = [[1, 0, 1], [1, 0, 1], [1, 1, -1]]
    op("embed", [], "x", dict(irreps_out=scalar), table=np.arange(4, dtype=np.float32).reshape(2, 2))
    op("linear", ["x"], "lin", dict(irreps_in=scalar, irreps_out=scalar, paths=[[0, 0]], bias_blocks=[0]),
       w0=np.arange(8, dtype=np.float64).reshape(2, 4)[:, ::2], b0=[0.5, -0.25])
    op("elem_linear", ["lin"], "elem", dict(irreps_in=scalar, irreps_out=scalar, paths=[[0, 0]]),
       w0=np.arange(8, dtype=np.int32).reshape(2, 2, 2))
    group = dict(acts=[None, dict(fn="silu", cst=1.25)], post="tanh_sq", col=0, ncol=2, pair_inputs=True,
                 bias=[True, False], ln_eps=[1e-5, None])
    base = dict(basis=dict(type="bessel", w=[1.0, 2.0], prefactor=0.5), cutoff=dict(r_max=4.5, p=5),
                transform=dict(type="agnesi", q=2, p=4, a=1.2, radii=[0.5, 0.75]), apply_cutoff=True, n_out=2)
    op("radial", ["r"], "radial", dict(base, groups=[group]), g0_w0=np.eye(2), g0_w1=np.eye(2) * 2,
       g0_b0=[0.1, -0.2], g0_lng0=[1.0, 1.5], g0_lnb0=[0.0, 0.2], g0_src=np.eye(2), g0_tgt=np.eye(2))
    op("radial", ["r"], "gaussian", dict(base, basis=dict(type="gaussian", w=[0.2, 0.8], coeff=-2.0),
                                          transform=dict(type="soft", alpha=0.4, radii=[0.7, 0.9]), groups=[]))
    op("radial", ["r"], "cheb", dict(base, basis=dict(type="chebyshev", n=3), transform=dict(type="none"),
                                      apply_cutoff=False))
    acts = [None] + [dict(fn=fn, cst=0.5 + j) for j, fn in enumerate(("identity", "tanh", "abs", "sigmoid"))]
    op("edge_mlp", ["r", "elem"], "edge", dict(base, r_max=4.5, acts=acts),
       w_r=np.eye(2), **{f"w{j}": np.eye(2) * j for j in range(1, len(acts))})
    op("zbl", ["r"], "zbl", dict(c=[0.2, 0.8], radii=[0.5, 0.9], Z=[8, 1], a_exp=0.23,
                                  a_prefactor=0.8854, p=6))
    instruction = dict(in_block=0, out_block=0, sh_off=0, w_off=0)
    op("conv", ["elem", "Y", "edge"], "conv", dict(irreps_in=scalar, irreps_out=scalar,
                                                     instructions=[instruction]),
       cg_idx0=np.array([[0, 0, 0]], dtype=np.int32), cg_val0=np.array([0.5], dtype=np.float32))
    op("edge_sum", ["radial"], "rho", dict(col=1))
    op("linear", ["conv"], "res", dict(irreps_in=scalar, irreps_out=gate_in, paths=[[0, 0]]), w0=[[0.5], [1.0]])
    op("node_div", ["conv", "rho"], "div", dict(a=0.25, b=1.5))
    op("add", ["div", "res"], "sum", {})
    op("gate", ["sum"], "gated", dict(irreps_in=gate_in, irreps_out=[[1, 0, 1], [1, 1, -1]], n_scalars=1,
                                        act_scalars=dict(fn="silu", cst=1.1), act_gates=dict(fn="sigmoid", cst=2.0),
                                        gated=[[1, 2]]))
    op("act", ["gated"], "activated", dict(fn="identity", cst=0.75))
    op("symcon", ["activated"], "symmetric", dict(irreps_in=scalar, irreps_out=scalar, agnostic=True, blocks=[{}]),
       mono0=np.array([[1, 2]], dtype=np.int16), uidx0=np.array([[0, 0]], dtype=np.float64),
       uval0=[0.25], w0=np.array(0.125))
    op("node_input", [], "hx", dict(irreps_out=scalar))
    op("energy", ["symmetric", "zbl"], "energy", dict(scale=1.5, shift=-0.2), e0=[-1.0, 0.5])
    return p


def snapshot(recorder, ids):
    def arrays(values):
        return {key: dict(shape=list(value.shape), dtype=str(value.dtype), values=value.reshape(-1).tolist())
                for key, value in values.items()}

    return dict(head=list(recorder.head.values()), ids=[list(item) for item in ids.items()],
                ops=[[kind, inputs, output, arrays(ints), arrays(reals)]
                     for kind, inputs, output, ints, reals in recorder.ops])


def fusion_case(case):
    """A minimal residual/divide/add/gate graph with explicit alias and consumer-count variants."""
    i = lambda value: np.asarray(value, dtype=np.int64)
    f = lambda value: np.asarray(value, dtype=np.float64)
    ids = dict(Y=0, r=1, E=2, m=3, rho=4, res=5, div=6, sum=7, gate=8)
    calls = [
        ("linear", [3], 5, dict(irreps_in=i([1, 0, 1]), irreps_out=i([1, 0, 1, 1, 0, 1, 1, 1, -1]),
                               paths=i([0, 0])), dict(w0=f([[2.0]]))),
        ("node_div", [3, 4], 6, {}, dict(a=f([0.5]), b=f([1.0]))),
        ("add", [6, 5], 7, {}, {}),
        ("gate", [7], 8, dict(irreps_in=i([1, 0, 1, 1, 0, 1, 1, 1, -1]), irreps_out=i([1, 0, 1, 1, 1, -1]),
                              n_scalars=i([1]), acts=i([1, 4]), gated=i([1, 2])), dict(csts=f([1.1, 2.0]))),
    ]
    if case == "sparse":
        remap = {0: 0, 1: 1, 2: 2, 3: 2**31 - 3, 4: 100, 5: 2**31 - 1, 6: 41, 7: 43, 8: 12}
        calls = [(kind, [remap[i] for i in inputs], remap[output], ints, reals)
                 for kind, inputs, output, ints, reals in calls]
        ids = {name: remap[i] for name, i in ids.items()}
    elif case == "alias_name":
        ids["m_alias"] = 3
    elif case == "same_add_inputs":
        calls[2] = ("add", [6, 6], 7, {}, {})
    elif case == "residual_alias":
        calls[2] = ("add", [6, 3], 7, {}, {})
    elif case == "same_div_inputs":
        calls[1] = ("node_div", [3, 3], 6, {}, calls[1][4])
    elif case == "zero_users":
        calls = calls[:2]
    elif case in ("multiple_div_users", "multiple_add_users", "multiple_residual_users"):
        source = {"multiple_div_users": 6, "multiple_add_users": 7, "multiple_residual_users": 5}[case]
        ids["extra"] = 9
        calls.append(("act", [source], 9, dict(fn=i([0])), dict(cst=f([1.0]))))
    elif case == "biased_residual":
        calls[0][3]["bias_blocks"] = i([0])
        calls[0][4]["b0"] = f([0.25])
    elif case != "single":
        raise ValueError(case)
    return calls, ids


FUSION_CASES = ("single", "sparse", "alias_name", "same_add_inputs", "residual_alias", "same_div_inputs", "zero_users",
                "multiple_div_users", "multiple_add_users", "multiple_residual_users", "biased_residual")
