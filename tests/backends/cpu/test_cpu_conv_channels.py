"""CPU convolution: channel-count dispatch, sender groups of more than 8 pairs and mixed multiplicities (#292).

The convolution takes the channel count C as a template constant for C = 16, 32, 64, 96, 128 and 192 (16, 96 and
192 since #292) and at run time for every other count. Since #287 and #288 the receiver and forward block kernels
take C at run time for every model, so the constant only reaches the row offsets and the sender kernels:
``TM_CONV_CC=0`` (the run-time count for every model, the path of 16, 96 and 192 channels before #292) must give
the same bytes. Input components with more than 8 pairs (output blocks with l >= 4) run a one-pass
sender kernel; ``TM_CONV_SENDN=0`` keeps the previous scratch-row path, again with the same bytes.
"""

import copy
import warnings

import numpy as np
import pytest

from support.model_cases import VARIANTS
from support.process_helpers import ROOT, python_env, run_python

SCRIPT = r'''
import sys
import numpy as np
from support.helpers import sample_structures
from turbomace import load, Graph
from turbomace.neighbors import build_graph

precision = sys.argv[2]
out = {}
for name, program in CASES:
    tm = load(program, device="cpu", precision=precision)
    g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
    keep = np.ones(len(g.sender), bool)
    keep[len(keep) // 3] = False
    drop = Graph(positions=g.positions, species=g.species, system=g.system, sender=g.sender[keep],
                 receiver=g.receiver[keep], shifts=g.shifts[keep], n_systems=g.n_systems)
    # one engine, two calls: a symmetric list (fused sender pass), then an asymmetric one (separate sender pass)
    for tag, gg in (("sym", g), ("drop", drop)):
        for k, v in tm.compute_graph(gg, node_energy=True, forces=True, virial=True).items():
            out[f"{name}/{tag}/{k}"] = v
np.savez(sys.argv[1], **out)
'''

# Every channel count with a template constant (16, 96 and 192 are new in #292; 32, 64, 128) and one without (12:
# the run-time count in both runs, a scalar tail in fp32); l = 2 hidden features; materialised weights (att: the
# weight gradient is stored per edge)
CC_CASES = [
    ("c16", {}),
    ("c12", dict(hidden="12x0e+12x1o")),
    ("c32", dict(hidden="32x0e+32x1o")),
    ("c64_l2", dict(hidden="64x0e+64x1o+64x2e", max_ell=2, correlation=2)),
    ("c96", dict(hidden="96x0e+96x1o", correlation=2)),
    ("c96_l2", dict(hidden="96x0e+96x1o+96x2e", max_ell=2, correlation=2)),
    ("c128", dict(hidden="128x0e+128x1o", correlation=2)),
    ("c192", dict(hidden="192x0e+192x1o", correlation=2)),
    ("att32", dict(VARIANTS["att"], hidden="32x0e+32x1o")),
]
# max_ell = 4: output blocks with l = 4, so input components with 9 pairs in the sender pass; channel counts with
# whole vectors (8), a scalar tail in both precisions (5) and a template constant (32)
SENDN_CASES = [
    ("lmax4_c8", dict(hidden="8x0e+8x1o", max_ell=4, correlation=2)),
    ("lmax4_c5", dict(hidden="5x0e+5x1o", max_ell=4, correlation=2)),
    ("lmax4_c32", dict(hidden="32x0e+32x1o", max_ell=4, correlation=2)),
]


def _export(directory, cases):
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    out, programs = [], {}
    for name, model_kw in cases:
        path = directory / f"{name}.tmace"
        programs[name] = export_model(make_model(**model_kw))
        programs[name].save(str(path))
        out.append((name, str(path)))
    return out, programs


@pytest.fixture(scope="module")
def cc_programs(tmp_path_factory):
    """Export each model once for the whole file; every run below still gets a fresh process and engine."""
    return _export(tmp_path_factory.mktemp("cc-programs"), CC_CASES)[0]


@pytest.fixture(scope="module")
def sendn_programs(tmp_path_factory):
    return _export(tmp_path_factory.mktemp("sendn-programs"), SENDN_CASES)


def _run(tmp_path, cases, precision, env_extra):
    tag = "_".join(f"{k}{v}" for k, v in sorted(env_extra.items())) or "default"
    path = tmp_path / f"conv_{precision}_{tag}.npz"
    env = python_env(remove=("TM_CONV_CC", "TM_CONV_SENDN", "TM_CONV_SIMD", "TM_CONV_FUSE"))
    env.update(env_extra)
    run_python(SCRIPT.replace("CASES", repr(cases)), path, precision, cwd=ROOT, env=env, timeout=1800)
    return dict(np.load(path))


def _same_bytes(got, ref):
    assert ref.keys() == got.keys()
    for k in ref:  # byte for byte (the sign of a zero too)
        assert got[k].dtype == ref[k].dtype and got[k].tobytes() == ref[k].tobytes(), \
            (k, float(np.abs(got[k] - ref[k]).max()))


def _pairs_per_input_component(program):
    """Largest number of (output component, input component) pairs of one input component in any conv
    instruction: the size of the largest sender group."""
    largest = 0
    for op in program.ops:
        if op.op != "conv":
            continue
        for k in range(len(op.attrs["instructions"])):
            idx = np.asarray(program.tensors[op.params[f"cg_idx{k}"]]).reshape(-1, 3)
            pairs = {(int(M), int(m1)) for M, m1, _ in idx}
            for m1 in {p[1] for p in pairs}:
                largest = max(largest, sum(1 for p in pairs if p[1] == m1))
    return largest


@pytest.mark.parametrize("isa", ["auto", "base", "v3"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cpu_conv_channel_dispatch_bit_identical(tmp_path, cc_programs, precision, isa):
    """The default dispatch (the channel count a template constant for 16, 32, 64, 96, 128 and 192 channels)
    gives the bytes of TM_CONV_CC=0 (the count at run time for every model; for 16, 96 and 192 channels the path
    before #292): each ISA build (an unsupported one falls back to base), both precisions, one and four threads,
    the fused and the separate sender pass."""
    for threads in ("1", "4"):
        env = {"TM_ISA": isa, "OMP_NUM_THREADS": threads}
        ref = _run(tmp_path, cc_programs, precision, dict(env, TM_CONV_CC="0"))
        got = _run(tmp_path, cc_programs, precision, env)
        _same_bytes(got, ref)


@pytest.mark.parametrize("isa", ["auto", "base", "v3"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cpu_conv_sender_many_pairs_bit_identical(tmp_path, sendn_programs, precision, isa):
    """Sender groups of 9 pairs (max_ell = 4) in one pass (send_group_n) against the previous scratch-row path
    (TM_CONV_SENDN=0): the same terms in the same order, so the same bytes. Each ISA build, both precisions,
    one and four threads, the fused and the separate sender pass."""
    cases, programs = sendn_programs
    for name, program in programs.items():  # the models do reach the new kernel
        assert _pairs_per_input_component(program) >= 9, name
    for threads in ("1", "4"):
        env = {"TM_ISA": isa, "OMP_NUM_THREADS": threads}
        ref = _run(tmp_path, cases, precision, dict(env, TM_CONV_SENDN="0"))
        got = _run(tmp_path, cases, precision, env)
        _same_bytes(got, ref)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("side", ["irreps_in", "irreps_out"])
def test_conv_mixed_multiplicities_are_rejected(precision, side):
    """The convolution uses one channel count for every block it reads or writes. A program whose conv blocks
    have different multiplicities used to run with the count of the last instruction's input block (wrong rows);
    it is now rejected when the engine is built, with the instruction and the two counts in the message."""
    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model

    program = export_model(make_model(hidden="8x0e+8x1o"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load(program, precision=precision)  # the exported program is accepted
    conv = [op for op in program.ops if op.op == "conv"][-1]
    assert [b[0] for b in conv.attrs[side]].count(8) == len(conv.attrs[side]) >= 2
    conv.attrs = copy.deepcopy(conv.attrs)
    conv.attrs[side][-1][0] = 4  # the last block: 4 channels instead of 8
    with pytest.raises(RuntimeError, match=r"conv: mixed multiplicities are not supported: instruction \d+ has "
                                           r"\d+ input and \d+ output channels"):
        load(program, precision=precision)
