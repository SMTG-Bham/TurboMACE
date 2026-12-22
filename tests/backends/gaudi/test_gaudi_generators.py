"""The Gaudi backend's kernel generators without a card: every generated TPC-C kernel is compiled for the CPU
(support.tpc_kernels) and its output compared with a float64 reference, gradients from autograd."""

import numpy as np
import pytest
import torch

from support.tpc_kernels import Kernels
from turbomace.gaudi import gen_conv, gen_geom, gen_node, gen_symcon, harmonics

N = 5
RTOL = 2e-5  # float32 kernels against float64, relative to the largest value


def f32(a):
    return np.ascontiguousarray(a, dtype=np.float32)


def i32(a):
    return np.ascontiguousarray(a, dtype=np.int32)


def close(got, want, rtol=RTOL):
    want = np.asarray(want)
    assert got.shape == want.shape
    assert np.isfinite(got).all()
    assert np.abs(got - want).max() <= rtol * max(1.0, np.abs(want).max())


def empty(*shape):
    """An output buffer whose unwritten elements fail the comparison."""
    return np.full(shape, np.nan, np.float32)


@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(3)


def program(**options):
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    return export_model(make_model(**options))


@pytest.fixture(scope="module")
def programs():
    return {"c64": program(hidden="64x0e+64x1o", max_ell=2), "c128": program(hidden="128x0e+128x1o")}


def ops(prog, name):
    return [i for i, op in enumerate(prog.ops) if op.op == name]


# ------------------------------------------------------------------------------------------------- harmonics


@pytest.mark.parametrize("lmax", [1, 2, 3])
def test_harmonics_and_gradient_match_e3nn(rng, lmax):
    import e3nn.o3 as o3

    vec = torch.tensor(rng.normal(size=(40, 3)), requires_grad=True)
    weight = torch.tensor(rng.normal(size=(40, (lmax + 1) ** 2)))
    want = o3.spherical_harmonics(list(range(lmax + 1)), vec, normalize=True, normalization="component")
    want_grad, = torch.autograd.grad((want * weight).sum(), vec)
    got = harmonics.spherical_harmonics(vec, lmax)
    got_grad, = torch.autograd.grad((got * weight).sum(), vec)
    assert torch.allclose(got, want, rtol=0, atol=1e-12) and torch.allclose(got_grad, want_grad, rtol=0, atol=1e-11)
    np.testing.assert_allclose(gen_geom.host_reference(vec.detach().numpy().T, lmax), want.detach().numpy().T, atol=1e-12)


# -------------------------------------------------------------------------------------------------- geometry


@pytest.mark.parametrize("lmax", [2, 3])
def test_edge_geometry_kernels(tmp_path, rng, lmax):
    """Harmonics, and dE/dvec of E = sum gY Y(vec) + sum gt r / h over two convs and one strided dE/dt array."""
    E, inv_h, nbk = 130, 7.5, 64
    ny = (lmax + 1) ** 2
    partial = [m if m < 4 else -1 for m in range(16)]  # a conv that reads l <= 1 only
    lanes = [(list(range(16)), 16), (partial, -1)]
    kernels = Kernels(tmp_path, {"geo": gen_geom.generate_geometry(lmax)[0],
                                 "dvec": gen_geom.generate_dvec(lanes, inv_h, lmax, n_dt=1)[0]})
    vec = rng.normal(size=(E, 3)) * 2
    ys, v6 = empty(16, E), empty(6, E)
    kernels.run("geo", 2, vec=f32(vec.T), Ys=ys, v6=v6, G=3, per=2)
    close(ys, np.vstack([gen_geom.host_reference(vec.T, lmax), np.zeros((16 - ny, E))]))
    close(v6, np.vstack([vec.T, vec.T]))

    g0, g1, dt = rng.normal(size=(17, E)), rng.normal(size=(4, E)), rng.normal(size=E)
    strided = np.zeros((64, nbk))
    for edge in range(E):
        k = edge // nbk
        strided[16 * (k // 4) + k % 4, edge % nbk] = dt[edge]
    v = torch.tensor(vec, requires_grad=True)
    y = harmonics.spherical_harmonics(v, lmax)
    energy = (y * torch.tensor(g0[:ny].T)).sum() + (y[:, :4] * torch.tensor(g1.T)).sum() \
        + (v.norm(dim=1) * inv_h * torch.tensor(g0[16] + dt)).sum()
    want, = torch.autograd.grad(energy, v)
    got = empty(6, E)
    kernels.run("dvec", 2, vec=f32(vec.T), gT0=f32(g0), gT1=f32(g1), dt0=f32(strided), gout=got, G=3, per=2, nbk=nbk)
    close(got, np.vstack([want.numpy().T] * 2), 1e-4)


def graph(rng, n=N, edges=23):
    """Edges sorted by receiver, node 1 without any; CSR offsets by receiver and by sender; two node chunks."""
    rcv = np.sort(rng.choice([k for k in range(n) if k != 1], edges))
    snd = rng.integers(0, n, edges)
    csr = lambda idx: np.searchsorted(np.sort(idx), np.arange(n + 1))  # noqa: E731
    return dict(rcv=rcv, snd=snd, rptr=csr(rcv), sedge=np.argsort(snd, kind="stable"), sptr=csr(snd), chunks=[0, 2, n])


def test_force_and_virial_kernel(tmp_path, rng):
    g = graph(rng)
    E = len(g["rcv"])
    grad, vec = rng.normal(size=(E, 3)), rng.normal(size=(E, 3))
    kernels = Kernels(tmp_path, {"force": gen_geom.generate_forces()[0]})
    F, V = empty(N, 3), empty(N, 6)
    kernels.run("force", 2, g6=f32(np.hstack([grad, grad])), v6=f32(np.hstack([vec, vec])), rptr=i32(g["rptr"]),
                sedge=i32(g["sedge"]), sptr=i32(g["sptr"]), nchunks=i32(g["chunks"]), F=F, V=V)
    forces, w = np.zeros((N, 3)), np.zeros((N, 3, 3))
    np.add.at(forces, g["snd"], grad)
    np.subtract.at(forces, g["rcv"], grad)
    np.add.at(w, g["rcv"], vec[:, :, None] * grad[:, None, :])
    w = (w + w.transpose(0, 2, 1)) / 2
    close(F, forces)
    close(V, np.stack([w[:, a, b] for a, b in ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))], 1))


def test_device_geometry_kernels(tmp_path, rng):
    """Edge vectors from displacements, spline locations (inside, beyond the table and padding), float -> int32."""
    E, n_int, h = 70, 40, 0.125
    snd, rcv = rng.integers(0, N, (2, E))
    ref, u = rng.normal(size=(E, 3)) * 2, rng.normal(size=(N, 3)) * 0.1
    kernels = Kernels(tmp_path, {"rows": gen_geom.generate_dvec_rows()[0], "loc": gen_geom.generate_spline_loc(1 / h, n_int)[0],
                                 "int": gen_geom.generate_f32_to_i32()[0]})
    v0 = np.zeros((E, 16), np.float32)
    v0[:, :3] = ref
    v0[:, 8:11] = ref - v0[:, :3].astype(np.float64)
    u4, rows = np.zeros((N, 4), np.float32), empty(E, 4)
    u4[:, :3] = u
    kernels.run("rows", 4, V0=v0, RS=i32(rcv), SS=i32(snd), U=u4, V4=rows, G=E, per=19)
    close(rows[:, :3], ref + u[rcv] - u[snd], 2e-7)

    ref[3] *= 6 / np.linalg.norm(ref[3])  # beyond the table's end at 5
    padded = 80
    row, t, rowf = np.full(padded, -1, np.int32), empty(padded), empty(padded)
    kernels.run("loc", 1, vec=f32(ref.T), erow=row, et=t, erowf=rowf, G=2, per=2)
    x = np.linalg.norm(ref, axis=1) / h
    k = np.where(x >= n_int, n_int - 1, np.floor(x))
    np.testing.assert_array_equal(row, np.r_[k, np.zeros(padded - E)])
    close(t, np.r_[np.where(x >= n_int, 1.0, x - k), np.zeros(padded - E)], 1e-4)
    back = np.full(padded, -1, np.int32)
    kernels.run("int", 1, x=rowf, y=back, G=2, per=2)
    np.testing.assert_array_equal(back, row)


# ------------------------------------------------------------------------------------------------------ convs


def rows_of(ls):
    """Offsets of the irreps blocks in component rows."""
    return np.r_[0, np.cumsum([2 * l + 1 for l in ls])]


def to_device(x, ls):
    """[N, rows, C] -> the card's layout: block b, node n, component m at row N * roff_b + n * d + m."""
    off = rows_of(ls)
    return np.concatenate([x[:, off[b]:off[b + 1]].reshape(-1, x.shape[-1]) for b in range(len(ls))])


class Conv:
    """One conv of a program with random inputs, its float64 reference and the gradients of sum(out * G)."""

    n_int = 6

    def __init__(self, prog, index, rng):
        self.spec = spec = gen_conv.spec_from_program(prog, index)
        self.graph = g = graph(rng)
        E, C = len(g["rcv"]), spec.C
        self.H = rng.normal(size=(N, spec.rows_in, C))
        self.Y = rng.normal(size=(E, 16))
        self.G = rng.normal(size=(N, spec.rows_out, C))
        self.row, self.t = rng.integers(0, self.n_int, E), rng.random(E)
        self.table = rng.normal(size=(self.n_int, spec.n_cols // 64, 4, 64))
        H, Y, G, t = (torch.tensor(a, requires_grad=True) for a in (self.H, self.Y, self.G, self.t))
        a, b, c, d = torch.tensor(self.table[self.row]).unbind(2)
        x = t[:, None, None]
        R = (a + x * (b + x * (c + x * d))).reshape(E, -1)
        off_in, off_out = rows_of(spec.in_l), rows_of(spec.out_l)
        columns = {}
        for ins in spec.instrs:
            w = ins.w_off - spec.col0
            for M, m1, m2, cg in ins.triples:
                edge = cg * H[g["snd"], off_in[ins.in_block] + m1] * Y[:, ins.sh_off + m2, None] * R[:, w:w + C]
                key = off_out[ins.out_block] + M
                columns[key] = columns.get(key, 0) + edge
        zero = torch.zeros(E, C)
        edges = torch.stack([columns.get(k, zero) for k in range(spec.rows_out)], 1)
        out = torch.zeros(N, spec.rows_out, C).index_add(0, torch.tensor(g["rcv"]), edges)
        grads = torch.autograd.grad((out * G).sum(), (H, Y, R, t))
        self.R, self.out = R.detach().numpy(), out.detach().numpy()
        self.gH, self.gY, self.gR, self.gt = (x.numpy() for x in grads)

    def inputs(self, radial):
        g = self.graph
        out = dict(H=f32(to_device(self.H, self.spec.in_l)), Y=f32(self.Y), snd=i32(g["snd"]), rptr=i32(g["rptr"]),
                   chunks=i32(g["chunks"]), N=N)
        if radial == "input":
            return dict(out, R=f32(self.R.reshape(-1, 64)))
        return dict(out, table=f32(self.table.reshape(-1, 64)), erow=i32(self.row), et=f32(self.t))


@pytest.fixture(scope="module")
def convs(programs, rng):
    """The second convs (features with l = 0 and 1) with 64 and 128 channels, and an element-factorised first conv."""
    first = {k: Conv(p, ops(p, "conv")[0], rng) for k, p in programs.items()}
    second = {k: Conv(p, ops(p, "conv")[1], rng) for k, p in programs.items()}
    return dict(first=first["c128"], **second)


@pytest.mark.parametrize("case", ["c64", "c128"])
def test_conv_forward_kernels(tmp_path, convs, case):
    conv = convs[case]
    options = {"spline": ("spline", 0, True), "plain": ("spline", 3, False), "rows": ("input", 4, True),
               "rows_plain": ("input", 0, False)}
    kernels = Kernels(tmp_path, {k: gen_conv.generate_forward(conv.spec, *v)[0] for k, v in options.items()})
    want = to_device(conv.out, conv.spec.out_l)
    for name, (radial, *_) in options.items():
        out = empty(*want.shape)
        kernels.run(name, 2, out=out, **conv.inputs(radial))
        close(out, want)


RECEIVER = {  # the emission orders, both radial paths, split passes and options
    "chain": dict(order="chain"),
    "ilp": dict(order="ilp", prefetch=False, interleave=False),
    "rr": dict(order="rr", radial="input"),
    "chain_no_sender": dict(order="chain", radial="input", sender_grad=False),
    "ilp_no_sender": dict(order="ilp", sender_grad=False),
    "lgroup": dict(order="lgroup"),
    "lgroup2_offset": dict(order="lgroup2", radial="input", gr_offset=True, y_vec=True),
    "part_a": dict(order="lgroup2", radial="input", part="A"),
    "part_g": dict(order="lgroup2", radial="input", part="G"),
}


@pytest.mark.parametrize("case,names", [("c64", list(RECEIVER)[:5]), ("c64", list(RECEIVER)[5:]), ("c128", ["ilp"]),
                                        ("c128", ["lgroup2_offset"])])
def test_conv_receiver_kernels(tmp_path, convs, case, names):
    """dE/dY, dE/dt or dE/dR, and the edges' shares of dE/dH, which the segment sum adds up by sender."""
    conv = convs[case]
    spec, E = conv.spec, len(conv.row)
    source = {k: gen_conv.generate_backward_recv(spec, **RECEIVER[k]) for k in names}
    kernels = Kernels(tmp_path, {**{k: s for k, (s, _) in source.items()},
                                 "sum": gen_conv.generate_segment_sum(spec)[0],
                                 "sum_plain": gen_conv.generate_segment_sum(spec, prefetch=False)[0]})
    for name in names:
        meta, tensors = source[name][1], kernels.signatures[name][0]
        given = dict(conv.inputs(meta["radial"]), G=f32(to_device(conv.G, spec.out_l)), masks=gen_conv.reduce_masks(),
                     pats=f32(gen_conv.shuffle_patterns()), bpat=f32(gen_conv.broadcast_patterns()), eo=i32([0]))
        made = dict(gyr=empty(E, 64), gR=empty(E * meta["n_blocks"], 64), P=empty(E * meta["n_p"], 64))
        kernels.run(name, 2, **{k: v for k, v in {**given, **made}.items() if k in (*tensors, "N")})
        if "gyr" in tensors:
            spline = meta["radial"] == "spline"
            lanes = gen_conv.reduce_lanes(len(meta["ys"]), spline)
            close(made["gyr"][:, lanes], np.c_[conv.gY[:, meta["ys"]], conv.gt] if spline else conv.gY[:, meta["ys"]])
        if "gR" in tensors:
            close(made["gR"], conv.gR.reshape(-1, 64))
        if "P" in tensors:
            for total in ("sum", "sum_plain"):
                gH = empty(N * spec.rows_in, spec.C)
                kernels.run(total, 2, P=made["P"], sptr=i32(conv.graph["sptr"]), sedge=i32(conv.graph["sedge"]),
                            chunks=i32(conv.graph["chunks"]), gH=gH, N=N)
                close(gH, to_device(conv.gH, spec.in_l))


@pytest.mark.parametrize("elements", [1, 3])
def test_element_factorised_conv_kernels(tmp_path, convs, rng, elements):
    """Z[n][m][s] = sum of Y h3 over the edges from element s, and the gradients of sum(Z * dZ)."""
    conv = convs["first"]
    rows, g, E = gen_conv.species_z_rows(conv.spec), conv.graph, len(conv.row)
    harmonic = [r[0] for r in rows]
    kernels = Kernels(tmp_path, {
        "z": gen_conv.generate_species_z(rows, elements)[0],
        "z_plain": gen_conv.generate_species_z(rows, elements, rows_ahead=False, y_vec=False)[0],
        "back": gen_conv.generate_species_z_recv(rows, elements)[0],
        "back_plain": gen_conv.generate_species_z_recv(rows, elements, y_vec=False)[0]})
    table, element = rng.normal(size=(conv.n_int, 4, 64)), rng.integers(0, elements, E)
    dZ = rng.normal(size=(N, len(rows), elements, 64))
    Y, t = torch.tensor(conv.Y, requires_grad=True), torch.tensor(conv.t, requires_grad=True)
    a, b, c, d = torch.tensor(table[conv.row]).unbind(1)
    x = t[:, None]
    hidden = a + x * (b + x * (c + x * d))
    Z = torch.zeros(N, elements, len(rows), 64).index_put(
        (torch.tensor(g["rcv"]), torch.tensor(element)), Y[:, harmonic, None] * hidden[:, None], accumulate=True)
    gY, gt = torch.autograd.grad((Z.transpose(1, 2) * torch.tensor(dZ)).sum(), (Y, t))
    layout = lambda z: to_device(z.reshape(N, len(rows), -1), conv.spec.out_l)  # noqa: E731
    want = layout(Z.detach().transpose(1, 2).numpy())
    given = dict(hid=f32(table.reshape(-1, 64)), erow=i32(conv.row), et=f32(conv.t), Y=f32(conv.Y), esp=i32(element),
                 rptr=i32(g["rptr"]), chunks=i32(g["chunks"]), N=N)
    patterns = dict(bpat=f32(gen_conv.broadcast_patterns()))
    for name, extra in (("z", patterns), ("z_plain", {})):
        out = empty(*want.shape)
        kernels.run(name, 2, Z=out, **given, **extra)
        close(out, want)
    for name, extra in (("back", patterns), ("back_plain", {})):
        out = empty(E, 64)
        kernels.run(name, 2, dZ=f32(layout(dZ)), masks=gen_conv.reduce_masks(), pats=f32(gen_conv.shuffle_patterns()),
                    gyr=out, **given, **extra)
        close(out[:, gen_conv.reduce_lanes(len(rows), True)], np.c_[gY.numpy()[:, harmonic], gt.numpy()])


def test_radial_hidden_kernels(tmp_path, rng):
    """The hidden layer's spline and dE/dt, with edges in order and strided over the blocks."""
    blocks, n_int = 3, 5
    E = 16 * blocks
    table, row, t, g = rng.normal(size=(n_int, 4, 64)), rng.integers(0, n_int, E), rng.random(E), rng.normal(size=(E, 64))
    kernels = Kernels(tmp_path, {
        "fwd": gen_conv.generate_radial_hidden()[0], "fwd_plain": gen_conv.generate_radial_hidden(prefetch="none")[0],
        "back": gen_conv.generate_radial_hidden(True)[0],
        "strided": gen_conv.generate_radial_hidden(True, prefetch="all", strided=True)[0]})
    a, b, c, d = np.moveaxis(table[row], 1, 0)
    x = t[:, None]
    common = dict(table=f32(table.reshape(-1, 64)), blocks=i32([0, 1, blocks]))
    for name in ("fwd", "fwd_plain"):
        h3 = empty(E, 64)
        kernels.run(name, 2, erow=i32(row), et=f32(t), h3=h3, **common)
        close(h3, a + x * (b + x * (c + x * d)))
    dt = (g * (b + x * (2 * c + 3 * x * d))).sum(1)
    lanes = gen_conv.reduce_lanes(16, False)
    common.update(g=f32(g), masks=gen_conv.reduce_masks(), pats=f32(gen_conv.shuffle_patterns()))
    out = empty(blocks, 64)
    kernels.run("back", 2, erow=i32(row), et=f32(t), gt=out, **common)
    close(out[:, lanes], dt.reshape(blocks, 16))
    slots, out = gen_conv.strided_slots(blocks), empty(blocks, 64)
    kernels.run("strided", 2, erow=i32(row[slots]), et=f32(t[slots]), gt=out, nbk=blocks, **common)
    close(out[:, sorted(lanes)].T, dt.reshape(16, blocks))
    edges = np.arange(E, dtype=float).reshape(16, blocks)  # the same slot order as a permutation GEMM
    np.testing.assert_array_equal((edges.T @ gen_geom.strided_permutation()).reshape(-1), slots)


def test_conv_generators_refuse_what_they_cannot_emit(programs, convs):
    from dataclasses import replace

    prog, spec = programs["c64"], convs["c64"].spec
    with pytest.raises(ValueError, match="not conv"):
        gen_conv.spec_from_program(prog, 0)
    odd = replace(spec, C=32)
    for generate in (gen_conv.generate_forward, gen_conv.generate_backward_recv):
        with pytest.raises(NotImplementedError, match="multiple of 64"):
            generate(odd)
        with pytest.raises(ValueError, match="radial"):
            generate(spec, "table")
        with pytest.raises(ValueError, match="VLM"):
            generate(replace(spec, C=64 * 64))
    for options, match in ((dict(order="best"), "order"), (dict(part="A"), "part"), (dict(y_vec=True), "y_vec")):
        with pytest.raises(ValueError, match=match):
            gen_conv.generate_backward_recv(spec, **options)
    with pytest.raises(ValueError, match="prefetch"):
        gen_conv.generate_radial_hidden(prefetch="some")
    with pytest.raises(NotImplementedError, match="single 0e"):
        gen_conv.species_z_rows(spec)
    first = convs["first"].spec
    ins = first.instrs[1]
    M, m1, m2, cg = ins.triples[0]
    for changed, match in (([*first.instrs, ins], "one instruction"), ([replace(ins, triples=ins.triples[1:])], "copy"),
                           ([replace(ins, triples=[(M, m1, m2, 2 * cg), *ins.triples[1:]])], "one CG"),
                           (first.instrs[1:], "every out block")):
        with pytest.raises(NotImplementedError, match=match):
            gen_conv.species_z_rows(replace(first, instrs=changed))
    for generate in (gen_conv.generate_species_z, gen_conv.generate_species_z_recv):
        with pytest.raises(ValueError, match="elements"):
            generate(gen_conv.species_z_rows(first), 13)
    with pytest.raises(NotImplementedError, match="16"):
        gen_conv.transposing_reduction(["v"] * 17)


# ---------------------------------------------------------------------------------------- symmetric contraction


class Symcon:
    """A symmetric contraction with random node features, its reference and the gradient of sum(out * G)."""

    def __init__(self, prog, rng):
        index = ops(prog, "symcon")[0]
        self.spec = spec = gen_symcon.symcon_spec(prog, index)
        self.element = np.sort(rng.integers(0, spec.n_el, N))
        self.W = [gen_symcon.block_weights(prog, prog.ops[index], b) for b in range(len(spec.blocks))]
        self.X, self.G = rng.normal(size=(N, spec.rows_in, spec.C)), rng.normal(size=(N, spec.rows_out, spec.C))
        X = torch.tensor(self.X, requires_grad=True)
        rows = []
        for blk, W in zip(spec.blocks, self.W):
            weight = torch.tensor(W)[self.element]
            out = [torch.zeros(N, spec.C) for _ in range(2 * blk.L + 1)]
            for m, terms in blk.terms.items():
                value = torch.ones(N, spec.C)
                for c in blk.monos[m]:
                    value = value * X[:, c]
                for M, k, u in terms:
                    out[M] = out[M] + u * weight[:, k] * value
            rows += out
        out = torch.stack(rows, 1)
        self.gX = torch.autograd.grad((out * torch.tensor(self.G)).sum(), X)[0].numpy()
        self.out = out.detach().numpy()
        self.out_l = [b.L for b in spec.blocks]

    def inputs(self):
        return dict(X=f32(to_device(self.X, self.spec.in_l)), spc=i32(self.element), chunks=i32([0, 2, N]), N=N)

    def weights(self, b):
        return f32(self.W[b].reshape(-1, self.spec.C))


@pytest.fixture(scope="module")
def symcon(programs, rng):
    return Symcon(programs["c64"], rng)


@pytest.mark.parametrize("scheme", ["whole", "parts", "weights_first", "weights_first_pairs"])
def test_symmetric_contraction_kernels(tmp_path, symcon, monkeypatch, scheme):
    """The forward and dE/dX, split into parts that must cover every term once."""
    spec = symcon.spec
    G = f32(to_device(symcon.G, symcon.out_l))
    if scheme == "whole":
        kernels = Kernels(tmp_path, {"f": gen_symcon.generate_symcon_forward(spec)[0]})
        out = empty(N * spec.rows_out, spec.C)
        kernels.run("f", 2, out=out, **{f"W{b}": symcon.weights(b) for b in range(len(spec.blocks))}, **symcon.inputs())
        close(out, to_device(symcon.out, symcon.out_l))
        return
    if scheme == "parts":
        forward, backward = gen_symcon.forward_parts(spec, budget=150), gen_symcon.backward_parts(spec, max_monos=40)
        make_f, make_b, weight = gen_symcon.generate_symcon_forward_part, gen_symcon.generate_symcon_backward, "W"
        tables = [symcon.weights(b) for b in range(len(spec.blocks))]
    else:
        monkeypatch.setattr(gen_symcon, "WF_HORNER", scheme == "weights_first")
        forward, backward = gen_symcon.wf_parts(spec, max_pairs=60), gen_symcon.wf_bwd_parts(spec, max_monos=40)
        make_f, make_b, weight = gen_symcon.generate_symcon_forward_wf, gen_symcon.generate_symcon_backward_wf, "CW"
        tables = [gen_symcon.wf_table(spec, b, W) for b, W in enumerate(symcon.W)]
    assert len(forward) > len(spec.blocks) and len(backward) > len(spec.blocks)
    kernels = Kernels(tmp_path, {
        **{f"f{j}": make_f(spec, b, part, j == 0 or forward[j - 1][0] != b)[0] for j, (b, part) in enumerate(forward)},
        **{f"b{j}": make_b(spec, b, part, j == 0)[0] for j, (b, part) in enumerate(backward)}})
    out, dX = empty(N * spec.rows_out, spec.C), empty(N * spec.rows_in, spec.C)
    for j, (b, _) in enumerate(forward):
        kernels.run(f"f{j}", 2, out=out, **{weight: tables[b]}, **symcon.inputs())
    close(out, to_device(symcon.out, symcon.out_l))
    for j, (b, _) in enumerate(backward):
        kernels.run(f"b{j}", 2, G=G, dX=dX, **{weight: tables[b]}, **symcon.inputs())
    close(dX, to_device(symcon.gX, spec.in_l), 1e-4)


def test_symmetric_contraction_spec_limits(programs, symcon):
    from dataclasses import replace

    with pytest.raises(ValueError, match="not symcon"):
        gen_symcon.symcon_spec(programs["c64"], 0)
    odd, blk = replace(symcon.spec, C=32), symcon.spec.blocks[0]
    for generate, args in ((gen_symcon.generate_symcon_forward, ()),
                           (gen_symcon.generate_symcon_forward_part, (0, [0], True)),
                           (gen_symcon.generate_symcon_forward_wf, (0, [0], True))):
        with pytest.raises(NotImplementedError, match="multiple of 64"):
            generate(odd, *args)
    monos = sorted(blk.terms)
    assert sorted(gen_symcon.spread_order(blk, monos)) == monos


# ------------------------------------------------------------------------------------------------- node kernels

ACT = {"silu": torch.nn.functional.silu, "sigmoid": torch.sigmoid, "tanh": torch.tanh, "identity": lambda x: x}


def act(fn, cst, x):
    v = torch.tensor(x, requires_grad=True)
    y = cst * ACT[fn](v)
    return y.detach().numpy(), torch.autograd.grad(y.sum(), v)[0].numpy()


def test_flat_node_kernels(tmp_path, rng):
    L = 200
    space, (G, per) = gen_node.flat_space(L, members=3)
    assert space == [2] and (G, per) == (4, 2)
    kernels = Kernels(tmp_path, {"add": gen_node.generate_add(3), "mul": gen_node.generate_mul(),
                                 "fill": gen_node.generate_fill(1.5), **{fn: gen_node.generate_act(fn, 1.3) for fn in ACT}})
    a, b, c = rng.normal(size=(3, L))
    size = dict(G=G, per=per)
    out = empty(L)
    kernels.run("add", 2, a0=f32(a), a1=f32(b), a2=f32(c), out=out, **size)
    close(out, a + b + c)
    kernels.run("mul", 2, a=f32(a), b=f32(b), out=out, **size)
    close(out, a * b)
    kernels.run("fill", 2, out=out, **size)
    close(out, np.full(L, 1.5))
    for fn in ACT:
        slope = empty(L)
        kernels.run(fn, 2, a=f32(a), out=out, slope=slope, **size)
        value, derivative = act(fn, 1.3, a)
        close(out, value)
        close(slope, derivative)
    with pytest.raises(NotImplementedError, match="activation"):
        gen_node.generate_act("relu", 1.0)


def test_row_node_kernels(tmp_path, rng):
    """Per-element tables gathered to nodes, rows scaled and a bias added."""
    ls, C, P = [0, 1], 128, 3
    kernels = Kernels(tmp_path, {"gather": gen_node.generate_gather(ls, C), "scale": gen_node.generate_row_scale(C),
                                 "bias": gen_node.generate_bias_add(C)})
    table, element = rng.normal(size=(P, 4, C)), rng.integers(0, P, N)
    out = empty(4 * N, C)
    kernels.run("gather", 2, table=f32(to_device(table, ls)), lsp=i32(element), nchunks=i32([0, 2, N]), out=out, N=N, P=P)
    want = to_device(table[element], ls)
    close(out, want)
    R = len(out)
    space, (rows, per) = gen_node.row_space(R, members=7)
    s, bias, y = rng.normal(size=R), rng.normal(size=C), empty(R, C)
    kernels.run("scale", space[0], x=out, s=f32(s), out=y, R=rows, per=per)
    close(y, want * s[:, None])
    kernels.run("bias", space[0], x=out, b=f32(bias), y=y, R=rows, per=per)
    close(y, want + bias)


@pytest.mark.parametrize("scalar,gate", [("silu", "sigmoid"), ("tanh", "identity")])
def test_gate_kernels(tmp_path, rng, scalar, gate):
    ns, gated = 64, [(64, 3, 0), (128, 5, 64)]
    kernels = Kernels(tmp_path, {
        "f": gen_node.generate_gate(ns, gated, dict(fn=scalar, cst=1.2), dict(fn=gate, cst=0.7)),
        "b": gen_node.generate_gate_backward(ns, gated)})
    ng = 192
    s = torch.tensor(rng.normal(size=(N, ns + ng)), requires_grad=True)
    xs = [torch.tensor(rng.normal(size=(N, d, C)), requires_grad=True) for C, d, _ in gated]
    outs = [1.2 * ACT[scalar](s[:, :ns])] + [x * 0.7 * ACT[gate](s[:, None, ns + o:ns + o + C])
                                             for x, (C, d, o) in zip(xs, gated)]
    gs = [torch.tensor(rng.normal(size=tuple(o.shape))) for o in outs]
    want = torch.autograd.grad(sum((o * g).sum() for o, g in zip(outs, gs)), [s, *xs])
    flat = lambda a: f32(a.detach().numpy().reshape(-1, a.shape[-1]))  # noqa: E731
    got = [empty(*flat(o).shape) for o in outs]
    ds, gv, dg = empty(N, ns), empty(N, ng), empty(N, ng)
    nodes = dict(nchunks=i32([0, 2, N]), N=N)
    x = {f"x{k}": flat(v) for k, v in enumerate(xs)}
    kernels.run("f", 2, sv=flat(s), out_s=got[0], out0=got[1], out1=got[2], ds=ds, gv=gv, dg=dg, **x, **nodes)
    for a, b in zip(got, outs):
        close(a, flat(b))
    back = [empty(*flat(v).shape) for v in want]
    kernels.run("b", 2, gos=flat(gs[0]), go0=flat(gs[1]), go1=flat(gs[2]), ds=ds, gv=gv, dg=dg, gs=back[0],
                gx0=back[1], gx1=back[2], **x, **nodes)
    for a, b in zip(back, want):
        close(a, flat(b))
    with pytest.raises(NotImplementedError, match="gate activation"):
        gen_node.generate_gate(ns, gated, dict(fn="relu", cst=1.0), dict(fn=gate, cst=1.0))
