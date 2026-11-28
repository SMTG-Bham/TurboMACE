"""Write a PIGLET or single-bead quantum-thermostat i-PI section from the GLE4MD library (#135), as its generator does.

The generator at gle4md.org (``ingen/gle_piglet.html`` and ``ingen/out_ipi.html``, client-side JavaScript) takes the
fitted bead-mode matrices ``piglet/pigle-<P>_<hw/kT>_8_t.[ac]`` and the centroid's optimal-sampling matrix
``optimal/kh_8-<decades>.a`` from its library (https://github.com/lab-cosmo/gle4md, branch ``gh-pages``,
``library/``) and scales them to a temperature and a centroid frequency range. Its internal units are ps, ps^-1 and
K:

- every non-centroid normal mode: ``A = A_lib T kB/hbar (hw/kT)`` and ``C = C_lib T``;
- the centroid: ``A = A_opt 2 pi w_max 10^(-decades/2)`` and ``C = P T`` on the diagonal;
- output as an i-PI ``nm_gle`` section, A in atomic units and C in kelvin.

``--quantum`` writes the generator's single-bead quantum thermostat instead (``ingen/gle_quantum.html``): the
library's ``quantum/qt-<hw/kT>_<Ns>.[ac]`` scaled like the bead modes above, as an i-PI ``gle`` section, for
``turbomace.md.GLE`` and ``pimd`` at one bead.

The library files carry no licence statement, so they are not distributed with TurboMACE: download the three files
and pass their paths. The six-bead 300 K fit of the PIGLET guide (``docs/guide/piglet.md``):

    base=https://raw.githubusercontent.com/lab-cosmo/gle4md/gh-pages/library
    curl -O $base/piglet/pigle-6_20_8_t.a -O $base/piglet/pigle-6_20_8_t.c -O $base/optimal/kh_8-4.a
    python -m bench.piglet_xml pigle-6_20_8_t.a pigle-6_20_8_t.c kh_8-4.a --beads 6 --temperature 300 \\
        --hw-kt 20 --centroid-max 4000 --decades 4 --output water-6beads.xml
    python -m bench.pimd_gle_harmonic water-6beads.xml --temperature 300   # the guide's harmonic table
    curl -O $base/quantum/qt-20_6.a -O $base/quantum/qt-20_6.c
    python -m bench.piglet_xml qt-20_6.a qt-20_6.c --quantum --temperature 300 --hw-kt 20 --output qt-300K.xml
"""

from __future__ import annotations

import argparse

import numpy as np

KB_OVER_HBAR = 0.13092049      # ps^-1 K^-1, the generator's constant
CM1_TO_THZ = 0.029979246       # cm^-1 -> ps^-1 (cycles)
AU_TIME_PS = 2.4188843e-05     # ps per atomic time unit


def _square(path):
    data = np.loadtxt(path).ravel()
    n = int(round(np.sqrt(data.size)))
    if n * n != data.size:
        raise ValueError(f"{path}: {data.size} numbers do not form a square matrix")
    return data.reshape(n, n)


def piglet_matrices(bead_a, bead_c, centroid_a, beads, temperature, hw_kt, centroid_max_cm1, decades):
    """The ``(beads, n, n)`` drift (atomic units) and covariance (K) matrices of the generator's PIGLET output."""
    ab = _square(bead_a) * temperature * KB_OVER_HBAR * hw_kt
    cb = _square(bead_c) * temperature
    a0 = _square(centroid_a) * 2 * np.pi * centroid_max_cm1 * CM1_TO_THZ * 10 ** (-0.5 * decades)
    n = a0.shape[0]
    if ab.shape != (n, n) or cb.shape != (n, n):
        raise ValueError(f"matrix sizes differ: centroid {a0.shape}, beads {ab.shape} and {cb.shape}")
    A = np.stack([a0] + [ab] * (beads - 1)) * AU_TIME_PS
    C = np.stack([np.eye(n) * temperature * beads] + [cb] * (beads - 1))
    return A, C


def quantum_matrices(bead_a, bead_c, temperature, hw_kt):
    """The ``(n, n)`` drift (atomic units) and covariance (K) of the generator's single-bead quantum thermostat."""
    A = _square(bead_a) * temperature * KB_OVER_HBAR * hw_kt * AU_TIME_PS
    C = _square(bead_c) * temperature
    if A.shape != C.shape:
        raise ValueError(f"matrix sizes differ: {A.shape} and {C.shape}")
    return A, C


def to_xml(A, C, comment=""):
    rows = lambda M: "[\n" + ",\n".join(", ".join(f"{x:.12e}" for x in r) for b in M for r in b) + "\n]"  # noqa: E731
    head = f"<!-- {comment} -->\n" if comment else ""
    if A.ndim == 2:  # single bead: an i-PI 'gle' section
        n = A.shape[0]
        return (f"{head}<thermostat mode='gle'>\n<A shape='({n},{n})'>\n{rows(A[None])}\n</A>\n"
                f"<C shape='({n},{n})' units='kelvin'>\n{rows(C[None])}\n</C>\n</thermostat>\n")
    P, n, _ = A.shape
    return (f"{head}<thermostat mode='nm_gle'>\n<A shape='({P},{n},{n})'>\n{rows(A)}\n</A>\n"
            f"<C shape='({P},{n},{n})' units='kelvin'>\n{rows(C)}\n</C>\n</thermostat>\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("bead_a", help="library piglet/pigle-<P>_<hw/kT>_8_t.a")
    p.add_argument("bead_c", help="library piglet/pigle-<P>_<hw/kT>_8_t.c")
    p.add_argument("centroid_a", nargs="?", help="library optimal/kh_8-<decades>.a (PIGLET only)")
    p.add_argument("--quantum", action="store_true", help="single-bead quantum thermostat (qt-*.[ac]), no centroid")
    p.add_argument("--beads", type=int, help="the P of the bead files (PIGLET)")
    p.add_argument("--temperature", type=float, required=True, help="K")
    p.add_argument("--hw-kt", type=float, required=True, help="the fit's hbar w / kT range (20 for pigle-*_20_8_t)")
    p.add_argument("--centroid-max", type=float, default=4000.0, help="largest centroid frequency (cm^-1)")
    p.add_argument("--decades", type=float, default=4.0, help="centroid range w_max/w_min = 10^decades (kh_8-4: 4)")
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)
    if args.quantum:
        A, C = quantum_matrices(args.bead_a, args.bead_c, args.temperature, args.hw_kt)
        with open(args.output, "w") as f:
            f.write(to_xml(A, C, f"quantum thermostat from the GLE4MD library ({args.bead_a}, {args.bead_c}), "
                                 f"T={args.temperature:g} K"))
        print(f"wrote {args.output}: one bead, {A.shape[0] - 1} auxiliary momenta")
        return
    if args.beads is None or args.centroid_a is None:
        p.error("PIGLET needs --beads and the centroid matrix (or use --quantum)")
    A, C = piglet_matrices(args.bead_a, args.bead_c, args.centroid_a, args.beads, args.temperature, args.hw_kt,
                           args.centroid_max, args.decades)
    note = (f"PIGLET from the GLE4MD library ({args.bead_a}, {args.bead_c}, centroid {args.centroid_a}), "
            f"P={args.beads}, T={args.temperature:g} K, centroid up to {args.centroid_max:g} cm^-1")
    with open(args.output, "w") as f:
        f.write(to_xml(A, C, note))
    print(f"wrote {args.output}: {A.shape[0]} modes, {A.shape[1] - 1} auxiliary momenta")


if __name__ == "__main__":
    main()
