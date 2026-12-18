# Checking symmetric contraction compaction

Each sparse term names an output component, a monomial row and a weight
slice. The term's position selects its coefficient. The exporter keeps the
rows used by the retained terms, including intermediate monomials needed
to evaluate longer products. It packs each table in its original order.

[Symcon.check_sound](Symcon.lean) proves that if the checker accepts a pair
of term streams, applying the compact stream to the selected rows gives the
same result as applying the original stream to the original rows. The proof
uses induction over the stream. It permits arbitrary table contents, initial
accumulators and deterministic per-term operations. For example, a step can
multiply the coefficient, weight and monomial and add to the output component.
No reassociation of floating-point operations is needed.

## Run the check

Use Lean 4.24.0 with its standard distribution. The optional certificate
generator requires NumPy and safetensors. Run from the repository root with
a trusted export made **before** compaction. A newly compacted file exercises
the identity mapping. Pick an unused output filename.

```sh
lean proofs/Symcon.lean
python proofs/certify_symcon.py original.tmace symcon.json
lean --run proofs/Symcon.lean symcon.json
```

The first command checks the theorem and positive and negative examples.
The Python script runs the checkout's compaction function on every block.
It verifies byte-for-byte table selection and parent availability, then
writes the original and remapped term indices and the two selectors.
The final command checks those indices against the selectors. A wrong
output, missing term or wrong lookup fails the check.

## Scope

This checks one transformation after the exporter's existing coefficient
filter. The proof assumes the original indices are valid, the two tables
are selected as specified and both evaluations use the same coefficient
sequence and step. It does not verify Python, file parsing, monomial
construction, backend scheduling or the handwritten derivatives. The JSON
describes indices only and does not authenticate a model file.

Run the numerical checks in a TurboMACE development environment.

```sh
python -m pytest -q tests/export/test_symcon_compaction.py
python -m pytest -q tests/qualification/test_q1_parity.py -k test_cpu_against_mace
```
