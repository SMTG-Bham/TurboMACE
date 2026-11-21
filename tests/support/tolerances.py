"""Tolerances shared by the parity tests."""

# The fp32 contract: an fp32 engine against the fp64 mace-torch (or reference executor) oracle, energy per atom (eV),
# forces (eV/A) and stress (eV/A^3), as model_cases.check and polar_cases.check apply them (scaled by the reference
# magnitudes above 1). bench.suite's accuracy gate keeps its own copy: it is part of the report schema.
FP32_CONTRACT = (2e-5, 2e-4, 2e-5)
