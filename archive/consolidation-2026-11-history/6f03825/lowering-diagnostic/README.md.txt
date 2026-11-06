# Lowering allocation diagnostic

Prepared only; do not execute while the controlled performance window is active.

Run `.conda/dev/bin/python build/consolidation/old-lower-diagnostic/prepare.py` after release. It independently
copies the final CPU package and changes only `turbomace/model.py`: the exact original `ece629b` definitions
of `_flat`, `_i64`, `_f64`, `lower`, `_nl_fuse_enabled`, `fuse_nl_gate`, `ACT_CODES`, and `RESERVED` are appended.
The existing `TurboMACE` class then resolves those original functions from its module globals. Native
binaries, bindings, graph execution, scientific ops, exported model weights, and the benchmark runner remain
the final versions. There is no runtime AST parser or extra callback in the measured process.

Select `build/consolidation/old-lower-diagnostic/candidate-package-cpu-old-lower` using the unchanged
`run_isolated.py --package ... --config build/consolidation/old-lower-diagnostic/cpu512.json` launcher.
Its existing import guard restricts all TurboMACE imports to that diagnostic package. The full package
manifest and `diagnostic.json` record source, per-definition, native binary, and configuration hashes.
The one case is copied exactly from `controlled-cpu.json`: `graph-512-spline`, repeat 4, one CPU thread,
three warmups, seven samples of thirty iterations, with all other original-runner defaults unchanged.

Compare final native + canonical lowering against final native + original Python lowering in a predeclared
balanced order. A concurrent same-window original-package control can distinguish overall native changes.
If the original lowerer recovers the original timing on final binaries, construction/heap layout is implicated;
if both final-binary variants behave alike, the remaining native dispatcher/code layout or noise is implicated.
This does not prove a particular alignment/cache mechanism. No results should be selected or discarded to
cross a performance threshold, and this diagnostic package must never replace the production package.
