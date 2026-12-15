"""Create a separate MPA-0 medium program for large-graph CUDA experiments.

The final convolution gets its own radial op and hence its own adaptive grid.
This changes interpolation and can change rounding. Use the original for
small graphs. See README.md for the measured range and accuracy checks.
"""

import argparse
from copy import deepcopy
from pathlib import Path

from turbomace.program import Program


def split_program(program: Program) -> Program:
    """Recognise the four MPA-0 medium consumers and preserve their weight slices."""
    ops = deepcopy(program.ops)
    radial = [op for op in ops if op.op == "radial"]
    if len(radial) != 1:
        raise ValueError("Expected one shared radial op")
    source = radial[0]
    groups = source.attrs["groups"]
    expected = [(0, 512), (512, 1), (513, 1280), (1793, 1)]
    if (source.attrs["n_out"] != 1794 or [(g["col"], g["ncol"]) for g in groups] != expected
            or source.attrs["transform"]["type"] != "agnesi"):
        raise ValueError("Expected MPA-0 medium radial groups")

    target = deepcopy(source)
    target.output += "_last_conv"
    if any(target.output == op.output or target.output in op.inputs for op in ops):
        raise ValueError("Second radial output name is already in use")

    seen = []
    for op in ops:
        if source.output not in op.inputs:
            continue
        if op.op == "edge_sum" and op.inputs == [source.output]:
            col = op.attrs["col"]
            if col not in (512, 1793):
                raise ValueError("Unexpected density column")
            seen.append(col)
            if col == 1793:
                op.attrs["col"] = 513
        elif (op.op == "conv" and op.inputs[2:] == [source.output]
              and source.output not in op.inputs[:2]):
            ins = op.attrs["instructions"]
            offsets = sorted(item["w_off"] for item in ins)
            if (any(block[0] != 128 for block in op.attrs["irreps_in"])
                    or offsets not in (list(range(0, 512, 128)), list(range(513, 1793, 128)))):
                raise ValueError("Unexpected convolution weight slices")
            seen.append(offsets[0])
            if offsets[0] == 513:
                op.inputs[2] = target.output
                for item in ins:
                    item["w_off"] -= 513
        else:
            raise ValueError("Unexpected reader of the radial output")
    if sorted(seen) != [0, 512, 513, 1793]:
        raise ValueError("Expected two convolutions and two density sums")

    # Keep both density sums together. The layer weights are unchanged.
    if any(not key.startswith(("g0_", "g1_", "g2_", "g3_")) for key in source.params):
        raise ValueError("Unrecognised radial parameters")
    target.attrs["groups"] = [target.attrs["groups"][2]]
    target.attrs["groups"][0]["col"] = 0
    target.attrs["n_out"] = 1280
    target.params = {"g0_" + k[3:]: v for k, v in source.params.items() if k.startswith("g2_")}
    source.attrs["groups"] = [groups[0], groups[1], groups[3]]
    source.attrs["groups"][-1]["col"] = 513
    source.attrs["n_out"] = 514
    source.params = {("g2_" + k[3:] if k.startswith("g3_") else k): v
                     for k, v in source.params.items() if not k.startswith("g2_")}
    ops.insert(ops.index(source) + 1, target)
    return Program(deepcopy(program.meta), ops, program.tensors.copy(), program._counter)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("Choose a new output path to preserve existing files")
    split_program(Program.load(str(args.source))).save(str(args.output))


if __name__ == "__main__":
    main()
