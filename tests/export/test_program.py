"""Program weights remain independent and retain their names when extended."""

import numpy as np
import pytest

from turbomace.program import Program


def test_added_tensor_owns_its_weights():
    source = np.arange(6, dtype=np.float64).reshape(2, 3)
    program = Program({}, [], {})
    name = program.add_tensor("weights", source)
    source[:] = -1
    np.testing.assert_array_equal(program.tensors[name], np.arange(6).reshape(2, 3))
    program.tensors[name][:] = 7
    np.testing.assert_array_equal(source, np.full((2, 3), -1))


@pytest.mark.parametrize("roundtrip", [False, True])
def test_adding_weights_preserves_existing_references(tmp_path, roundtrip):
    program = Program({}, [], {"weights#0": np.array([1.0]), "weights#2": np.array([2.0])})
    program.add_op("embed", [], "embedded", params={"table": "weights#0"})
    if roundtrip:
        path = str(tmp_path / "weights.tmace")
        program.save(path)
        program = Program.load(path)
    first = program.add_tensor("weights", [3.0])
    second = program.add_tensor("weights", [4.0])
    assert len({"weights#0", "weights#2", first, second}) == 4
    np.testing.assert_array_equal(program.tensors[program.ops[0].params["table"]], [1.0])
    np.testing.assert_array_equal(program.tensors["weights#2"], [2.0])
    np.testing.assert_array_equal(program.tensors[first], [3.0])
    np.testing.assert_array_equal(program.tensors[second], [4.0])
