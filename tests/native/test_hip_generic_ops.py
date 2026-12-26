"""Portable source selection contracts; these are not GPU numerical tests."""

import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("hip_generic_ops", ROOT / "build_tools/hip_generic_ops.py")
PORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PORT)


class HipGenericSourceTests(unittest.TestCase):
    def source(self, stage):
        return (ROOT / f"cpp/src/cuda/cuda_{stage}.cu").read_text()

    def test_retains_numerical_kernels_without_runtime_compiler(self):
        for stage in ("conv", "symcon"):
            with self.subTest(stage=stage):
                source = self.source(stage)
                result = PORT.transform(f"cuda_{stage}.cu", source)
                for forbidden in ("CUfunction", "DriverModule", "compile_and_load", "__syncwarp"):
                    self.assertNotIn(forbidden, result)
                if stage == "conv":
                    signatures = ("__global__ void k_conv_fwd(", "__global__ void k_conv_bwd_recv(",
                                  "__global__ void k_conv_bwd_send_blk(", "  WSrc wsrc(")
                    self.assertNotIn("k_conv_bwd_send<<<", result)
                    self.assertIn("k_conv_bwd_send_blk<<<", result)
                    self.assertIn("const size_t sh_f = sh_fwd(), sh_b = sh_send_blk();", result)
                    # A reverse receiver has already accumulated dE/dH. No gather, wave or block
                    # sender may run a second time. Generic receivers still need both original guards.
                    guard = "if (reversed || !Hv.needs_grad || E.gv.n_snd == 0) return;"
                    self.assertEqual(result.count(guard), 1)
                    stop = result.index(guard)
                    self.assertLess(result.index("receiver_weights, J, gather, reversed)"), stop)
                    for launch in ("k_conv_gather<<<", "k_conv_bwd_send_wave<32><<<", "k_conv_bwd_send_wave<64><<<",
                                   "k_conv_bwd_send_blk<<<"):
                        self.assertLess(stop, result.index(launch))
                else:
                    signatures = ("__global__ void k_symcon_fwd(", "__global__ void k_symcon_bwd(",
                                  "__global__ void k_symcon_fwd_walk(", "__global__ void k_symcon_bwd_walk(",
                                  "  void upload_walk()")
                    self.assertIn("if (dfs && walk_ok) upload_walk();", result)
                    self.assertIn("return q == 0 && use_walk();", result)
                for signature in signatures:
                    self.assertEqual(PORT._function(source, signature), PORT._function(result, signature))

    def test_regeneration_retains_sort_path_without_warp_shared_memory(self):
        source = self.source("graph")
        result = PORT.transform("cuda_graph.cu", source)
        for removed in ("__syncwarp", "k_regen_warp", "kRegenWarp"):
            self.assertNotIn(removed, result)
        for retained in ("k_regen_edges<<<", "k_regen_gather<<<", "DeviceSegmentedRadixSort::SortPairs"):
            self.assertIn(retained, result)
        self.assertEqual(PORT._function(source, "static __global__ void k_regen_edges("),
                         PORT._function(result, "static __global__ void k_regen_edges("))

    def test_upstream_marker_changes_fail_closed(self):
        for stage, marker in (("conv", "  explicit CConv("), ("symcon", "  explicit CSymcon(")):
            source = self.source(stage)
            for changed in (source.replace(marker, marker.replace("explicit", "inline")), source + marker):
                with self.subTest(stage=stage), self.assertRaisesRegex(ValueError, "expected one"):
                    PORT.transform(f"cuda_{stage}.cu", changed)

    def test_other_stages_and_precision_wrappers_are_unchanged(self):
        for stage in ("node_ops", "conv_f32", "symcon_f32"):
            source = self.source(stage)
            self.assertEqual(PORT.transform(f"cuda_{stage}.cu", source), source)

    def test_scope_parser_handles_cpp_literals_and_comments(self):
        source = 'void f() { const char* s = R"tag({})tag"; /* } */ if (true) { "}"; } // }\n}\nother'
        self.assertEqual(PORT._function(source, "void f()"), source[:-5])
