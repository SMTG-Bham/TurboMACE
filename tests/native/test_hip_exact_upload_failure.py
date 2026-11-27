"""Execute the exact-upload body with failure at every upload stage.

Covers the canonical CUDA function and the generated HIP one, in both feature
precisions (#355). Host stand-in only: this tests publication/retry of
device-buffer metadata, not GPU execution or inference. The production function
is extracted, not copied.
"""
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


def function_body(source, signature):
    """Independent balanced-scope extraction, ignoring comments and literals."""
    assert source.count(signature) == 1
    start = source.index(signature)
    cursor = source.index('{', start)
    depth = 0
    while cursor < len(source):
        if source.startswith('//', cursor):
            cursor = source.index('\n', cursor)
            continue
        if source.startswith('/*', cursor):
            cursor = source.index('*/', cursor+2)+2
            continue
        if source[cursor] in ('"', "'"):
            quote = source[cursor]
            cursor += 1
            while cursor < len(source):
                if source[cursor] == '\\':
                    cursor += 2
                elif source[cursor] == quote:
                    cursor += 1
                    break
                else:
                    cursor += 1
            continue
        if source[cursor] == '{':
            depth += 1
        elif source[cursor] == '}':
            depth -= 1
            if depth == 0:
                return source[start:cursor+1]
        cursor += 1
    raise AssertionError('unclosed production function')


HARNESS = r'''
#include <cassert>
#include <cstdint>
#include <stdexcept>
#include <vector>
using fp = FEATURE_TYPE;
struct Fault : std::runtime_error { Fault() : std::runtime_error("injected typed allocation failure") {} };
int stage = 0, fail_at = 0;
const bool* published = nullptr;
struct Buffer {
  std::vector<fp> values;
  const fp* p = nullptr;
  void upload(const std::vector<double>& source) {
    assert(published && !*published); // no incomplete state may be published
    if (++stage == fail_at) throw Fault();
    values.assign(source.begin(), source.end());
    p = values.data();
  }
};
struct Layer {
  std::vector<double> W, b, ln_g, ln_b;
  double ln_eps = .125, cst = 2;
  int act = 1;
};
struct Group { bool pair_inputs = true; std::vector<double> src, tgt; std::vector<Layer> layers; };
struct RadialOp {
  std::vector<double> bw, radii;
  std::vector<Group> groups;
  int basis = 1, n_basis = 3, cut_p = 5, transform = 2;
  bool apply_cutoff = true;
  double prefactor = 2, gcoeff = 3, cut_rmax = 4, tq = 5, tp = 6, ta = 7, talpha = 8;
};
struct DLayer {
  Buffer W, b, lng, lnb;
  struct { const fp *b = nullptr, *lng = nullptr, *lnb = nullptr; fp eps = 0, cst = 0; int act = -1; } L;
};
struct DGroup { Buffer src, tgt; std::vector<DLayer> layers; };
struct Fixture {
  bool uploaded = false;
  struct { RadialOp host; } R;
  Buffer bw, radii;
  std::vector<DGroup> dg;
  struct {
    int basis = 0, n_basis = 0, cut_p = 0, transform = 0;
    bool apply_cutoff = false;
    fp prefactor = 0, gcoeff = 0, cut_rmax = 0, tq = 0, tp = 0, ta = 0, talpha = 0;
    const fp *bw = nullptr, *radii = nullptr;
  } B;
  Fixture() {
    R.host.bw = {1, 2, 3}; R.host.radii = {4, 5};
    Group g; g.src = {6, 7}; g.tgt = {8, 9};
    g.layers.push_back({{10, 11}, {12}, {13, 14}, {15, 16}});
    g.layers.push_back({{17, 18}, {19}, {20, 21}, {22, 23}});
    R.host.groups.push_back(g);
  }
  GENERATED_FUNCTION
  std::vector<fp> snapshot() const {
    std::vector<fp> result;
    auto add = [&](const Buffer& b) {
      assert(b.p == b.values.data() && !b.values.empty());
      result.insert(result.end(), b.values.begin(), b.values.end());
    };
    add(bw); add(radii);
    assert(B.bw == bw.p && B.radii == radii.p);
    assert(B.basis == R.host.basis && B.n_basis == R.host.n_basis && B.cut_p == R.host.cut_p);
    assert(B.transform == R.host.transform && B.apply_cutoff == R.host.apply_cutoff);
    assert(B.prefactor == R.host.prefactor && B.gcoeff == R.host.gcoeff && B.cut_rmax == R.host.cut_rmax);
    assert(B.tq == R.host.tq && B.tp == R.host.tp && B.ta == R.host.ta && B.talpha == R.host.talpha);
    assert(dg.size() == 1 && dg[0].layers.size() == 2);
    for (const auto& g : dg) {
      add(g.src); add(g.tgt);
      for (const auto& d : g.layers) {
        add(d.W); add(d.b); add(d.lng); add(d.lnb);
        assert(d.L.b == d.b.p && d.L.lng == d.lng.p && d.L.lnb == d.lnb.p);
        assert(d.L.eps == fp(.125) && d.L.cst == fp(2) && d.L.act == 1);
      }
    }
    return result;
  }
};
int main() {
  Fixture clean;
  published = &clean.uploaded;
  clean.upload_exact();
  assert(stage == 12 && clean.uploaded);
  const auto expected = clean.snapshot();
  for (int failure = 1; failure <= 12; ++failure) {
    Fixture retry;
    published = &retry.uploaded;
    stage = 0; fail_at = failure;
    try { retry.upload_exact(); assert(false); } catch (const Fault&) {}
    assert(stage == failure && !retry.uploaded);
    stage = 0; fail_at = 0;
    retry.upload_exact();
    assert(stage == 12 && retry.uploaded && retry.snapshot() == expected);
    stage = 0;
    retry.upload_exact();
    assert(stage == 0 && retry.snapshot() == expected);
  }
}
'''


SIGNATURE = '  void upload_exact()'


def production_function(backend, tmp_path):
    """upload_exact() as compiled: canonical CUDA source, or the generated HIP source."""
    if backend == 'cuda':
        return function_body((ROOT/'cpp/src/cuda/cuda_radial.cu').read_text(), SIGNATURE)
    spec = importlib.util.spec_from_file_location('fault_hip_transpile', ROOT/'build_tools/hip_transpile.py')
    translator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(translator)
    sys.path.insert(0, str(ROOT/'build_tools'))
    try:
        translator.generate(ROOT, tmp_path/'generated')
    finally:
        sys.path.remove(str(ROOT/'build_tools'))
    return function_body((tmp_path/'generated/hip_radial.hip').read_text(), SIGNATURE)


def run_harness(tmp_path, feature_type, function):
    compiler = shutil.which(os.environ.get('CXX', 'c++'))  # the environment's compiler: a system c++ may predate C++20
    if compiler is None:
        pytest.skip('a host C++ compiler is required')
    source = tmp_path/'exact_upload.cpp'
    source.write_text(HARNESS.replace('FEATURE_TYPE', feature_type).replace('GENERATED_FUNCTION', function))
    executable = tmp_path/'exact_upload'
    build = subprocess.run([compiler, '-std=c++20', '-O2', '-Wall', '-Wextra', '-Werror',
                            str(source), '-o', str(executable)], capture_output=True, text=True, timeout=60)
    assert build.returncode == 0, build.stdout+build.stderr
    return subprocess.run([str(executable)], capture_output=True, text=True, timeout=10)


@pytest.mark.parametrize('feature_type', ['float', 'double'])
@pytest.mark.parametrize('backend', ['cuda', 'hip'])
def test_every_exact_upload_failure_retries_complete_state(tmp_path, backend, feature_type):
    result = run_harness(tmp_path, feature_type, production_function(backend, tmp_path))
    assert result.returncode == 0, result.stdout+result.stderr


def test_harness_detects_publication_before_upload(tmp_path):
    """Negative control: the CUDA function with completion published first (main before #355) fails."""
    function = production_function('cuda', tmp_path)
    guard = '    if (uploaded) return;\n'
    assert function.count(guard) == 1 and function.count('uploaded = true;') == 1
    early = function.replace(guard, guard + '    uploaded = true;\n')
    early = early[:early.rindex('uploaded = true;')] + early[early.rindex('uploaded = true;') + len('uploaded = true;'):]
    assert early.count('uploaded = true;') == 1 and early.index('uploaded = true;') < early.index('upload(')
    result = run_harness(tmp_path, 'double', early)
    assert result.returncode != 0 and 'published' in result.stdout+result.stderr
