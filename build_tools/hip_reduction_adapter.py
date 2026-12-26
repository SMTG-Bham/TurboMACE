"""Count selected HIP submissions for the untiled, short-range E/F/stress benchmark.

Instrument the stream argument at the actual launch so a skipped branch costs
nothing and repeated axpys count separately. Names for indirect launches refer
to their kernel family. Each pattern must still match exactly the reviewed sites.
"""

import re


# (report key, launch prefix, expected occurrences). Restrict the axpys to
# CEnergy, excluding the unrelated add and readout operators.
_SITES = {
    "cuda_node_ops.cu": (
        ("energy_fwd", "k_energy_fwd<<<", 1),
        ("energy_bwd", "k_energy_bwd<<<", 1),
        ("energy_final", "k_energy_final<<<", 1),
        ("energy_add", "k_energy_add<<<", 1),
        ("energy_axpy", "k_axpy<<<", 1),
        ("energy_axpy_ow", "k_axpy_ow<<<", 1),
    ),
    "cuda_radial.cu": (
        ("zbl_warp", "k_zbl<<<", 2),
        ("zbl_block", "k_zbl_blk<<<", 2),
        ("density", "k_edge_sum<<<", 2),
        ("density_pair", "k_edge_sum2<<<", 2),
        ("density_zbl_fwd", "kernel<<<grid, two_warps", 1),
        ("density_zbl_bwd", "kernel<<<grid, lead->two_warps", 1),
    ),
    "cuda_engine.cu": (
        ("sys_energy", "k_sys_energy<<<", 2),
        ("seed", "k_fill<<<nblocks(N,", 1),
        ("zero_multi", "k_zero_multi<<<", 1),
        ("dvec", "k_dvec<decltype(lf)::value><<<", 2),
        ("dvec_vir", "k_dvec_vir<decltype(lf)::value, decltype(pending)::value><<<", 1),
        ("dvec_vir_forces", "kernel<<<nb + nfb,", 1),
        ("dvec_rows", "k_dvec_rows<<<", 1),
        ("forces", "k_forces<<<", 1),
        ("forces_warp", "k_forces_virial_small<<<unsigned((N + 3)", 1),
        ("forces_virial", "k_forces_virial_small<<<unsigned(nfb", 1),
        ("pair_tail", "pair_kernel<<<", 1),
        ("forces_dvec_fin", "k_forces_dvec_fin<<<", 1),
        ("virial_part", "k_sys_virial_part<<<", 1),
        ("virial_fin", "k_sys_virial_fin<<<", 2),
    ),
}
KEYS = tuple(key for sites in _SITES.values() for key, _, _ in sites)


def reductions(name, source):
    if name == "cuda_engine_impl.cuh":
        marker = "  hipStream_t stream = nullptr;"
        if source.count(marker) != 1:
            raise ValueError("HIP reduction stream changed")
        return source.replace(marker, marker + f"""
  std::array<int64_t, {len(KEYS)}> hip_reductions{{}}, hip_graph_reductions{{}};
  hipStream_t hip_reduction_stream(size_t slot) {{
    ++hip_reductions[slot];
    return stream;
  }}""")
    if name not in _SITES:
        return source
    if name == "cuda_engine.cu":
        marker = '  m["hip_sender_width"] = E.hip_sender_width;'
        if source.count(marker) != 1:
            raise ValueError("HIP reduction report hook changed")
        labels = ", ".join(f'"{key}"' for key in KEYS)
        source = source.replace(marker, marker + f"""
  static constexpr const char* reductions[] = {{{labels}}};
  for (size_t i = 0; i < E.hip_reductions.size(); ++i) {{
    m[std::string("hip_reduction/") + reductions[i]] = E.hip_reductions[i];
    m[std::string("hip_graph_reduction/") + reductions[i]] = E.hip_graph_reductions[i];
  }}""")
    start, stop = 0, len(source)
    if name == "cuda_node_ops.cu":
        start = source.index("struct CEnergy : COp {")
        stop = source.index("// ---------------------------------------------------------------- fused readout", start)
    body = source[start:stop]
    for key, prefix, expected in _SITES[name]:
        launch = r"\b" + re.escape(prefix) + r"[^;\n]*?, E\.stream>>>"
        replacement = f"E.hip_reduction_stream({KEYS.index(key)})"
        body, count = re.subn(launch, lambda m: m[0].replace("E.stream", replacement), body)
        if count != expected:
            raise ValueError(f"expected {expected} HIP reduction sites for {key}, found {count}")
    return source[:start] + body + source[stop:]
