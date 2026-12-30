#!/usr/bin/env python3
"""Run AMD acceptance checks, failing if the extension or a GPU is missing."""
from __future__ import annotations

import argparse
import fcntl
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import subprocess
import sys
from xml.etree import ElementTree


STANDARD_SUITES = ("resident", "simulation", "graphs", "hiprtc", "multi-gpu", "torchsim",
                   "device-graph", "neighbors", "inference", "tiling", "dispersion")
MPI_PLUGINS = {"lammps": "HIP", "kokkos": "KK_HIP"}
# Keep larger allocations, external executables and trained inputs strictly opt-in.
EXTERNAL_SUITES = ("domains", "domains-8", "ipi", "torchsim-water", *MPI_PLUGINS)
SUITES = STANDARD_SUITES + EXTERNAL_SUITES
TEST_DIRS = {
    "test_dispersion_cuda": "dispersion",
    "test_hip_dispersion_bench": "bench",
    "test_hip_regen": "bench",
    "test_hip_rebuild": "bench",
    "test_torchsim_skin": "qualification",
    "test_pimd_ipi": "pimd",
    "test_lammps_hip": "interfaces",
    "test_hip_domain_runs": "domain_decomposition",
    "test_hip_domains": "domain_decomposition",
}


def dispersion_cases(*, full):
    """A build with dispersion always needs the nine core cases. Require the rest on request."""
    cases = {}
    for model, suffix in (("d3", "P1"), ("d4", "Q2")):
        for precision in ("fp32", "fp64"):
            cases[f"test_combined_model_on_amd[{precision}-{model}]"] = "test_hip_dispersion"
        cases[f"test_resident_stage_report[{model}]"] = "test_hip_dispersion_bench"
        name = f"test_native_and_resident_match_pinned_dispersion_oracles[hip-{model}-periodic-skewed_triclinic-{suffix}]"
        cases[name] = "test_dispersion_cuda"
    cases["test_d4_minres_charge_update_and_resident_parity[hip]"] = "test_dispersion_cuda"
    if full:
        for case in ("d3-molecules-water-P1", "d3-molecules-water_dimer-P2", "d3-trimers-cno_scalene-P6",
                     "d3-partial_pbc-carbon_wire-P1", "d4-molecules-water-Q1", "d4-molecules-water_dimer-Q2",
                     "d4-trimers-cno_scalene-Q6", "d4-ions-ammonium-Q2", "d4-periodic-skewed_triclinic_unwrapped-Q1",
                     "d4-eeq_stress-hydrogen_cluster_indefinite-Q1"):
            cases[f"test_native_and_resident_match_pinned_dispersion_oracles[hip-{case}]"] = "test_dispersion_cuda"
        for model in ("d3", "d4"):
            for test in ("explicit_neighbor_invalidation_preserves_skin_capacity_and_outputs",
                         "changing_cell_cache_matches_forced_rebuild_and_survives_output_changes",
                         "context_can_alternate_streams_with_pending_output_consumers",
                         "index_gather_scatter_and_accumulation_preserve_other_systems",
                         "nonfinite_device_geometry_rejected_without_poisoning_context",
                         "host_metadata_validation_and_device_context_reuse", "resident_empty_system_has_zero_outputs"):
                cases[f"test_{test}[hip-{model}]"] = "test_dispersion_cuda"
            for flags in ("False-False-False", "True-True-True"):
                cases[f"test_optional_device_outputs_and_nondefault_stream[hip-{flags}-{model}]"] = "test_dispersion_cuda"
        cases["test_d4_resident_partial_periodicity_matches_the_host[hip]"] = "test_dispersion_cuda"
    return cases


def suite_cases(suites):
    """Required pytest IDs by feature. A skip with a reason still fails a requested suite."""
    if unknown := set(suites) - set(SUITES):
        raise ValueError(f"unknown HIP suites: {sorted(unknown)}")
    cases = {}

    def include(module, test, params=()):
        for param in params or [None]:
            name = f"test_{test}" + (f"[{param}]" if param is not None else "")
            cases[name] = f"test_hip_{module}"

    precisions = ("fp64", "fp32")
    modes = [f"{r}-{p}" for r in ("exact", "spline") for p in precisions]
    core_modes = ("exact-fp64", "spline-fp32")
    if "inference" in suites:
        include("runtime", "hip_device_discovery")
        include("inference", "host_batch_budget_preserves_native_results", [f"embedding-{m}" for m in core_modes])
        include("inference", "grouped_retry_restores_native_outputs_and_features", ["embedding-spline-fp32"])
        include("inference", "optional_outputs_and_host_apis", ("False-False-exact-fp64", "True-True-spline-fp32"))
        include("inference", "forces_and_stress_are_energy_derivatives", ("exact", "spline"))
        include("inference", "zero_edges_empty_graphs_and_rejected_rebuild_recovery", precisions)
        include("inference", "owned_host_topology_live_geometry_features_and_recovery", ("spline-fp64", "spline-fp32"))
        include("inference", "invalid_geometry_is_rejected_synchronously",
                ("coincident", "nonfinite_position", "nonfinite_shift"))
        include("inference", "native_binding_rejects_invalid_in_place_outputs", ["HipEngine"])
        for method in ("hip_small_linear", "hip_wave_sender", "hip_reduction_shapes"):
            include("inference", method, modes)
        include("inference", "hip_sender_chunks",
                [f"{kind}-{m}" for kind in ("block", "wave") for m in ("fp64-exact", "fp32-spline")])
        include("displacements", "native_hip_vibrations_match_cpu_modes_and_rebatching", core_modes)
        include("phonons", "native_hip_phonons_match_cpu_bands_dos_and_acoustic_rule", core_modes)
    if "tiling" in suites:
        include("checkpoint", "checkpoint_all_variants_outputs_repeats_and_release", core_modes)
        include("checkpoint", "checkpoint_optional_outputs_and_controls",
                ("False-False-True-exact-fp64", "True-True-True-spline-fp32"))
        include("checkpoint", "checkpoint_reduces_live_and_allocated_arena", ["spline-fp32"])
        include("checkpoint", "tile_replay_inputs", [f"{v}-{m}" for v in ("three_layers", "embedding_density", "att")
                                                      for m in ("fp64-exact", "fp32-spline")])
        include("checkpoint", "tiled_geometry_and_cutoff", ("fp64-spline", "fp32-exact"))
        include("checkpoint", "hip_tiled_system_virial_limit", [f"{s}-{p}" for s in (1, 64, 65) for p in precisions])
        include("checkpoint", "hip_reservation_exhaustion_and_recovery")
        include("checkpoint", "mapped_host_offload", [f"{i}-{p}" for i in (0, 1) for p in precisions])
        include("checkpoint", "host_keep_full_partial_replay_and_offload", precisions)
    if "dispersion" in suites:
        cases.update(dispersion_cases(full=True))
    if "device-graph" in suites:  # Sorting and checking topology is separate from replaying commands.
        include("inference", "device_graph_sort_and_reuse", modes)
        include("inference", "device_graph_prepared_shift_widths", precisions)
    if "neighbors" in suites:
        include("regen", "regen_measurement_on_amd", ("stored", "attached", "counts"))
        include("rebuild", "handoff_on_real_caller_stream")
        include("neighbors", "mixed_systems_and_owned_buffers", ("0.4", "1.7", "3.7"))
        include("neighbors", "cutoff_and_invalid_geometry_recovery")
        include("neighbors", "measured_search_and_rebuild_counts", ("resident", "rebuild", "reuse"))
        include("counts", "regeneration_on_amd", [f"{rows}-{p}" for rows in (0, 8) for p in precisions])
    if "resident" in suites:
        include("runtime", "backend_before_torch_shares_one_hip_runtime")
        include("autograd", "weighted_resident_vjp_finite_difference_and_stream_lifetime",
                ("exact-fp64", "spline-fp32"))
        include("polar", "hip_polar_caller_stream", precisions)
        include("halo", "halo_setup_and_callback_recovery")
        include("halo", "explicit_ghosts", [f"{rows}-{p}" for rows in (0, 32) for p in precisions])
        include("halo", "spline_sender_halo_with_offload", precisions)
        include("pimd", "energies_forces_and_strains",
                [f"hip-{budget}-{centroid}" for budget in (None, 4) for centroid in (False, True)])
        include("pimd", "restart_and_microbatches", ("hip-beads", "hip-modes", "hip-barostat", "hip-restraint"))
    if "simulation" in suites:
        include("drivers", "motion_and_batch_invariance", ("hip-nve", "hip-langevin", "hip-bussi", "hip-npt"))
        include("drivers", "continuation_and_constraints", ["hip"])
        include("drivers", "relaxation", ("hip-fire-fixed", "hip-lbfgs-cell"))
        include("md_graph", "chunks_replay_and_scalar_steps",
                ("hip-nve", "hip-bussi", "hip-langevin-torch", "hip-npt", "hip-andersen", "hip-gjf", "hip-vec",
                 "hip-melchionna", "hip-gle"))
        include("md_graph", "rebuild_rollback_and_batch_changes", ["hip"])
        include("md_graph", "eager_steps_obey_hip_switches_and_constraints", ["hip"])
        include("md_graph", "native_step_dispatch", ("hip-nve", "hip-torch-com", "hip-torch", "hip-hash", "hip-bussi"))
        include("md_graph", "native_hip_nve_controls")
    if "graphs" in suites:
        include("experimental_graph", "experimental_graph_staging_replay_and_invalidation", modes)
        include("experimental_graph", "direct_io_pointer_replacement_and_node_energy_fallback", modes)
    if "hiprtc" in suites:
        include("inference", "experimental_generated_add", precisions)
        include("inference", "experimental_add_unavailable_provider_uses_generic")
        include("inference", "experimental_generated_symcon", [f"{n}-{p}" for n in (1, 2) for p in precisions])
        include("inference", "experimental_symcon_generic_fallback", ("provider", "limit"))
        include("inference", "generated_convolution_fallback", ("missing_compiler", "part_limits"))
        include("inference", "generated_convolution_modes", modes)
        include("inference", "generated_convolution_locations", modes)
        include("inference", "reverse_convolution_gradients", modes)
        include("inference", "buffered_convolution_gradients",
                [f"{v}-{p}" for v in ("residual-spline", "residual-exact", "att-exact") for p in precisions])
    if "multi-gpu" in suites:
        include("multi_gpu", "multi_gpu_host_inference", ["embedding-spline-fp32"])
    if "torchsim" in suites:
        include("torchsim", "torchsim_on_amd", precisions)
        for workflow in ("npt", "cell-filter"):
            cases[f"test_autobatched_changing_cells_match_fresh_graphs[{workflow}-hip]"] = "test_torchsim_skin"
    if "domains" in suites:
        include("domain_runs", "hip_domain_runs", ["True"])
        include("domains", "hip_domains_on_rocm", [2])
    if "domains-8" in suites:
        include("domains", "hip_domains_on_rocm", [8])
    if "ipi" in suites:
        cases["test_turbomace_ipi_client_serves_the_model_energy[hip:0]"] = "test_pimd_ipi"
    if "torchsim-water" in suites:
        for workflow in ("npt", "cell-filter"):
            cases[f"test_trained_water_autobatched_runs_match_fresh_graphs[{workflow}-hip]"] = "test_torchsim_skin"
    for suite, mode in MPI_PLUGINS.items():
        if suite in suites:
            for policy in ("gpu_aware yes-on-requires host-staged MPI", "gpu_aware no-off-requires newton pair on"):
                cases[f"test_hip_rejections[{policy}-{mode}]"] = "test_lammps_hip"
            for ranks in (1, 2):
                for prec in precisions:
                    cases[f"test_hip_lammps[{mode}-{ranks}-{prec}]"] = "test_lammps_hip"
    return cases


def cpu_reference(report):
    """Both fp64 tests must have used the same CPU binary, including when a forced ISA fell back."""
    references = []
    for mode in ("exact", "spline"):
        name = f"turbomace.hip.cpu_reference.{mode}"
        entries = report.findall(f".//property[@name='{name}']")
        if len(entries) != 1:
            raise ValueError(f"expected one CPU reference for {mode}")
        references.append(json.loads(entries[0].get("value", "")))
    cpu, other = references
    if cpu != other:
        raise ValueError("different CPU references for exact and spline comparisons")
    if (not cpu["file"] or not cpu["isa"] or not re.fullmatch("[0-9a-f]{64}", cpu["sha256"])):
        raise ValueError("incomplete CPU reference")
    return cpu


def radial_ids(tables, mode):
    """The radial output slots must match. Table sizes may differ between CPU and HIP."""
    slots = set()
    if not isinstance(tables, dict) or not tables:
        raise ValueError("missing radial memory report")
    for label, size in tables.items():
        prefix, slot, method = label.split()
        valid = (size == 0 and method == "exact" if mode == "exact"
                 else size > 0 and method in {"cubic", "bspline", "quintic", "xtable"})
        if prefix != "radial" or not slot.isdecimal() or int(slot) in slots or type(size) is not int or not valid:
            raise ValueError(f"invalid {mode} radial entry {label!r} with {size} bytes")
        slots.add(int(slot))
    return slots


def consistent_error(error, ndim, *, shape=None, limit=1e-9):
    """Recompute the signed pair's discrepancy after the round trip through JSON and JUnit."""
    index = error["index"]
    if not isinstance(index, list) or len(index) != ndim or any(type(i) is not int or i < 0 for i in index):
        return False
    if shape is None:  # Cartesian component(s) after the system or atom number
        shape = (None,) + (3,) * (ndim - 1)
    if any(size is not None and i >= size for i, size in zip(index, shape)):
        return False
    values = [error[k] for k in ("cpu", "hip", "scale", "absolute", "scaled")]
    if not all(type(v) in (float, int) and math.isfinite(v) for v in values):
        return False
    cpu, hip, scale, absolute, scaled = values
    return (scale >= max(1., abs(cpu)) and absolute == abs(hip - cpu)
            and scaled == absolute / scale and scaled <= limit)


def fp64_results(report):
    """Collect CPU comparisons even when a hardware test failed part way through the model matrix."""
    rows = {"exact": [], "spline": []}
    cases = None
    for prop in report.iter("property"):
        key = prop.get("name", "")
        if not key.startswith("turbomace.hip.fp64."):
            continue
        mode = key.removeprefix("turbomace.hip.fp64.")
        data = json.loads(prop.get("value", ""))
        if mode == "cases":
            if cases is not None:
                raise ValueError("duplicate fp64 model list")
            cases = data
        else:
            rows[mode].append(data)
    if not cases or ["nonlinear", None] not in cases:
        raise ValueError("missing fp64 model list or nonlinear control")
    expected = {tuple(case) for case in cases}
    complete = len(expected) == len(cases)
    for mode, values in rows.items():
        seen = {(item["variant"], item["head"]) for item in values}
        if len(values) != len(expected) or seen != expected:
            complete = False
        for item in values:
            tables = item["radial_bytes"]
            if radial_ids(tables["cpu"], mode) != radial_ids(tables["hip"], mode):
                complete = False
            if item["limit"] != 1e-9:
                complete = False
            for ndim, key in enumerate(("energy", "forces", "stress"), 1):
                if not consistent_error(item["errors"][key], ndim):
                    complete = False
    return rows, complete


def lammps_results(report, rows, required):
    """Account for every rank of each requested nine-step, 216-atom motion check."""
    prefix = "turbomace.hip.lammps."
    for prop in report.iter("property"):
        key = prop.get("name", "")
        if key.startswith(prefix):
            name = key.removeprefix(prefix)
            if name in rows:
                raise ValueError(f"duplicate LAMMPS measurements for {name}")
            rows[name] = json.loads(prop.get("value", ""))
    if rows.keys() != {key for key in required if key.startswith("test_hip_lammps[")}:
        raise ValueError("missing or unexpected LAMMPS measurements")
    for name, row in rows.items():
        mode, rank_count, precision = name.split("[")[1][:-1].split("-")
        ranks = int(rank_count)
        profiles, grid = row["rank_profiles"], row["mpi_grid"]
        if (row["precision"] != precision or row["atoms"] != 216 or not isinstance(grid, list) or len(grid) != 3
                or not all(type(i) is int and i > 0 for i in grid) or math.prod(grid) != ranks
                or not isinstance(profiles, list) or len(profiles) != ranks):
            raise ValueError(f"inconsistent LAMMPS layout for {name}")
        exchange = ("KOKKOS " if mode == "KK_HIP" else "") + "host-staged MPI exchange"
        if row["pair_style"] != f"HIP device {profiles[0]['device']} on rank 0, {exchange}":
            raise ValueError(f"inconsistent LAMMPS backend for {name}")
        if sum(p["owned"] for p in profiles) != row["atoms"] or len({p["calls"] for p in profiles}) != 1:
            raise ValueError(f"inconsistent LAMMPS ownership or calls for {name}")
        for rank, p in enumerate(profiles):
            if (not isinstance(p, dict) or any(type(x) is not int or x < 0 for x in p.values())
                    or p["rank"] != rank or p["device"] < 0 or p["calls"] < 10 or not 2 <= p["builds"] <= p["calls"]
                    or not p["owned"] or not p["ghosts"] or not p["edges"]
                    or not p["peak_device_buffer_bytes"] or not p["peak_rss_bytes"]
                    or bool(p["mpi_staged_bytes"]) != (ranks == 2) or bool(p["pinned_bytes"]) != (ranks == 2)):
                raise ValueError(f"invalid LAMMPS profile for {name} on rank {rank}")


def device_graph_results(report, rows, require_scan):
    """Require one native device build check per changed graph, including the prepared inputs."""
    prefix = "turbomace.hip.device_graph."
    for prop in report.iter("property"):
        key = prop.get("name", "")
        if key.startswith(prefix):
            name = key.removeprefix(prefix)
            if name in rows:
                raise ValueError(f"duplicate device graph measurements for {name}")
            rows[name] = json.loads(prop.get("value", ""))
    if rows.keys() != suite_cases(["device-graph"]).keys():
        raise ValueError("missing or unexpected device graph measurements")
    for name, row in rows.items():
        # A full build and a preparation at each of four widths, or two edge orders with one reuse.
        prepared = name.startswith("test_device_graph_prepared_shift_widths[")
        count = 8 if prepared else 2
        if (not isinstance(row, dict) or any(type(v) is not int or v < 0 for v in row.values())
                or row["hip_device_graph_builds"] != count or row["hip_device_graph_verified"] != count
                or row["hip_device_graph_rejected"] or row["hip_host_graph_builds"]
                or row["hip_sort_workspace_max_bytes"] < int(not prepared)
                or row["hip_scan_workspace_max_bytes"] < int(require_scan and not prepared)):
            raise ValueError(f"invalid device graph counters for {name}")


def _replay_measurements(name, rows):
    """Read the same two graphs under each independent replay and retention policy."""
    policies = ((0, False, 0), (0, True, 0), (8, False, 0), (64, False, 0),
                (64, True, 0), (1 << 20, False, 0), (0, False, 1))
    if not isinstance(rows, list) or len(rows) != 2 * len(policies):
        raise ValueError(f"incomplete replay sweep for {name}")
    edges = set()
    for offset, version in enumerate((7, 8)):
        start = offset * len(policies)
        batch = rows[start:start + len(policies)]
        ref = batch[0]
        if not isinstance(ref, dict) or not ref["edges"] or ref["tile_kept_value_bytes"]:
            raise ValueError(f"missing full replay reference for {name}")
        edges.add(ref["edges"])
        for r, (cols, rec, keep) in zip(batch, policies):
            if (not isinstance(r, dict) or r["recompute"] is not rec
                    or any(type(v) is not int or v < 0 for k, v in r.items() if k != "recompute")
                    or (r["version"], r["columns"], r["keep"]) != (version, cols, keep)
                    or r["atoms"] != 22 or r["tile_rows_active"] != 7 or r["edges"] != ref["edges"]
                    or not r["tile_layer_count"] or r["tile_layer_count"] != ref["tile_layer_count"]
                    or r["tile_keep_fallbacks"] or r["tile_keep_mask"] != (0xffffffff if keep else 0)
                    or not 0 < r["node_arena_used"] <= r["node_values"] or not r["tile_arena"]
                    or r["tile_replay_ops"] > ref["tile_replay_ops"]
                    or r["tile_kept_value_bytes"] % (r["atoms"] * (4 if "fp32" in name else 8))
                    or (not rec and r["tile_input_replay_ops"])
                    or ("three_layers" in name and rec and not r["tile_input_replay_ops"])
                    or ((keep or cols == 1 << 20) and r["tile_replay_ops"])):
                raise ValueError(f"invalid replay measurements for {name}")
        if (batch[-2]["tile_kept_value_bytes"] != batch[-1]["tile_kept_value_bytes"]
                or ("three_layers" in name and not batch[-1]["tile_kept_value_bytes"])):
            raise ValueError(f"inconsistent full retention for {name}")
        for r in batch:
            r["replay_ops_saved_per_tile"] = ref["tile_replay_ops"] - r["tile_replay_ops"]
            r["node_arena_delta_bytes"] = r["node_arena_used"] - ref["node_arena_used"]
    if len(edges) != 2:
        raise ValueError(f"unchanged topology for {name}")


def _virial_measurements(name, rows):
    """Virial capacity includes allocator headroom and any system sums retained across mode changes."""
    modes = ((1, 0), (0, 0), (-1, 0), (-1, 1), (1, 1))
    if not isinstance(rows, list) or len(rows) != len(modes):
        raise ValueError(f"incomplete virial sweep for {name}")
    count, precision = name.split("[")[1][:-1].split("-")
    systems = int(count)
    atoms = {1: 16, 64: 204, 65: 208}[systems]
    for r, (mode, lazy) in zip(rows, modes):
        per_system = systems <= 64 and (mode == 0 or mode == -1 and lazy == 1)
        if (not isinstance(r, dict)
                or any(type(r[k]) is not int for k in ("atoms", "systems", "mode", "lazy", "tile_rows", "per_system",
                                                        "capacity"))
                or (r["atoms"], r["systems"], r["mode"], r["lazy"]) != (atoms, systems, mode, lazy)
                or r["tile_rows"] != 7 or r["per_system"] != int(per_system)
                or r["capacity"] < 72 * (7 + systems if per_system else atoms)
                or (per_system and r["capacity"] >= rows[0]["capacity"])
                or not all(type(r[k]) in (float, int) and math.isfinite(r[k]) for k in ("stress_max", "stress_scaled"))
                or not 0 <= r["stress_scaled"] <= r["stress_max"]
                or r["stress_scaled"] > (1.e-11 if precision == "fp64" else 1.e-6)):
            raise ValueError(f"invalid virial measurements for {name}")
        r["capacity_saved"] = rows[0]["capacity"] - r["capacity"]


def tiling_results(report, rows):
    prefix = "turbomace.hip.tiling."
    for prop in report.iter("property"):
        key = prop.get("name", "")
        if key.startswith(prefix):
            name = key.removeprefix(prefix)
            if name in rows:
                raise ValueError(f"duplicate tiling measurements for {name}")
            rows[name] = json.loads(prop.get("value", ""))
    expected = {k for k in suite_cases(["tiling"]) if k.startswith(("test_tile_replay_inputs[",
                                                                  "test_hip_tiled_system_virial_limit["))}
    if rows.keys() != expected:
        raise ValueError("missing or unexpected tiling measurements")
    for name, values in rows.items():
        if name.startswith("test_tile_replay_inputs["):
            _replay_measurements(name, values)
        else:
            _virial_measurements(name, values)


def polar_results(report, rows, digest):
    """Check six full-output calls per model and precision. Preserve failed measurements for diagnosis."""
    # The two bulk cells have the same size and different charges. See support.polar_cases.
    counts = [16, 4, 8, 16, 2]
    bulk = [True] * 3
    pbc = [bulk, [False] * 3, [True, True, False], bulk, bulk]
    charges = [1., -1., 0., 2., 0.]
    groups = [([n], [flags], [q]) for n, flags, q in zip(counts, pbc, charges)] + [(counts, pbc, charges)]
    for kind in ("synthetic", "trained"):
        for precision in ("fp64", "fp32"):
            name = f"{kind}-{precision}"
            entries = report.findall(f".//property[@name='turbomace.hip.polar.{name}']")
            rows[name] = [json.loads(prop.get("value", "")) for prop in entries]
    for kind in ("synthetic", "trained"):
        model = None
        for precision in ("fp64", "fp32"):
            name = f"{kind}-{precision}"
            e, f, q = (1e-10, 1e-9, 1e-10) if precision == "fp64" else (2e-5, 2e-4, 5e-5)
            spin = q if precision == "fp64" else 4 * q
            for item, (atoms, flags, totals) in zip(rows[name], groups):
                if (item["atoms"] != atoms or item["pbc"] != flags
                        or item["total_charges"] != totals or any(type(q) is not float for q in item["total_charges"])
                        or any(type(n) is not int for n in item["atoms"])
                        or any(type(flag) is not bool for axes in item["pbc"] for flag in axes)):
                    raise ValueError(f"unexpected POLAR inputs for {name}")
                info = item["model"]
                if model is None:
                    model = info
                for field in ("interactions", "elements"):
                    if type(info[field]) is not int or info[field] <= 0:
                        raise ValueError(f"invalid POLAR {field} for {name}")
                if info != model or info["sha256"] != (digest if kind == "trained" else None):
                    raise ValueError(f"mismatched POLAR model for {name}")
                n, b = sum(atoms), len(atoms)
                outputs = dict(energy=((b,), e), node_energy=((n,), f), forces=((n, 3), f),
                               stress=((b, 3, 3), e), charges=((n,), q), dipoles=((n, 3), q),
                               dipole=((b, 3), q), spins=((n,), spin), spin_charge_density=((n, 2, 4), spin))
                for key, (shape, limit) in outputs.items():
                    error = item["errors"][key]
                    if error["limit"] != limit or not consistent_error(error, len(shape), shape=shape, limit=limit):
                        raise ValueError(f"invalid or out-of-tolerance POLAR {key} for {name} with {atoms} atoms")
            if len(rows[name]) != len(groups):
                raise ValueError(f"expected {len(groups)} POLAR comparisons for {name}")


def required_cases(suites, *, dispersion, polar):
    modules = suite_cases(suites)
    for precision in ("fp64", "fp32"):
        for radial in ("exact", "spline"):
            modules[f"test_all_variants_against_cpu_and_oracle[{radial}-{precision}]"] = "test_hip_inference"
            modules[f"test_subgroup_workspace_lifetime[{radial}-{precision}]"] = "test_hip_runtime"
    if dispersion and "dispersion" not in suites:
        modules.update(dispersion_cases(full=False))
    if polar:
        for kind in ("synthetic", "trained"):
            for precision in ("fp64", "fp32"):
                modules[f"test_hip_polar[{kind}-{precision}]"] = "test_hip_polar"
    return modules


def pytest_selection(suites, *, dispersion, polar, only_required):
    """Use pytest node IDs to limit an allocation to its required checks, including the core."""
    def nodes(modules):
        return sorted(f"tests/{TEST_DIRS.get(module, 'backends/hip')}/{module}.py::{name}"
                      for name, module in modules.items())

    if only_required:
        return nodes(required_cases(suites, dispersion=dispersion, polar=polar))
    paths = ["tests/backends/hip"]
    if dispersion:
        paths.extend(["tests/dispersion/test_dispersion_cuda.py", "tests/bench/test_hip_dispersion_bench.py"])
    if "neighbors" in suites:
        paths.extend(["tests/bench/test_hip_regen.py", "tests/bench/test_hip_rebuild.py"])
    if "torchsim" in suites:
        paths.append("tests/qualification/test_torchsim_skin.py::test_autobatched_changing_cells_match_fresh_graphs")
    # Use exact IDs even in broad runs. A two-device test file can also contain an eight-device job.
    paths.extend(nodes(suite_cases(set(suites).intersection(EXTERNAL_SUITES))))
    return paths


def qualification_results(path: Path, pytest_status: int, *, polar_sha256=None, dispersion=False,
                          suites=(), require_scan=False) -> dict:
    """Read pytest's JUnit results. Every variant in both radial modes must pass in both precisions."""
    counts = dict(passed=0, skipped=0, failure=0, error=0)
    modules = required_cases(suites, dispersion=dispersion, polar=polar_sha256 is not None)
    required = dict.fromkeys(modules, "missing")
    skips = []
    try:
        report = ElementTree.parse(path)
    except (OSError, ElementTree.ParseError) as exc:
        return {"report_error": f"Could not read pytest JUnit report: {exc}", "exit_code": pytest_status or 1}
    for case in report.iter("testcase"):
        outcome = next((tag for tag in ("error", "failure", "skipped") if case.find(tag) is not None), "passed")
        counts[outcome] += 1
        name = case.get("name")
        if outcome == "skipped":
            skip = case.find("skipped")
            reason = (skip.get("message") or skip.text or "").strip()
            skips.append({"module": case.get("classname"), "case": name, "reason": reason})
        if name in required and case.get("classname", "").split(".")[-1] == modules[name]:
            required[name] = outcome if required[name] == "missing" else "duplicate"
    complete = (all(outcome == "passed" for outcome in required.values())
                and not counts["failure"] and not counts["error"] and all(s["reason"] for s in skips))
    result = {"counts": counts, "required_cases": required, "skipped_cases": skips}
    try:
        result["fp64_comparisons"], comparisons_ok = fp64_results(report)
        result["cpu_reference"] = cpu_reference(report)
        if not comparisons_ok:
            result["report_error"] = "Incomplete, inconsistent or out-of-tolerance fp64 comparisons"
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        result["report_error"] = f"Invalid fp64 comparisons: {exc}"
    if polar_sha256 is not None:
        result["polar_comparisons"] = {}
        try:
            polar_results(report, result["polar_comparisons"], polar_sha256)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            prior = result.get("report_error", "")
            result["report_error"] = f"{prior} Invalid POLAR comparisons: {exc}".strip()
    if "device-graph" in suites:
        result["device_graph"] = {}
        try:
            device_graph_results(report, result["device_graph"], require_scan)
        except (KeyError, TypeError, ValueError) as exc:
            prior = result.get("report_error", "")
            result["report_error"] = f"{prior} Invalid device graph measurements: {exc}".strip()
    if "tiling" in suites:
        result["tiling"] = {}
        try:
            tiling_results(report, result["tiling"])
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            prior = result.get("report_error", "")
            result["report_error"] = f"{prior} Invalid tiling measurements: {exc}".strip()
    if set(suites).intersection(MPI_PLUGINS):
        result["lammps"] = {}
        try:
            lammps_results(report, result["lammps"], required)
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            prior = result.get("report_error", "")
            result["report_error"] = f"{prior} Invalid LAMMPS measurements: {exc}".strip()
    result["exit_code"] = pytest_status or int(not complete or "report_error" in result)
    return result


def write_record(path, record):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def allocation_inputs(suites, env):
    """Resolve explicitly requested external inputs before the first test changes directory."""
    files = {}
    extra = {}

    def require_file(key, *, executable=False):
        path = Path(env.get(key, "")).absolute()
        if not path.is_file() or (executable and not os.access(path, os.X_OK)):
            kind = "executable" if executable else "file"
            raise RuntimeError(f"set {key} to an existing {kind}")
        env[key] = str(path)
        files[key] = {"file": path.name, "sha256": digest(path)}

    if "ipi" in suites:
        require_file("TM_IPI", executable=True)
        require_file("TM_PIMD_MODEL")
    if "torchsim-water" in suites:
        require_file("TM_TORCHSIM_QUAL_MODEL")
    for suite, default in (("torchsim", 6), ("torchsim-water", 200)):
        if suite in suites:
            value = env.get("TM_TORCHSIM_QUAL_STEPS", str(default))
            if not re.fullmatch(r"[0-9]+", value) or int(value) < 1:
                raise RuntimeError("TM_TORCHSIM_QUAL_STEPS must be a positive integer")
            extra.setdefault("torchsim_steps", {})[suite] = int(value)

    for suite, mode in MPI_PLUGINS.items():
        if suite not in suites:
            continue
        prefix = f"TM_LAMMPS_{mode}"
        require_file(prefix + "_PLUGIN")
        key = prefix + "_RUN"
        launch = env.get(key, "")
        try:
            one, two = (shlex.split(launch.format(n=n)) for n in (1, 2))
        except (ValueError, KeyError, IndexError, AttributeError) as exc:
            raise RuntimeError(f"invalid {key} template") from exc
        if not one or not two or one == two:
            raise RuntimeError(f"set {key} to a launch template with {{n}} for the rank count")
        # Launcher arguments can contain credentials. Only retain a digest for comparisons.
        extra.setdefault("launcher_sha256", {})[key] = hashlib.sha256(launch.encode()).hexdigest()
    if files:
        extra["files"] = files
    return extra


def check_suites(suites, devices, hip, env, record):
    """Check prerequisites without enabling experimental paths implicitly."""
    two_devices = {"multi-gpu", "domains", *MPI_PLUGINS}
    count = 8 if "domains-8" in suites else 2 if two_devices.intersection(suites) else 1
    if count > 1 and len(devices) < count:
        needed = "eight" if count == 8 else "two"
        raise RuntimeError(f"the requested suites require {needed} visible AMD devices on one host")
    for device in range(1, count):
        hip.check_device(device)
    if inputs := allocation_inputs(suites, env):
        record["allocation_inputs"] = inputs
    if "device-graph" in suites:
        keys = ("TM_HIP_DEVICE_GRAPH_EDGES", "TM_HIP_DEVICE_GRAPH_CHECK", "TM_GRAPH_SCRATCH", "TM_SORTED_OFFSETS")
        record["device_graph_settings"] = {key: env.get(key) for key in keys}
        if env.get("TM_HIP_DEVICE_GRAPH_EDGES") != "1" or env.get("TM_HIP_DEVICE_GRAPH_CHECK") != "1":
            raise RuntimeError("device-graph requires TM_HIP_DEVICE_GRAPH_EDGES=1 and TM_HIP_DEVICE_GRAPH_CHECK=1")
    if "graphs" in suites and (env.get("TM_HIP_EXPERIMENTAL_GRAPH") != "1" or env.get("TM_GRAPH") == "0"):
        raise RuntimeError("graphs requires TM_HIP_EXPERIMENTAL_GRAPH=1 and TM_GRAPH enabled")
    if "hiprtc" in suites:
        provider = Path(env.get("TM_HIP_RTC_LIBRARY", ""))
        if not provider.is_absolute() or not provider.is_file():
            raise RuntimeError("hiprtc requires an absolute TM_HIP_RTC_LIBRARY path to the compiler library")
        record["hiprtc"] = {"file": str(provider), "sha256": digest(provider)}
    if "dispersion" in suites and not record["build"].get("has_experimental_dispersion", False):
        raise RuntimeError("dispersion requires a native HIP dispersion build")
    tensor_suites = ("graphs", "resident", "simulation", "torchsim", "device-graph", "neighbors", "dispersion",
                     "domains", "domains-8", "torchsim-water")
    if set(suites).intersection(tensor_suites):
        torch = importlib.import_module("torch")
        if not torch.version.hip or not torch.cuda.is_available():
            raise RuntimeError("the requested suites need ROCm PyTorch with an AMD device")
        record["torch"] = {"version": str(torch.__version__), "hip": torch.version.hip}
        if {"domains", "domains-8"}.intersection(suites) and torch.cuda.device_count() < count:
            raise RuntimeError(f"the requested domains need {count} AMD devices visible to ROCm PyTorch")
    if {"torchsim", "torchsim-water"}.intersection(suites):
        importlib.import_module("torch_sim")


def qualify(args, record, report, lock):
    record["git_head"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    record["git_status"] = subprocess.check_output(["git", "status", "--short"], text=True)
    from turbomace._hip_backend import load_backend

    hip = load_backend()  # share ROCm PyTorch's runtime before the native device query
    record["build"] = hip.build_info()
    image = Path(hip.__file__) if getattr(hip, "__file__", None) else None
    if image is not None:
        record["extension"] = {"file": image.name, "sha256": digest(image)}
    record["runtime_version"] = hip.runtime_version()
    devices = record["devices"] = []
    for index in range(hip.device_count()):
        devices.append(hip.device_info(index))
        if index == 0:
            record["qualification_device"] = devices[0]
    if not devices:
        raise RuntimeError("no AMD device is visible; run inside a GPU allocation")
    qualification_device = devices[0]  # The required inference tests load device="hip".
    if args.expected_gfx is not None:
        actual = qualification_device["architecture"]
        architecture, *features = actual.split(":")
        expected, *required_features = args.expected_gfx.split(":")
        if architecture != expected or not set(required_features).issubset(features):
            raise RuntimeError(f"Expected {args.expected_gfx}, but the required inference tests use "
                               f"logical HIP device 0 ({actual})")
    if args.expected_wave_size is not None and qualification_device.get("wave_size") != args.expected_wave_size:
        raise RuntimeError(f"Expected wave size {args.expected_wave_size}, but logical HIP device 0 reports "
                           f"{qualification_device.get('wave_size')}")
    # A visible device need not have a compatible image in this wheel.
    hip.check_device(0)
    record["kernel_image_resolved"] = True
    # Require the export API and numerical oracle before accepting a pytest result.
    for module in ("pytest", "torch", "mace.modules", "e3nn", "ase"):
        importlib.import_module(module)
    env = os.environ.copy()
    check_suites(args.require, devices, hip, env, record)
    if args.polar_model:
        path = args.polar_model.resolve(strict=True)
        env["TM_HIP_POLAR_MODEL"] = str(path)
        record["polar_model"] = {"file": path.name, "sha256": digest(path)}
        record["polar_radial"] = "exact"
    print(json.dumps(record, indent=2), flush=True)
    junit = args.output / "pytest.xml"
    dispersion = record["build"].get("has_experimental_dispersion", False)
    selection = pytest_selection(args.require, dispersion=dispersion, polar=args.polar_model is not None,
                                 only_required=args.only_required)
    command = [sys.executable, "-m", "pytest", "-q", "-ra", "-m", "hip", f"--junitxml={junit}", *selection]
    record["command"] = command
    write_record(report, record)
    log = args.output / "pytest.log"
    print(f"Running AMD acceptance; output: {log}", flush=True)
    with log.open("w") as output:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   pass_fds=(lock.fileno(),), env=env)
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            output.write(line)
        status = process.wait()
    record["pytest_exit_code"] = status
    record.update(qualification_results(junit, status, polar_sha256=record.get("polar_model", {}).get("sha256"),
                                        dispersion=dispersion, suites=args.require,
                                        require_scan=env.get("TM_SORTED_OFFSETS") == "0"))
    for key, entry in record.get("allocation_inputs", {}).get("files", {}).items():
        if digest(Path(env[key])) != entry["sha256"]:
            raise ValueError(f"{key} changed during qualification")
    if "hiprtc" in record and digest(Path(record["hiprtc"]["file"])) != record["hiprtc"]["sha256"]:
        raise ValueError("HIPRTC library changed during qualification")
    if image is not None and digest(image) != record["extension"]["sha256"]:
        raise ValueError("HIP extension changed during qualification")
    if args.polar_model and digest(path) != record["polar_model"]["sha256"]:
        raise ValueError("POLAR model changed during qualification")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("build/hip-validation"))
    parser.add_argument("--expected-gfx", help="require this architecture and any colon-separated features "
                        "on logical device 0 (e.g. gfx90a:xnack-)")
    parser.add_argument("--expected-wave-size", type=int, choices=(32, 64),
                        help="require this wave size on logical HIP device 0")
    parser.add_argument("--polar-model", type=Path, default=os.environ.get("TM_HIP_POLAR_MODEL"),
                        help="require MACE-POLAR synthetic and trained cases with this .tmace file")
    parser.add_argument("--require", nargs="+", choices=SUITES, action="extend", default=[],
                        help="require every case of these additional suites to pass, including optional paths")
    parser.add_argument("--only-required", action="store_true",
                        help="run just the mandatory core, build-dependent checks and explicitly requested cases")
    args = parser.parse_args()
    if args.polar_model:
        args.polar_model = args.polar_model.absolute()
    root = Path(__file__).resolve().parents[2]
    os.chdir(root)
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(variable, "1")
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    args.output.mkdir(parents=True, exist_ok=True)
    report = args.output / "environment.json"
    with (args.output / ".validation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"AMD qualification already running in {args.output}", file=sys.stderr)
            return 1
        record = dict(status="running", started=datetime.now(timezone.utc).isoformat(), expected_gfx=args.expected_gfx,
                      expected_wave_size=args.expected_wave_size, required_suites=sorted(set(args.require)),
                      only_required=args.only_required, python=sys.version, platform=platform.platform())
        write_record(report, record)
        try:
            for filename in ("pytest.xml", "pytest.log"):
                (args.output / filename).unlink(missing_ok=True)
            qualify(args, record, report, lock)
        except (Exception, KeyboardInterrupt) as exc:
            record.update(report_error=f"{type(exc).__name__}: {exc}",
                          exit_code=130 if isinstance(exc, KeyboardInterrupt) else 1)
        record.update(status="passed" if record["exit_code"] == 0 else "failed",
                      finished=datetime.now(timezone.utc).isoformat())
        write_record(report, record)
    if "report_error" in record:
        print(record["report_error"], file=sys.stderr)
    for case, outcome in record.get("required_cases", {}).items():
        if outcome != "passed":
            print(f"Required HIP qualification {outcome}: {case}", file=sys.stderr)
    return record["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
