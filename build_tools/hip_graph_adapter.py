"""Experimental HIP capture boundary using canonical TurboMACE staging code.

The GPU algorithms remain canonical CUDA inputs. Every extracted section has a
unique checked anchor; a changed staging contract requires adaptation review.
"""


def _section(source, begin, end):
    if source.count(begin) != 1 or source.count(end) != 1:
        raise ValueError("HIP graph staging anchors changed")
    return source[source.index(begin):source.index(end)]


def graph_pipeline(source):
    allocation = _section(source, "  E.st_pos.ensure(3 * size_t(N));", "  // the captured graph reads each node input")
    key = _section(source, "  const int64_t key[9] = {N, Ne, S, nl_version,", "  auto same =")
    key = key.replace("key[9]", "raw_key[9]")
    copies = _section(source, "  if (!sio) CK(cudaMemcpyAsync(E.st_pos.p", "  struct RestoreInputs")
    # (static IO, sio, is CUDA-only: HIP always stages)
    copies = copies.replace("if (!sio) CK", "CK").replace("ishift && S && !sio", "ishift && S")
    copies = copies.replace("Ne && !g.internal_shifts && !sio", "Ne && !g.internal_shifts")
    call = _section(source, "      pipeline(uintptr_t(E.st_pos.p)", "    CK(cudaStreamEndCapture")
    # This section ends after the staged pipeline call; no CUDA graph API survives.
    call = call.rstrip() + "\n"
    # (ends before the CUDA path's return to the caller's stream, own_stream: GraphReplay does that)
    output = _section(source, "  if (S && !sio) CK(cudaMemcpyAsync((void*)energy",
                      "  if (own_stream) {\n    CK(cudaEventRecord(E.ev_out")
    output = output.replace("S && !sio", "S").replace(" && !sio", "")
    return r'''  // Explicit HIP experiment only. TM_GRAPH=0 remains a veto; no CUDA size threshold.
  if (E.lr) lr_prepare(E, (const double*)positions);
  const bool hip_graphs = hip_detail::experimental_graph_enabled();
  const bool hip_graph_eligible = hip_graphs && N > 0 && !E.lr && !E.halo.on && !E.atom_vir_out && E.inputs.empty() && !prof.on &&
      E.active_tile_rows == 0 && !E.sender_chunk && !E.geo_tiled && !hip_detail::rtc::add_enabled() && !E.rtc_add_context_tried;
  if (!hip_graph_eligible) {
    if (E.hip_replay) {
      E.hip_replay->invalidate();
      ++E.hip_graph_unsupported;
    }
    if (hip_graphs && (E.lr || E.active_tile_rows || E.sender_chunk || E.geo_tiled || E.halo.on || E.atom_vir_out || !E.inputs.empty() ||
                      hip_detail::rtc::add_enabled() || E.rtc_add_context_tried))
      E.notify("experimental HIP graph replay is unavailable for polar models, tiling, sender chunks, halos, node inputs, per-atom virials or HIPRTC add; running eagerly");
    pipeline(positions, shifts, uintptr_t(E.image_cells), energy, forces, virial, node_energy);
    CK(cudaGetLastError());
    return;
  }
  // Before any staging reallocation, finish work that still holds those addresses.
  if (E.hip_replay && (3 * size_t(N) > E.st_pos.n || 3 * size_t(Ne) + 1 > E.st_shift.n ||
      size_t(S) + 1 > E.st_en.n || 3 * size_t(N) + 1 > E.st_fo.n ||
      9 * size_t(S) + 1 > E.st_vi.n || size_t(N) + 1 > E.st_ne.n ||
      (ishift && 9 * size_t(S) > E.st_cells.n))) E.hip_replay->invalidate();
''' + allocation + copies + key + r'''  hip_detail::GraphReplay::Key hip_key{};
  for (size_t i = 0; i < 9; ++i) hip_key[i] = uint64_t(raw_key[i]);
  hip_key[9] = uintptr_t(E.st_pos.p); hip_key[10] = uintptr_t(E.st_shift.p);
  hip_key[11] = uintptr_t(E.st_cells.p); hip_key[12] = uintptr_t(E.st_en.p);
  hip_key[13] = uintptr_t(E.st_fo.p); hip_key[14] = uintptr_t(E.st_vi.p);
  hip_key[15] = uintptr_t(E.st_ne.p); hip_key[16] = uint64_t(E.graph_epoch);
  if (!E.hip_replay) E.hip_replay = std::make_unique<hip_detail::GraphReplay>(E.device, true);
  auto hip_enqueue = [&](cudaStream_t target) {
    E.stream = target;
    try {
      CB(cublasSetStream(E.blas, target));
''' + call + r'''      CK(cudaGetLastError());
    } catch (...) {
      E.stream = user;
      (void)cublasSetStream(E.blas, user);
      throw;
    }
    E.stream = user;
    CB(cublasSetStream(E.blas, user));
  };
  const auto hip_result = E.hip_replay->run(hip_key, user, hip_enqueue);
  using HipGraphResult = hip_detail::GraphReplay::Result;
  switch (hip_result) {
    case HipGraphResult::EagerWarmup: ++E.hip_graph_warmups; break;
    case HipGraphResult::Captured: ++E.hip_graph_captures; break;
    case HipGraphResult::Updated: ++E.hip_graph_updates; break;
    case HipGraphResult::Reinstantiated: ++E.hip_graph_reinstantiates; break;
    case HipGraphResult::Replayed: ++E.hip_graph_replays; break;
    case HipGraphResult::EagerFallback:
      ++E.hip_graph_fallbacks;
      E.notify("experimental HIP graph preparation failed; running eagerly for this key");
      break;
    case HipGraphResult::EagerDisabled: break;
  }
  // A callback may invalidate/drop the graph. Never delete its running helper.
  if (E.hip_graph_drop_deferred) { E.hip_graph_invalidate(true); }
  // GraphReplay has inserted the private-stream completion wait onto user.
''' + output + r'''  CK(cudaGetLastError());
'''
