# A torch wheel can supply a different libomp install name, or live in another
# site-packages tree. _openmp.py selects the runtime before Python loads _core.
foreach(omp_library IN LISTS OpenMP_CXX_LIBRARIES)
  if(NOT omp_library MATCHES "/libomp\\.dylib$")
    continue()
  endif()

  # Preserve compiler flags on all targets and normal linkage for native clients
  # such as LAMMPS. Only the Python extension gets its OpenMP symbols at load time.
  get_target_property(omp_link_libraries OpenMP::OpenMP_CXX INTERFACE_LINK_LIBRARIES)
  set_property(TARGET OpenMP::OpenMP_CXX PROPERTY INTERFACE_LINK_LIBRARIES
    "$<$<NOT:$<STREQUAL:$<TARGET_PROPERTY:NAME>,_core>>:${omp_link_libraries}>")

  # Keep link-time errors for unrelated symbols. Different Clang versions emit
  # different __kmpc calls, so take the allowed names from the actual LLVM runtime.
  execute_process(COMMAND /usr/bin/nm -gjU "${omp_library}" OUTPUT_VARIABLE exports COMMAND_ERROR_IS_FATAL ANY)
  string(REPLACE "\n" ";" exports "${exports}")
  list(FILTER exports INCLUDE REGEX "^(___kmpc_|_omp_)[a-zA-Z0-9_]+$")
  list(REMOVE_DUPLICATES exports)
  list(JOIN exports "\n-U\n" omp_symbols)
  set(omp_response "${CMAKE_CURRENT_BINARY_DIR}/openmp-symbols.rsp")
  file(WRITE "${omp_response}" "-U\n${omp_symbols}\n")
  target_link_options(_core PRIVATE "-Wl,@${omp_response}")

  # A torch-free process loads this shim. Its ordinary Mach-O dependency lets
  # delocate vendor the same fallback libomp used by the standalone native library.
  set(omp_shim "${CMAKE_CURRENT_BINARY_DIR}/openmp_fallback.cpp")
  file(WRITE "${omp_shim}" "// This dylib re-exports the build's OpenMP runtime.\n")
  add_library(_openmp_fallback SHARED "${omp_shim}")
  target_link_options(_openmp_fallback PRIVATE "LINKER:-reexport_library,${omp_library}")
  get_filename_component(omp_dir "${omp_library}" DIRECTORY)
  set_target_properties(_openmp_fallback PROPERTIES PREFIX "" INSTALL_RPATH "${omp_dir}" BUILD_RPATH "${omp_dir}")
  install(TARGETS _openmp_fallback LIBRARY DESTINATION turbomace)
endforeach()
