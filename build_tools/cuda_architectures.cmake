# The architectures to compile for when CMAKE_CUDA_ARCHITECTURES is "native". Without a visible GPU, e.g. on a cluster's
# login node, nvcc only warns and compiles for the oldest one it knows, which has no fast linear layers, and CMake puts
# an error message in CMAKE_CUDA_ARCHITECTURES_NATIVE. Then take those of the wheels, and sm_100 if the toolkit has it.
function(turbomace_native_architectures out native all)
  if("${native}" MATCHES "^[0-9]")
    set(${out} native PARENT_SCOPE)
    return()
  endif()
  set(archs 80-real 86-real 89-real 90)
  if("100" IN_LIST all OR "100-real" IN_LIST all)
    list(APPEND archs 100-real)
  endif()
  set(${out} "${archs}" PARENT_SCOPE)
  message(WARNING "No NVIDIA GPU is visible, so the CUDA backend is compiled for ${archs}, which takes longer. "
                  "For one card alone, set CMAKE_CUDA_ARCHITECTURES, e.g. 80 for an A100, 90 for an H100 or 100 for a B200.")
endfunction()
