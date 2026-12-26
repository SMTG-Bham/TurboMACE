# Keep the migrated host/data targets shared. Only AMD sources see the generated headers.
set(TM_HD_ROOT "${PROJECT_SOURCE_DIR}/cpp/dispersion")
set(TM_HD_GEN "${CMAKE_CURRENT_BINARY_DIR}/hip-dispersion")
file(GLOB TM_HD_INPUTS CONFIGURE_DEPENDS "${TM_HD_ROOT}/src/cuda/*.cu" "${TM_HD_ROOT}/src/cuda/*.cuh")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${TM_HD_INPUTS}
  "${TM_HD_ROOT}/bridge.cu" "${TM_HD_ROOT}/src/common/d3_math.hpp"
  "${PROJECT_SOURCE_DIR}/cpp/include/turbomace/dispersion.hpp"
  "${PROJECT_SOURCE_DIR}/build_tools/hip_dispersion.py")
execute_process(COMMAND "${Python_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/build_tools/hip_dispersion.py"
  --root "${PROJECT_SOURCE_DIR}" --output "${TM_HD_GEN}" COMMAND_ERROR_IS_FATAL ANY)
set(TM_HD_SOURCES "${TM_HD_GEN}/bridge.hip")
foreach(path IN LISTS TM_HD_INPUTS)
  if(path MATCHES "[.]cu$")
    get_filename_component(stem "${path}" NAME_WE)
    list(APPEND TM_HD_SOURCES "${TM_HD_GEN}/src/hip/${stem}.hip")
  endif()
endforeach()
add_library(turbomace_hip_dispersion STATIC ${TM_HD_SOURCES})
set_target_properties(turbomace_hip_dispersion PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON
  POSITION_INDEPENDENT_CODE ON HIP_VISIBILITY_PRESET hidden)
target_include_directories(turbomace_hip_dispersion PRIVATE "${TM_HD_GEN}"
  "${TM_HD_ROOT}" "${TM_HD_ROOT}/src" "${PROJECT_SOURCE_DIR}/cpp/src/hip"
  $<TARGET_PROPERTY:hip::hipcub,INTERFACE_INCLUDE_DIRECTORIES>)
target_compile_options(turbomace_hip_dispersion PRIVATE -O3 -fno-fast-math)
target_link_libraries(turbomace_hip_dispersion PUBLIC hip::host turbomace_dispersion_host PRIVATE roc::rocprim)
target_sources(_hip PRIVATE cpp/bindings/dispersion_binding.cpp)
target_compile_definitions(_hip PRIVATE TURBOMACE_HIP_DISPERSION)
target_include_directories(_hip PRIVATE "${TM_HD_GEN}")
target_link_libraries(_hip PRIVATE turbomace_hip_dispersion)
message(STATUS "turbomace: experimental AMD D3/D4 dispersion enabled")
