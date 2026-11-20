// Synthetic loader providers; never a HIP numerical/compiler oracle.
#include <hip/hiprtc.h>
#if defined(TEST_COMGR)
extern "C" int amd_comgr_get_version() { return 3; }
#elif defined(TEST_UNRELATED)
extern "C" int unrelated_host_library() { return 7; }
#elif defined(TEST_RUNTIME)
extern "C" int hipRuntimeGetVersion(int* result) { *result = 60342134; return 0; }
#else
extern "C" int amd_comgr_get_version();
extern "C" {
hiprtcResult hiprtcVersion(int* major,int* minor) { *major=amd_comgr_get_version();*minor=0;return HIPRTC_SUCCESS; }
hiprtcResult hiprtcCreateProgram(hiprtcProgram*,const char*,const char*,int,const char*const*,const char*const*) { return HIPRTC_SUCCESS; }
hiprtcResult hiprtcDestroyProgram(hiprtcProgram*) { return HIPRTC_SUCCESS; }
hiprtcResult hiprtcCompileProgram(hiprtcProgram,int,const char*const*) { return HIPRTC_SUCCESS; }
hiprtcResult hiprtcGetProgramLogSize(hiprtcProgram,size_t*) { return HIPRTC_SUCCESS; }
hiprtcResult hiprtcGetProgramLog(hiprtcProgram,char*) { return HIPRTC_SUCCESS; }
hiprtcResult hiprtcGetCodeSize(hiprtcProgram,size_t*) { return HIPRTC_SUCCESS; }
hiprtcResult hiprtcGetCode(hiprtcProgram,char*) { return HIPRTC_SUCCESS; }
const char* hiprtcGetErrorString(hiprtcResult) { return "test provider"; }
}
#endif
