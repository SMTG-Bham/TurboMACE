#pragma once
#include <cstddef>
extern "C" {
struct MockRtcProgram;
using hiprtcProgram = MockRtcProgram*;
enum hiprtcResult { HIPRTC_SUCCESS=0, HIPRTC_ERROR_INVALID_INPUT=3, HIPRTC_ERROR_COMPILATION=6 };
hiprtcResult hiprtcVersion(int*,int*);
hiprtcResult hiprtcCreateProgram(hiprtcProgram*,const char*,const char*,int,const char*const*,const char*const*);
hiprtcResult hiprtcDestroyProgram(hiprtcProgram*);
hiprtcResult hiprtcCompileProgram(hiprtcProgram,int,const char*const*);
hiprtcResult hiprtcGetProgramLogSize(hiprtcProgram,size_t*);
hiprtcResult hiprtcGetProgramLog(hiprtcProgram,char*);
hiprtcResult hiprtcGetCodeSize(hiprtcProgram,size_t*);
hiprtcResult hiprtcGetCode(hiprtcProgram,char*);
const char* hiprtcGetErrorString(hiprtcResult);
}
