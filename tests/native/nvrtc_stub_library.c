/* A stand-in libnvrtc.so.13 for cuda_nvrtc_load_test.cpp: the entry points cuda_nvrtc.hpp binds. */
#include <stddef.h>

int nvrtcVersion(int* major, int* minor) {
  *major = 13;
  *minor = 2;
  return 0;
}
int nvrtcCreateProgram(void* p, const char* s, const char* n, int c, const char* const* h, const char* const* i) {
  (void)p, (void)s, (void)n, (void)c, (void)h, (void)i;
  return 1;
}
int nvrtcDestroyProgram(void* p) { (void)p; return 0; }
int nvrtcCompileProgram(void* p, int n, const char* const* o) { (void)p, (void)n, (void)o; return 1; }
int nvrtcGetProgramLogSize(void* p, size_t* n) { (void)p; *n = 0; return 0; }
int nvrtcGetProgramLog(void* p, char* l) { (void)p, (void)l; return 0; }
int nvrtcGetCUBINSize(void* p, size_t* n) { (void)p; *n = 0; return 0; }
int nvrtcGetCUBIN(void* p, char* c) { (void)p, (void)c; return 0; }
