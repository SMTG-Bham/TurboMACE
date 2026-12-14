#pragma once
#define CUDA_VERSION 13020  // a CUDA 13 toolkit: cuda_nvrtc.hpp loads libnvrtc.so.13 first
using CUmodule = void*;
using CUcontext = void*;
using CUresult = int;
constexpr CUresult CUDA_SUCCESS = 0;
CUresult cuModuleLoadData(CUmodule*, const void*);
CUresult cuModuleUnload(CUmodule);
CUresult cuCtxGetCurrent(CUcontext*);
CUresult cuCtxPushCurrent(CUcontext);
CUresult cuCtxPopCurrent(CUcontext*);
