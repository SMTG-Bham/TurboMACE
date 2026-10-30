#pragma once
using CUmodule = void*;
using CUcontext = void*;
using CUresult = int;
constexpr CUresult CUDA_SUCCESS = 0;
CUresult cuModuleLoadData(CUmodule*, const void*);
CUresult cuModuleUnload(CUmodule);
CUresult cuCtxGetCurrent(CUcontext*);
CUresult cuCtxPushCurrent(CUcontext);
CUresult cuCtxPopCurrent(CUcontext*);
