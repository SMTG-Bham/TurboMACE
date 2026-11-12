// Optional runtime preparation smoke. This does not enable inference JIT.
#include "hip_rtc_probe.hpp"
#include "hip_rtc_prepare.hpp"
#include "hip_rtc_prewarm.hpp"
#include "hip_rtc_identity.hpp"
#include <chrono>
#include <iostream>
#include <iomanip>

using namespace turbomace::hip_detail;
namespace rtc = turbomace::hip_detail::rtc;

template<class T>
__global__ void generic_probe(T* output) {
  __shared__ T values[64];
  const unsigned t=threadIdx.x, lane=t&31;
  values[t]=T(t+1);
  __syncthreads();
  for(unsigned width=16;width;width>>=1) {
    if(lane<width)values[t]+=values[t+width];
    __syncthreads();
  }
  if(!lane)output[t/32]=values[t];
}

template<class T>
void run_probe(const std::shared_ptr<rtc::CompilerLibrary>& compiler,int runtime,const hipDeviceProp_t& properties,
               const rtc::cache::ProviderSnapshot& providers,const rtc::cache::Store& store) {
  Stream stream(0);
  DeviceBuffer<T> output(0);
  output.ensure_exact(2);
  auto verify=[&] {
    T values[2]{};
    DeviceGuard guard(0);
    check_hip(hipMemcpyAsync(values,output.p,sizeof(values),hipMemcpyDeviceToHost,stream.handle),"probe output");
    check_hip(hipStreamSynchronize(stream.handle),"probe output wait");
    if(values[0]!=T(528) || values[1]!=T(1552))throw std::runtime_error("logical32 probe parity failed");
  };
  auto generic=[&] {
    DeviceGuard guard(0);
    hipLaunchKernelGGL(generic_probe<T>,dim3(1),dim3(64),0,stream.handle,output.p);
    check_hip(hipGetLastError(),"generic probe launch");
    verify();
  };
  generic();
  auto request=rtc_probe(properties.gcnArchName,sizeof(T)==4?"fp32":"fp64",runtime);
  const auto begin=std::chrono::steady_clock::now();
  auto code=rtc::compile(compiler,request);
  const double compile_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
  rtc::Module module(0);
  const auto load_begin=std::chrono::steady_clock::now();
  module.load(code);
  const double load_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-load_begin).count();
  T* pointer=output.p;void* arguments[]={&pointer};
  module.launch("tm_rtc_probe",1,1,1,64,1,1,0,arguments,stream.handle);
  code.bytes.clear();code.bytes.shrink_to_fit(); // Driver module must own loaded code.
  module.reset(); // Drains its actual queued caller stream before unloading.
  verify();
  if(module.loaded())throw std::runtime_error("module reset did not unpublish its handle");
  code=rtc::compile(compiler,request);
  auto wrong=code;wrong.identity.target="gfxINVALID";
  bool target_rejected=false;
  try{module.load(wrong);}catch(const std::invalid_argument&){target_rejected=true;}
  if(!target_rejected || module.loaded())throw std::runtime_error("mismatched target accepted");
  auto truncated=code;truncated.bytes.resize(64);
  bool truncated_rejected=false;
  try{module.load(truncated);}catch(const std::invalid_argument&){truncated_rejected=true;}
  if(!truncated_rejected || module.loaded())throw std::runtime_error("truncated object accepted");
  module.load(code);
  bool missing_rejected=false;
  try{module.launch("no_such_tm_kernel",1,1,1,64,1,1,0,arguments,stream.handle);}
  catch(const RuntimeError&){missing_rejected=true;}
  if(!missing_rejected)throw std::runtime_error("missing function unexpectedly resolved");
  module.reset();
  // Exercise current persistent cache and bounded worker preparation, then load
  // and execute their actual code objects on the caller stream. A separate
  // process using the same cache root establishes persistent warm reuse.
  const auto cached=rtc::prepare_cached(compiler,request,providers.fingerprints,store,module);
  module.launch("tm_rtc_probe",1,1,1,64,1,1,0,arguments,stream.handle);
  module.reset();verify();
  const auto warm=rtc::prepare_cached(compiler,request,providers.fingerprints,store,module);
  if(!warm.cache_hit || warm.refreshed)throw std::runtime_error("warm persistent code object not reused");
  module.launch("tm_rtc_probe",1,1,1,64,1,1,0,arguments,stream.handle);
  module.reset();verify();
  rtc::PreparationQueue queue(compiler,providers.fingerprints,store,2,4,size_t(32)<<20);
  rtc::PreparationOwner owner;
  auto async_request=request;async_request.name+=".async";
  auto ticket=queue.submit(owner,async_request);
  auto other_request=async_request;other_request.name+=".other";
  auto other_ticket=queue.submit(owner,other_request);
  if(!ticket || !other_ticket)throw std::runtime_error("bounded preparation unexpectedly rejected probe");
  auto asynchronous=queue.take(*ticket);
  auto other=queue.take(*other_ticket);
  if(!asynchronous.prepared || !asynchronous.error.empty() || !other.prepared || !other.error.empty())
    throw std::runtime_error("asynchronous preparation failed");
  module.load(asynchronous.prepared->object);
  module.launch("tm_rtc_probe",1,1,1,64,1,1,0,arguments,stream.handle);
  module.reset();verify();
  module.load(other.prepared->object);
  module.launch("tm_rtc_probe",1,1,1,64,1,1,0,arguments,stream.handle);
  module.reset();verify();queue.drop(owner);queue.drain(owner);
  if(queue.retained_bytes())throw std::runtime_error("async preparation retained consumed code");
  int notices=0,generic_calls=0;
  rtc::Fallback fallback([&](const std::string& log){++notices;std::cerr<<log<<'\n';});
  auto invalid=request;invalid.source+="\ninvalid source for expected fallback;\n";
  for(int i=0;i<2;++i) {
    bool prepared=fallback.prepare_or_generic([&]{auto bad=rtc::compile(compiler,invalid);module.load(bad);},
                                             [&]{++generic_calls;generic();});
    if(prepared)throw std::runtime_error("invalid source did not select generic probe");
  }
  if(notices!=1 || generic_calls!=2)throw std::runtime_error("fallback was not deterministic/once-noticed");
  std::cout<<"{\"precision\":"<<std::quoted(request.precision)<<",\"target\":"<<std::quoted(request.target)
           <<",\"wave_size\":"<<properties.warpSize<<",\"runtime_abi\":"<<runtime
           <<",\"compiler_api_major\":"<<code.identity.compiler_major<<",\"compiler_api_minor\":"<<code.identity.compiler_minor
           <<",\"compile_seconds\":"<<compile_seconds<<",\"load_seconds\":"<<load_seconds
           <<",\"logical32_AOT_RTC_parity\":true,\"queued_release\":true,\"target_rejected\":true,\"truncated_rejected\":true"
           <<",\"missing_function_rejected\":true,\"first_cache_hit\":"<<(cached.cache_hit?"true":"false")
           <<",\"persistent_warm_execution\":true,\"async_parallel_execution\":true"
           <<",\"async_first_cache_hit\":"<<(asynchronous.prepared->from_cache?"true":"false")
           <<",\"provider_closure_sha256\":"<<std::quoted(providers.fingerprints.dependencies)
           <<",\"provider_files\":"<<providers.files.size()
           <<",\"fallback_calls\":"<<generic_calls<<",\"notices\":"<<notices<<"}\n";
}

int main(int argc,char** argv) {
  if(argc<4){std::cerr<<"usage: rtc_smoke ABSOLUTE_HIPRTC_PROVIDER CACHE_ROOT PINNED_COMGR [EXTRA_INPUT_FILES...]\n";return 2;}
  try {
    int count=0;check_hip(hipGetDeviceCount(&count),"hipGetDeviceCount");
    if(!count)throw std::runtime_error("actual AMD GPU required");
    const int caller=count>1?1:0;
    check_hip(hipSetDevice(caller),"select caller device");
    hipDeviceProp_t properties{};check_hip(hipGetDeviceProperties(&properties,0),"device0 properties");
    int runtime=0;check_hip(hipRuntimeGetVersion(&runtime),"runtime version");
    auto compiler=rtc::CompilerLibrary::open(argv[1]);
    std::vector<std::filesystem::path> inputs;
    for(int i=4;i<argc;++i)inputs.emplace_back(argv[i]);
    const auto providers=rtc::cache::provider_snapshot(compiler,reinterpret_cast<void*>(&hipRuntimeGetVersion),inputs);
    if(providers.comgr!=std::filesystem::canonical(argv[3]).string())
      throw std::runtime_error("loaded COMGR differs from pinned provider");
    for(const auto& file:providers.files)
      std::cerr<<"provider_file "<<std::quoted(file.path)<<' '<<file.sha256<<'\n';
    rtc::cache::Store store(std::filesystem::absolute(argv[2]));
    run_probe<double>(compiler,runtime,properties,providers,store);
    run_probe<float>(compiler,runtime,properties,providers,store);
    int after=-1;check_hip(hipGetDevice(&after),"caller device restored");
    if(after!=caller)throw std::runtime_error("module boundary changed caller device");
  }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
}
