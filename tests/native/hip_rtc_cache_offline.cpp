// Actual compiler/cache probe; GPU-free and separate from inference defaults.
#include "hip_rtc_probe.hpp"
#include "hip_rtc_identity.hpp"
#include <chrono>
#include <iostream>
#include <iomanip>

int main(int argc,char** argv) {
  using namespace turbomace::hip_detail::rtc;
  using Clock=std::chrono::steady_clock;
  if(argc<8){std::cerr<<"usage: rtc_cache PROVIDER RUNTIME_LIBRARY TARGET PRECISION RUNTIME_ABI CACHE_ROOT COMGR [OTHER_COMPILER_DEPENDENCIES...]\n";return 2;}
  try{
    const auto begin=Clock::now();
    auto compiler=CompilerLibrary::open(argv[1]);
    const auto opened=Clock::now();
    cache::RuntimeProvider runtime(argv[2]);
    std::vector<std::filesystem::path> dependencies;
    for(int i=8;i<argc;++i)dependencies.push_back(std::filesystem::canonical(argv[i]));
    const auto providers=cache::provider_snapshot(compiler,runtime.symbol(),dependencies);
    if(providers.comgr!=std::filesystem::canonical(argv[7]).string())
      throw std::runtime_error("loaded COMGR does not match pinned COMGR provider");
    for(const auto& file:providers.files)
      std::cerr<<"provider_file "<<std::quoted(file.path)<<' '<<file.sha256<<'\n';
    const auto& fingerprints=providers.fingerprints;
    auto request=rtc_probe(argv[3],argv[4],std::stoi(argv[5]));
    cache::Store store(std::filesystem::absolute(argv[6]));
    const auto fingerprinted=Clock::now();
    auto first=cache::compile_cached(compiler,request,fingerprints,store);
    const auto prepared=Clock::now();
    auto warm=cache::compile_cached(compiler,request,fingerprints,store);
    const auto finished=Clock::now();
    if(!warm.from_cache || first.object.bytes!=warm.object.bytes)throw std::runtime_error("persistent warm cache did not match compiled object");
    auto seconds=[](auto a,auto b){return std::chrono::duration<double>(b-a).count();};
    std::cout<<"{\"target\":"<<std::quoted(request.target)<<",\"precision\":"<<std::quoted(request.precision)
             <<",\"compiler_major\":"<<first.object.identity.compiler_major<<",\"compiler_minor\":"<<first.object.identity.compiler_minor
             <<",\"runtime_abi_tag\":"<<request.runtime_abi<<",\"first_from_cache\":"<<(first.from_cache?"true":"false")
             <<",\"warm_from_cache\":true,\"provider_open_seconds\":"<<seconds(begin,opened)
             <<",\"fingerprint_seconds\":"<<seconds(opened,fingerprinted)<<",\"first_seconds\":"<<seconds(fingerprinted,prepared)
             <<",\"warm_seconds\":"<<seconds(prepared,finished)<<",\"main_to_prepared_seconds\":"<<seconds(begin,prepared)
             <<",\"object_bytes\":"<<first.object.bytes.size()<<",\"provider_files\":"<<providers.files.size()
             <<",\"provider_closure_sha256\":"<<std::quoted(fingerprints.dependencies)
             <<",\"GPU_executed\":false}\n";
  }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
