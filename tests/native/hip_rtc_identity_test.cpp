#include "hip_rtc_identity.hpp"
#include <cassert>
#include <iostream>

int main(int argc,char** argv) {
  using namespace turbomace::hip_detail::rtc;
  assert(argc==5);
  auto compiler=CompilerLibrary::open(argv[1]);
  cache::RuntimeProvider runtime(argv[2]);
  const std::filesystem::path input=argv[3];
  {std::ofstream file(input);file<<"build/bitcode identity one";}
  auto first=cache::provider_snapshot(compiler,runtime.symbol(),{input});
  first.fingerprints.validate();
  assert(first.compiler==std::filesystem::canonical(argv[1]));
  assert(first.runtime==std::filesystem::canonical(argv[2]));
  assert(first.comgr.find("libtest_comgr.so")!=std::string::npos);
  assert(first.build==std::filesystem::canonical("/proc/self/exe"));
  assert(first.files.size()>=4);
  assert(first.fingerprints.compiler==cache::file_digest(first.compiler));
  assert(first.fingerprints.runtime==cache::file_digest(first.runtime));
  assert(std::any_of(first.files.begin(),first.files.end(),[&](const auto& file){
    return file.path==first.build && file.sha256==cache::file_digest(first.build);
  }));
  auto mislabeled=std::make_shared<CompilerLibrary>(compiler->api,"/wrong/provider");
  try{(void)cache::provider_snapshot(mislabeled,runtime.symbol());assert(false);}catch(const std::invalid_argument&){}
  assert(cache::provider_snapshot(compiler,runtime.symbol(),{input,input}).fingerprints.dependencies==first.fingerprints.dependencies);
  {std::ofstream file(input);file<<"build/bitcode identity two";}
  auto changed=cache::provider_snapshot(compiler,runtime.symbol(),{input});
  assert(changed.fingerprints.dependencies!=first.fingerprints.dependencies);
  assert(changed.fingerprints.compiler==first.fingerprints.compiler);
  try{(void)cache::provider_snapshot(compiler,nullptr);assert(false);}catch(const std::runtime_error&){}
  try{(void)cache::provider_snapshot(compiler,runtime.symbol(),{"relative"});assert(false);}catch(const std::invalid_argument&){}
  try{cache::RuntimeProvider wrong(argv[1]);assert(false);}catch(const std::runtime_error&){}
  // A library the host application loads that the compiler does not need is not an
  // identity input: loading it changes neither the files nor the dependency digest.
  const auto before=cache::provider_snapshot(compiler,runtime.symbol());
  void* unrelated=dlopen(argv[4],RTLD_NOW|RTLD_LOCAL);
  assert(unrelated);
  const auto after=cache::provider_snapshot(compiler,runtime.symbol());
  const auto unrelated_path=std::filesystem::canonical(argv[4]).string();
  assert(std::none_of(after.files.begin(),after.files.end(),[&](const auto& file){return file.path==unrelated_path;}));
  assert(after.fingerprints.dependencies==before.fingerprints.dependencies);
  // The dynamic loader, by its canonical file: ld-linux-x86-64.so.2 (glibc 2.34 and later), or before glibc 2.34
  // the ld-<version>.so that the ld-linux name links to (ld-2.28.so on Rocky 8).
  assert(std::any_of(after.files.begin(),after.files.end(),[](const auto& file){
    const auto name=std::filesystem::path(file.path).filename().string();
    return name.find("ld-linux")!=std::string::npos ||
           (name.rfind("ld-",0)==0 && name.size()>6 && name.compare(name.size()-3,3,".so")==0);}));
  dlclose(unrelated);
  std::cout<<"provider ownership, needed closure, unrelated-library exclusion, extra input mutation and failure contracts passed\n";
}
