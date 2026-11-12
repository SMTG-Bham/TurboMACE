#include "hip_rtc_identity.hpp"
#include <cassert>
#include <iostream>

int main(int argc,char** argv) {
  using namespace turbomace::hip_detail::rtc;
  assert(argc==4);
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
  std::cout<<"provider ownership, loaded closure, extra input mutation and failure contracts passed\n";
}
