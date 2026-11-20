// Actual HIPRTC concurrency/cache contracts; no module load or GPU execution.
#include "hip_rtc_add.hpp"
#include <barrier>
#include <iostream>
#include <iomanip>
#include <thread>

int main(int argc, char** argv) {
  using namespace turbomace::hip_detail::rtc;
  if (argc != 7) {
    std::cerr << "usage: rtc_add_prewarm PROVIDER RUNTIME_LIBRARY COMGR TARGET RUNTIME_ABI CACHE_ROOT\n";
    return 2;
  }
  try {
    auto compiler = CompilerLibrary::open(argv[1]);
    cache::RuntimeProvider runtime(argv[2]);
    const auto providers = cache::provider_snapshot(compiler, runtime.symbol());
    if (providers.comgr != std::filesystem::canonical(argv[3]).string())
      throw std::runtime_error("loaded COMGR differs from pinned provider");
    const std::string target = argv[4];
    const int abi = std::stoi(argv[5]); // Explicit offline tag, no device query.
    cache::Store store(std::filesystem::absolute(argv[6]));
    auto context = std::make_shared<AddContext>(compiler, providers.fingerprints, store, target, abi);
    const auto shared_request = add_request(32, false, target, abi);
    std::vector<AddContext::Object> shared(8), distinct(2);
    std::vector<std::exception_ptr> errors(8);
    std::vector<std::thread> threads;
    std::barrier ready(8);
    for (size_t i = 0; i < shared.size(); ++i) threads.emplace_back([&, i] {
      ready.arrive_and_wait();
      try { shared[i] = context->prepare(shared_request); }
      catch (...) { errors[i] = std::current_exception(); }
    });
    for (auto& thread : threads) thread.join();
    for (size_t i = 0; i < shared.size(); ++i) {
      if (errors[i]) std::rethrow_exception(errors[i]);
      if (!shared[i] || shared[i] != shared[0]) throw std::runtime_error("same-key producer was not shared");
    }
    if (context->memory_hits != 7) throw std::runtime_error("same-key dedupe counter mismatch");
    const Request requests[] = {add_request(96, false, target, abi), add_request(128, true, target, abi)};
    threads.clear(); errors.assign(8, {});
    std::barrier parallel(2);
    for (size_t i = 0; i < distinct.size(); ++i) threads.emplace_back([&, i] {
      parallel.arrive_and_wait();
      try { distinct[i] = context->prepare(requests[i]); }
      catch (...) { errors[i] = std::current_exception(); }
    });
    for (auto& thread : threads) thread.join();
    for (size_t i = 0; i < distinct.size(); ++i) {
      if (errors[i]) std::rethrow_exception(errors[i]);
      validate_object(distinct[i]->object.bytes);
      if (distinct[i]->object.identity.precision != requests[i].precision ||
          distinct[i]->object.identity.target != target) throw std::runtime_error("parallel identity mismatch");
    }
    const auto after = cache::provider_snapshot(compiler, runtime.symbol());
    if (after.fingerprints.dependencies != providers.fingerprints.dependencies)
      throw std::runtime_error("compiler loaded an unaccounted provider after identity snapshot");
    auto warm = std::make_shared<AddContext>(compiler, providers.fingerprints, store, target, abi);
    const auto shared_warm = warm->prepare(shared_request);
    if (!shared_warm->from_cache || shared_warm->object.bytes != shared[0]->object.bytes)
      throw std::runtime_error("warm shared-key cache mismatch");
    for (size_t i = 0; i < distinct.size(); ++i) {
      const auto cached = warm->prepare(requests[i]);
      if (!cached->from_cache || cached->object.bytes != distinct[i]->object.bytes)
        throw std::runtime_error("warm parallel-key cache mismatch");
    }
    for (const auto& file : providers.files)
      std::cerr << "provider_file " << std::quoted(file.path) << ' ' << file.sha256 << '\n';
    std::cout << "{\"target\":" << std::quoted(target) << ",\"same_key_waiters\":8,\"shared_object\":true"
              << ",\"parallel_distinct_requests\":2,\"warm_cache_matches\":3,\"provider_files\":" << providers.files.size()
              << ",\"provider_closure_stable\":true,\"provider_closure_sha256\":" << std::quoted(providers.fingerprints.dependencies)
              << ",\"first_from_cache\":" << (shared[0]->from_cache ? "true" : "false")
              << ",\"GPU_executed\":false}\n";
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
