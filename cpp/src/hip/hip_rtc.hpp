#pragma once

// Optional preparation resources only. The generic HIP engine does not include
// this header or enable runtime compilation by default.
#include <hip/hiprtc.h>
#include <dlfcn.h>

#include <algorithm>
#include <cstdint>
#include <climits>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace turbomace::hip_detail::rtc {

struct Header { std::string name, source; };
struct Request {
  std::string source, name, target, precision;
  std::vector<Header> headers;
  // ABI selected by the preparation caller, including offline compilation.
  int runtime_abi = 0;
};
struct Identity {
  std::string target, precision, compiler_provider;
  int compiler_major = 0, compiler_minor = 0, runtime_abi = 0;
  std::vector<std::string> options;
};
struct CodeObject { Identity identity; std::vector<char> bytes; };

struct CompilerApi {
  decltype(&hiprtcVersion) version = nullptr;
  decltype(&hiprtcCreateProgram) create = nullptr;
  decltype(&hiprtcDestroyProgram) destroy = nullptr;
  decltype(&hiprtcCompileProgram) compile = nullptr;
  decltype(&hiprtcGetProgramLogSize) log_size = nullptr;
  decltype(&hiprtcGetProgramLog) log = nullptr;
  decltype(&hiprtcGetCodeSize) code_size = nullptr;
  decltype(&hiprtcGetCode) code = nullptr;
  decltype(&hiprtcGetErrorString) error_string = nullptr;
  bool complete() const {
    return version && create && destroy && compile && log_size && log && code_size && code && error_string;
  }
};

class CompilerLibrary {
 public:
  const CompilerApi api;
  const std::string provider;
  // Injection is for host contract tests; the real loader always uses an
  // explicit absolute library path, without changing global loader settings.
  CompilerLibrary(CompilerApi functions, std::string identity)
      : api(functions), provider(std::move(identity)) {
    if (!api.complete() || provider.empty()) throw std::invalid_argument("incomplete HIPRTC provider");
  }
  static std::shared_ptr<CompilerLibrary> open(const std::filesystem::path& path) {
    if (!path.is_absolute()) throw std::invalid_argument("HIPRTC provider path must be absolute");
    const std::string canonical = std::filesystem::canonical(path).string();
    void* handle = dlopen(canonical.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
      const char* error = dlerror();
      throw std::runtime_error(std::string("HIPRTC provider load failed: ") + (error ? error : canonical));
    }
    try {
      CompilerApi api;
#define TM_RTC_BIND(field, symbol) api.field = reinterpret_cast<decltype(api.field)>(dlsym(handle, #symbol))
      TM_RTC_BIND(version, hiprtcVersion);
      TM_RTC_BIND(create, hiprtcCreateProgram);
      TM_RTC_BIND(destroy, hiprtcDestroyProgram);
      TM_RTC_BIND(compile, hiprtcCompileProgram);
      TM_RTC_BIND(log_size, hiprtcGetProgramLogSize);
      TM_RTC_BIND(log, hiprtcGetProgramLog);
      TM_RTC_BIND(code_size, hiprtcGetCodeSize);
      TM_RTC_BIND(code, hiprtcGetCode);
      TM_RTC_BIND(error_string, hiprtcGetErrorString);
#undef TM_RTC_BIND
      auto library = std::make_shared<CompilerLibrary>(api, canonical);
      library->handle_ = handle;
      return library;
    } catch (...) {
      dlclose(handle);
      throw;
    }
  }
  CompilerLibrary(const CompilerLibrary&) = delete;
  CompilerLibrary& operator=(const CompilerLibrary&) = delete;
  ~CompilerLibrary() noexcept { if (handle_) dlclose(handle_); }

  // Inspect dependencies through this provider's loader scope, not RTLD_DEFAULT.
  void* symbol(const char* name) const {
    if (!handle_) throw std::invalid_argument("provider inspection requires a loaded HIPRTC library");
    void* address = dlsym(handle_, name);
    if (!address) throw std::runtime_error(std::string("HIPRTC dependency symbol unavailable: ") + name);
    return address;
  }

 private:
  void* handle_ = nullptr;
};

inline void check(const CompilerLibrary& library, hiprtcResult result, const char* operation) {
  if (result != HIPRTC_SUCCESS)
    throw std::runtime_error(std::string("HIPRTC ") + operation + ": " + library.api.error_string(result));
}

class Program {
 public:
  const std::shared_ptr<CompilerLibrary> library;
  hiprtcProgram handle = nullptr;
  explicit Program(std::shared_ptr<CompilerLibrary> owner) : library(std::move(owner)) {}
  Program(const Program&) = delete;
  Program& operator=(const Program&) = delete;
  ~Program() noexcept { if (handle) (void)library->api.destroy(&handle); }
};

inline std::vector<std::string> options(const Request& request) {
  // These documented runtime overrides can replace the explicit target/math
  // policy behind our back. Reject optional preparation rather than cache or
  // execute code under an incomplete identity; never mutate process globals.
  for (const char* variable : {"HIPRTC_COMPILE_OPTIONS_APPEND", "AMD_COMGR_DRIVER_OPTIONS_APPEND"})
    if (const char* value = std::getenv(variable); value && *value)
      throw std::invalid_argument(std::string("explicit HIPRTC preparation does not accept ") + variable);
  if (request.source.empty() || request.name.empty() || request.source.find('\0') != std::string::npos ||
      request.name.find('\0') != std::string::npos || request.runtime_abi <= 0)
    throw std::invalid_argument("HIPRTC source/name/runtime ABI must be explicit and valid");
  // No opaque option override can silently select another target or emit LLVM
  // bitcode in place of the requested AMD code object.
  if (request.target.size() < 4 || request.target.compare(0, 3, "gfx") ||
      request.target.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789:+-") != std::string::npos)
    throw std::invalid_argument("HIPRTC target must be an explicit gfx architecture/features string");
  if (request.precision != "fp32" && request.precision != "fp64")
    throw std::invalid_argument("HIPRTC precision must be fp32 or fp64");
  return {"--gpu-architecture=" + request.target, "--std=c++17", "-O3", "-fno-fast-math",
          request.precision == "fp32" ? "-DTM_HIP_FP32=1" : "-DTM_HIP_FP32=0"};
}

// Reject other vendors, bitcode and truncated/corrupt ELF table/segment ranges
// before calling HIP's lengthless module-load API. Driver loading still checks
// the actual AMD target; request identity is also checked by the module owner.
inline void validate_object(const std::vector<char>& image) {
  auto fail = [] { throw std::invalid_argument("invalid AMD HSA ELF code object"); };
  if (image.size() < 64) fail();
  const auto* p = reinterpret_cast<const unsigned char*>(image.data());
  if (p[0] != 0x7f || p[1] != 'E' || p[2] != 'L' || p[3] != 'F' || p[4] != 2 ||
      p[5] != 1 || p[6] != 1 || p[7] != 64) fail();
  auto u16 = [&](size_t i) { return unsigned(p[i]) | (unsigned(p[i + 1]) << 8); };
  auto u32 = [&](size_t i) { return uint32_t(u16(i)) | (uint32_t(u16(i + 2)) << 16); };
  auto u64 = [&](size_t i) { uint64_t v = 0; for (int j = 7; j >= 0; --j) v = (v << 8) | p[i + j]; return v; };
  auto range = [&](uint64_t offset, uint64_t bytes) { if (offset > image.size() || bytes > image.size() - offset) fail(); };
  if (u16(16) != 3 || u16(18) != 224 || u32(20) != 1 || u16(52) != 64) fail();
  const uint64_t ph = u64(32), sh = u64(40);
  const unsigned pn = u16(56), sn = u16(60);
  if (!pn || pn == 0xffff || !sn || ph < 64 || sh < 64 ||
      u16(54) != 56 || u16(58) != 64 || u16(62) >= sn) fail();
  range(ph, uint64_t(pn) * 56); range(sh, uint64_t(sn) * 64);
  for (unsigned i = 0; i < pn; ++i) {
    const size_t at = size_t(ph) + size_t(i) * 56;
    range(u64(at + 8), u64(at + 32));
  }
  for (unsigned i = 0; i < sn; ++i) {
    const size_t at = size_t(sh) + size_t(i) * 64;
    if (u32(at + 4) != 8) range(u64(at + 24), u64(at + 32));  // SHT_NOBITS has no file payload.
  }
}

inline CodeObject compile(std::shared_ptr<CompilerLibrary> library, const Request& request) {
  if (!library) throw std::invalid_argument("HIPRTC compiler is unavailable");
  const auto flags = options(request);
  if (request.headers.size() > size_t(INT_MAX)) throw std::invalid_argument("too many HIPRTC headers");
  std::vector<const char*> names, sources, arguments;
  for (const auto& header : request.headers) {
    if (header.name.empty() || header.name.find('\0') != std::string::npos ||
        header.source.find('\0') != std::string::npos ||
        std::any_of(names.begin(), names.end(), [&](const char* n) { return header.name == n; }))
      throw std::invalid_argument("invalid or duplicate HIPRTC header");
    names.push_back(header.name.c_str()); sources.push_back(header.source.c_str());
  }
  for (const auto& flag : flags) arguments.push_back(flag.c_str());
  CodeObject result;
  result.identity = {request.target, request.precision, library->provider, 0, 0, request.runtime_abi, flags};
  check(*library, library->api.version(&result.identity.compiler_major, &result.identity.compiler_minor), "version");
  Program program(library);
  check(*library, library->api.create(&program.handle, request.source.c_str(), request.name.c_str(),
                                     int(names.size()), sources.data(), names.data()), "create program");
  const auto status = library->api.compile(program.handle, int(arguments.size()), arguments.data());
  if (status != HIPRTC_SUCCESS) {
    size_t bytes = 0;
    check(*library, library->api.log_size(program.handle, &bytes), "log size");
    if (bytes > (size_t(16) << 20)) throw std::runtime_error("HIPRTC compiler log exceeds16MiB");
    std::string log(bytes, '\0');
    if (bytes) check(*library, library->api.log(program.handle, log.data()), "compiler log");
    throw std::runtime_error(std::string("HIPRTC compilation failed: ") + library->api.error_string(status) + "\n" + log);
  }
  size_t bytes = 0;
  check(*library, library->api.code_size(program.handle, &bytes), "code size");
  if (bytes < 64 || bytes > (size_t(256) << 20)) throw std::runtime_error("HIPRTC code object size outside64B–256MiB");
  result.bytes.resize(bytes);
  check(*library, library->api.code(program.handle, result.bytes.data()), "code object");
  validate_object(result.bytes);
  return result;
}

}  // namespace turbomace::hip_detail::rtc
