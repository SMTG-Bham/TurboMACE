// GPU-free compiler smoke: link only libdl, not libamdhip64/hipRTC.
#include "hip_rtc_probe.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
#include <iomanip>

int main(int argc, char** argv) {
  using namespace turbomace::hip_detail::rtc;
  if (argc != 6) {
    std::cerr << "usage: rtc_offline PROVIDER TARGET fp32|fp64 RUNTIME_ABI OUTPUT.hsaco\n";
    return 2;
  }
  try {
    auto library = CompilerLibrary::open(argv[1]);
    auto request = rtc_probe(argv[2], argv[3], std::stoi(argv[4]));
    const auto begin = std::chrono::steady_clock::now();
    auto code = compile(library, request);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
    std::ofstream output(argv[5], std::ios::binary);
    output.write(code.bytes.data(), std::streamsize(code.bytes.size()));
    if (!output) throw std::runtime_error("failed writing offline code object");
    request.source += "\nthis is deliberately invalid HIP C++ syntax;\n";
    bool rejected = false;
    try { (void)compile(library, request); }
    catch (const std::runtime_error& error) { rejected = true; std::cerr << error.what() << '\n'; }
    if (!rejected) throw std::runtime_error("invalid source unexpectedly compiled");
    std::cout << "{\"target\":" << std::quoted(code.identity.target) << ",\"precision\":"
              << std::quoted(code.identity.precision) << ",\"compiler_major\":" << code.identity.compiler_major
              << ",\"compiler_minor\":" << code.identity.compiler_minor << ",\"runtime_abi_tag\":"
              << code.identity.runtime_abi << ",\"code_bytes\":" << code.bytes.size()
              << ",\"compile_seconds\":" << seconds << ",\"invalid_source_rejected\":true,\"GPU_executed\":false}\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n'; return 1;
  }
}
