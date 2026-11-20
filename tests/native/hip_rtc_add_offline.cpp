// Real compiler check for the engine's generated add; no GPU execution.
#include "hip_rtc_add.hpp"
#include <iostream>
#include <iomanip>

int main(int argc, char** argv) {
  using namespace turbomace::hip_detail::rtc;
  if (argc != 6) {
    std::cerr << "usage: rtc_add_offline PROVIDER TARGET fp32|fp64 RUNTIME_ABI WIDTH\n";
    return 2;
  }
  try {
    const std::string precision = argv[3];
    if (precision != "fp32" && precision != "fp64") throw std::invalid_argument("invalid precision");
    auto compiler = CompilerLibrary::open(argv[1]);
    const auto width = std::stoll(argv[5]);
    const auto code = compile(compiler, add_request(width, precision == "fp32", argv[2], std::stoi(argv[4])));
    std::cout << "{\"target\":" << std::quoted(code.identity.target)
              << ",\"precision\":" << std::quoted(precision) << ",\"width\":" << width
              << ",\"code_bytes\":" << code.bytes.size() << ",\"GPU_executed\":false}\n";
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
