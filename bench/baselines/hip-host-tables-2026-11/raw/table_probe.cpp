// Diagnostic only: inspect host coefficients through our native reader/RadialOp.
// This does not read live HIP allocations and never calls the HIP runtime.
#include "radial_host.hpp"
#include "turbomace/tmace_reader.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#if defined(TM_RADIAL_TABLE_OPENMP) || defined(TURBOMACE_OPENMP)
#include <omp.h>
#endif

template <class T> void dump(std::ofstream& out, const T* values, size_t count) {
  const uint64_t bytes = count * sizeof(T);
  out.write(reinterpret_cast<const char*>(&bytes), sizeof(bytes));
  if (bytes) out.write(reinterpret_cast<const char*>(values), std::streamsize(bytes));
}
template <class C> void dump(std::ofstream& out, const C& values) { dump(out, values.data(), values.size()); }

int main(int argc, char** argv) {
  try {
    if (argc != 8) throw std::runtime_error("program.tmace dump.bin fp64|fp32 present_csv tol budget_bytes report.json");
    const auto program = turbomace::tmace::read(argv[1]);
    const std::string precision = argv[3];
    if (precision != "fp64" && precision != "fp32") throw std::runtime_error("bad precision");
    std::vector<int32_t> present;
    std::istringstream input(argv[4]);
    for (std::string item; std::getline(input, item, ',');) present.push_back(std::stoi(item));
    if (present.empty()) throw std::runtime_error("empty present species");
    turbomace::Options options;
    options.spline_tol = std::stod(argv[5]);
    options.spline_mem_budget = std::stoll(argv[6]);
    options.validate();
    int workers = 1;
#if defined(TM_RADIAL_TABLE_OPENMP) || defined(TURBOMACE_OPENMP)
    workers = 0;
#pragma omp parallel reduction(+ : workers)
    ++workers;
    if (workers != omp_get_max_threads()) throw std::runtime_error("OpenMP team was reduced");
#endif
    std::ofstream bytes(argv[2], std::ios::binary), report(argv[7]);
    if (!bytes || !report) throw std::runtime_error("cannot create diagnostic outputs");
    report << std::setprecision(17) << "{\"preparation_threads\":" << workers << ",\"radials\":[";
    size_t index = 0;
    double last_error = 0;
    for (const auto& call : program.ops) {
      if (call.kind != "radial") continue;
      turbomace::RadialOp radial(call.params);
      const auto start = std::chrono::steady_clock::now();
      radial.prepare_tables(program.n_elements, options, present, last_error, precision == "fp32",
                            turbomace::RadialOp::pair_grid_enabled());
      const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      if (!radial.use_spline || !radial.fallback_notice.empty()) throw std::runtime_error("spline fallback");
      const int64_t scalars[] = {call.out, radial.n_el, radial.n_out, radial.n_int, radial.nsp, radial.per_pair};
      dump(bytes, scalars, 6);
      const double grid[] = {radial.seg_len, radial.inv_seg_len, radial.pseg_len, radial.inv_pseg_len};
      dump(bytes, grid, 4);
      dump(bytes, radial.seg_start, radial.kSeg + 1);
      dump(bytes, radial.seg_n, radial.kSeg);
      dump(bytes, radial.seg_inv_h, radial.kSeg);
      dump(bytes, radial.pair_table);
      dump(bytes, radial.pseg_start);
      dump(bytes, radial.pseg_n);
      dump(bytes, radial.pseg_inv_h);
      dump(bytes, radial.pseg_rec);
      // GPU fp32 stores the rounded host coefficients as floats during upload.
      if (precision == "fp32") {
        const std::vector<float> device_coefficients(radial.table.begin(), radial.table.end());
        dump(bytes, device_coefficients);
      } else dump(bytes, radial.table);
      if (index++) report << ',';
      report << "{\"value_id\":" << call.out << ",\"seconds\":" << seconds
             << ",\"coefficient_count\":" << radial.table.size() << ",\"running_error\":" << last_error
             << ",\"accuracy_notice\":" << std::quoted(radial.accuracy_notice)
             << ",\"storage_notice\":" << std::quoted(radial.storage_notice) << '}';
    }
    if (!index || !bytes.good()) throw std::runtime_error("no radial tables or incomplete dump");
    report << "],\"spline_error\":" << last_error << ",\"mapped_libraries\":[";
    std::ifstream maps("/proc/self/maps");
    bool first = true;
    for (std::string line; std::getline(maps, line);) {
      const auto path = line.find('/');
      if (path == std::string::npos) continue;
      if (line.find("libgomp") == std::string::npos && line.find("libomp") == std::string::npos &&
          line.find("libiomp") == std::string::npos) continue;
      if (!first) report << ',';
      first = false;
      report << std::quoted(line.substr(path));
    }
    report << "]}\n";
    if (!report.good()) throw std::runtime_error("incomplete diagnostic report");
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
