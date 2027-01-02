#pragma once
// The charge equations of D4, [A 1; 1' 0] [q; l] = [b; c], from a Cholesky factorisation. A is symmetric and as a rule
// positive definite for charges that add up to zero, but not always for a uniform charge: in a dense crystal the
// background takes that eigenvalue through zero. The equations have the same q for S = A + s 1 1', because 1' q is fixed,
// and a positive s keeps that eigenvalue away from zero. S is stored in rows of its lower triangle, and the factorisation
// S = L' L goes from the last row to the first, because each step then works along rows. Results do not depend on the
// number of threads.

#include <array>
#include <cstddef>
#include <memory>
#include <vector>

namespace vanderfast {

class PackedCholesky {
 public:
  static constexpr std::size_t kBlock = 64;  // rows of a block, all of the length that the last one needs

  static std::size_t bytes(std::size_t n);  // SIZE_MAX if they overflow
  void resize(std::size_t n);
  void release();                                             // the memory
  double* row(std::size_t i) { return values_ + offset(i); }  // of S, columns 0 to i

  // L in place of S = A + shift 1 1'; false if S is not positive definite.
  bool factor(double shift);
  // x = [q; l] in place of [b; c]; false, from the first solution on, if S is close to singular for a uniform charge.
  bool solve(double* x);

 private:
  std::size_t n_ = 0;
  std::unique_ptr<double[]> memory_;
  double *values_ = nullptr, *panel_ = nullptr;  // aligned; the matrix and the rows of one block by tiles
  std::vector<double> inverse_;  // 1 / L_ii
  std::vector<double> ones_;     // S^-1 1, which the first solution brings
  double total_ = 0.0;           // its sum
  double shift_ = 0.0;

  static std::size_t offset(std::size_t i) {
    const std::size_t b = i / kBlock;
    return kBlock * (b + 1) * (kBlock * b / 2 + i % kBlock);
  }
  const double* row(std::size_t i) const { return values_ + offset(i); }
  template <std::size_t K>
  void sweep(const std::array<double*, K>& x) const;
};

}  // namespace vanderfast
