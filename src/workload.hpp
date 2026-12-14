// workload.hpp — host-only: workload generation, CSR, Matrix Market loader, CPU baselines.
// Kept free of CUDA so it can be unit-tested with a plain C++ compiler (tests/test_workload.cpp).
#pragma once
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace wl {

// ---------------------------------------------------------------------------
// CSR matrix. One row = one task; the row length (nnz) is the task cost.
// ---------------------------------------------------------------------------
struct CSR {
  int rows = 0, cols = 0;
  std::vector<int> rowptr;  // size rows+1
  std::vector<int> col;     // size nnz
  std::vector<float> val;   // size nnz
  long long nnz() const { return rowptr.empty() ? 0 : rowptr.back(); }
};

struct LenStats {
  double mean = 0, cv = 0;  // cv = stddev / mean (skew indicator)
  int max = 0, min = 0;
  long long empty_rows = 0;
};

inline LenStats len_stats(const CSR& A) {
  LenStats s;
  if (A.rows == 0) return s;
  double sum = 0, sq = 0;
  s.max = 0;
  s.min = std::numeric_limits<int>::max();
  for (int r = 0; r < A.rows; ++r) {
    int l = A.rowptr[r + 1] - A.rowptr[r];
    sum += l;
    sq += double(l) * l;
    s.max = std::max(s.max, l);
    s.min = std::min(s.min, l);
    if (l == 0) ++s.empty_rows;
  }
  s.mean = sum / A.rows;
  double var = sq / A.rows - s.mean * s.mean;
  s.cv = s.mean > 0 ? std::sqrt(std::max(0.0, var)) / s.mean : 0;
  return s;
}

// ---------------------------------------------------------------------------
// Row-length (task-cost) generators
// ---------------------------------------------------------------------------

// Every row has the same length: the no-skew control.
inline std::vector<int> gen_uniform(int rows, int avg) {
  return std::vector<int>(rows, avg);
}

// Power-law (Pareto) row lengths, P(len > x) ~ x^-(alpha-1).
// Smaller alpha => heavier tail => more imbalance. alpha in (1, inf).
// Lengths are capped at maxdeg, floored at 1 (every row is a real task; without the floor a heavy
// tail, e.g. alpha=1.6, rescales most rows down to 0), and rescaled so the mean is close to `avg`.
inline std::vector<int> gen_powerlaw(int rows, double avg, double alpha, int maxdeg, uint64_t seed) {
  if (alpha <= 1.0) throw std::runtime_error("alpha must be > 1");
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> U(std::numeric_limits<double>::min(), 1.0);
  std::vector<double> raw(rows);
  for (int i = 0; i < rows; ++i) raw[i] = std::pow(U(rng), -1.0 / (alpha - 1.0));  // xmin = 1
  // Rescale + cap, iterate a few times because the cap shifts the mean.
  double scale = 1.0;
  std::vector<int> len(rows);
  for (int it = 0; it < 6; ++it) {
    double sum = 0;
    for (int i = 0; i < rows; ++i) {
      double v = std::min<double>(raw[i] * scale, maxdeg);
      len[i] = std::max(1, int(std::lround(v)));
      sum += len[i];
    }
    double mean = sum / rows;
    if (mean <= 0) break;
    if (std::fabs(mean - avg) / avg < 0.01) break;
    scale *= avg / mean;
  }
  return len;
}

// Bimodal: a fraction `heavy_frac` of rows has length `heavy_len`, the rest are light,
// with the light length chosen so the overall mean is about `avg`.
// Gives a controlled, easy-to-reason-about imbalance.
inline std::vector<int> gen_bimodal(int rows, double avg, double heavy_frac, int heavy_len, uint64_t seed) {
  std::mt19937_64 rng(seed);
  long long n_heavy = std::llround(rows * heavy_frac);
  n_heavy = std::max(0LL, std::min<long long>(n_heavy, rows));
  double light = (avg * rows - double(n_heavy) * heavy_len) / std::max<long long>(1, rows - n_heavy);
  int light_len = std::max(0, int(std::lround(light)));
  std::vector<int> len(rows, light_len);
  for (long long i = 0; i < n_heavy; ++i) len[i] = heavy_len;
  std::shuffle(len.begin(), len.end(), rng);
  return len;
}

// Where heavy rows sit in the row order matters for static blocked assignment.
//   random : shuffled (default)
//   asc    : heavy rows last  (worst case for blocked static / "longest task runs last")
//   desc   : heavy rows first
//   asis   : leave generator order
inline void apply_layout(std::vector<int>& len, const std::string& layout, uint64_t seed) {
  if (layout == "random") {
    std::mt19937_64 rng(seed ^ 0x9E3779B97F4A7C15ULL);
    std::shuffle(len.begin(), len.end(), rng);
  } else if (layout == "asc") {
    std::sort(len.begin(), len.end());
  } else if (layout == "desc") {
    std::sort(len.begin(), len.end(), std::greater<int>());
  } else if (layout != "asis") {
    throw std::runtime_error("unknown layout: " + layout);
  }
}

// Build a CSR with the given row lengths; columns uniform random in [0, cols).
inline CSR build_csr(const std::vector<int>& len, int cols, uint64_t seed) {
  CSR A;
  A.rows = int(len.size());
  A.cols = cols;
  A.rowptr.assign(A.rows + 1, 0);
  long long acc = 0;
  for (int r = 0; r < A.rows; ++r) {
    A.rowptr[r] = int(acc);
    acc += len[r];
    if (acc > std::numeric_limits<int>::max())
      throw std::runtime_error("nnz exceeds 2^31-1; reduce rows or avg");
  }
  A.rowptr[A.rows] = int(acc);
  A.col.resize(size_t(acc));
  A.val.resize(size_t(acc));
  std::mt19937_64 rng(seed + 1);
  std::uniform_int_distribution<int> C(0, cols - 1);
  std::uniform_real_distribution<float> V(0.0f, 1.0f);
  for (long long j = 0; j < acc; ++j) {
    A.col[size_t(j)] = C(rng);
    A.val[size_t(j)] = V(rng);
  }
  return A;
}

// Minimal Matrix Market loader: coordinate, real|integer|pattern, general|symmetric.
// Real matrices: https://sparse.tamu.edu (e.g. web-Google, soc-LiveJournal1, com-Orkut).
inline CSR load_mtx(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path);
  std::string line;
  std::getline(in, line);
  std::string lower = line;
  std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
  if (lower.find("matrixmarket") == std::string::npos || lower.find("coordinate") == std::string::npos)
    throw std::runtime_error("only MatrixMarket coordinate format is supported");
  bool pattern = lower.find("pattern") != std::string::npos;
  bool symmetric = lower.find("symmetric") != std::string::npos;
  while (std::getline(in, line))
    if (!line.empty() && line[0] != '%') break;
  long long m, n, entries;
  {
    std::istringstream ss(line);
    ss >> m >> n >> entries;
  }
  if (m > std::numeric_limits<int>::max() || n > std::numeric_limits<int>::max())
    throw std::runtime_error("matrix too large");
  std::vector<int> I, J;
  std::vector<float> X;
  I.reserve(size_t(symmetric ? 2 * entries : entries));
  J.reserve(I.capacity());
  X.reserve(I.capacity());
  for (long long k = 0; k < entries; ++k) {
    long long i, j;
    double v = 1.0;
    if (!(in >> i >> j)) throw std::runtime_error("truncated mtx file");
    if (!pattern) in >> v;
    I.push_back(int(i - 1)); J.push_back(int(j - 1)); X.push_back(float(v));
    if (symmetric && i != j) { I.push_back(int(j - 1)); J.push_back(int(i - 1)); X.push_back(float(v)); }
  }
  if (I.size() > size_t(std::numeric_limits<int>::max())) throw std::runtime_error("nnz exceeds 2^31-1");
  CSR A;
  A.rows = int(m);
  A.cols = int(n);
  A.rowptr.assign(A.rows + 1, 0);
  for (int i : I) A.rowptr[i + 1]++;
  for (int r = 0; r < A.rows; ++r) A.rowptr[r + 1] += A.rowptr[r];
  A.col.resize(I.size());
  A.val.resize(I.size());
  std::vector<int> pos(A.rowptr.begin(), A.rowptr.end() - 1);
  for (size_t k = 0; k < I.size(); ++k) {
    int p = pos[I[k]]++;
    A.col[p] = J[k];
    A.val[p] = X[k];
  }
  return A;
}

// ---------------------------------------------------------------------------
// The per-nonzero work. K extra dependent FMAs per nonzero turn the memory-bound
// SpMV (K=0) into a compute-bound workload: K is the arithmetic-intensity knob.
// GPU kernels use exactly the same formula (see main.cu: process_row).
// ---------------------------------------------------------------------------
inline float elem_work(float v, int K) {
  for (int k = 0; k < K; ++k) v = std::fmaf(v, 0.999f, 1e-6f);
  return v;
}

// Reference result in double precision + per-row sum of |terms| (for a relative error bound).
inline void cpu_reference(const CSR& A, const std::vector<float>& x, int K,
                          std::vector<double>& y, std::vector<double>& absum) {
  y.assign(A.rows, 0.0);
  absum.assign(A.rows, 0.0);
#pragma omp parallel for schedule(dynamic, 256)
  for (int r = 0; r < A.rows; ++r) {
    double s = 0, a = 0;
    for (int j = A.rowptr[r]; j < A.rowptr[r + 1]; ++j) {
      float v = elem_work(A.val[j] * x[A.col[j]], K);
      s += v;
      a += std::fabs(v);
    }
    y[r] = s;
    absum[r] = a;
  }
}

// Timed CPU baselines (float accumulation, same work as the GPU).
inline void cpu_seq(const CSR& A, const float* x, int K, float* y) {
  for (int r = 0; r < A.rows; ++r) {
    float s = 0;
    for (int j = A.rowptr[r]; j < A.rowptr[r + 1]; ++j) s += elem_work(A.val[j] * x[A.col[j]], K);
    y[r] = s;
  }
}

inline void cpu_omp_static(const CSR& A, const float* x, int K, float* y) {
#pragma omp parallel for schedule(static)
  for (int r = 0; r < A.rows; ++r) {
    float s = 0;
    for (int j = A.rowptr[r]; j < A.rowptr[r + 1]; ++j) s += elem_work(A.val[j] * x[A.col[j]], K);
    y[r] = s;
  }
}

inline void cpu_omp_dynamic(const CSR& A, const float* x, int K, float* y) {
#pragma omp parallel for schedule(dynamic, 64)
  for (int r = 0; r < A.rows; ++r) {
    float s = 0;
    for (int j = A.rowptr[r]; j < A.rowptr[r + 1]; ++j) s += elem_work(A.val[j] * x[A.col[j]], K);
    y[r] = s;
  }
}

inline int omp_threads() {
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}

// Max over rows of |got - ref| / (absum + tiny). Rows never written (NaN) count as failure.
inline double max_rel_err(const std::vector<float>& got, const std::vector<double>& ref,
                          const std::vector<double>& absum) {
  double worst = 0;
  for (size_t r = 0; r < got.size(); ++r) {
    if (!std::isfinite(got[r])) return std::numeric_limits<double>::infinity();
    double e = std::fabs(double(got[r]) - ref[r]) / (absum[r] + 1e-6);
    worst = std::max(worst, e);
  }
  return worst;
}

}  // namespace wl
