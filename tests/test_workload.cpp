// Host-only tests for workload.hpp. Build: g++ -O2 -fopenmp -std=c++17 tests/test_workload.cpp -o test_workload
#include "../src/workload.hpp"
#include <cassert>
#include <cstdio>
#include <fstream>

static int fails = 0;
#define EXPECT(c)                                                        \
  do {                                                                   \
    if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } \
  } while (0)

static void check_csr(const wl::CSR& A) {
  EXPECT(int(A.rowptr.size()) == A.rows + 1);
  EXPECT(A.rowptr[0] == 0);
  for (int r = 0; r < A.rows; ++r) EXPECT(A.rowptr[r] <= A.rowptr[r + 1]);
  EXPECT(size_t(A.nnz()) == A.col.size());
  for (int c : A.col) EXPECT(c >= 0 && c < A.cols);
}

int main() {
  // power-law: mean close to target, skew increases as alpha decreases, cap respected
  {
    auto l3 = wl::gen_powerlaw(200000, 16, 3.0, 65536, 1);
    auto l2 = wl::gen_powerlaw(200000, 16, 2.0, 65536, 1);
    auto l16 = wl::gen_powerlaw(200000, 16, 1.6, 65536, 1);
    auto A3 = wl::build_csr(l3, 200000, 1), A2 = wl::build_csr(l2, 200000, 1), A16 = wl::build_csr(l16, 200000, 1);
    check_csr(A2);
    auto s3 = wl::len_stats(A3), s2 = wl::len_stats(A2), s16 = wl::len_stats(A16);
    std::printf("powerlaw alpha=3.0 mean=%.2f cv=%.2f max=%d\n", s3.mean, s3.cv, s3.max);
    std::printf("powerlaw alpha=2.0 mean=%.2f cv=%.2f max=%d\n", s2.mean, s2.cv, s2.max);
    std::printf("powerlaw alpha=1.6 mean=%.2f cv=%.2f max=%d\n", s16.mean, s16.cv, s16.max);
    EXPECT(std::fabs(s2.mean - 16) / 16 < 0.05);
    EXPECT(std::fabs(s3.mean - 16) / 16 < 0.05);
    EXPECT(s3.cv < s2.cv && s2.cv < s16.cv);
    EXPECT(s16.max <= 65536);
  }
  // uniform: no skew
  {
    auto A = wl::build_csr(wl::gen_uniform(1000, 8), 1000, 2);
    auto s = wl::len_stats(A);
    EXPECT(s.cv == 0 && s.mean == 8);
  }
  // bimodal: mean and heavy count
  {
    auto l = wl::gen_bimodal(100000, 16, 0.001, 4096, 3);
    long long heavy = std::count(l.begin(), l.end(), 4096);
    double mean = std::accumulate(l.begin(), l.end(), 0.0) / l.size();
    std::printf("bimodal heavy=%lld mean=%.2f light=%d\n", heavy, mean, l[std::find_if(l.begin(), l.end(), [](int v){return v!=4096;}) - l.begin()]);
    EXPECT(heavy == 100);
    EXPECT(std::fabs(mean - 16) < 0.6);
  }
  // layout
  {
    auto l = wl::gen_powerlaw(10000, 16, 2.0, 4096, 4);
    auto asc = l; wl::apply_layout(asc, "asc", 4);
    EXPECT(std::is_sorted(asc.begin(), asc.end()));
    auto desc = l; wl::apply_layout(desc, "desc", 4);
    EXPECT(std::is_sorted(desc.rbegin(), desc.rend()));
    auto rnd = l; wl::apply_layout(rnd, "random", 4);
    std::sort(rnd.begin(), rnd.end());
    EXPECT(rnd == asc);  // permutation of the same multiset
  }
  // Matrix Market: symmetric pattern, 1-based, mirrored entries
  {
    const char* path = "test_tmp.mtx";
    {
      std::ofstream f(path);
      f << "%%MatrixMarket matrix coordinate pattern symmetric\n% comment\n4 4 4\n1 1\n2 1\n3 2\n4 4\n";
    }
    auto A = wl::load_mtx(path);
    check_csr(A);
    EXPECT(A.rows == 4 && A.nnz() == 6);  // 2 diagonal + 2*2 mirrored off-diagonal
    EXPECT(A.rowptr[1] - A.rowptr[0] == 2);  // row 0: (0,0),(0,1)
    std::remove(path);
  }
  // CPU kernels agree with the double reference, for K = 0 and K > 0
  {
    auto A = wl::build_csr(wl::gen_powerlaw(50000, 16, 1.8, 8192, 5), 50000, 5);
    std::vector<float> x(A.cols);
    for (int i = 0; i < A.cols; ++i) x[i] = float((i * 2654435761u) % 1000) / 1000.f;
    for (int K : {0, 16}) {
      std::vector<double> ref, ab;
      wl::cpu_reference(A, x, K, ref, ab);
      std::vector<float> y1(A.rows), y2(A.rows), y3(A.rows);
      wl::cpu_seq(A, x.data(), K, y1.data());
      wl::cpu_omp_static(A, x.data(), K, y2.data());
      wl::cpu_omp_dynamic(A, x.data(), K, y3.data());
      double e1 = wl::max_rel_err(y1, ref, ab), e2 = wl::max_rel_err(y2, ref, ab), e3 = wl::max_rel_err(y3, ref, ab);
      std::printf("K=%d rel err seq=%.2e omp_static=%.2e omp_dyn=%.2e (threads=%d)\n", K, e1, e2, e3, wl::omp_threads());
      EXPECT(e1 < 1e-3 && e2 < 1e-3 && e3 < 1e-3);
      std::vector<float> bad = y1; bad[7] = std::nanf("");
      EXPECT(!(wl::max_rel_err(bad, ref, ab) < 1e-3));  // unwritten rows are caught
    }
  }
  std::printf(fails ? "TESTS FAILED (%d)\n" : "ALL TESTS PASSED\n", fails);
  return fails ? 1 : 0;
}
