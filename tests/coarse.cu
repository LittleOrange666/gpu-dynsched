// coarse: is the `hw` slowdown on short rows a per-row fixed cost? (Table 6 of the paper)
// The `hw` kernel launches one warp per row. Here each warp of `hw` processes R consecutive rows,
// so the grid has R times fewer blocks and every warp pays its start-up and exit once per R rows.
// The row loop is the same as process_row in src/main.cu. For comparison, static_cyclic is a
// persistent kernel (resident blocks only) in which warp w takes rows w, w+W, w+2W, ...
// Usage: coarse <rows> <row_len> [K=0] [threads=256] [reps=15]
// Output: CSV on stdout: device,rows,row_len,K,kernel,R,ms_median,ms_min,max_rel_err
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "../src/workload.hpp"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  std::fprintf(stderr, "CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

// Same layout and row loop as DevCSR / process_row / k_hw in src/main.cu, including the
// (unused here) permutation pointers and the tracing hook, so the per-row instruction count matches.
struct Dev {
  const int* rowptr; const int* col; const float* val; const float* x; float* y;
  const int* perm; const int* yperm; int rows; int K;
};
struct Trace { unsigned long long* sm_start; unsigned long long* sm_end; };

__device__ __forceinline__ unsigned get_smid() {
  unsigned r;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(r));
  return r;
}
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ void process_row(const Dev& A, int idx, int lane) {
  int r = A.perm ? A.perm[idx] : idx;
  int b = A.rowptr[r], e = A.rowptr[r + 1];
  float sum = 0.f;
  for (int j = b + lane; j < e; j += 32) {
    float v = A.val[j] * A.x[A.col[j]];
    for (int k = 0; k < A.K; ++k) v = fmaf(v, 0.999f, 1e-6f);
    sum += v;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  if (lane == 0) A.y[A.yperm ? A.yperm[idx] : r] = sum;
}

// hw with R consecutive rows per warp (R = 1 is the plain hw kernel)
__global__ void k_hw_coarse(Dev A, int R, Trace tr) {
  if (tr.sm_start && threadIdx.x == 0) {
    unsigned s = get_smid();
    if (s < 1024) atomicMin(&tr.sm_start[s], gtimer());
  }
  const int lane = threadIdx.x & 31;
  long long gw = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  long long r0 = gw * R, r1 = min(r0 + R, (long long)A.rows);
  for (long long r = r0; r < r1; ++r) process_row(A, int(r), lane);
  if (tr.sm_end) {
    __syncthreads();
    unsigned s = get_smid();
    if (threadIdx.x == 0 && s < 1024) atomicMax(&tr.sm_end[s], gtimer());
  }
}

// persistent static_cyclic over all resident warps
__global__ void k_cyclic(Dev A) {
  const int lane = threadIdx.x & 31;
  const long long W = ((long long)gridDim.x * blockDim.x) >> 5;
  for (long long r = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5; r < A.rows; r += W)
    process_row(A, int(r), lane);
}

template <class F>
static void time_kernel(F launch, int reps, float& med, float& mn) {
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  // warm up for at least 200 ms so the GPU is at boost clock
  auto w0 = std::chrono::steady_clock::now();
  for (int i = 0; i < 3 || std::chrono::steady_clock::now() - w0 < std::chrono::milliseconds(200); ++i) {
    launch();
    CK(cudaDeviceSynchronize());
  }
  std::vector<float> t(reps);
  for (int i = 0; i < reps; ++i) {
    CK(cudaEventRecord(a));
    launch();
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    CK(cudaEventElapsedTime(&t[i], a, b));
  }
  CK(cudaGetLastError());
  std::sort(t.begin(), t.end());
  med = t[reps / 2];
  mn = t[0];
  CK(cudaEventDestroy(a));
  CK(cudaEventDestroy(b));
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <rows> <row_len> [K=0] [threads=256] [reps=15]\n", argv[0]);
    return 1;
  }
  const int rows = std::atoi(argv[1]), len = std::atoi(argv[2]);
  const int K = argc > 3 ? std::atoi(argv[3]) : 0;
  const int threads = argc > 4 ? std::atoi(argv[4]) : 256;
  const int reps = argc > 5 ? std::atoi(argv[5]) : 15;
  const int wpb = threads / 32;

  wl::CSR A = wl::build_csr(wl::gen_uniform(rows, len), rows, 42);
  std::vector<float> x(rows);
  for (int i = 0; i < rows; ++i) x[i] = float((i * 2654435761u) % 1000u) / 1000.f;
  std::vector<double> ref, absum;
  wl::cpu_reference(A, x, K, ref, absum);

  int *d_rowptr, *d_col;
  float *d_val, *d_x, *d_y;
  CK(cudaMalloc(&d_rowptr, A.rowptr.size() * sizeof(int)));
  CK(cudaMalloc(&d_col, A.col.size() * sizeof(int)));
  CK(cudaMalloc(&d_val, A.val.size() * sizeof(float)));
  CK(cudaMalloc(&d_x, x.size() * sizeof(float)));
  CK(cudaMalloc(&d_y, rows * sizeof(float)));
  CK(cudaMemcpy(d_rowptr, A.rowptr.data(), A.rowptr.size() * sizeof(int), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_col, A.col.data(), A.col.size() * sizeof(int), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_val, A.val.data(), A.val.size() * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
  Dev D{d_rowptr, d_col, d_val, d_x, d_y, nullptr, nullptr, rows, K};
  const Trace noTrace{nullptr, nullptr};

  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  int bps = 0;
  CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, k_cyclic, threads, 0));

  std::vector<float> y(rows);
  auto check = [&]() {
    CK(cudaMemcpy(y.data(), d_y, rows * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemset(d_y, 0xff, rows * sizeof(float)));  // NaN: unwritten rows fail the next check
    return wl::max_rel_err(y, ref, absum);
  };
  CK(cudaMemset(d_y, 0xff, rows * sizeof(float)));

  std::printf("device,rows,row_len,K,kernel,R,ms_median,ms_min,max_rel_err\n");
  for (int R : {1, 2, 4, 8}) {
    long long warps = (rows + R - 1) / R;
    unsigned blocks = unsigned((warps + wpb - 1) / wpb);
    float med, mn;
    time_kernel([&] { k_hw_coarse<<<blocks, threads>>>(D, R, noTrace); }, reps, med, mn);
    std::printf("%s,%d,%d,%d,hw,%d,%.4f,%.4f,%.2e\n", prop.name, rows, len, K, R, med, mn, check());
  }
  {
    unsigned blocks = unsigned(prop.multiProcessorCount * bps);
    float med, mn;
    time_kernel([&] { k_cyclic<<<blocks, threads>>>(D); }, reps, med, mn);
    std::printf("%s,%d,%d,%d,static_cyclic,0,%.4f,%.4f,%.2e\n", prop.name, rows, len, K, med, mn, check());
  }
  cudaFree(d_rowptr); cudaFree(d_col); cudaFree(d_val); cudaFree(d_x); cudaFree(d_y);
  return 0;
}
