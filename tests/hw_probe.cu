// hw_probe: why is the non-persistent `hw` kernel slow when each block has little work?
// Each block records (smid, start, end) with clock64 (per-SM cycle counter, so only compared
// within one SM). From that we get, per SM:
//   * achieved resident blocks = sum(block lifetimes) / SM busy span        (Little's law)
//   * theoretical resident blocks from the occupancy API
//   * mean block lifetime, and the mean "refill gap": time from a block ending to the next
//     block starting on that SM while the grid still has blocks left.
// Usage: hw_probe <rows> <row_len> <threads> [K] [blocks_per_sm_cap] [smem_carveout_pct]
// The cap is enforced with dynamic shared memory, to measure time vs. occupancy.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  std::fprintf(stderr, "CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

struct Rec { unsigned sm; unsigned pad; long long t0, t1; };

__global__ void k_hw_probe(const int* rowptr, const int* col, const float* val, const float* x,
                           float* y, int rows, int K, Rec* rec) {
  long long t0 = clock64();
  int lane = threadIdx.x & 31;
  long long gw = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (gw < rows) {
    int b = rowptr[gw], e = rowptr[gw + 1];
    float s = 0.f;
    for (int j = b + lane; j < e; j += 32) {
      float v = val[j] * x[col[j]];
      for (int k = 0; k < K; ++k) v = fmaf(v, 0.999f, 1e-6f);
      s += v;
    }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0) y[gw] = s;
  }
  __shared__ long long s_t0;
  if (threadIdx.x == 0) s_t0 = t0;  // thread 0 is (roughly) the first to start
  __syncthreads();                   // block is released only when every warp is done
  if (threadIdx.x == 0) {
    unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    rec[blockIdx.x] = Rec{sm, 0, s_t0, clock64()};
  }
}

int main(int argc, char** argv) {
  if (argc < 4) { std::fprintf(stderr, "usage: hw_probe rows row_len threads [K] [cap] [carveout_pct]\n"); return 1; }
  const int rows = std::atoi(argv[1]), len = std::atoi(argv[2]), threads = std::atoi(argv[3]);
  const int K = argc > 4 ? std::atoi(argv[4]) : 0;
  const int cap = argc > 5 ? std::atoi(argv[5]) : 0;
  const long long nnz = (long long)rows * len;
  std::vector<int> rp(rows + 1), col(nnz);
  std::vector<float> val(nnz, 1.f), x(rows, 1.f);
  std::mt19937 g(1);
  std::uniform_int_distribution<int> U(0, rows - 1);
  for (int i = 0; i <= rows; ++i) rp[i] = int((long long)i * len);
  for (auto& c : col) c = U(g);
  int *dr, *dc; float *dv, *dx, *dy; Rec* drec;
  const long long blocks = ((long long)rows * 32 + threads - 1) / threads;
  CK(cudaMalloc(&dr, rp.size() * 4)); CK(cudaMalloc(&dc, nnz * 4)); CK(cudaMalloc(&dv, nnz * 4));
  CK(cudaMalloc(&dx, rows * 4)); CK(cudaMalloc(&dy, rows * 4)); CK(cudaMalloc(&drec, blocks * sizeof(Rec)));
  CK(cudaMemcpy(dr, rp.data(), rp.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dc, col.data(), nnz * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dv, val.data(), nnz * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dx, x.data(), rows * 4, cudaMemcpyHostToDevice));

  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  // optional 6th arg: shared-memory carveout in percent (hint). The cap uses a lot of dynamic smem,
  // which shrinks L1; pass 100 so the uncapped baseline runs with the same small L1.
  if (argc > 6) CK(cudaFuncSetAttribute(k_hw_probe, cudaFuncAttributePreferredSharedMemoryCarveout, std::atoi(argv[6])));
  size_t smem = 0;
  if (cap > 0) {  // smallest dynamic smem that limits residency to `cap` blocks per SM
    CK(cudaFuncSetAttribute(k_hw_probe, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)p.sharedMemPerBlockOptin - 1024));
    for (smem = 256; smem <= p.sharedMemPerBlockOptin - 1024; smem += 256) {
      int o; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, k_hw_probe, threads, smem));
      if (o <= cap) break;
    }
  }
  int occ = 0; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_hw_probe, threads, smem));
  cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
  // warm up ~300 ms so clocks settle, then time the median of 15
  for (int i = 0; i < 2000; ++i) {
    k_hw_probe<<<(unsigned)blocks, threads, smem>>>(dr, dc, dv, dx, dy, rows, K, drec);
    if (i % 50 == 0) { CK(cudaDeviceSynchronize()); }
  }
  std::vector<float> ts;
  for (int i = 0; i < 15; ++i) {
    CK(cudaEventRecord(a));
    k_hw_probe<<<(unsigned)blocks, threads, smem>>>(dr, dc, dv, dx, dy, rows, K, drec);
    CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
    float ms; CK(cudaEventElapsedTime(&ms, a, b)); ts.push_back(ms);
  }
  std::sort(ts.begin(), ts.end());
  std::vector<Rec> rec(blocks);
  CK(cudaMemcpy(rec.data(), drec, blocks * sizeof(Rec), cudaMemcpyDeviceToHost));

  // per-SM analysis
  const int S = p.multiProcessorCount;
  std::vector<std::vector<Rec>> per(1024);
  for (auto& r : rec) per[r.sm].push_back(r);
  double sum_life = 0, sum_span = 0, sum_gap = 0; long long ngap = 0, nb = 0;
  for (auto& v : per) {
    if (v.empty()) continue;
    long long lo = v[0].t0, hi = v[0].t1;
    for (auto& r : v) { lo = std::min(lo, r.t0); hi = std::max(hi, r.t1); sum_life += double(r.t1 - r.t0); }
    sum_span += double(hi - lo); nb += v.size();
    // refill gap: sort ends and starts; each start (after the first `occ` ones) is matched to
    // the earliest unmatched end before it -> how long a freed slot stayed empty
    std::vector<long long> st, en;
    for (auto& r : v) { st.push_back(r.t0); en.push_back(r.t1); }
    std::sort(st.begin(), st.end()); std::sort(en.begin(), en.end());
    size_t k = 0;
    for (size_t i = std::min<size_t>(occ, st.size()); i < st.size(); ++i, ++k) {
      if (k < en.size() && en[k] <= st[i]) { sum_gap += double(st[i] - en[k]); ++ngap; }
    }
  }
  std::printf("%s rows=%d len=%d threads=%d K=%d blocks=%lld | median %.3f ms | "
              "occ_theory=%d blk/SM (%d warps) | achieved=%.2f blk/SM (%.0f%%) | "
              "life=%.0f cyc | refill_gap=%.0f cyc (%.1f%% of life) | blocks/SM=%.0f\n",
              p.name, rows, len, threads, K, blocks, ts[ts.size() / 2], occ, occ * threads / 32,
              sum_life / sum_span, 100.0 * sum_life / sum_span / occ, sum_life / nb,
              ngap ? sum_gap / ngap : 0.0, ngap ? 100.0 * (sum_gap / ngap) / (sum_life / nb) : 0.0,
              double(nb) / S);
  return 0;
}
