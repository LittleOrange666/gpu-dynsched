// atomic_probe: saturated throughput of the single global work-queue counter.
// Runs the `dyn` kernel's grab loop with an empty task body: lane 0 of every warp does
// atomicAdd(&head, 1) and broadcasts the result, until N items have been handed out.
// Same launch shape as dynsched's persistent kernels (threads per block, resident blocks per SM,
// %smid filter), so N / time is the highest rate at which `dyn` with G=1 can obtain rows.
// The dyn G=1 time cannot drop below N / rate, which gives a quantitative floor for its penalty.
// Usage: atomic_probe [N=1048576] [threads=256] [reps=15]
// Output (CSV on stdout): device,sms_total,sms_used,N,threads,ms_median,ms_min,ms_max,gops
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  std::fprintf(stderr, "CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

__device__ __forceinline__ unsigned get_smid() {
  unsigned s;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
  return s;
}

__global__ void k_grab(int* head, int n, int active_sms, int* sink) {
  if (int(get_smid()) >= active_sms) return;
  const int lane = threadIdx.x & 31;
  int count = 0;
  while (true) {
    int r = 0;
    if (lane == 0) r = atomicAdd(head, 1);
    r = __shfl_sync(0xffffffffu, r, 0);
    if (r >= n) break;
    ++count;
  }
  if (lane == 0 && count < 0) sink[0] = count;  // never true; keeps the loop from being removed
}

static float time_once(int* head, int* sink, int n, int sms, int blocks, int threads) {
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  CK(cudaMemsetAsync(head, 0, sizeof(int)));
  CK(cudaEventRecord(a));
  k_grab<<<blocks, threads>>>(head, n, sms, sink);
  CK(cudaEventRecord(b));
  CK(cudaEventSynchronize(b));
  CK(cudaGetLastError());
  float ms = 0.f;
  CK(cudaEventElapsedTime(&ms, a, b));
  CK(cudaEventDestroy(a));
  CK(cudaEventDestroy(b));
  return ms;
}

int main(int argc, char** argv) {
  const int n = argc > 1 ? std::atoi(argv[1]) : 1 << 20;
  const int threads = argc > 2 ? std::atoi(argv[2]) : 256;
  const int reps = argc > 3 ? std::atoi(argv[3]) : 15;
  if (n <= 0 || threads <= 0 || threads % 32 != 0 || reps <= 0) {
    std::fprintf(stderr, "usage: atomic_probe [N>0] [threads, multiple of 32] [reps>0]\n");
    return 1;
  }

  cudaDeviceProp p;
  CK(cudaGetDeviceProperties(&p, 0));
  int bps = 0;
  CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, k_grab, threads, 0));
  const int blocks = p.multiProcessorCount * bps;

  int *head, *sink;
  CK(cudaMalloc(&head, sizeof(int)));
  CK(cudaMalloc(&sink, sizeof(int)));

  // Warm up for about 200 ms so the GPU leaves its idle clocks.
  for (float spent = 0.f; spent < 200.f;)
    spent += time_once(head, sink, n, p.multiProcessorCount, blocks, threads);

  std::vector<int> sm_list;
  for (int k = 1; k < p.multiProcessorCount; k *= 2) sm_list.push_back(k);
  sm_list.push_back(p.multiProcessorCount);

  std::printf("device,sms_total,sms_used,N,threads,ms_median,ms_min,ms_max,gops\n");
  for (int sms : sm_list) {
    std::vector<float> t(reps);
    for (int i = 0; i < reps; ++i) t[i] = time_once(head, sink, n, sms, blocks, threads);
    std::sort(t.begin(), t.end());
    const float med = t[reps / 2];
    std::printf("%s,%d,%d,%d,%d,%.4f,%.4f,%.4f,%.4f\n", p.name, p.multiProcessorCount, sms, n,
                threads, med, t.front(), t.back(), n / (med * 1e6));
  }
  CK(cudaFree(head));
  CK(cudaFree(sink));
  return 0;
}
