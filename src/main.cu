// main.cu — GPU task-assignment study: static vs. dynamic vs. hierarchical-dynamic
// assignment of irregular tasks (CSR rows), with SM-count scaling.
//
// One task = one CSR row, processed by one warp. Row length = task cost.
// Per nonzero:  v = val*x[col];  repeat K times: v = fma(v, 0.999, 1e-6);  y[row] += v
// (K = 0 is plain SpMV, memory-bound; larger K is compute-bound.)
//
// Variants (all persistent except `hw`):
//   hw             one warp per row, full grid; the hardware block scheduler does the
//                  (block-granularity) dynamic assignment. Baseline.
//   static_block   each virtual warp gets a contiguous range of rows    (Lecture 11: blocked)
//   static_cyclic  virtual warp w gets rows w, w+W, w+2W, ...           (Lecture 11: interleaved)
//   dyn            global atomic counter, a warp grabs G rows per atomic (work queue, granularity G)
//   dyn_hier       a block grabs S = G*warps*factor rows with one global atomic, its warps then
//                  share them through a shared-memory counter (two-level queue: fewer global atomics)
//   dyn_guided     like dyn, but chunk = max(G, remaining_rows / active_warps) (OpenMP guided:
//                  big chunks first, shrinking toward G)
//   dyn_nnz        like dyn, but chunks are cut by cost, not row count: row cost = nnz + ROW_COST,
//                  each chunk costs about G average rows (a row heavier than that is a chunk of its own).
//                  Chunk boundaries are precomputed on the GPU; that cost is reported as chunk_ms.
// Orthogonal option --order: process rows in descending-cost order (LPT, "longest first"):
//   sorted         the CSR is physically reordered by row length (rowptr/col/val rebuilt), so the
//                  kernels stream memory exactly as in natural order; only y is scattered back.
//   sorted_idx     rows are visited through a permutation (no reorder): ablation for the locality cost.
//   shuffled       the CSR is physically reordered by a fixed random permutation (breaks up clustered
//                  heavy rows of real matrices); the permutation is built on the host and not timed.
// The sort (+ reorder) cost is reported separately as prep_ms.
//
// SM scaling: persistent kernels launch (#SM x max-resident-blocks) blocks; blocks whose %smid is
// >= the requested SM count exit at once, so only the first k SMs do work. The SMs actually used are
// measured (sms_used) from a traced run.
#include <cuda_runtime.h>
#include <thrust/copy.h>
#include <thrust/device_ptr.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/execution_policy.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <string>
#include <vector>

#ifdef USE_CUSPARSE
#include <cusparse.h>
#endif

#include "workload.hpp"

#define CK(x)                                                                              \
  do {                                                                                     \
    cudaError_t e_ = (x);                                                                  \
    if (e_ != cudaSuccess) {                                                               \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
      std::exit(1);                                                                        \
    }                                                                                      \
  } while (0)

static constexpr unsigned FULL = 0xffffffffu;
static constexpr int MAX_SMID = 1024;  // size of per-SM trace arrays (> any %nsmid)

// ---------------------------------------------------------------------------
// Device side
// ---------------------------------------------------------------------------
struct Ctl {
  int head;    // dynamic work-queue head (next row index)
  int ticket;  // virtual-block ticket for static variants
};

struct DevCSR {
  const int* rowptr;
  const int* col;
  const float* val;
  const float* x;
  float* y;
  const int* perm;   // sorted_idx: processing position -> row of rowptr (nullptr = identity)
  const int* yperm;  // sorted: processing position -> original row index for y (nullptr = identity)
  int rows;
  int K;
};

struct Trace {  // nullptr pointers = tracing off
  unsigned long long* sm_start;
  unsigned long long* sm_end;
};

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

// One warp processes one row (task). Lanes stride over the nonzeros, then a warp reduction.
__device__ __forceinline__ void process_row(const DevCSR& A, int idx, int lane) {
  int r = A.perm ? A.perm[idx] : idx;
  int b = A.rowptr[r], e = A.rowptr[r + 1];
  float sum = 0.f;
  for (int j = b + lane; j < e; j += 32) {
    float v = A.val[j] * A.x[A.col[j]];
    for (int k = 0; k < A.K; ++k) v = fmaf(v, 0.999f, 1e-6f);
    sum += v;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(FULL, sum, o);
  if (lane == 0) A.y[A.yperm ? A.yperm[idx] : r] = sum;
}

// Block prologue for persistent kernels: drop blocks that landed on SMs we are not using.
__device__ __forceinline__ bool block_enter(int active_sms, const Trace& tr) {
  unsigned s = get_smid();
  if (int(s) >= active_sms) return false;  // uniform per block
  if (tr.sm_start && threadIdx.x == 0 && s < MAX_SMID) atomicMin(&tr.sm_start[s], gtimer());
  return true;
}

__device__ __forceinline__ void block_exit(const Trace& tr) {
  if (tr.sm_end) {
    __syncthreads();
    unsigned s = get_smid();
    if (threadIdx.x == 0 && s < MAX_SMID) atomicMax(&tr.sm_end[s], gtimer());
  }
}

// --- hw: non-persistent, one warp per row -----------------------------------
__global__ void k_hw(DevCSR A, Trace tr) {
  if (tr.sm_start && threadIdx.x == 0) {
    unsigned s = get_smid();
    if (s < MAX_SMID) atomicMin(&tr.sm_start[s], gtimer());
  }
  int lane = threadIdx.x & 31;
  long long gw = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (gw < A.rows) process_row(A, int(gw), lane);
  block_exit(tr);
}

// --- static_block / static_cyclic -------------------------------------------
// Blocks claim virtual-block ids from a ticket so the partition covers all rows even if
// fewer physical blocks survive the SM filter (a block may then serve several vblocks).
template <bool CYCLIC>
__global__ void k_static(DevCSR A, Ctl* ctl, int active_sms, int vblocks, Trace tr) {
  if (!block_enter(active_sms, tr)) return;
  __shared__ int s_vb;
  const int lane = threadIdx.x & 31, wib = threadIdx.x >> 5, wpb = blockDim.x >> 5;
  const long long W = (long long)vblocks * wpb;
  while (true) {
    if (threadIdx.x == 0) s_vb = atomicAdd(&ctl->ticket, 1);
    __syncthreads();
    int vb = s_vb;
    __syncthreads();
    if (vb >= vblocks) break;
    long long w = (long long)vb * wpb + wib;
    if (CYCLIC) {
      for (long long r = w; r < A.rows; r += W) process_row(A, int(r), lane);
    } else {
      long long r0 = w * A.rows / W, r1 = (w + 1) * A.rows / W;
      for (long long r = r0; r < r1; ++r) process_row(A, int(r), lane);
    }
  }
  block_exit(tr);
}

// --- dyn: global work queue, G rows per atomic -------------------------------
__global__ void k_dyn(DevCSR A, Ctl* ctl, int active_sms, int G, Trace tr) {
  if (!block_enter(active_sms, tr)) return;
  const int lane = threadIdx.x & 31;
  while (true) {
    int r0 = 0;
    if (lane == 0) r0 = atomicAdd(&ctl->head, G);
    r0 = __shfl_sync(FULL, r0, 0);
    if (r0 >= A.rows) break;
    int r1 = min(r0 + G, A.rows);
    for (int r = r0; r < r1; ++r) process_row(A, r, lane);
  }
  block_exit(tr);
}

// --- dyn_hier: two-level queue (global per block, shared per warp) ----------
__global__ void k_dyn_hier(DevCSR A, Ctl* ctl, int active_sms, int G, int S, Trace tr) {
  if (!block_enter(active_sms, tr)) return;
  __shared__ int s_base, s_end, s_next;
  const int lane = threadIdx.x & 31;
  while (true) {
    if (threadIdx.x == 0) {
      int b = atomicAdd(&ctl->head, S);
      s_base = b;
      s_end = min(b + S, A.rows);
      s_next = b;
    }
    __syncthreads();
    if (s_base >= A.rows) break;  // uniform
    while (true) {
      int r0 = 0;
      if (lane == 0) r0 = atomicAdd(&s_next, G);
      r0 = __shfl_sync(FULL, r0, 0);
      if (r0 >= s_end) break;
      int r1 = min(r0 + G, s_end);
      for (int r = r0; r < r1; ++r) process_row(A, r, lane);
    }
    __syncthreads();  // everyone done with this superchunk before thread 0 overwrites it
  }
  block_exit(tr);
}

// --- dyn_guided: chunk shrinks with the remaining work (OpenMP guided) -------
__global__ void k_dyn_guided(DevCSR A, Ctl* ctl, int active_sms, int G, int warps, Trace tr) {
  if (!block_enter(active_sms, tr)) return;
  const int lane = threadIdx.x & 31;
  while (true) {
    int r0 = 0, r1 = 0;
    if (lane == 0) {
      int h = *(volatile int*)&ctl->head;  // stale read is fine: it only sizes the chunk
      int chunk = max(G, (A.rows - h) / warps);
      r0 = atomicAdd(&ctl->head, chunk);
      r1 = min(r0 + chunk, A.rows);
    }
    r0 = __shfl_sync(FULL, r0, 0);
    r1 = __shfl_sync(FULL, r1, 0);
    if (r0 >= A.rows) break;
    for (int r = r0; r < r1; ++r) process_row(A, r, lane);
  }
  block_exit(tr);
}

// --- dyn_nnz: one atomic per cost-bounded chunk [cstart[c], cstart[c+1]) -----
__global__ void k_dyn_nnz(DevCSR A, Ctl* ctl, int active_sms, const int* cstart, int nchunks, Trace tr) {
  if (!block_enter(active_sms, tr)) return;
  const int lane = threadIdx.x & 31;
  while (true) {
    int c = 0;
    if (lane == 0) c = atomicAdd(&ctl->head, 1);
    c = __shfl_sync(FULL, c, 0);
    if (c >= nchunks) break;
    const int r1 = cstart[c + 1];
    for (int r = cstart[c]; r < r1; ++r) process_row(A, r, lane);
  }
  block_exit(tr);
}

__global__ void k_row_len(const int* rowptr, int rows, int* len) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < rows) len[i] = rowptr[i + 1] - rowptr[i];
}

// dyn_nnz cost of a row = nnz + ROW_COST: the fixed per-row work (rowptr read, warp reduction,
// store) is about one warp iteration. Without it, long runs of empty rows (e.g. sorted real graphs)
// collapse into one huge "free" chunk that a single warp must walk.
static constexpr int ROW_COST = 32;

// Cost of the row at processing position i (through perm if given).
__global__ void k_cost_in_order(const int* rowptr, const int* perm, int rows, int* cost) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < rows) {
    int r = perm ? perm[i] : i;
    cost[i] = rowptr[r + 1] - rowptr[r] + ROW_COST;
  }
}

// flag[i] = 1 if position i starts a new chunk: the cumulative nnz before it crosses a multiple of T.
__global__ void k_chunk_flags(const long long* cum, int rows, long long T, int* flag) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < rows) flag[i] = (i == 0) || (cum[i] / T != cum[i - 1] / T) ? 1 : 0;
}

struct NonZero {
  __host__ __device__ bool operator()(int v) const { return v != 0; }
};

// Physical reorder: one warp copies source row perm[i] to new position i.
__global__ void k_gather_rows(const int* rowptr, const int* col, const float* val, const int* perm,
                              const int* rowptr2, int rows, int* col2, float* val2) {
  long long gw = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (gw >= rows) return;
  int src = perm[gw], b = rowptr[src], e = rowptr[src + 1], d = rowptr2[gw];
  for (int j = lane; j < e - b; j += 32) {
    col2[d + j] = col[b + j];
    val2[d + j] = val[b + j];
  }
}

// ---------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------
struct Args {
  std::map<std::string, std::string> kv;
  std::string get(const std::string& k, const std::string& d) const {
    auto it = kv.find(k);
    return it == kv.end() ? d : it->second;
  }
};

static Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    if (k == "-h" || k == "--help") { a.kv["help"] = "1"; continue; }
    if (k.rfind("--", 0) != 0) { std::fprintf(stderr, "bad arg %s\n", argv[i]); std::exit(1); }
    k = k.substr(2);
    if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) a.kv[k] = argv[++i];
    else a.kv[k] = "1";
  }
  return a;
}

static std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> out;
  size_t p = 0;
  while (p <= s.size()) {
    size_t q = s.find(',', p);
    if (q == std::string::npos) q = s.size();
    if (q > p) out.push_back(s.substr(p, q - p));
    p = q + 1;
  }
  return out;
}

static std::vector<int> split_int(const std::string& s) {
  std::vector<int> v;
  for (auto& t : split(s)) v.push_back(std::stoi(t));
  return v;
}

static const char* USAGE = R"(gpu-dynsched — static vs dynamic task assignment on GPUs

Workload (one of):
  --gen powerlaw  --rows N --avg D --alpha A --maxdeg M      (default; smaller alpha = more skew)
  --gen uniform   --rows N --avg D                            (no-skew control)
  --gen bimodal   --rows N --avg D --heavy-frac F --heavy-len L
  --mtx file.mtx                                              (real matrix, Matrix Market)
  --layout random|asc|desc|asis   row order of generated rows (asc = heavy rows last)
  --seed S

Experiment lists (comma separated, every combination is run):
  --variants hw,static_block,static_cyclic,dyn,dyn_hier,dyn_guided,dyn_nnz
  --G 1,4,16,64            rows per grab (dyn, dyn_hier); minimum chunk (dyn_guided);
                           chunk ~ G average rows of cost nnz+32 (dyn_nnz)
  --hier-factor 4          dyn_hier superchunk = G * warps_per_block * factor
  --sms all|pow2|1,2,4,... SMs used by persistent kernels ("all" = no filter, pow2 = 1,2,4..+all)
  --order natural,sorted,sorted_idx,shuffled
                           longest rows first (LPT): sorted = CSR physically reordered,
                           sorted_idx = visited through a permutation (no reorder)
                           shuffled = CSR physically reordered by a fixed random permutation
  --K 0,32                 extra FMAs per nonzero (0 = plain SpMV)
  --threads 256            threads per block
  --bps N                  cap resident blocks per SM of the persistent kernels (occupancy sweep)

Measurement:
  --warmup 3 --reps 10     GPU timing: median/min/max over reps (cudaEvent)
  --cpu 1|0 --cpu-reps 3   CPU baselines (seq, OpenMP static, OpenMP dynamic)
  --cusparse 1|0           cuSPARSE SpMV baseline (K=0 only; needs USE_CUSPARSE build)
  --csv results.csv        append results (header written if file is new)
  --tag text               free-form label stored in every row
  --check                  small quick correctness run of every variant, then exit
)";

struct Row {  // one CSV line
  std::map<std::string, std::string> f;
  template <class T> void set(const std::string& k, T v) { f[k] = std::to_string(v); }
  void set(const std::string& k, double v) {
    char b[64];
    std::snprintf(b, sizeof b, "%.6g", v);
    f[k] = b;
  }
  void set(const std::string& k, const std::string& v) { f[k] = v; }
  void set(const std::string& k, const char* v) { f[k] = v; }
};

static const std::vector<std::string> COLS = {
    "tag", "device", "sms_total", "cc", "workload", "rows", "nnz", "len_mean", "len_cv", "len_max",
    "layout", "alpha", "K", "order", "variant", "G", "sms_req", "sms_used", "threads",
    "blocks_per_sm", "prep_ms", "ms_median", "ms_min", "ms_max", "gflops", "gbps", "idle_frac",
    "max_rel_err", "valid", "chunk_ms"};

struct CsvOut {
  FILE* fp = nullptr;
  explicit CsvOut(const std::string& path) {
    FILE* t = std::fopen(path.c_str(), "r");
    bool exists = false;
    if (t) { std::fseek(t, 0, SEEK_END); exists = std::ftell(t) > 0; std::fclose(t); }
    fp = std::fopen(path.c_str(), "a");
    if (!fp) { std::perror(path.c_str()); std::exit(1); }
    if (!exists) {
      for (size_t i = 0; i < COLS.size(); ++i) std::fprintf(fp, "%s%s", COLS[i].c_str(), i + 1 < COLS.size() ? "," : "\n");
    }
  }
  void write(const Row& r) {
    for (size_t i = 0; i < COLS.size(); ++i) {
      auto it = r.f.find(COLS[i]);
      std::fprintf(fp, "%s%s", it == r.f.end() ? "" : it->second.c_str(), i + 1 < COLS.size() ? "," : "\n");
    }
    std::fflush(fp);
  }
  ~CsvOut() { if (fp) std::fclose(fp); }
};

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

struct Timing { double med, mn, mx; };

static Timing time_gpu(const std::function<void()>& launch, int warmup, int reps) {
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  // Warm up for at least `warmup` launches AND ~200 ms, so the GPU is back at boost clocks even
  // after a long CPU-only phase (CPU baselines / reference) let it drop to idle clocks.
  const auto w0 = std::chrono::steady_clock::now();
  for (int i = 0; i < warmup || std::chrono::steady_clock::now() - w0 < std::chrono::milliseconds(200); ++i) {
    launch();
    CK(cudaDeviceSynchronize());
  }
  std::vector<double> t;
  for (int i = 0; i < reps; ++i) {
    CK(cudaEventRecord(a));
    launch();
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms;
    CK(cudaEventElapsedTime(&ms, a, b));
    t.push_back(ms);
  }
  CK(cudaGetLastError());
  CK(cudaEventDestroy(a));
  CK(cudaEventDestroy(b));
  return {median(t), *std::min_element(t.begin(), t.end()), *std::max_element(t.begin(), t.end())};
}

static Timing time_cpu(const std::function<void()>& f, int reps) {
  std::vector<double> t;
  for (int i = 0; i < reps; ++i) {
    auto s = std::chrono::steady_clock::now();  // monotonic (system clock can jump, e.g. WSL time sync)
    f();
    auto e = std::chrono::steady_clock::now();
    t.push_back(std::chrono::duration<double, std::milli>(e - s).count());
  }
  return {median(t), *std::min_element(t.begin(), t.end()), *std::max_element(t.begin(), t.end())};
}

// Max resident blocks per SM for a kernel (uses the typed runtime-API overload).
template <class Kernel>
static int occupancy(Kernel kern, int threads) {
  int b = 0;
  CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, kern, threads, 0));
  return std::max(1, b);
}

static std::string clean(std::string s) {
  for (auto& c : s) if (c == ',' || c == '\n') c = ' ';
  return s;
}

int main(int argc, char** argv) {
  Args args = parse(argc, argv);
  if (args.kv.count("help")) { std::fputs(USAGE, stdout); return 0; }
  const bool check = args.kv.count("check") > 0;

  // ---------------- workload ----------------
  const uint64_t seed = std::stoull(args.get("seed", "42"));
  std::string workload, layout = args.get("layout", "random");
  double alpha = 0;
  wl::CSR A;
  if (args.kv.count("mtx")) {
    A = wl::load_mtx(args.get("mtx", ""));
    workload = "mtx:" + clean(args.get("mtx", ""));
    layout = "asis";
  } else {
    std::string gen = args.get("gen", "powerlaw");
    int rows = std::stoi(args.get("rows", check ? "200000" : "4194304"));
    double avg = std::stod(args.get("avg", "16"));
    std::vector<int> len;
    if (gen == "uniform") len = wl::gen_uniform(rows, int(avg));
    else if (gen == "powerlaw") {
      alpha = std::stod(args.get("alpha", "2.0"));
      len = wl::gen_powerlaw(rows, avg, alpha, std::stoi(args.get("maxdeg", "4096")), seed);
    } else if (gen == "bimodal") {
      len = wl::gen_bimodal(rows, avg, std::stod(args.get("heavy-frac", "0.001")),
                            std::stoi(args.get("heavy-len", "4096")), seed);
    } else { std::fprintf(stderr, "unknown --gen %s\n", gen.c_str()); return 1; }
    wl::apply_layout(len, layout, seed);
    A = wl::build_csr(len, rows, seed);
    workload = gen;
  }
  const wl::LenStats ls = wl::len_stats(A);
  std::printf("workload %s: rows=%d nnz=%lld mean=%.2f cv=%.2f max=%d empty=%lld\n", workload.c_str(),
              A.rows, A.nnz(), ls.mean, ls.cv, ls.max, ls.empty_rows);

  std::vector<float> x(A.cols);
  {
    std::mt19937 rng(unsigned(seed) + 7);
    std::uniform_real_distribution<float> U(0.f, 1.f);
    for (auto& v : x) v = U(rng);
  }

  // ---------------- device ----------------
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  const int numSMs = prop.multiProcessorCount;
  const std::string devname = clean(prop.name);
  const std::string cc = std::to_string(prop.major) + "." + std::to_string(prop.minor);
  std::printf("device %s, %d SMs, cc %s, %.1f GB\n", devname.c_str(), numSMs, cc.c_str(),
              prop.totalGlobalMem / 1e9);
  if (args.kv.count("info")) { std::printf("SMS=%d\n", numSMs); return 0; }

  int *d_rowptr, *d_col, *d_perm, *d_len;
  float *d_val, *d_x, *d_y;
  Ctl* d_ctl;
  unsigned long long *d_sm_start, *d_sm_end;
  const size_t nnz = size_t(A.nnz());
  CK(cudaMalloc(&d_rowptr, sizeof(int) * (A.rows + 1)));
  CK(cudaMalloc(&d_col, sizeof(int) * std::max<size_t>(1, nnz)));
  CK(cudaMalloc(&d_val, sizeof(float) * std::max<size_t>(1, nnz)));
  CK(cudaMalloc(&d_x, sizeof(float) * A.cols));
  CK(cudaMalloc(&d_y, sizeof(float) * A.rows));
  CK(cudaMalloc(&d_perm, sizeof(int) * A.rows));
  CK(cudaMalloc(&d_len, sizeof(int) * A.rows));
  CK(cudaMalloc(&d_ctl, sizeof(Ctl)));
  CK(cudaMalloc(&d_sm_start, sizeof(unsigned long long) * MAX_SMID));
  CK(cudaMalloc(&d_sm_end, sizeof(unsigned long long) * MAX_SMID));
  CK(cudaMemcpy(d_rowptr, A.rowptr.data(), sizeof(int) * (A.rows + 1), cudaMemcpyHostToDevice));
  if (nnz) {
    CK(cudaMemcpy(d_col, A.col.data(), sizeof(int) * nnz, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_val, A.val.data(), sizeof(float) * nnz, cudaMemcpyHostToDevice));
  }
  CK(cudaMemcpy(d_x, x.data(), sizeof(float) * A.cols, cudaMemcpyHostToDevice));
  // Allocated on first use: reordered CSR (order=sorted) and chunk tables (dyn_nnz).
  int *d_rowptr2 = nullptr, *d_col2 = nullptr, *d_flag = nullptr, *d_cstart = nullptr;
  float* d_val2 = nullptr;
  long long* d_cum = nullptr;

  // ---------------- experiment lists ----------------
  auto variants = split(args.get("variants", "hw,static_block,static_cyclic,dyn,dyn_hier,dyn_guided,dyn_nnz"));
  auto Gs = split_int(args.get("G", check ? "1,8" : "1,4,16,64"));
  auto orders = split(args.get("order", check ? "natural,sorted,sorted_idx" : "natural"));
  auto Ks = split_int(args.get("K", check ? "0,8" : "0"));
  std::vector<int> smsList;
  for (auto& s : split(args.get("sms", check ? "all,1" : "all"))) {
    if (s == "all") smsList.push_back(INT_MAX);
    else if (s == "pow2") {  // 1,2,4,... below the SM count, plus all
      for (int k = 1; k < numSMs; k *= 2) smsList.push_back(k);
      smsList.push_back(INT_MAX);
    } else smsList.push_back(std::stoi(s));
  }
  const int threads = std::stoi(args.get("threads", "256"));
  const int hierFactor = std::stoi(args.get("hier-factor", "4"));
  const int warmup = std::stoi(args.get("warmup", check ? "1" : "3"));
  const int reps = std::stoi(args.get("reps", check ? "2" : "10"));
  const bool doCpu = args.get("cpu", check ? "0" : "1") == "1";
  const int cpuReps = std::stoi(args.get("cpu-reps", "3"));
  const bool doCusparse = args.get("cusparse", check ? "0" : "1") == "1";
  const std::string tag = clean(args.get("tag", ""));
  if (threads % 32 || threads < 32 || threads > 1024) { std::fprintf(stderr, "--threads must be a multiple of 32\n"); return 1; }
  const int wpb = threads / 32;

  CsvOut csv(args.get("csv", check ? "check.csv" : "results.csv"));
  auto base_row = [&](int K, const std::string& order) {
    Row r;
    r.set("tag", tag); r.set("device", devname); r.set("sms_total", numSMs); r.set("cc", cc);
    r.set("workload", workload); r.set("rows", A.rows); r.set("nnz", (long long)nnz);
    r.set("len_mean", ls.mean); r.set("len_cv", ls.cv); r.set("len_max", ls.max);
    r.set("layout", layout); r.set("alpha", alpha); r.set("K", K); r.set("order", order);
    r.set("threads", threads);
    return r;
  };
  auto perf = [&](Row& r, int K, double ms) {
    double flops = double(nnz) * (2.0 + 2.0 * K);
    double bytes = double(nnz) * (4 + 4 + 4) + double(A.rows) * (4 + 4);  // val,col,x-gather + rowptr,y
    r.set("gflops", flops / (ms * 1e6));
    r.set("gbps", bytes / (ms * 1e6));
  };

  // Occupancy of each persistent kernel => blocks per SM. --bps N caps it (fewer resident warps
  // without touching shared memory / the L1 carveout), to measure time vs. occupancy.
  const int bpsCap = std::stoi(args.get("bps", "0"));
  auto capped = [&](int o) { return bpsCap > 0 ? std::min(o, bpsCap) : o; };
  const int bps_sb = capped(occupancy(k_static<false>, threads));
  const int bps_sc = capped(occupancy(k_static<true>, threads));
  const int bps_dyn = capped(occupancy(k_dyn, threads));
  const int bps_hier = capped(occupancy(k_dyn_hier, threads));
  const int bps_guided = capped(occupancy(k_dyn_guided, threads));
  const int bps_nnz = capped(occupancy(k_dyn_nnz, threads));

  bool all_valid = true;
  std::vector<float> ygot(A.rows);

  // Phase order matters because the GPU idles into a low-power state during long CPU phases: after seconds
  // of all-core CPU work the GPU needs seconds to regain its clocks. So: (1) all CPU references,
  // (2) all GPU measurements after a ~1 s GPU prime, (3) CPU baselines last.
  std::map<int, std::pair<std::vector<double>, std::vector<double>>> refs;
  for (int K : Ks) wl::cpu_reference(A, x, K, refs[K].first, refs[K].second);

  {  // GPU prime: keep the GPU busy ~1 s so it is at steady boost clocks before any timing
    DevCSR p{d_rowptr, d_col, d_val, d_x, d_y, nullptr, nullptr, A.rows, Ks.empty() ? 0 : Ks.back()};
    const long long blocks = ((long long)A.rows * 32 + threads - 1) / threads;
    const auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(1000)) {
      k_hw<<<(unsigned)blocks, threads>>>(p, Trace{nullptr, nullptr});
      CK(cudaDeviceSynchronize());
    }
  }

  auto run_cpu_baselines = [&](int K, const std::vector<double>& yref, const std::vector<double>& absum) {
    {
      std::vector<float> yc(A.rows);
      struct { const char* name; void (*fn)(const wl::CSR&, const float*, int, float*); } cpus[] = {
          {"cpu_seq", wl::cpu_seq}, {"cpu_omp_static", wl::cpu_omp_static}, {"cpu_omp_dynamic", wl::cpu_omp_dynamic}};
      for (auto& c : cpus) {
        Timing t = time_cpu([&] { c.fn(A, x.data(), K, yc.data()); }, cpuReps);
        double err = wl::max_rel_err(yc, yref, absum);
        Row r = base_row(K, "natural");
        r.set("device", "CPU");
        r.set("variant", c.name);
        r.set("sms_used", std::string(c.name) == "cpu_seq" ? 1 : wl::omp_threads());
        r.set("ms_median", t.med); r.set("ms_min", t.mn); r.set("ms_max", t.mx);
        r.set("max_rel_err", err); r.set("valid", err < 1e-3 ? 1 : 0);
        perf(r, K, t.med);
        csv.write(r);
        std::printf("  K=%d %-16s %10.3f ms\n", K, c.name, t.med);
      }
    }
  };

  for (int K : Ks) {
    const std::vector<double>& yref = refs[K].first;
    const std::vector<double>& absum = refs[K].second;

#ifdef USE_CUSPARSE
    if (doCusparse && K == 0) {
      cusparseHandle_t h;
      cusparseCreate(&h);
      cusparseSpMatDescr_t mA;
      cusparseDnVecDescr_t vx, vy;
      cusparseCreateCsr(&mA, A.rows, A.cols, (int64_t)nnz, d_rowptr, d_col, d_val, CUSPARSE_INDEX_32I,
                        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
      cusparseCreateDnVec(&vx, A.cols, d_x, CUDA_R_32F);
      cusparseCreateDnVec(&vy, A.rows, d_y, CUDA_R_32F);
      float one = 1.f, zero = 0.f;
      size_t bufsz = 0;
      void* buf = nullptr;
      cusparseSpMV_bufferSize(h, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, mA, vx, &zero, vy, CUDA_R_32F,
                              CUSPARSE_SPMV_ALG_DEFAULT, &bufsz);
      CK(cudaMalloc(&buf, std::max<size_t>(bufsz, 1)));
      auto run = [&] {
        cusparseSpMV(h, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, mA, vx, &zero, vy, CUDA_R_32F,
                     CUSPARSE_SPMV_ALG_DEFAULT, buf);
      };
      CK(cudaMemset(d_y, 0xFF, sizeof(float) * A.rows));
      run();
      CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(ygot.data(), d_y, sizeof(float) * A.rows, cudaMemcpyDeviceToHost));
      double err = wl::max_rel_err(ygot, yref, absum);
      Timing t = time_gpu(run, warmup, reps);
      Row r = base_row(K, "natural");
      r.set("variant", "cusparse"); r.set("sms_req", "all"); r.set("sms_used", numSMs);
      r.set("ms_median", t.med); r.set("ms_min", t.mn); r.set("ms_max", t.mx);
      r.set("max_rel_err", err); r.set("valid", err < 1e-3 ? 1 : 0);
      perf(r, K, t.med);
      csv.write(r);
      std::printf("  K=%d %-16s %10.3f ms  err=%.1e\n", K, "cusparse", t.med, err);
      CK(cudaFree(buf));
      cusparseDestroySpMat(mA); cusparseDestroyDnVec(vx); cusparseDestroyDnVec(vy); cusparseDestroy(h);
    }
#else
    (void)doCusparse;
#endif

    for (const std::string& order : orders) {
      // ---------- processing order ----------
      double prep_ms = 0;
      DevCSR dA{d_rowptr, d_col, d_val, d_x, d_y, nullptr, nullptr, A.rows, K};
      if (order == "sorted" || order == "sorted_idx" || order == "shuffled") {
        const bool phys = order != "sorted_idx";
        const bool shuf = order == "shuffled";
        std::vector<int> hperm, hlen;
        if (shuf) {  // fixed-seed random permutation, prepared on the host (not timed)
          hperm.resize(A.rows); hlen.resize(A.rows);
          for (int i = 0; i < A.rows; ++i) hperm[i] = i;
          std::mt19937 rng(12345);
          std::shuffle(hperm.begin(), hperm.end(), rng);
          for (int i = 0; i < A.rows; ++i) hlen[i] = A.rowptr[hperm[i] + 1] - A.rowptr[hperm[i]];
        }
        if (phys && !d_rowptr2) {
          CK(cudaMalloc(&d_rowptr2, sizeof(int) * (A.rows + 1)));
          CK(cudaMalloc(&d_col2, sizeof(int) * std::max<size_t>(1, nnz)));
          CK(cudaMalloc(&d_val2, sizeof(float) * std::max<size_t>(1, nnz)));
        }
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        CK(cudaEventRecord(a));
        thrust::device_ptr<int> keys(d_len), vals(d_perm);
        if (shuf) {
          CK(cudaMemcpy(d_perm, hperm.data(), sizeof(int) * A.rows, cudaMemcpyHostToDevice));
          CK(cudaMemcpy(d_len, hlen.data(), sizeof(int) * A.rows, cudaMemcpyHostToDevice));
        } else {
          k_row_len<<<(A.rows + 255) / 256, 256>>>(d_rowptr, A.rows, d_len);
          thrust::sequence(thrust::device, vals, vals + A.rows);
          thrust::stable_sort_by_key(thrust::device, keys, keys + A.rows, vals, thrust::greater<int>());
        }
        if (phys) {  // rebuild rowptr from the sorted lengths, then copy each row to its new place
          thrust::device_ptr<int> rp2(d_rowptr2);
          thrust::exclusive_scan(thrust::device, keys, keys + A.rows, rp2);
          const int nnzInt = int(nnz);
          CK(cudaMemcpyAsync(d_rowptr2 + A.rows, &nnzInt, sizeof(int), cudaMemcpyHostToDevice));
          const long long gb = ((long long)A.rows * 32 + 255) / 256;
          k_gather_rows<<<(unsigned)gb, 256>>>(d_rowptr, d_col, d_val, d_perm, d_rowptr2, A.rows, d_col2, d_val2);
        }
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        CK(cudaGetLastError());
        float ms; CK(cudaEventElapsedTime(&ms, a, b));
        prep_ms = ms;
        CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
        if (phys) dA = DevCSR{d_rowptr2, d_col2, d_val2, d_x, d_y, nullptr, d_perm, A.rows, K};
        else dA.perm = d_perm;
      } else if (order != "natural") {
        std::fprintf(stderr, "unknown --order %s\n", order.c_str()); return 1;
      }

      // dyn_nnz chunk table for this order and a given G: chunks of ~G*mean nonzeros.
      // Returns the number of chunks; d_cstart[0..n] holds the boundaries.
      auto build_chunks = [&](int G, double& chunk_ms) -> int {
        if (!d_cum) {
          CK(cudaMalloc(&d_cum, sizeof(long long) * A.rows));
          CK(cudaMalloc(&d_flag, sizeof(int) * A.rows));
          CK(cudaMalloc(&d_cstart, sizeof(int) * (A.rows + 1)));
        }
        const long long T = std::max(1LL, (long long)std::llround(G * (ls.mean + ROW_COST)));
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        CK(cudaEventRecord(a));
        const unsigned g = (A.rows + 255) / 256;
        k_cost_in_order<<<g, 256>>>(dA.rowptr, dA.perm, A.rows, d_len);
        thrust::device_ptr<int> len(d_len), flag(d_flag), cs(d_cstart);
        thrust::device_ptr<long long> cum(d_cum);
        thrust::exclusive_scan(thrust::device, len, len + A.rows, cum, 0LL);
        k_chunk_flags<<<g, 256>>>(d_cum, A.rows, T, d_flag);
        auto end = thrust::copy_if(thrust::device, thrust::counting_iterator<int>(0),
                                   thrust::counting_iterator<int>(A.rows), flag, cs, NonZero{});
        const int n = int(end - cs);
        CK(cudaMemcpyAsync(d_cstart + n, &A.rows, sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        CK(cudaGetLastError());
        float ms; CK(cudaEventElapsedTime(&ms, a, b));
        chunk_ms = ms;
        CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
        return n;
      };
      const Trace noTrace{nullptr, nullptr};
      const Trace trace{d_sm_start, d_sm_end};

      for (const std::string& v : variants) {
        const bool usesG = (v == "dyn" || v == "dyn_hier" || v == "dyn_guided" || v == "dyn_nnz");
        std::vector<int> gList = usesG ? Gs : std::vector<int>{0};
        for (int G : gList) {
          double chunk_ms = 0;
          const int nchunks = v == "dyn_nnz" ? build_chunks(G, chunk_ms) : 0;
          for (int smsReq : smsList) {
            if (v == "hw" && smsReq != INT_MAX) continue;  // hw cannot be restricted
            const int active = smsReq;                        // INT_MAX = no filter
            const int k = std::min(smsReq, numSMs);
            int bps = 0;
            std::function<void(const Trace&)> launch;
            if (v == "hw") {
              long long blocks = ((long long)A.rows * 32 + threads - 1) / threads;
              launch = [=](const Trace& tr) { k_hw<<<(unsigned)blocks, threads>>>(dA, tr); };
            } else if (v == "static_block" || v == "static_cyclic") {
              const bool cyc = v == "static_cyclic";
              bps = cyc ? bps_sc : bps_sb;
              const int vblocks = k * bps, grid = numSMs * bps;
              launch = [=](const Trace& tr) {
                CK(cudaMemsetAsync(d_ctl, 0, sizeof(Ctl)));
                if (cyc) k_static<true><<<grid, threads>>>(dA, d_ctl, active, vblocks, tr);
                else k_static<false><<<grid, threads>>>(dA, d_ctl, active, vblocks, tr);
              };
            } else if (v == "dyn") {
              bps = bps_dyn;
              const int grid = numSMs * bps;
              launch = [=](const Trace& tr) {
                CK(cudaMemsetAsync(d_ctl, 0, sizeof(Ctl)));
                k_dyn<<<grid, threads>>>(dA, d_ctl, active, G, tr);
              };
            } else if (v == "dyn_hier") {
              bps = bps_hier;
              const int grid = numSMs * bps;
              const int S = G * wpb * hierFactor;
              launch = [=](const Trace& tr) {
                CK(cudaMemsetAsync(d_ctl, 0, sizeof(Ctl)));
                k_dyn_hier<<<grid, threads>>>(dA, d_ctl, active, G, S, tr);
              };
            } else if (v == "dyn_guided") {
              bps = bps_guided;
              const int grid = numSMs * bps;
              const int warps = k * bps * wpb;  // warps that survive the SM filter
              launch = [=](const Trace& tr) {
                CK(cudaMemsetAsync(d_ctl, 0, sizeof(Ctl)));
                k_dyn_guided<<<grid, threads>>>(dA, d_ctl, active, G, warps, tr);
              };
            } else if (v == "dyn_nnz") {
              bps = bps_nnz;
              const int grid = numSMs * bps;
              const int* cstart = d_cstart;
              launch = [=](const Trace& tr) {
                CK(cudaMemsetAsync(d_ctl, 0, sizeof(Ctl)));
                k_dyn_nnz<<<grid, threads>>>(dA, d_ctl, active, cstart, nchunks, tr);
              };
            } else {
              std::fprintf(stderr, "unknown variant %s\n", v.c_str()); return 1;
            }

            // 1) traced + validated run
            std::vector<unsigned long long> st(MAX_SMID, ~0ULL), en(MAX_SMID, 0ULL);
            CK(cudaMemcpy(d_sm_start, st.data(), sizeof(unsigned long long) * MAX_SMID, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_sm_end, en.data(), sizeof(unsigned long long) * MAX_SMID, cudaMemcpyHostToDevice));
            CK(cudaMemset(d_y, 0xFF, sizeof(float) * A.rows));  // NaN: detects rows never written
            launch(trace);
            CK(cudaGetLastError());
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(ygot.data(), d_y, sizeof(float) * A.rows, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(st.data(), d_sm_start, sizeof(unsigned long long) * MAX_SMID, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(en.data(), d_sm_end, sizeof(unsigned long long) * MAX_SMID, cudaMemcpyDeviceToHost));
            const double err = wl::max_rel_err(ygot, yref, absum);
            const bool ok = err < 1e-3;
            all_valid &= ok;
            // idle fraction: 1 - mean(SM busy end - global start) / (global end - global start)
            int used = 0;
            unsigned long long g0 = ~0ULL, g1 = 0;
            for (int s = 0; s < MAX_SMID; ++s)
              if (en[s]) { ++used; g0 = std::min(g0, st[s]); g1 = std::max(g1, en[s]); }
            double idle = 0;
            if (used && g1 > g0) {
              double acc = 0;
              for (int s = 0; s < MAX_SMID; ++s) if (en[s]) acc += double(en[s] - g0);
              idle = 1.0 - acc / used / double(g1 - g0);
            }

            // 2) timed runs (no tracing)
            Timing t = time_gpu([&] { launch(noTrace); }, warmup, reps);

            Row r = base_row(K, order);
            r.set("variant", v);
            r.set("G", G);
            r.set("sms_req", smsReq == INT_MAX ? std::string("all") : std::to_string(smsReq));
            r.set("sms_used", used);
            r.set("blocks_per_sm", bps);
            r.set("prep_ms", prep_ms);
            r.set("chunk_ms", chunk_ms);
            r.set("ms_median", t.med); r.set("ms_min", t.mn); r.set("ms_max", t.mx);
            r.set("idle_frac", idle);
            r.set("max_rel_err", err);
            r.set("valid", ok ? 1 : 0);
            perf(r, K, t.med);
            csv.write(r);
            std::printf("  K=%d %-7s %-14s G=%-4d sms=%-4s used=%-4d %10.3f ms  idle=%.3f  err=%.1e%s\n", K,
                        order.c_str(), v.c_str(), G, smsReq == INT_MAX ? "all" : std::to_string(smsReq).c_str(),
                        used, t.med, idle, err, ok ? "" : "  <-- INVALID");
          }
        }
      }
    }
  }

  // ---------- CPU baselines (last, see phase order above) ----------
  if (doCpu)
    for (int K : Ks) run_cpu_baselines(K, refs[K].first, refs[K].second);

  cudaFree(d_rowptr); cudaFree(d_col); cudaFree(d_val); cudaFree(d_x); cudaFree(d_y);
  cudaFree(d_perm); cudaFree(d_len); cudaFree(d_ctl); cudaFree(d_sm_start); cudaFree(d_sm_end);
  cudaFree(d_rowptr2); cudaFree(d_col2); cudaFree(d_val2); cudaFree(d_cum); cudaFree(d_flag); cudaFree(d_cstart);
  if (check) std::printf(all_valid ? "CHECK PASSED\n" : "CHECK FAILED\n");
  return all_valid ? 0 : 2;
}
