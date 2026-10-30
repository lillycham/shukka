// Smallest useful proof that a Nix-built CUDA binary can reach the host
// driver: report versions and devices, run a kernel, check the result.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e)); \
  return 2; } } while (0)

__global__ void add(const float *a, const float *b, float *c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

int main() {
  int drv = 0, rt = 0, n = 0;
  CHECK(cudaDriverGetVersion(&drv));
  CHECK(cudaRuntimeGetVersion(&rt));
  printf("driver API %d.%d, runtime %d.%d\n", drv / 1000, drv % 1000 / 10, rt / 1000, rt % 1000 / 10);
  CHECK(cudaGetDeviceCount(&n));
  for (int d = 0; d < n; d++) {
    cudaDeviceProp p;
    CHECK(cudaGetDeviceProperties(&p, d));
    printf("device %d: %s, sm_%d%d, %.1f GiB, %d SMs\n", d, p.name, p.major, p.minor,
           p.totalGlobalMem / 1073741824.0, p.multiProcessorCount);
  }

  const int N = 1 << 26;  // 64M floats, 256 MiB per vector
  const size_t bytes = N * sizeof(float);
  float *a = (float *)malloc(bytes), *b = (float *)malloc(bytes), *c = (float *)malloc(bytes);
  for (int i = 0; i < N; i++) { a[i] = i * 0.5f; b[i] = i * 0.25f; }
  float *da, *db, *dc;
  CHECK(cudaMalloc(&da, bytes)); CHECK(cudaMalloc(&db, bytes)); CHECK(cudaMalloc(&dc, bytes));
  CHECK(cudaMemcpy(da, a, bytes, cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(db, b, bytes, cudaMemcpyHostToDevice));

  cudaEvent_t t0, t1;
  CHECK(cudaEventCreate(&t0)); CHECK(cudaEventCreate(&t1));
  add<<<(N + 255) / 256, 256>>>(da, db, dc, N);  // warm-up
  CHECK(cudaGetLastError());
  CHECK(cudaEventRecord(t0));
  const int reps = 20;
  for (int r = 0; r < reps; r++) add<<<(N + 255) / 256, 256>>>(da, db, dc, N);
  CHECK(cudaEventRecord(t1));
  CHECK(cudaEventSynchronize(t1));
  float ms = 0;
  CHECK(cudaEventElapsedTime(&ms, t0, t1));
  CHECK(cudaMemcpy(c, dc, bytes, cudaMemcpyDeviceToHost));

  int bad = 0;
  for (int i = 0; i < N; i++) if (c[i] != a[i] + b[i]) bad++;
  double gbs = 3.0 * bytes * reps / (ms / 1000.0) / 1e9;
  printf("vector add: %d elements x %d reps, %.2f ms each, %.0f GB/s, %d mismatches\n",
         N, reps, ms / reps, gbs, bad);
  printf(bad ? "RESULT: FAIL\n" : "RESULT: OK\n");
  return bad ? 1 : 0;
}
