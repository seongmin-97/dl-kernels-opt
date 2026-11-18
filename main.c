#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/resource.h>

#include <omp.h>

#include "Matrix.h"
#include "Utils.h"

typedef void (*Func)(void* arg);

double measure_time(Func func, void* arg)
{
    struct timespec start, end;
    timespec_get(&start, TIME_UTC);
    func(arg);
    timespec_get(&end, TIME_UTC);
    return (double)(end.tv_sec - start.tv_sec) + (double)(end.tv_nsec - start.tv_nsec) * 1e-9;
}

// Process CPU time (user + sys) summed over all threads
static double process_cpu_time(void)
{
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return (double)(ru.ru_utime.tv_sec + ru.ru_stime.tv_sec)
         + (double)(ru.ru_utime.tv_usec + ru.ru_stime.tv_usec) * 1e-6;
}

// Wall time like measure_time, plus the CPU time spent by all threads and the core trace
static double measure_time_omp(Func func, void* arg, const char* label)
{
    core_trace_reset();
    double cpuStart = process_cpu_time();
    double wall = measure_time(func, arg);
    double cpu = process_cpu_time() - cpuStart;
    core_trace_print(label, wall, cpu);
    return wall;
}

static int matmul_tiling_16(const float* A, const float*B, float* C, size_t M, size_t N, size_t K)
{
    return matmul_tiling(A, B, C, M, N, K, 160);
}

typedef struct
{
    float* A; float* B; float* C;
    size_t M; size_t N; size_t K;
} MatmulArgs;

static void run_naive(void* arg)
{
    MatmulArgs* a = (MatmulArgs*)arg;
    matmul_naive(a->A, a->B, a->C, a->M, a->N, a->K);
}

static void run_ikj(void* arg)
{
    MatmulArgs* a = (MatmulArgs*)arg;
    matmul_ikj(a->A, a->B, a->C, a->M, a->N, a->K);
}

static void run_tiling_16(void* arg)
{
    MatmulArgs* a = (MatmulArgs*)arg;
    matmul_tiling_16(a->A, a->B, a->C, a->M, a->N, a->K);
}

static void run_neon_4x16(void* arg)
{
    MatmulArgs* a = (MatmulArgs*)arg;
    matmul_neon_4x16(a->A, a->B, a->C, a->M, a->N, a->K);
}

static void run_packed(void* arg)
{
    MatmulArgs* a = (MatmulArgs*)arg;
    matmul_packed(a->A, a->B, a->C, a->M, a->N, a->K);
}

static void run_ikj_omp(void* arg)
{
    MatmulArgs* a = (MatmulArgs*)arg;
    mamul_ikj_omp(a->A, a->B, a->C, a->M, a->N, a->K);
}

static void run_neon_4x16_omp(void* arg)
{
    MatmulArgs* a = (MatmulArgs*)arg;
    matmul_neon_4x16_omp(a->A, a->B, a->C, a->M, a->N, a->K);
}

static void run_packed_omp(void* arg)
{
    MatmulArgs* a = (MatmulArgs*)arg;
    matmul_packed_omp(a->A, a->B, a->C, a->M, a->N, a->K);
}

void batch_matmul_microbenchmark(size_t M, size_t N, size_t K)
{
    float* A = (float*)calloc(M * K, sizeof(float));
    float* B = (float*)calloc(K * N, sizeof(float));
    
    float* C1 = (float*)calloc(M * N, sizeof(float));
    float* C2 = (float*)calloc(M * N, sizeof(float));
    float* C3 = (float*)calloc(M * N, sizeof(float));
    float* C4 = (float*)calloc(M * N, sizeof(float));
    float* C5 = (float*)calloc(M * N, sizeof(float));

    MatmulArgs naive  = { A, B, C1, M, N, K };
    MatmulArgs ikj    = { A, B, C2, M, N, K };
    MatmulArgs tiling = { A, B, C3, M, N, K };
    MatmulArgs neon   = { A, B, C4, M, N, K };  // 4x16 kernel: M % 4 == 0, N % 16 == 0
    MatmulArgs packed = { A, B, C5, M, N, K };  // same 4x16 kernel + packing: M % 4 == 0, N % 16 == 0

    printf("--------------------------------\n");
    printf("Input 1 = %zux%zu, Input 2 = %zux%zu, Output = %zux%zu\n", M, K, K, N, M, N);

    generate_random_data(A, M * K);
    generate_random_data(B, K * N);

    double naiveTime = measure_time(run_naive, &naive);
    double ikjTime = measure_time(run_ikj, &ikj);
    double tilingTime = measure_time(run_tiling_16, &tiling);
    double neonTime = measure_time(run_neon_4x16, &neon);
    double packedTime = measure_time(run_packed, &packed);

    // float summation error grows with K, so the tolerance scales with K
    const double tol = (double)K * FLT_EPSILON;
    int closeIkj = allclose(C2, C1, M * N, tol, tol);
    int closeTiling = allclose(C3, C1, M * N, tol, tol);
    int closeNeon = allclose(C4, C1, M * N, tol, tol);
    int closePacked = allclose(C5, C1, M * N, tol, tol);
    printf("Precision     : IKJ %s, Tiling %s, NEON 4x16 %s, Packed %s (rtol = atol = %.2e)\n",
           closeIkj ? "OK" : "FAIL", closeTiling ? "OK" : "FAIL", closeNeon ? "OK" : "FAIL",
           closePacked ? "OK" : "FAIL", tol);

    // matmul does M*N*K multiply-adds = 2*M*N*K flops
    const double gflop = 2.0 * (double)M * (double)N * (double)K * 1e-9;
    printf("Matmul Navie  : %lf seconds, %8.2lf GFLOPS\n", naiveTime, gflop / naiveTime);
    printf("Matmul IKJ    : %lf seconds, %8.2lf GFLOPS\n", ikjTime, gflop / ikjTime);
    printf("Matmul Tiling : %lf seconds, %8.2lf GFLOPS\n", tilingTime, gflop / tilingTime);
    printf("Matmul NEON   : %lf seconds, %8.2lf GFLOPS\n", neonTime, gflop / neonTime);
    printf("Matmul Packed : %lf seconds, %8.2lf GFLOPS\n", packedTime, gflop / packedTime);

    free(A);
    free(B);
    free(C1);
    free(C2);
    free(C3);
    free(C4);
    free(C5);
}

static const char* omp_schedule_name(omp_sched_t kind)
{
    switch (kind & ~omp_sched_monotonic)
    {
        case omp_sched_static:  return "static";
        case omp_sched_dynamic: return "dynamic";
        case omp_sched_guided:  return "guided";
        case omp_sched_auto:    return "auto";
        default:                return "unknown";
    }
}

// Opens a parallel region and returns the real team size.
// It also serves as a warm-up: the first parallel region creates the thread pool,
// so that one-time cost stays out of the timed kernels.
static int omp_team_size(void)
{
    int team = 0;
    #pragma omp parallel
    {
        #pragma omp single
        team = omp_get_num_threads();
    }
    return team;
}

// Thread counts to test. 0 terminates the list.
static const int ompThreadCounts[] = { 1, 2, 4, 6, 8, 10, 0 };

void batch_matmul_openMP_microbenchmark(size_t M, size_t N, size_t K)
{
    float* A = (float*)calloc(M * K, sizeof(float));
    float* B = (float*)calloc(K * N, sizeof(float));

    float* Cref = (float*)calloc(M * N, sizeof(float));
    float* C1 = (float*)calloc(M * N, sizeof(float));
    float* C2 = (float*)calloc(M * N, sizeof(float));
    float* C3 = (float*)calloc(M * N, sizeof(float));

    MatmulArgs ikj    = { A, B, C1, M, N, K };
    MatmulArgs neon   = { A, B, C2, M, N, K };  // 4x16 kernel: M % 4 == 0, N % 16 == 0
    MatmulArgs packed = { A, B, C3, M, N, K };  // same 4x16 kernel + packing: M % 4 == 0, N % 16 == 0

    printf("================================\n");
    printf("OpenMP Input 1 = %zux%zu, Input 2 = %zux%zu, Output = %zux%zu\n", M, K, K, N, M, N);

    generate_random_data(A, M * K);
    generate_random_data(B, K * N);

    // single-thread ikj is the reference (naive is too slow for the large sizes)
    matmul_ikj(A, B, Cref, M, N, K);

    const double tol = (double)K * FLT_EPSILON;
    const double gflop = 2.0 * (double)M * (double)N * (double)K * 1e-9;

    for (int i = 0; ompThreadCounts[i] > 0; i++)
    {
        int threads = ompThreadCounts[i];
        if (threads > omp_get_num_procs())
            continue;

        omp_set_num_threads(threads);
        int team = omp_team_size();

        omp_sched_t kind;
        int chunk;
        omp_get_schedule(&kind, &chunk);

        printf("--------------------------------\n");
        printf("OpenMP threads: %d (requested %d, cores %d), schedule(runtime) = %s, chunk %d\n",
               team, threads, omp_get_num_procs(), omp_schedule_name(kind), chunk);

        double ikjTime = measure_time_omp(run_ikj_omp, &ikj, "IKJ");
        double neonTime = measure_time_omp(run_neon_4x16_omp, &neon, "NEON");
        double packedTime = measure_time_omp(run_packed_omp, &packed, "Packed");

        int closeIkj = allclose(C1, Cref, M * N, tol, tol);
        int closeNeon = allclose(C2, Cref, M * N, tol, tol);
        int closePacked = allclose(C3, Cref, M * N, tol, tol);
        printf("Precision     : IKJ %s, NEON 4x16 %s, Packed %s (rtol = atol = %.2e)\n",
               closeIkj ? "OK" : "FAIL", closeNeon ? "OK" : "FAIL", closePacked ? "OK" : "FAIL", tol);

        printf("Matmul IKJ    : %lf seconds, %8.2lf GFLOPS\n", ikjTime, gflop / ikjTime);
        printf("Matmul NEON   : %lf seconds, %8.2lf GFLOPS\n", neonTime, gflop / neonTime);
        printf("Matmul Packed : %lf seconds, %8.2lf GFLOPS\n", packedTime, gflop / packedTime);

        // clear outputs so a kernel that writes nothing cannot pass with the previous result
        memset(C1, 0, sizeof(float) * M * N);
        memset(C2, 0, sizeof(float) * M * N);
        memset(C3, 0, sizeof(float) * M * N);
    }

    free(A);
    free(B);
    free(Cref);
    free(C1);
    free(C2);
    free(C3);
}

// Schedules to compare for schedule(runtime). chunk 0 = implementation default
typedef struct { omp_sched_t kind; int chunk; } Schedule;
static const Schedule ompSchedules[] = {
    { omp_sched_static, 0 }, { omp_sched_static, 16 },
    { omp_sched_dynamic, 1 }, { omp_sched_dynamic, 4 }, { omp_sched_dynamic, 16 }, { omp_sched_dynamic, 64 },
    { omp_sched_guided, 0 },
};
#define SCHEDULE_REPEAT 3   // differences between schedules are small, so keep the best of 3 runs

static double best_time(Func func, void* arg)
{
    double best = measure_time(func, arg);
    for (int i = 1; i < SCHEDULE_REPEAT; i++)
    {
        double t = measure_time(func, arg);
        if (t < best) best = t;
    }
    return best;
}

void batch_matmul_openMP_schedule_microbenchmark(size_t M, size_t N, size_t K, int threads)
{
    float* A = (float*)calloc(M * K, sizeof(float));
    float* B = (float*)calloc(K * N, sizeof(float));

    float* Cref = (float*)calloc(M * N, sizeof(float));
    float* C1 = (float*)calloc(M * N, sizeof(float));
    float* C2 = (float*)calloc(M * N, sizeof(float));
    float* C3 = (float*)calloc(M * N, sizeof(float));

    MatmulArgs ikj    = { A, B, C1, M, N, K };
    MatmulArgs neon   = { A, B, C2, M, N, K };  // 4x16 kernel: M % 4 == 0, N % 16 == 0
    MatmulArgs packed = { A, B, C3, M, N, K };  // same 4x16 kernel + packing: M % 4 == 0, N % 16 == 0

    printf("================================\n");
    printf("OpenMP schedule Input 1 = %zux%zu, Input 2 = %zux%zu, Output = %zux%zu\n", M, K, K, N, M, N);
    // what one loop iteration is in each kernel, so the chunk size can be read in rows
    printf("Iterations    : IKJ %zu (1 row each), NEON %zu (4 rows each), Packed %zu per pc block (%d rows each)\n",
           M, M / 4, (M + 127) / 128, 128);

    generate_random_data(A, M * K);
    generate_random_data(B, K * N);
    matmul_ikj(A, B, Cref, M, N, K);

    const double tol = (double)K * FLT_EPSILON;
    const double gflop = 2.0 * (double)M * (double)N * (double)K * 1e-9;

    omp_set_num_threads(threads);
    int team = omp_team_size();

    for (size_t i = 0; i < sizeof(ompSchedules) / sizeof(ompSchedules[0]); i++)
    {
        // omp_set_schedule overrides OMP_SCHEDULE for every schedule(runtime) loop
        omp_set_schedule(ompSchedules[i].kind, ompSchedules[i].chunk);

        omp_sched_t kind;
        int chunk;
        omp_get_schedule(&kind, &chunk);

        printf("--------------------------------\n");
        printf("OpenMP threads: %d, schedule(runtime) = %s, chunk %d (best of %d runs)\n",
               team, omp_schedule_name(kind), chunk, SCHEDULE_REPEAT);

        double ikjTime = best_time(run_ikj_omp, &ikj);
        double neonTime = best_time(run_neon_4x16_omp, &neon);
        double packedTime = best_time(run_packed_omp, &packed);

        int closeIkj = allclose(C1, Cref, M * N, tol, tol);
        int closeNeon = allclose(C2, Cref, M * N, tol, tol);
        int closePacked = allclose(C3, Cref, M * N, tol, tol);
        printf("Precision     : IKJ %s, NEON 4x16 %s, Packed %s (rtol = atol = %.2e)\n",
               closeIkj ? "OK" : "FAIL", closeNeon ? "OK" : "FAIL", closePacked ? "OK" : "FAIL", tol);

        printf("Matmul IKJ    : %lf seconds, %8.2lf GFLOPS\n", ikjTime, gflop / ikjTime);
        printf("Matmul NEON   : %lf seconds, %8.2lf GFLOPS\n", neonTime, gflop / neonTime);
        printf("Matmul Packed : %lf seconds, %8.2lf GFLOPS\n", packedTime, gflop / packedTime);

        memset(C1, 0, sizeof(float) * M * N);
        memset(C2, 0, sizeof(float) * M * N);
        memset(C3, 0, sizeof(float) * M * N);
    }

    free(A);
    free(B);
    free(Cref);
    free(C1);
    free(C2);
    free(C3);
}

// Usage: ./build/matmul [serial | omp | sched | all]   (default: all = serial + omp)
int main(int argc, char** argv)
{
    srand((unsigned int)time(NULL));

    const char* mode = argc > 1 ? argv[1] : "all";
    int runSerial = strcmp(mode, "serial") == 0 || strcmp(mode, "all") == 0;
    int runOmp = strcmp(mode, "omp") == 0 || strcmp(mode, "all") == 0;
    int runSched = strcmp(mode, "sched") == 0;

    // (M, N, K): A = M x K, B = K x N  -- sizes from result/SIMDResult.txt
    if (runSerial)
    {
        batch_matmul_microbenchmark(160, 160, 160);
        batch_matmul_microbenchmark(1600, 1600, 1600);
        batch_matmul_microbenchmark(1600, 1600, 6400);
        batch_matmul_microbenchmark(3200, 1600, 12000);
        batch_matmul_microbenchmark(6400, 1600, 1600);
        batch_matmul_microbenchmark(12000, 1600, 3200);
        batch_matmul_microbenchmark(12000, 800, 3200);
    }

    if (runOmp)
    {
        batch_matmul_openMP_microbenchmark(1600, 1600, 1600);
        batch_matmul_openMP_microbenchmark(6400, 1600, 1600);
        batch_matmul_openMP_microbenchmark(12000, 800, 3200);
    }

    if (runSched)
    {
        const int threads = omp_get_num_procs();   // all cores (4 P + 6 E): where load balancing matters
        batch_matmul_openMP_schedule_microbenchmark(1600, 1600, 1600, threads);
        batch_matmul_openMP_schedule_microbenchmark(6400, 1600, 1600, threads);
    }
    return 0;
}