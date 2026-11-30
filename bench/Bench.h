#pragma once
#include <stddef.h>

#include <omp.h>

// Benchmark machinery: timing, correctness check, result printing, OpenMP sweeps.
// It knows nothing about specific kernels or sizes; main.c describes the experiments as data.

#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))
#define BENCH_MAX_KERNELS 16    // kernels per experiment

typedef void (*Func)(void* arg);

typedef struct
{
    float* A; float* B; float* C;
    size_t M; size_t N; size_t K;
    double time;            // written by self-timed kernels (Kernel.selfTimed)
} MatmulArgs;

// Wraps a kernel into the void(void*) shape the benchmark calls.
// The kernel's return value (int or void) is ignored.
#define DEFINE_RUN(name, kernel)                            \
    static void run_##name(void* arg)                       \
    {                                                       \
        MatmulArgs* a = (MatmulArgs*)arg;                   \
        kernel(a->A, a->B, a->C, a->M, a->N, a->K);         \
    }

typedef struct
{
    const char* label;      // "Matmul <label>: ..." line (padded to 7 chars)
    const char* checkName;  // name in the "Precision : ..." line
    Func run;
    int isReference;        // 1: its output is the reference the others are checked against
    int selfTimed;          // 1: run() stores its own time in MatmulArgs.time (e.g. GPU execution time),
                            //    used instead of the wall time of the whole call
} Kernel;

typedef struct { size_t M, N, K; } Shape;                   // A = M x K, B = K x N
typedef struct { omp_sched_t kind; int chunk; } Schedule;   // chunk 0 = implementation default

typedef enum
{
    SWEEP_NONE,             // measure once per shape
    SWEEP_THREADS,          // once per thread count
    SWEEP_SCHEDULES,        // once per schedule(runtime) setting, with a fixed thread count
} SweepKind;

typedef struct
{
    const char* mode;       // command-line mode that runs this experiment
    int inAll;              // 1: also runs in mode "all"
    const char* banner;     // separator printed before each shape
    const char* title;      // prefix of the "Input 1 = ..." line

    const Shape* shapes;    size_t nShapes;
    const Kernel* kernels;  size_t nKernels;
    Func refRun;            // reference computed without timing; NULL if a kernel has isReference = 1

    int repeat;             // measure this many times and keep the best (minimum) time
    int traceCores;         // 1: print the OpenMP core trace (busy cores, cores seen)

    SweepKind sweep;
    const int* threadCounts;    size_t nThreadCounts;   // SWEEP_THREADS
    const Schedule* schedules;  size_t nSchedules;      // SWEEP_SCHEDULES
    int threads;                                        // SWEEP_SCHEDULES, 0 = all cores

    void (*printInfo)(const Shape* s);  // optional extra line after the "Input" line
    int (*setup)(void);                 // optional, called once before the experiment; returns 0 on failure
} Experiment;

// One shape of an experiment: inputs, reference, one output buffer per kernel (used inside Bench.c)
typedef struct
{
    const Experiment* e;
    Shape s;
    float* A;
    float* B;
    float* Cref;
    float* C[BENCH_MAX_KERNELS];
    double tol;             // allclose tolerance (float summation error grows with K)
    double gflop;           // 2*M*N*K flops
} Case;

void bench_experiment(const Experiment* e);
