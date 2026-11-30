#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/resource.h>

#include "Bench.h"
#include "Utils.h"

// ---- timing ----

static double measure_time(Func func, void* arg)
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
    return (double)(ru.ru_utime.tv_sec + ru.ru_stime.tv_sec) + (double)(ru.ru_utime.tv_usec + ru.ru_stime.tv_usec) * 1e-6;
}

// Best time of `repeat` calls: the wall time of each call, or *selfTime when the kernel reports its own.
// A negative *selfTime means the kernel skipped this shape: returns -1 without repeating.
// With traceCores, also prints the OpenMP core trace
// (busy cores = CPU time of all threads / wall time, over all repeats).
static double measure(Func func, void* arg, const char* label, int repeat, int traceCores, const double* selfTime)
{
    if (repeat < 1)
        repeat = 1;

    if (traceCores)
        core_trace_reset();

    double cpuStart = process_cpu_time();

    double best = 0.0, wallSum = 0.0;
    for (int i = 0; i < repeat; i++)
    {
        double wall = measure_time(func, arg);
        double t = selfTime ? *selfTime : wall;

        if (t < 0.0)
            return -1.0;

        wallSum += wall;

        if (i == 0 || t < best)
            best = t;
    }

    if (traceCores)
        core_trace_print(label, wallSum, process_cpu_time() - cpuStart);

    return best;
}

// ---- OpenMP helpers ----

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

// ---- one shape ----

static void case_free(Case* c)
{
    free(c->A);
    free(c->B);
    free(c->Cref);

    for (size_t i = 0; i < BENCH_MAX_KERNELS; i++)
        free(c->C[i]);
}

static int case_init(Case* c, const Experiment* e, Shape s)
{
    memset(c, 0, sizeof(*c));
    c->e = e;
    c->s = s;
    c->tol = (double)s.K * FLT_EPSILON;
    c->gflop = 2.0 * (double)s.M * (double)s.N * (double)s.K * 1e-9;

    c->A = (float*)calloc(s.M * s.K, sizeof(float));
    c->B = (float*)calloc(s.K * s.N, sizeof(float));
    c->Cref = (float*)calloc(s.M * s.N, sizeof(float));
    int ok = c->A && c->B && c->Cref && e->nKernels <= BENCH_MAX_KERNELS;

    // the reference kernel writes straight into Cref; every other kernel gets its own buffer
    for (size_t i = 0; ok && i < e->nKernels; i++)
    {
        if (e->kernels[i].isReference)
            continue;
        c->C[i] = (float*)calloc(s.M * s.N, sizeof(float));
        ok = c->C[i] != NULL;
    }

    if (!ok)
    {
        fprintf(stderr, "bench: allocation failed for %zux%zux%zu\n", s.M, s.N, s.K);
        case_free(c);
        return 0;
    }

    generate_random_data(c->A, s.M * s.K);
    generate_random_data(c->B, s.K * s.N);

    if (e->refRun)
    {
        MatmulArgs ref = { c->A, c->B, c->Cref, s.M, s.N, s.K, 0.0 };
        e->refRun(&ref);
    }
    return 1;
}

// Measures every kernel, then prints the "Precision" line and one "Matmul" line per kernel.
static void case_run(Case* c)
{
    const Experiment* e = c->e;
    const size_t count = c->s.M * c->s.N;
    double times[BENCH_MAX_KERNELS];

    for (size_t i = 0; i < e->nKernels; i++)
    {
        const Kernel* k = &e->kernels[i];
        float* out = k->isReference ? c->Cref : c->C[i];

        // start from zeros so a kernel that writes nothing cannot pass with an old result
        if (!k->isReference)
            memset(out, 0, sizeof(float) * count);

        MatmulArgs args = { c->A, c->B, out, c->s.M, c->s.N, c->s.K, 0.0 };
        times[i] = measure(k->run, &args, k->label, e->repeat, e->traceCores, k->selfTimed ? &args.time : NULL);
    }

    printf("Precision     : ");
    const char* sep = "";

    for (size_t i = 0; i < e->nKernels; i++)
    {
        if (e->kernels[i].isReference)
            continue;

        const char* result = times[i] < 0.0 ? "SKIP"
                           : allclose(c->C[i], c->Cref, count, c->tol, c->tol) ? "OK" : "FAIL";

        printf("%s%s %s", sep, e->kernels[i].checkName, result);
        sep = ", ";
    }

    printf(" (rtol = atol = %.2e)\n", c->tol);

    for (size_t i = 0; i < e->nKernels; i++)
    {
        if (times[i] < 0.0)
            printf("Matmul %-7s: skipped (shape not supported)\n", e->kernels[i].label);
        else
            printf("Matmul %-7s: %lf seconds, %8.2lf GFLOPS\n", e->kernels[i].label, times[i], c->gflop / times[i]);
    }
}

// ---- sweeps ----

static void sweep_threads(Case* c)
{
    const Experiment* e = c->e;
    for (size_t i = 0; i < e->nThreadCounts; i++)
    {
        int threads = e->threadCounts[i];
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

        case_run(c);
    }
}

static void sweep_schedules(Case* c)
{
    const Experiment* e = c->e;
    omp_set_num_threads(e->threads > 0 ? e->threads : omp_get_num_procs());
    int team = omp_team_size();

    for (size_t i = 0; i < e->nSchedules; i++)
    {
        // omp_set_schedule overrides OMP_SCHEDULE for every schedule(runtime) loop
        omp_set_schedule(e->schedules[i].kind, e->schedules[i].chunk);

        omp_sched_t kind;
        int chunk;
        omp_get_schedule(&kind, &chunk);

        printf("--------------------------------\n");
        printf("OpenMP threads: %d, schedule(runtime) = %s, chunk %d (best of %d runs)\n",
               team, omp_schedule_name(kind), chunk, e->repeat);

        case_run(c);
    }
}

void bench_experiment(const Experiment* e)
{
    if (e->setup && !e->setup())
    {
        fprintf(stderr, "bench: setup failed for mode \"%s\", skipped\n", e->mode);
        return;
    }

    for (size_t i = 0; i < e->nShapes; i++)
    {
        Shape s = e->shapes[i];
        Case c;
        if (!case_init(&c, e, s))
            continue;

        printf("%s\n", e->banner);
        printf("%sInput 1 = %zux%zu, Input 2 = %zux%zu, Output = %zux%zu\n",
               e->title, s.M, s.K, s.K, s.N, s.M, s.N);
               
        if (e->printInfo)
            e->printInfo(&s);

        switch (e->sweep)
        {
            case SWEEP_NONE:      case_run(&c);        break;
            case SWEEP_THREADS:   sweep_threads(&c);   break;
            case SWEEP_SCHEDULES: sweep_schedules(&c); break;
        }
        case_free(&c);
    }
}
