#include <math.h>
#include <stdlib.h>
#include <time.h>

#include "Utils.h"

void generate_random_data(float* arr, size_t size)
{
    for (size_t i = 0; i < size; i++)
    {
        float randomValue = -1.0f + ((float)rand() / (float)RAND_MAX) * 2.0f;
        arr[i] = randomValue;
    }
}

void generate_random_int_data(float* arr, size_t size)
{
    // |a*b| <= 4, so every partial sum is an integer below 4K and exactly representable in float
    for (size_t i = 0; i < size; i++)
        arr[i] = (float)(rand() % 5 - 2);
}

int compare_exact(const float* input1, const float* input2, size_t size)
{
    // no rounding happens with integer inputs, so any difference is a kernel bug
    // (value compare, not memcmp: +0.0 == -0.0, and NaN fails)
    for (size_t i = 0; i < size; i++)
        if (input1[i] != input2[i])
            return 0;
    return 1;
}

int allclose(const float* out, const float* ref, size_t size, double rtol, double atol)
{
    // same rule as numpy.allclose(out, ref): |out - ref| <= atol + rtol * |ref| for every element
    // (atol covers elements that cancel to near zero, where a pure relative check breaks)
    for (size_t i = 0; i < size; i++)
    {
        double diff = fabs((double)out[i] - (double)ref[i]);
        // written as !(<=) so NaN fails, like numpy's default equal_nan=False
        if (!(diff <= atol + rtol * fabs((double)ref[i])))
            return 0;
    }
    return 1;
}
