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

double max_rel_error(const float* ref, const float* out, size_t size)
{
    // normwise error: elementwise tolerance breaks on elements that cancel to near zero
    double maxDiff = 0.0, maxRef = 0.0;
    for (size_t i = 0; i < size; i++)
    {
        double diff = fabs((double)ref[i] - (double)out[i]);
        if (diff > maxDiff) 
            maxDiff = diff;

        if (fabs((double)ref[i]) > maxRef) 
            maxRef = fabs((double)ref[i]);
    }
    return maxRef > 0.0 ? maxDiff / maxRef : maxDiff;
}
