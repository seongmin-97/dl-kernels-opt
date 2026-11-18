#pragma once
#include <stddef.h>

void generate_random_data(float* arr, size_t size);
void generate_random_int_data(float* arr, size_t size); // integers in [-2, 2] : float sums stay exact (K < 2^22)

int compare_exact(const float* input1, const float* input2, size_t size); // exactly same : 1, dif : 0
int allclose(const float* out, const float* ref, size_t size, double rtol, double atol); // numpy.allclose : 1, dif : 0
