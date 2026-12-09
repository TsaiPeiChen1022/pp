// seq-attention.c -- sequential standard attention (reference for understanding).
//
// O = softmax(scale * Q K^T [+ causal mask]) V, for each of B independent batches.
// Builds the full Nq x Nkv score matrix S. FP32 storage, FP64 accumulation.
//
// build: gcc -O2 -o seq-attention seq-attention.c -lm
// usage: ./seq-attention B Nq Nkv D causal
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static void attention(const float *Q, const float *K, const float *V, float *O,
                      int B, int Nq, int Nkv, int D, int causal, double scale) {
    double *S = malloc(sizeof(double) * (size_t)Nq * Nkv);
    for (int b = 0; b < B; b++) {
        const float *q = Q + (size_t)b * Nq * D, *k = K + (size_t)b * Nkv * D, *v = V + (size_t)b * Nkv * D;
        float *o = O + (size_t)b * Nq * D;
        // S = scale * Q K^T
        for (int i = 0; i < Nq; i++)
            for (int j = 0; j < Nkv; j++) {
                double s = 0;
                for (int c = 0; c < D; c++) s += (double)q[i * D + c] * k[j * D + c];
                S[(size_t)i * Nkv + j] = scale * s;
            }
        // P = softmax(S) row-wise; masked entries (j > i + Nkv - Nq) get probability 0
        for (int i = 0; i < Nq; i++) {
            int nk = causal ? i + (Nkv - Nq) + 1 : Nkv;
            double m = -INFINITY, l = 0;
            for (int j = 0; j < nk; j++) m = fmax(m, S[(size_t)i * Nkv + j]);
            for (int j = 0; j < Nkv; j++) {
                double p = j < nk ? exp(S[(size_t)i * Nkv + j] - m) : 0.0;
                S[(size_t)i * Nkv + j] = p;
                l += p;
            }
            for (int j = 0; j < Nkv; j++) S[(size_t)i * Nkv + j] /= l;
        }
        // O = P V
        for (int i = 0; i < Nq; i++)
            for (int c = 0; c < D; c++) {
                double acc = 0;
                for (int j = 0; j < Nkv; j++) acc += S[(size_t)i * Nkv + j] * v[j * D + c];
                o[i * D + c] = (float)acc;
            }
    }
    free(S);
}

int main(int argc, char **argv) {
    if (argc != 6) { fprintf(stderr, "usage: %s B Nq Nkv D causal\n", argv[0]); return 1; }
    int B = atoi(argv[1]), Nq = atoi(argv[2]), Nkv = atoi(argv[3]), D = atoi(argv[4]), causal = atoi(argv[5]);
    if (causal && Nq > Nkv) { fprintf(stderr, "causal needs Nq <= Nkv\n"); return 1; }
    size_t nq = (size_t)B * Nq * D, nkv = (size_t)B * Nkv * D;
    float *Q = malloc(nq * 4), *K = malloc(nkv * 4), *V = malloc(nkv * 4), *O = malloc(nq * 4);
    srand(1);
    for (size_t i = 0; i < nq; i++) Q[i] = rand() / (float)RAND_MAX - 0.5f;
    for (size_t i = 0; i < nkv; i++) { K[i] = rand() / (float)RAND_MAX - 0.5f; V[i] = rand() / (float)RAND_MAX - 0.5f; }
    attention(Q, K, V, O, B, Nq, Nkv, D, causal, 1.0 / sqrt((double)D));
    double sum = 0;
    for (size_t i = 0; i < nq; i++) sum += O[i];
    printf("checksum %.10f\n", sum);
    free(Q); free(K); free(V); free(O);
    return 0;
}
