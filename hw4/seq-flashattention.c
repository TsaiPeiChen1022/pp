// seq-flashattention.c -- sequential FlashAttention forward pass (reference for understanding).
//
// Same result as seq-attention.c, but never builds the full score matrix:
// Q is split into blocks of Br rows, K/V into blocks of Bc rows, and each query
// row keeps a running max m, running sum l and an unnormalized output.
//
// build: gcc -O2 -o seq-flashattention seq-flashattention.c -lm
// usage: ./seq-flashattention B Nq Nkv D causal [Br Bc]
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void flash_attention(const float *Q, const float *K, const float *V, float *O,
                            int B, int Nq, int Nkv, int D, int causal, double scale, int Br, int Bc) {
    double *S = malloc(sizeof(double) * Br * Bc);   // one Br x Bc tile ("on chip")
    double *Oi = malloc(sizeof(double) * Br * D);
    double *m = malloc(sizeof(double) * Br), *l = malloc(sizeof(double) * Br);
    for (int b = 0; b < B; b++) {
        const float *q = Q + (size_t)b * Nq * D, *k = K + (size_t)b * Nkv * D, *v = V + (size_t)b * Nkv * D;
        float *o = O + (size_t)b * Nq * D;
        for (int i0 = 0; i0 < Nq; i0 += Br) {
            int br = Nq - i0 < Br ? Nq - i0 : Br;
            for (int r = 0; r < br; r++) { m[r] = -INFINITY; l[r] = 0; }
            memset(Oi, 0, sizeof(double) * Br * D);
            for (int j0 = 0; j0 < Nkv; j0 += Bc) {
                int bc = Nkv - j0 < Bc ? Nkv - j0 : Bc;
                // causal: skip the block if every key in it is masked for every row
                if (causal && j0 > i0 + br - 1 + (Nkv - Nq)) break;
                // S_ij = scale * Q_i K_j^T, masked entries = -inf
                for (int r = 0; r < br; r++)
                    for (int cc = 0; cc < bc; cc++) {
                        int i = i0 + r, j = j0 + cc;
                        if (causal && j > i + (Nkv - Nq)) { S[r * Bc + cc] = -INFINITY; continue; }
                        double s = 0;
                        for (int c = 0; c < D; c++) s += (double)q[i * D + c] * k[j * D + c];
                        S[r * Bc + cc] = scale * s;
                    }
                for (int r = 0; r < br; r++) {
                    double mnew = m[r];
                    for (int cc = 0; cc < bc; cc++) mnew = fmax(mnew, S[r * Bc + cc]);
                    if (mnew == -INFINITY) continue;   // whole row of this tile masked
                    double corr = exp(m[r] - mnew), rowsum = 0;
                    for (int c = 0; c < D; c++) Oi[r * D + c] *= corr;
                    for (int cc = 0; cc < bc; cc++) {
                        double p = exp(S[r * Bc + cc] - mnew);   // exp(-inf) = 0 for masked entries
                        rowsum += p;
                        for (int c = 0; c < D; c++) Oi[r * D + c] += p * v[(j0 + cc) * D + c];
                    }
                    l[r] = corr * l[r] + rowsum;
                    m[r] = mnew;
                }
            }
            for (int r = 0; r < br; r++)
                for (int c = 0; c < D; c++) o[(i0 + r) * D + c] = (float)(Oi[r * D + c] / l[r]);
        }
    }
    free(S); free(Oi); free(m); free(l);
}

int main(int argc, char **argv) {
    if (argc != 6 && argc != 8) { fprintf(stderr, "usage: %s B Nq Nkv D causal [Br Bc]\n", argv[0]); return 1; }
    int B = atoi(argv[1]), Nq = atoi(argv[2]), Nkv = atoi(argv[3]), D = atoi(argv[4]), causal = atoi(argv[5]);
    int Br = argc == 8 ? atoi(argv[6]) : 32, Bc = argc == 8 ? atoi(argv[7]) : 32;
    if (causal && Nq > Nkv) { fprintf(stderr, "causal needs Nq <= Nkv\n"); return 1; }
    size_t nq = (size_t)B * Nq * D, nkv = (size_t)B * Nkv * D;
    float *Q = malloc(nq * 4), *K = malloc(nkv * 4), *V = malloc(nkv * 4), *O = malloc(nq * 4);
    srand(1);
    for (size_t i = 0; i < nq; i++) Q[i] = rand() / (float)RAND_MAX - 0.5f;
    for (size_t i = 0; i < nkv; i++) { K[i] = rand() / (float)RAND_MAX - 0.5f; V[i] = rand() / (float)RAND_MAX - 0.5f; }
    flash_attention(Q, K, V, O, B, Nq, Nkv, D, causal, 1.0 / sqrt((double)D), Br, Bc);
    double sum = 0;
    for (size_t i = 0; i < nq; i++) sum += O[i];
    printf("checksum %.10f\n", sum);
    free(Q); free(K); free(V); free(O);
    return 0;
}
