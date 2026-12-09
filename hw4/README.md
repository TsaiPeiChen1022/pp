# PP26 HW4 resources

| File | |
|---|---|
| `pp_gemm.h`, `pp_attn.h` | interface headers (do not modify) |
| `driver_gemm.cu`, `driver_attn.cu`, `driver_common.cuh` | the drivers used by the judge (do not modify) |
| `gemm_naive.cu`, `gemm_device.cuh` | a correct but very slow starting point: `cp gemm_naive.cu gemm.cu` |
| `seq-attention.c`, `seq-flashattention.c` | sequential reference codes |
| `Makefile` | example Makefile (`make hw4a`, `make hw4b`) |
| `testcases/` | public cases `a01.case`–`a32.case`, `b01.case`–`b28.case` |

`nvcc` and `ncu` are in `/usr/local/cuda/bin`, which is not on the default `PATH`:

```sh
export PATH=/usr/local/cuda/bin:$PATH
```

## Build and run

```sh
make hw4a hw4b
srun -p nvidia -N1 -n1 --gres=gpu:nvidia:1 ./hw4a testcases/a01.case
srun -p nvidia -N1 -n1 --gres=gpu:nvidia:1 ./hw4b testcases/b01.case
```

The driver prints the case, the time and maximum error of every timed call, the
median time, the time limit and the workspace it measured. The last line is

```
RESULT case=a01 status=AC err=1.234e-03 at=(0,12,34) time_ms=3.210 limit_ms=12.000 workspace_mib=0.0
```

| status | meaning |
|---|---|
| `AC` | all three timed outputs are within `tol`, and the median time is within the limit |
| `WA` | an output is wrong: error above `tol`, NaN or inf, an unwritten element, an element outside the logical output modified, or workspace above the limit (see `reason`) |
| `TLE` | correct, but the median time is above `time_limit_ms` |
| `RE` | your init/compute function returned non-zero, or a CUDA error happened |
| `IE` | the case file is invalid |

`at=` is the position of the maximum error: `(batch, i, j)` for GEMM, `(b, query, column)` for attention.

What the driver does, in order:

1. Generates the input data on the GPU from the case's `seed`.
2. Calls `pp_gemm_init` / `pp_attn_init` (not timed).
3. Calls `pp_gemm` / `pp_attention` once on separate warm-up data (not timed).
4. Calls it three more times, each on different input data, timing each call from
   the call until `cudaDeviceSynchronize()` returns. The median of the three is the time.
   Every output is checked.

Workspace is measured as the peak device memory in use from step 2 to the end,
minus what the driver allocated itself. Limits: 4 GiB for `hw4a`, 1 GiB for `hw4b`.

How the judge builds your code: it uses the official drivers and headers, and
compiles your `gemm.cu` (and `attn.cu`) with the `NVFLAGS` value from your
Makefile if you submit one (otherwise `-O3 -std=c++17 -arch=sm_120`). Other rules
in your Makefile are not used. Only the CUDA runtime may be linked.

## Case file format

Plain text, one `key=value` per line, `#` starts a comment, any order. Unknown
keys are an error.

### GEMM (`kind=gemm`)

| key | meaning | default |
|---|---|---|
| `M`, `N`, `K` | sizes | required |
| `opA`, `opB` | `N` or `T` | `N` |
| `typeAB`, `typeC` | `fp16`, `bf16`, `fp32`, `fp64` | required |
| `lda`, `ldb`, `ldc` | leading dimensions | smallest legal value |
| `batch` | number of matrices | `1` |
| `strideA`, `strideB`, `strideC` | batch strides (elements) | matrices packed one after another |
| `alpha`, `beta` | scalars | `1`, `0` |
| `tol` | required accuracy | required |
| `distA`, `distB` | distribution of A and B | required |
| `distC` | distribution of the input C; must be `none` when `beta=0`, and not `none` otherwise | `none` |
| `seed` | random seed | required |
| `time_limit_ms` | time limit | required |
| `category` | category label (informational) | |

Supported type combinations: fp16→fp16, fp16→fp32, bf16→bf16, bf16→fp32, fp32→fp32, fp64→fp64.

### Attention (`kind=attn`)

| key | meaning | default |
|---|---|---|
| `B`, `Nq`, `Nkv`, `D` | sizes (`D` is 64 or 128) | required |
| `dtype` | `fp16`, `bf16`, `fp32` | required |
| `causal` | `0` or `1` (`1` requires `Nq <= Nkv`) | `0` |
| `scale` | score scale | `1/sqrt(D)` |
| `tol` | required accuracy | required |
| `distQ`, `distK`, `distV` | distributions | `normal(0,1)` |
| `seed`, `time_limit_ms`, `category` | as for GEMM | |

### Distributions

Values are generated in FP64 and rounded to the storage type (round to nearest even).

| syntax | values |
|---|---|
| `uniform(a,b)` | uniform in `[a, b)` |
| `normal(mu,sigma)` | normal distribution |
| `int(a,b)` | uniform integers in `[a, b]` |
| `logrange(r)` | random sign times `2^u`, `u` uniform in `(-r, r)` |
| `outer(base, r)` | `base`, then row `i` of `op(A)` (or column `j` of `op(B)`) multiplied by `2^e`, `e` a uniform integer in `[-r, r]` |
| `inner(base, r)` | `base`, then column `k` of `op(A)` and row `k` of `op(B)` multiplied by `2^e` (the same `e` for both when `r` is the same) |
| `const(v)` | the constant `v` |
| `none` | no data (only for `distC`) |

`outer` and `inner` refer to the logical matrices `op(A)` and `op(B)`, not to the
storage layout. They are only allowed for `distA` and `distB`.

Elements outside the logical matrices (padding from `ld`, gaps between batches)
and the unused input C (when `beta=0`) are filled with NaN. A case is rejected
if its distribution can exceed the range of the storage type.
