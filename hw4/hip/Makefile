# PP26 HW4 Makefile for AMD Radeon AI PRO R9700 (RDNA4, gfx1201) using HIP/ROCm.
#
# Mirrors the NVIDIA Makefile: the judge only reads HIPFLAGS (analogous to
# NVFLAGS) and uses it to compile gemm.hip and attn.hip. Only the HIP runtime
# may be linked.

HIPCC    ?= $(or $(shell command -v hipcc 2>/dev/null),/opt/rocm/bin/hipcc)
HIPFLAGS  = -O3 -std=c++17 --offload-arch=gfx1201

# Any header in the directory triggers a rebuild.
COMMON_DEPS = $(wildcard *.h *.hpp *.cuh)

.PHONY: all clean
all: hw4a hw4b

hw4a: driver_gemm.hip gemm.hip $(COMMON_DEPS)
	$(HIPCC) $(HIPFLAGS) -o $@ driver_gemm.hip gemm.hip

hw4b: driver_attn.hip attn.hip gemm.hip $(COMMON_DEPS)
	$(HIPCC) $(HIPFLAGS) -o $@ driver_attn.hip attn.hip gemm.hip

clean:
	rm -f hw4a hw4b
