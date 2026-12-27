UNAME_S   := $(shell uname -s)
CXX       ?= clang++
ifeq ($(UNAME_S),Linux)
CXX       := g++
endif
CXXFLAGS  := -O3 -std=c++17 -Wall -Wextra -Wno-unused-parameter
OBJCXX    := clang++ -O3 -std=c++17 -fobjc-arc -framework Foundation -framework Metal
METAL     := xcrun -sdk macosx metal
METALLIB  := xcrun -sdk macosx metallib
NVCC      ?= $(shell command -v nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)
CUDA_ARCH ?= native
NVCCFLAGS := -O3 -std=c++17 -arch=$(CUDA_ARCH) --use_fast_math
NVCC_ENC_FLAGS := -O3 -std=c++17 -arch=$(CUDA_ARCH) --fmad=false --prec-div=true --prec-sqrt=true
METAL_ENC_FLAGS := -fno-fast-math -fmetal-math-mode=safe -fmetal-math-fp32-functions=precise -ffp-contract=off -I src/converters
HIPCC     ?= hipcc
# Default gfx942 (AMD Instinct MI300X, CDNA3); override e.g. HIP_ARCH=gfx90a (MI250) or HIP_ARCH=gfx1100 (RDNA3)
HIP_ARCH  ?= gfx942
HIPFLAGS  := -O3 -std=c++17 --offload-arch=$(HIP_ARCH)
HIP_ENC_FLAGS := -O3 -std=c++17 --offload-arch=$(HIP_ARCH) -ffp-contract=off -fno-fast-math
# Portable CBLAS/LAPACK (+ AMD rocBLAS/rocSOLVER) for TFQ5 Hessian LDLQ/polish on Linux:
#   HIP defaults ON (disable CBLAS via USE_CBLAS=0; disable GPU rocBLAS/rocSOLVER via HIP_USE_ROCBLAS=0).
#   CUDA defaults OFF for minimal CI (enable via USE_CBLAS=1).
CBLAS_CFLAGS    ?=
CBLAS_LIBS      ?= -lopenblas -llapack
HIP_USE_CBLAS   ?= $(if $(USE_CBLAS),$(USE_CBLAS),1)
HIP_USE_ROCBLAS ?= 1
CUDA_USE_CBLAS  ?= $(if $(USE_CBLAS),$(USE_CBLAS),0)
ifeq ($(HIP_USE_CBLAS),1)
HIP_BLAS_CFLAGS := -DTFQ5_USE_CBLAS $(CBLAS_CFLAGS)
HIP_BLAS_LIBS   := $(CBLAS_LIBS)
ifeq ($(HIP_USE_ROCBLAS),1)
HIP_BLAS_CFLAGS += -DTFQ5_USE_ROCBLAS
HIP_BLAS_LIBS   += -lrocblas -lrocsolver
endif
else
HIP_BLAS_CFLAGS :=
HIP_BLAS_LIBS   :=
endif
ifeq ($(CUDA_USE_CBLAS),1)
CUDA_BLAS_CFLAGS := -DTFQ5_USE_CBLAS $(CBLAS_CFLAGS)
CUDA_BLAS_LIBS   := $(CBLAS_LIBS)
else
CUDA_BLAS_CFLAGS :=
CUDA_BLAS_LIBS   :=
endif
BUILD     := build
PREFIX    ?= $(HOME)/.local
BINDIR    := $(PREFIX)/bin
LIBDIR    := $(PREFIX)/lib/tfq3

.PHONY: all metal cuda hip generic qwen27 flashnext glm inkling2 tfq4 tfq5 tfq5-convert tfq5-convert-cuda tfq5-convert-hip tfq5-moe-convert tfq5-moe-convert-cuda tfq5-moe-convert-hip tfq5-metal-bench tfq5-cuda-bench tfq6 tfq6-convert tfq6-convert-cuda tfq6-convert-hip tfq6-moe-convert tfq6-moe-convert-cuda tfq6-moe-convert-hip tfq6-dequant-hip tools test test-metal test-tfq4-metal test-tfq5-metal test-cuda test-tfq4-cuda test-tfq5-cuda test-hip install uninstall clean

ifeq ($(UNAME_S),Darwin)
all: tools metal
else
all: tools cuda
endif

$(BUILD):
	@mkdir -p $(BUILD)

tools: $(BUILD)/tfq3-inspect $(BUILD)/tfq3-qwen27-package $(BUILD)/tfq3-train-tables

metal: generic qwen27 flashnext glm inkling2 tfq4 tfq5-convert tfq5-moe-convert tfq5-metal-bench tfq6-convert tfq6-moe-convert $(BUILD)/tfq3-metal-test $(BUILD)/tfq3-metal-test.metallib $(BUILD)/tfq4-metal-test $(BUILD)/tfq4-metal-test.metallib

cuda: tools $(BUILD)/tfq3-generic-convert-cuda $(BUILD)/tfq3-qwen27-convert-cuda $(BUILD)/tfq3-flashnext-convert-cuda $(BUILD)/tfq3-glm-convert-cuda $(BUILD)/tfq3-inkling2-convert-cuda $(BUILD)/tfq3-ernie-convert-cuda $(BUILD)/tfq4-convert-cuda $(BUILD)/tfq5-convert-cuda $(BUILD)/tfq5-moe-convert-cuda $(BUILD)/tfq6-convert-cuda $(BUILD)/tfq6-moe-convert-cuda $(BUILD)/tfq3-cuda-test $(BUILD)/tfq4-cuda-test $(BUILD)/tfq5-cuda-bench

generic: $(BUILD)/tfq3-generic-convert $(BUILD)/tfq3-generic-convert.metallib

tfq4: $(BUILD)/tfq4-convert $(BUILD)/tfq4-convert.metallib

tfq5: tfq5-convert tfq5-moe-convert tfq5-metal-bench

tfq5-convert: $(BUILD)/tfq5-convert $(BUILD)/tfq5-convert.metallib

tfq5-convert-cuda: $(BUILD)/tfq5-convert-cuda

tfq5-convert-hip: $(BUILD)/tfq5-convert-hip

tfq5-moe-convert: $(BUILD)/tfq5-moe-convert $(BUILD)/tfq5-moe-convert.metallib

tfq5-moe-convert-cuda: $(BUILD)/tfq5-moe-convert-cuda

tfq5-moe-convert-hip: $(BUILD)/tfq5-moe-convert-hip

tfq6: tfq6-convert tfq6-moe-convert

tfq6-convert: $(BUILD)/tfq6-convert $(BUILD)/tfq6-convert.metallib

tfq6-convert-cuda: $(BUILD)/tfq6-convert-cuda

tfq6-convert-hip: $(BUILD)/tfq6-convert-hip

tfq6-moe-convert: $(BUILD)/tfq6-moe-convert $(BUILD)/tfq6-moe-convert.metallib

tfq6-moe-convert-cuda: $(BUILD)/tfq6-moe-convert-cuda

tfq6-moe-convert-hip: $(BUILD)/tfq6-moe-convert-hip

tfq6-dequant-hip: $(BUILD)/libtfq6_dequant_hip.so

tfq5-metal-bench: $(BUILD)/tfq5-metal-bench $(BUILD)/tfq5-metal-bench.metallib

tfq5-cuda-bench: $(BUILD)/tfq5-cuda-bench

qwen27: $(BUILD)/tfq3-qwen27-convert $(BUILD)/tfq3-qwen27-convert.metallib $(BUILD)/tfq3-qwen27-package

flashnext: $(BUILD)/tfq3-flashnext-convert $(BUILD)/tfq3-flashnext-convert.metallib

glm: $(BUILD)/tfq3-glm-convert $(BUILD)/tfq3-glm-convert.metallib

inkling2: $(BUILD)/tfq3-inkling2-convert $(BUILD)/tfq3-inkling2-convert.metallib

$(BUILD)/tfq3-inspect: src/tools/tfq3_inspect.cpp src/converters/tfq_xxh64.hpp src/converters/tfq/tfq5_format.hpp src/converters/tfq6/tfq6_format.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/tfq3-qwen27-package: src/converters/qwen27/package.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/tfq3-train-tables: src/tools/tfq3_train_tables.cpp src/converters/tfq_constants.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

# --- Apple Silicon Metal Targets (encoders use -fno-fast-math for cross-platform bit identity) ---
METAL_ENC_HDRS := src/converters/tfq_constants.hpp src/converters/canonical_tables.hpp src/converters/tfq_tables_io.hpp src/converters/tfq_xxh64.hpp

$(BUILD)/tfq3-generic-convert: src/converters/generic/convert.mm src/converters/generic/planner.hpp $(METAL_ENC_HDRS) | $(BUILD)
	$(OBJCXX) $< -o $@

$(BUILD)/tfq3-generic-convert.metallib: src/converters/generic/convert.metal src/converters/metal_encode_common.metal | $(BUILD)
	$(METAL) $(METAL_ENC_FLAGS) -c $< -o $(BUILD)/generic.air
	$(METALLIB) $(BUILD)/generic.air -o $@
	@rm -f $(BUILD)/generic.air

$(BUILD)/tfq3-qwen27-convert: src/converters/qwen27/convert.mm $(METAL_ENC_HDRS) | $(BUILD)
	$(OBJCXX) $< -o $@

$(BUILD)/tfq3-qwen27-convert.metallib: src/converters/qwen27/convert.metal src/converters/metal_encode_common.metal | $(BUILD)
	$(METAL) $(METAL_ENC_FLAGS) -c $< -o $(BUILD)/qwen27.air
	$(METALLIB) $(BUILD)/qwen27.air -o $@
	@rm -f $(BUILD)/qwen27.air

$(BUILD)/tfq3-flashnext-convert: src/converters/flashnext/convert.mm src/converters/flashnext/flashnext_common.hpp src/converters/moe_heat_rank.hpp $(METAL_ENC_HDRS) | $(BUILD)
	$(OBJCXX) $< -o $@

$(BUILD)/tfq3-flashnext-convert.metallib: src/converters/flashnext/convert.metal src/converters/metal_encode_common.metal | $(BUILD)
	$(METAL) $(METAL_ENC_FLAGS) -c $< -o $(BUILD)/flashnext.air
	$(METALLIB) $(BUILD)/flashnext.air -o $@
	@rm -f $(BUILD)/flashnext.air

$(BUILD)/tfq3-glm-convert: src/converters/glm/convert.mm src/converters/moe_heat_rank.hpp src/converters/tfq4/tfq4_format.hpp $(METAL_ENC_HDRS) | $(BUILD)
	$(OBJCXX) $< -o $@

$(BUILD)/tfq3-glm-convert.metallib: src/converters/glm/convert.metal src/converters/metal_encode_common.metal src/converters/tfq4/tfq4_encode_common.metal | $(BUILD)
	$(METAL) $(METAL_ENC_FLAGS) -c $< -o $(BUILD)/glm.air
	$(METALLIB) $(BUILD)/glm.air -o $@
	@rm -f $(BUILD)/glm.air

$(BUILD)/tfq3-inkling2-convert: src/converters/inkling2/convert.mm src/converters/inkling2/ink2_common.hpp src/converters/tfq4/tfq4_format.hpp $(METAL_ENC_HDRS) | $(BUILD)
	$(OBJCXX) $< -o $@

$(BUILD)/tfq3-inkling2-convert.metallib: src/converters/inkling2/convert.metal src/converters/metal_encode_common.metal src/converters/tfq4/tfq4_encode_common.metal | $(BUILD)
	$(METAL) $(METAL_ENC_FLAGS) -c $< -o $(BUILD)/inkling2.air
	$(METALLIB) $(BUILD)/inkling2.air -o $@
	@rm -f $(BUILD)/inkling2.air

$(BUILD)/tfq3-metal-test: src/tools/tfq3_metal_bench.mm | $(BUILD)
	$(OBJCXX) $< -o $@

$(BUILD)/tfq3-metal-test.metallib: src/kernels/metal/tfq3_metal.metal | $(BUILD)
	$(METAL) -c $< -o $(BUILD)/tfq3_metal.air
	$(METALLIB) $(BUILD)/tfq3_metal.air -o $@
	@rm -f $(BUILD)/tfq3_metal.air

$(BUILD)/tfq4-convert: src/converters/tfq4/convert.mm src/converters/tfq4/tfq4_format.hpp src/converters/generic/planner.hpp $(METAL_ENC_HDRS) | $(BUILD)
	$(OBJCXX) $< -o $@

$(BUILD)/tfq4-convert.metallib: src/converters/tfq4/convert.metal src/converters/tfq4/tfq4_encode_common.metal | $(BUILD)
	$(METAL) $(METAL_ENC_FLAGS) -c $< -o $(BUILD)/tfq4_convert.air
	$(METALLIB) $(BUILD)/tfq4_convert.air -o $@
	@rm -f $(BUILD)/tfq4_convert.air

$(BUILD)/tfq4-metal-test: src/tools/tfq4_metal_bench.mm src/converters/tfq4/tfq4_format.hpp | $(BUILD)
	$(OBJCXX) $< -o $@

$(BUILD)/tfq4-metal-test.metallib: src/kernels/metal/tfq4_metal.metal | $(BUILD)
	$(METAL) -fno-fast-math -c $< -o $(BUILD)/tfq4_metal.air
	$(METALLIB) $(BUILD)/tfq4_metal.air -o $@
	@rm -f $(BUILD)/tfq4_metal.air

$(BUILD)/tfq5-convert: src/converters/tfq/convert.mm src/converters/tfq/tfq5_common.hpp src/converters/tfq/tfq5_format.hpp src/converters/generic/planner.hpp src/converters/tfq_xxh64.hpp | $(BUILD)
	$(OBJCXX) -ffp-contract=off -DTFQ5_USE_ACCELERATE -DACCELERATE_NEW_LAPACK -framework Accelerate $< -o $@

$(BUILD)/tfq5-convert.metallib: src/converters/tfq/convert.metal | $(BUILD)
	$(METAL) $(METAL_ENC_FLAGS) -c $< -o $(BUILD)/tfq5_convert.air
	$(METALLIB) $(BUILD)/tfq5_convert.air -o $@
	@rm -f $(BUILD)/tfq5_convert.air

$(BUILD)/tfq5-moe-convert: src/converters/tfq/convert_moe.mm src/converters/tfq/tfq5_moe_common.hpp src/converters/tfq/tfq5_common.hpp src/converters/tfq/tfq5_format.hpp src/converters/generic/planner.hpp src/converters/tfq_xxh64.hpp | $(BUILD)
	$(OBJCXX) -ffp-contract=off -DTFQ5_USE_ACCELERATE -DACCELERATE_NEW_LAPACK -framework Accelerate $< -o $@

$(BUILD)/tfq5-moe-convert.metallib: src/converters/tfq/convert.metal | $(BUILD)
	$(METAL) $(METAL_ENC_FLAGS) -c $< -o $(BUILD)/tfq5_moe_convert.air
	$(METALLIB) $(BUILD)/tfq5_moe_convert.air -o $@
	@rm -f $(BUILD)/tfq5_moe_convert.air

$(BUILD)/tfq5-metal-bench: src/tools/tfq5_metal_bench.mm src/converters/tfq/tfq5_format.hpp src/converters/tfq_xxh64.hpp | $(BUILD)
	$(OBJCXX) $< -o $@

$(BUILD)/tfq5-metal-bench.metallib: src/kernels/metal/tfq5_metal.metal | $(BUILD)
	$(METAL) -fno-fast-math -c $< -o $(BUILD)/tfq5_metal.air
	$(METALLIB) $(BUILD)/tfq5_metal.air -o $@
	@rm -f $(BUILD)/tfq5_metal.air

$(BUILD)/tfq6-convert: src/converters/tfq6/convert_v6.mm src/converters/tfq6/tfq6_common.hpp src/converters/tfq6/tfq6_format.hpp src/converters/generic/planner.hpp src/converters/tfq_xxh64.hpp | $(BUILD)
	$(OBJCXX) -Wall -Wextra -Wno-unused-parameter -ffp-contract=off -DTFQ5_USE_ACCELERATE -DACCELERATE_NEW_LAPACK -framework Accelerate $< -o $@

$(BUILD)/tfq6-convert.metallib: src/converters/tfq6/convert_v6.metal | $(BUILD)
	$(METAL) $(METAL_ENC_FLAGS) -c $< -o $(BUILD)/tfq6_convert.air
	$(METALLIB) $(BUILD)/tfq6_convert.air -o $@
	@rm -f $(BUILD)/tfq6_convert.air

$(BUILD)/tfq6-moe-convert: src/converters/tfq6/convert_moe_v6.mm src/converters/tfq6/tfq6_moe_common.hpp src/converters/tfq6/tfq6_common.hpp src/converters/tfq6/tfq6_format.hpp src/converters/generic/planner.hpp src/converters/tfq_xxh64.hpp | $(BUILD)
	$(OBJCXX) -Wall -Wextra -Wno-unused-parameter -ffp-contract=off -DTFQ5_USE_ACCELERATE -DACCELERATE_NEW_LAPACK -framework Accelerate $< -o $@

$(BUILD)/tfq6-moe-convert.metallib: src/converters/tfq6/convert_v6.metal | $(BUILD)
	$(METAL) $(METAL_ENC_FLAGS) -c $< -o $(BUILD)/tfq6_moe_convert.air
	$(METALLIB) $(BUILD)/tfq6_moe_convert.air -o $@
	@rm -f $(BUILD)/tfq6_moe_convert.air

# --- NVIDIA CUDA Targets (sm_80+: Ampere, Ada, Hopper, Blackwell / GB10) ---
# Encoders compile with --fmad=false (no --use_fast_math) for cross-platform bit identity with Metal.
$(BUILD)/tfq3-generic-convert-cuda: src/converters/generic/convert.cu src/converters/generic/planner.hpp src/converters/cuda_encode_common.cuh $(METAL_ENC_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_ENC_FLAGS) $< -o $@

$(BUILD)/tfq4-convert-cuda: src/converters/tfq4/convert.cu src/converters/tfq4/tfq4_format.hpp src/converters/tfq4/tfq4_encode_common.cuh src/converters/generic/planner.hpp $(METAL_ENC_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_ENC_FLAGS) $< -o $@

$(BUILD)/tfq5-convert-cuda: src/converters/tfq/convert.cu src/converters/tfq/tfq5_common.hpp src/converters/tfq/tfq5_conv_kernels.cuh src/converters/tfq/tfq5_format.hpp src/converters/generic/planner.hpp src/converters/tfq_xxh64.hpp | $(BUILD)
	$(NVCC) $(NVCC_ENC_FLAGS) -Xcompiler -ffp-contract=off $(CUDA_BLAS_CFLAGS) $< -o $@ $(CUDA_BLAS_LIBS)

$(BUILD)/tfq5-moe-convert-cuda: src/converters/tfq/convert_moe.cu src/converters/tfq/tfq5_moe_common.hpp src/converters/tfq/tfq5_common.hpp src/converters/tfq/tfq5_conv_kernels.cuh src/converters/tfq/tfq5_format.hpp src/converters/generic/planner.hpp src/converters/tfq_xxh64.hpp | $(BUILD)
	$(NVCC) $(NVCC_ENC_FLAGS) -Xcompiler -ffp-contract=off -Xcompiler -pthread $(CUDA_BLAS_CFLAGS) $< -o $@ $(CUDA_BLAS_LIBS)

$(BUILD)/tfq6-convert-cuda: src/converters/tfq6/convert_v6.cu src/converters/tfq6/tfq6_common.hpp src/converters/tfq6/tfq6_conv_kernels.cuh src/converters/tfq6/tfq6_topk.hpp src/converters/tfq6/tfq6_format.hpp src/converters/generic/planner.hpp src/converters/tfq_xxh64.hpp | $(BUILD)
	$(NVCC) $(NVCC_ENC_FLAGS) -Xcompiler -ffp-contract=off $(CUDA_BLAS_CFLAGS) $< -o $@ $(CUDA_BLAS_LIBS)

$(BUILD)/tfq6-moe-convert-cuda: src/converters/tfq6/convert_moe_v6.cu src/converters/tfq6/tfq6_moe_common.hpp src/converters/tfq6/tfq6_common.hpp src/converters/tfq6/tfq6_conv_kernels.cuh src/converters/tfq6/tfq6_topk.hpp src/converters/tfq6/tfq6_format.hpp src/converters/generic/planner.hpp src/converters/tfq_xxh64.hpp | $(BUILD)
	$(NVCC) $(NVCC_ENC_FLAGS) -Xcompiler -ffp-contract=off -Xcompiler -pthread $(CUDA_BLAS_CFLAGS) $< -o $@ $(CUDA_BLAS_LIBS)

$(BUILD)/tfq3-qwen27-convert-cuda: src/converters/qwen27/convert.cu src/converters/cuda_encode_common.cuh $(METAL_ENC_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_ENC_FLAGS) $< -o $@

$(BUILD)/tfq3-flashnext-convert-cuda: src/converters/flashnext/convert.cu src/converters/flashnext/flashnext_common.hpp src/converters/cuda_encode_common.cuh src/converters/moe_heat_rank.hpp $(METAL_ENC_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_ENC_FLAGS) $< -o $@

$(BUILD)/tfq3-glm-convert-cuda: src/converters/glm/convert.cu src/converters/cuda_encode_common.cuh src/converters/moe_heat_rank.hpp src/converters/tfq4/tfq4_format.hpp src/converters/tfq4/tfq4_encode_common.cuh $(METAL_ENC_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_ENC_FLAGS) $< -o $@

$(BUILD)/tfq3-inkling2-convert-cuda: src/converters/inkling2/convert.cu src/converters/inkling2/ink2_common.hpp src/converters/cuda_encode_common.cuh src/converters/tfq4/tfq4_format.hpp src/converters/tfq4/tfq4_encode_common.cuh $(METAL_ENC_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_ENC_FLAGS) $< -o $@

$(BUILD)/tfq3-ernie-convert-cuda: src/converters/ernie/convert.cu src/converters/cuda_encode_common.cuh $(METAL_ENC_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_ENC_FLAGS) $< -o $@

$(BUILD)/tfq3-cuda-test: src/tools/tfq3_cuda_bench.cu src/kernels/cuda/tfq3_cuda.cuh | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BUILD)/tfq4-cuda-test: src/tools/tfq4_cuda_bench.cu src/kernels/cuda/tfq4_cuda.cuh src/converters/tfq4/tfq4_format.hpp | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BUILD)/tfq5-cuda-bench: src/tools/tfq5_cuda_bench.cu src/kernels/cuda/tfq5_cuda.cuh src/converters/tfq/tfq5_format.hpp src/converters/tfq_xxh64.hpp | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BUILD)/tfq4-e8-bench: src/tools/tfq4_e8_bench.cu | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $< -o $@

# --- AMD ROCm / HIP Targets (CDNA3 gfx942 MI300X, CDNA2 gfx90a MI250, RDNA3/4 gfx1100/gfx1200) ---
hip: tools $(BUILD)/tfq5-convert-hip $(BUILD)/tfq5-moe-convert-hip $(BUILD)/tfq6-convert-hip $(BUILD)/tfq6-moe-convert-hip $(BUILD)/libtfq6_dequant_hip.so $(BUILD)/tfq3-hip-test

$(BUILD)/tfq5-convert-hip: src/converters/tfq/convert.cu src/converters/tfq/tfq5_common.hpp src/converters/tfq/tfq5_rocblas.hpp src/converters/tfq/tfq5_conv_kernels.cuh src/converters/tfq/tfq5_format.hpp src/converters/generic/planner.hpp src/converters/tfq_xxh64.hpp | $(BUILD)
	$(HIPCC) $(HIP_ENC_FLAGS) -pthread $(HIP_BLAS_CFLAGS) -x hip $< -o $@ $(HIP_BLAS_LIBS)

$(BUILD)/tfq5-moe-convert-hip: src/converters/tfq/convert_moe.cu src/converters/tfq/tfq5_moe_common.hpp src/converters/tfq/tfq5_common.hpp src/converters/tfq/tfq5_rocblas.hpp src/converters/tfq/tfq5_conv_kernels.cuh src/converters/tfq/tfq5_format.hpp src/converters/generic/planner.hpp src/converters/tfq_xxh64.hpp | $(BUILD)
	$(HIPCC) $(HIP_ENC_FLAGS) -pthread $(HIP_BLAS_CFLAGS) -x hip $< -o $@ $(HIP_BLAS_LIBS)

$(BUILD)/tfq6-convert-hip: src/converters/tfq6/convert_v6.cu src/converters/tfq6/tfq6_common.hpp src/converters/tfq/tfq5_rocblas.hpp src/converters/tfq6/tfq6_conv_kernels.cuh src/converters/tfq6/tfq6_topk.hpp src/converters/tfq6/tfq6_format.hpp src/converters/generic/planner.hpp src/converters/tfq_xxh64.hpp | $(BUILD)
	$(HIPCC) $(HIP_ENC_FLAGS) -pthread $(HIP_BLAS_CFLAGS) -x hip $< -o $@ $(HIP_BLAS_LIBS)

$(BUILD)/tfq6-moe-convert-hip: src/converters/tfq6/convert_moe_v6.cu src/converters/tfq6/tfq6_moe_common.hpp src/converters/tfq6/tfq6_common.hpp src/converters/tfq/tfq5_rocblas.hpp src/converters/tfq6/tfq6_conv_kernels.cuh src/converters/tfq6/tfq6_topk.hpp src/converters/tfq6/tfq6_format.hpp src/converters/generic/planner.hpp src/converters/tfq_xxh64.hpp | $(BUILD)
	$(HIPCC) $(HIP_ENC_FLAGS) -pthread $(HIP_BLAS_CFLAGS) -x hip $< -o $@ $(HIP_BLAS_LIBS)

$(BUILD)/libtfq6_dequant_hip.so: src/converters/tfq6/tfq6_dequant_hip.cu | $(BUILD)
	$(HIPCC) $(HIP_ENC_FLAGS) -shared -fPIC -x hip $< -o $@

$(BUILD)/tfq3-hip-test: src/tools/tfq3_hip_bench.hip src/kernels/hip/tfq3_hip.h | $(BUILD)
	$(HIPCC) $(HIPFLAGS) $< -o $@

test-hip: hip
	@$(BUILD)/tfq3-hip-test

test: all
	@python3 reference/tfq3_reference.py --self-test
	@python3 reference/tfq4_lattice.py --self-test
	@$(CXX) -std=c++17 -O2 -Wall -Wextra tests/tfq6_topk.cpp -o $(BUILD)/tfq6-topk-test && $(BUILD)/tfq6-topk-test
	@python3 tests/vectors_test.py
	@python3 tests/e2e_test.py
	@python3 tests/inkling2_test.py
	@python3 tests/test_tfq4_225_hybrid.py
	@if [ "$(UNAME_S)" = "Darwin" ] && [ -x "$(BUILD)/tfq3-metal-test" ]; then $(BUILD)/tfq3-metal-test; fi
	@if [ "$(UNAME_S)" = "Darwin" ] && [ -x "$(BUILD)/tfq4-metal-test" ]; then $(BUILD)/tfq4-metal-test; fi
	@if [ "$(UNAME_S)" != "Darwin" ] && [ -x "$(BUILD)/tfq3-cuda-test" ]; then $(BUILD)/tfq3-cuda-test; fi
	@if [ "$(UNAME_S)" != "Darwin" ] && [ -x "$(BUILD)/tfq4-cuda-test" ]; then $(BUILD)/tfq4-cuda-test; fi
	@echo "All TFQ3 & TFQ4 targets built and verified in $(BUILD)/"

test-metal: $(BUILD)/tfq3-metal-test $(BUILD)/tfq3-metal-test.metallib
	@$(BUILD)/tfq3-metal-test --bench

test-tfq4-metal: $(BUILD)/tfq4-metal-test $(BUILD)/tfq4-metal-test.metallib
	@$(BUILD)/tfq4-metal-test --bench

test-tfq5-metal: $(BUILD)/tfq5-metal-bench $(BUILD)/tfq5-metal-bench.metallib
	@$(BUILD)/tfq5-metal-bench --bench

test-cuda: cuda
	@$(BUILD)/tfq3-cuda-test --bench

test-tfq4-cuda: $(BUILD)/tfq4-cuda-test
	@$(BUILD)/tfq4-cuda-test --bench

test-tfq5-cuda: $(BUILD)/tfq5-cuda-bench
	@$(BUILD)/tfq5-cuda-bench --bench

install: all
	@mkdir -p "$(BINDIR)" "$(LIBDIR)"
	@install -m 0755 bin/tfq3 "$(BINDIR)/tfq3"
	@install -m 0755 bin/tfq "$(BINDIR)/tfq"
	@install -m 0755 $(BUILD)/tfq3-inspect $(BUILD)/tfq3-qwen27-package "$(LIBDIR)/"
	@install -m 0644 src/converters/flashnext/package.py "$(LIBDIR)/flashnext_package.py"
	@install -m 0644 tools/tfq_profiles.py "$(LIBDIR)/tfq_profiles.py"
	@install -m 0644 tools/tfq5_knapsack.py "$(LIBDIR)/tfq5_knapsack.py"
ifeq ($(UNAME_S),Darwin)
	@install -m 0755 $(BUILD)/tfq3-generic-convert $(BUILD)/tfq3-qwen27-convert $(BUILD)/tfq3-flashnext-convert $(BUILD)/tfq3-glm-convert $(BUILD)/tfq3-inkling2-convert $(BUILD)/tfq4-convert $(BUILD)/tfq5-convert $(BUILD)/tfq5-moe-convert $(BUILD)/tfq6-convert $(BUILD)/tfq6-moe-convert "$(LIBDIR)/"
	@install -m 0644 $(BUILD)/tfq3-generic-convert.metallib $(BUILD)/tfq3-qwen27-convert.metallib $(BUILD)/tfq3-flashnext-convert.metallib $(BUILD)/tfq3-glm-convert.metallib $(BUILD)/tfq3-inkling2-convert.metallib $(BUILD)/tfq4-convert.metallib $(BUILD)/tfq5-convert.metallib $(BUILD)/tfq5-moe-convert.metallib $(BUILD)/tfq6-convert.metallib $(BUILD)/tfq6-moe-convert.metallib "$(LIBDIR)/"
else
	@install -m 0755 $(BUILD)/tfq3-generic-convert-cuda $(BUILD)/tfq3-qwen27-convert-cuda $(BUILD)/tfq3-flashnext-convert-cuda $(BUILD)/tfq3-glm-convert-cuda $(BUILD)/tfq3-inkling2-convert-cuda $(BUILD)/tfq3-ernie-convert-cuda $(BUILD)/tfq4-convert-cuda $(BUILD)/tfq5-convert-cuda $(BUILD)/tfq5-moe-convert-cuda $(BUILD)/tfq6-convert-cuda $(BUILD)/tfq6-moe-convert-cuda $(BUILD)/tfq3-cuda-test "$(LIBDIR)/"
endif
	@echo "Installed tfq & tfq3 -> $(BINDIR)/ (runtime binaries in $(LIBDIR))"

uninstall:
	rm -f "$(BINDIR)/tfq" "$(BINDIR)/tfq3"
	rm -rf "$(LIBDIR)"

clean:
	rm -rf $(BUILD)
