CXX      ?= g++
CC       ?= gcc
NVCC     ?= nvcc
BUILD    := build

CXXFLAGS := -std=c++20 -O3 -march=x86-64-v3 -mno-avx512vnni -fopenmp -Wall -Wextra -Werror -Iinclude
NVCCFLAGS_COMMON := -std=c++17 -O3 -Iinclude -Xcompiler "-Wall,-Wextra,-mno-avx512vnni" -Xptxas -v -maxrregcount=38

.PHONY: all cpu cuda-sm86 cuda-sm75 check-ptxas check-vnni test-cpu test-gpu test-negatives isolation clean

all: cpu cuda-sm86 cuda-sm75 check-ptxas check-vnni

$(BUILD):
	mkdir -p $(BUILD)

cpu: $(BUILD)
	$(CC) -std=c11 -Wall -Wextra -Werror -Iinclude -fsyntax-only include/cps_causal_ledger.h
	$(CC) -std=c11 -Wall -Wextra -Werror -Iinclude -fsyntax-only include/cps_format.h
	$(CC) -std=c11 -Wall -Wextra -Werror -Iinclude -fsyntax-only include/cps_topology.h
	$(CC) -std=c11 -Wall -Wextra -Werror -Iinclude -fsyntax-only include/cps_pointers.h
	$(CC) -std=c11 -Wall -Wextra -Werror -Iinclude -fsyntax-only include/cps_transformer.h
	$(CXX) $(CXXFLAGS) -c src/cps_codec.cpp -o $(BUILD)/cps_codec.o
	$(CXX) $(CXXFLAGS) -c src/cps_safetensors.cpp -o $(BUILD)/cps_safetensors.o
	$(CXX) $(CXXFLAGS) tests/test_cps_cpu.cpp $(BUILD)/cps_codec.o $(BUILD)/cps_safetensors.o -o $(BUILD)/test_cps_cpu

cuda-sm86: cpu
	$(NVCC) $(NVCCFLAGS_COMMON) -arch=sm_86 -c cuda/htile_inflate_gemv.cu -o $(BUILD)/htile_sm86.o 2> $(BUILD)/ptxas_htile_sm86.log
	$(NVCC) $(NVCCFLAGS_COMMON) -arch=sm_86 -c cuda/streaming_topology.cu -o $(BUILD)/topology_sm86.o 2> $(BUILD)/ptxas_topology_sm86.log
	$(NVCC) $(NVCCFLAGS_COMMON) -arch=sm_86 -c cuda/model_pointer_prefetch.cu -o $(BUILD)/pointers_sm86.o 2> $(BUILD)/ptxas_pointers_sm86.log
	$(NVCC) $(NVCCFLAGS_COMMON) -arch=sm_86 -c cuda/transformer_runtime.cu -o $(BUILD)/transformer_sm86.o 2> $(BUILD)/ptxas_transformer_sm86.log
	$(NVCC) -std=c++17 -O3 -arch=sm_86 -Iinclude -Xcompiler "-fopenmp,-mno-avx512vnni" \
		tests/test_cps_gpu.cu $(BUILD)/cps_codec.o $(BUILD)/cps_safetensors.o \
		$(BUILD)/htile_sm86.o $(BUILD)/topology_sm86.o $(BUILD)/pointers_sm86.o $(BUILD)/transformer_sm86.o \
		-o $(BUILD)/test_cps_gpu_sm86
	$(NVCC) -std=c++17 -O3 -arch=sm_86 -Iinclude -Xcompiler "-fopenmp,-mno-avx512vnni" \
		tools/cps_cli.cpp $(BUILD)/cps_codec.o $(BUILD)/cps_safetensors.o \
		$(BUILD)/htile_sm86.o $(BUILD)/topology_sm86.o $(BUILD)/pointers_sm86.o $(BUILD)/transformer_sm86.o \
		-o $(BUILD)/cps_cli

cuda-sm75: cpu
	$(NVCC) $(NVCCFLAGS_COMMON) -arch=sm_75 -c cuda/htile_inflate_gemv.cu -o $(BUILD)/htile_sm75.o 2> $(BUILD)/ptxas_htile_sm75.log
	$(NVCC) $(NVCCFLAGS_COMMON) -arch=sm_75 -c cuda/streaming_topology.cu -o $(BUILD)/topology_sm75.o 2> $(BUILD)/ptxas_topology_sm75.log
	$(NVCC) $(NVCCFLAGS_COMMON) -arch=sm_75 -c cuda/model_pointer_prefetch.cu -o $(BUILD)/pointers_sm75.o 2> $(BUILD)/ptxas_pointers_sm75.log
	$(NVCC) $(NVCCFLAGS_COMMON) -arch=sm_75 -c cuda/transformer_runtime.cu -o $(BUILD)/transformer_sm75.o 2> $(BUILD)/ptxas_transformer_sm75.log

check-ptxas:
	@for f in $(BUILD)/ptxas_*_sm86.log $(BUILD)/ptxas_*_sm75.log; do \
		echo "=== $$f ==="; \
		cat "$$f"; \
		if grep -E '[1-9][0-9]* bytes spill' "$$f"; then \
			echo "[FAIL] Non-zero register spill detected in $$f"; exit 1; \
		fi; \
		awk '/Used [0-9]+ registers/ { for (i=1;i<=NF;i++) if ($$i=="Used") { r=$$(i+1)+0; if (r>38) { print "[FAIL] Register count " r " > 38"; exit 1 } } }' "$$f"; \
	done
	@echo "[PASS] All sm_86 and sm_75 GPU kernels across all 4 CUDA units use <= 38 registers and 0 bytes spill"

check-vnni:
	@if objdump -d $(BUILD)/test_cps_cpu | grep -E '\bvpdp(busd|busds|wssd|wssds)\b'; then \
		echo "[FAIL] Unguarded AVX-512 VNNI instruction leaked into cross-host binary"; exit 1; \
	fi
	@echo "[PASS] Cross-host binary free of unguarded vpdp* VNNI instructions"

test-cpu: cpu
	./$(BUILD)/test_cps_cpu
	$(CXX) -std=c++20 -O1 -g -fsanitize=undefined -fno-sanitize-recover=all -fopenmp -Wall -Wextra -Werror -Iinclude \
		src/cps_codec.cpp src/cps_safetensors.cpp tests/test_cps_cpu.cpp -o $(BUILD)/test_cpu_ubsan
	./$(BUILD)/test_cpu_ubsan
	$(CXX) -std=c++20 -O1 -g -fsanitize=address -fopenmp -Wall -Wextra -Werror -Iinclude \
		src/cps_codec.cpp src/cps_safetensors.cpp tests/test_cps_cpu.cpp -o $(BUILD)/test_cpu_asan
	./$(BUILD)/test_cpu_asan

test-gpu: cuda-sm86
	./$(BUILD)/test_cps_gpu_sm86
	./$(BUILD)/cps_cli --self-test

test-negatives: cuda-sm86
	@set +e; ./$(BUILD)/cps_cli --inject-bang-bang; rc=$$?; if [ "$$rc" -ne 3 ]; then echo "[FAIL] expected exit 3, got $$rc"; exit 1; fi
	@set +e; ./$(BUILD)/cps_cli --inject-stale-cache; rc=$$?; if [ "$$rc" -ne 4 ]; then echo "[FAIL] expected exit 4, got $$rc"; exit 1; fi
	@set +e; ./$(BUILD)/cps_cli --inject-nf4-requant; rc=$$?; if [ "$$rc" -ne 5 ]; then echo "[FAIL] expected exit 5, got $$rc"; exit 1; fi
	@echo "[PASS] Fail-closed negative controls exited with expected codes 3, 4, and 5"

isolation:
	node scripts/check-project-isolation.mjs

clean:
	rm -rf $(BUILD) .test_scratch*
