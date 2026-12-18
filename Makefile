# Tests and benches into build/; the kernel modules are built by kernel/Makefile.
NVCC ?= nvcc
NVCCFLAGS ?= -O3 -arch=native
# CCCL (libcu++ mdspan, span, stream_ref; CUB, Thrust) from a pinned release, fetched once; CCCL=DIR uses a checkout.
CCCL_VERSION ?= 3.5.0
CCCL_SHA256 ?= d15dedf5ae235a33297708091544729b6c623c4164e38d2343615818c77e99dd
CCCL_DEFAULT := build/_deps/cccl-$(CCCL_VERSION)
CCCL ?= $(CCCL_DEFAULT)
SHA256 ?= $(shell command -v sha256sum > /dev/null && echo sha256sum || echo shasum -a 256)
CCCL_INC := -I$(CCCL)/libcudacxx/include -I$(CCCL)/cub -I$(CCCL)/thrust
PROGS := tests/pins tests/claim_node tests/nvme_soft tests/cache_soft tests/cache_plain tests/contract tests/store tests/array tests/split_run tests/ring tests/stream tests/io_verify bench/ssd bench/ssd_cpu bench/vm bench/bfs bench/store bench/ring
# Host-only (no CUDA): the repository's rules (tools/rules.sh), the claim limits of xmem.ko, the split policies, the path registry, the conformance kit,
# topology, the resource model and the benchmarks' latency summary; KIT_PLUGINS: plugin headers compiled into the kit.
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -pthread
HOST := tests/claim tests/split tests/paths tests/conformance tests/rdma_core tests/topology tests/model tests/ring_pump tests/latency tests/verify arbiter/test_zerosm_ring arbiter/test_wave_done arbiter/test_wave_issuer arbiter/test_extent arbiter/test_wfq arbiter/test_client arbiter/test_stress arbiter/test_content_check arbiter/pattern_fill arbiter/bench_serve apps/vsearch/vsearch_host
KIT_PLUGINS ?=

all: $(PROGS:%=build/%)

host: $(HOST:%=build/%)

check-host: host
	tools/rules.sh
	build/tests/claim
	build/tests/split
	build/tests/paths
	build/tests/rdma_core
	build/tests/topology
	build/tests/model
	build/tests/ring_pump
	build/tests/latency
	build/tests/verify
	build/arbiter/test_zerosm_ring
	build/arbiter/test_wave_done
	CXX="$(CXX)" CXXFLAGS="$(CXXFLAGS)" tools/wave_mutants.sh
	build/arbiter/test_wave_issuer
	build/arbiter/test_extent
	build/arbiter/test_wfq
	build/arbiter/test_client
	build/arbiter/test_stress
	build/arbiter/test_content_check
	build/arbiter/pattern_fill --selftest
	build/apps/vsearch/vsearch_host --selftest
	XMEM_PATHS='emu:write=1;emu:pages=512,page=16384,slots=64,batch=32,lat_ns=50000,mbps=4000,write=1' build/tests/conformance

# Only the default copy is fetched; a CCCL=DIR without the headers is an error, never touched.
$(CCCL_DEFAULT)/libcudacxx/include/cuda/std/mdspan:
	@mkdir -p build/_deps
	curl -sfL -o build/_deps/cccl.tar.gz https://github.com/NVIDIA/cccl/archive/refs/tags/v$(CCCL_VERSION).tar.gz
	echo "$(CCCL_SHA256)  build/_deps/cccl.tar.gz" | $(SHA256) -c -
	rm -rf $(CCCL_DEFAULT) $(CCCL_DEFAULT).part && mkdir -p $(CCCL_DEFAULT).part
	tar xzf build/_deps/cccl.tar.gz -C $(CCCL_DEFAULT).part --strip-components=1 && mv $(CCCL_DEFAULT).part $(CCCL_DEFAULT) && rm build/_deps/cccl.tar.gz

cccl: $(CCCL)/libcudacxx/include/cuda/std/mdspan

print-cccl:
	@echo $(CCCL)

# The GPU tests, on the CPU-played controller and on the store without an SSD and with the emulated one.
check-gpu: all
	CUDA_MODULE_LOADING=EAGER build/tests/nvme_soft
	CUDA_MODULE_LOADING=EAGER build/tests/contract
	CUDA_MODULE_LOADING=EAGER build/tests/ring
	CUDA_MODULE_LOADING=EAGER build/tests/cache_soft
	CUDA_MODULE_LOADING=EAGER build/tests/cache_plain
	CUDA_MODULE_LOADING=EAGER build/tests/store 65536
	CUDA_MODULE_LOADING=EAGER XMEM_EMU=1 build/tests/store 65536
	CUDA_MODULE_LOADING=EAGER build/tests/array
	CUDA_MODULE_LOADING=EAGER XMEM_EMU=1 build/tests/array
	CUDA_MODULE_LOADING=EAGER build/tests/stream
	CUDA_MODULE_LOADING=EAGER build/tests/io_verify
	$(MAKE) check-gpu-arbiter

# The arbiter's GPU-side tests: completion-time check, stream client ordering, per-wave done word, scatter by drive (no SSD needed).
GPU_ARB := arbiter/test_verify_now arbiter/test_stream_client arbiter/test_wave_channel apps/vsearch/test_scatter
check-gpu-arbiter: $(GPU_ARB:%=build/%)
	build/arbiter/test_verify_now
	build/arbiter/test_stream_client
	build/arbiter/test_wave_channel
	build/apps/vsearch/test_scatter

# The NVMe queue and Level A ring TLA+ models with TLC: TLA2TOOLS=path/to/tla2tools.jar.
check-model:
	@[ -n "$(TLA2TOOLS)" ] || { echo "set TLA2TOOLS to tla2tools.jar"; exit 2; }
	cd tests/tla && for c in nvme_queue nvme_queue_timeout; do java -cp "$(TLA2TOOLS)" tlc2.TLC -workers auto -config $$c.cfg nvme_queue.tla || exit 1; done
	cd tests/tla && for c in ring ring_pipelined ring_timeout; do java -cp "$(TLA2TOOLS)" tlc2.TLC -workers auto -config $$c.cfg ring.tla || exit 1; done

check-tsan: clean
	$(MAKE) CXXFLAGS="$(CXXFLAGS) -fsanitize=thread" check-host
	$(MAKE) clean

check-asan: clean
	$(MAKE) CXXFLAGS="$(CXXFLAGS) -fsanitize=address,undefined -fno-omit-frame-pointer" check-host
	$(MAKE) clean

build/%: %.cu $(wildcard include/xmem/* tests/*.h bench/*.h bench/*.cuh) | cccl
	@mkdir -p $(@D)
	$(NVCC) $(NVCCFLAGS) $(CCCL_INC) -Iinclude $< -lcuda -o $@

build/tests/cache_plain: tests/cache_soft.cu

# .cu binaries next to their own headers rebuild when those headers change.
$(patsubst %.cu,build/%,$(wildcard arbiter/*.cu)): $(wildcard arbiter/*.h arbiter/*.cuh)
$(patsubst %.cu,build/%,$(wildcard apps/vsearch/*.cu)): $(wildcard apps/vsearch/*.h apps/vsearch/*.cuh)

build/tests/claim: kernel/claim.h

build/tests/%: tests/%.cpp $(wildcard include/xmem/*.h include/xmem/*/*.h tests/*.h bench/*.h)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -Iinclude $< -o $@

build/arbiter/%: arbiter/%.cpp $(wildcard arbiter/*.h include/xmem/*.h bench/*.h)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -Iinclude -Iarbiter $< -o $@

arbiter: build/arbiter/test_zerosm_ring build/arbiter/bench_multireader

build/apps/vsearch/%: apps/vsearch/%.cpp $(wildcard apps/vsearch/*.h include/xmem/*.h)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -Iinclude $< -o $@

# The vector-search application (apps/vsearch), not in all: FAISS (C++, GPU) and liburing. FAISS_DIR / URING_DIR: their
# install prefixes (include/, lib/) where they are not on the compiler's own paths.
vsearch: build/apps/vsearch/vsearch build/apps/vsearch/vsearch_host

build/apps/vsearch/vsearch: apps/vsearch/vsearch.cu $(wildcard apps/vsearch/* arbiter/*.h include/xmem/* bench/latency.h) | cccl
	@mkdir -p $(@D)
	$(NVCC) $(NVCCFLAGS) $(CCCL_INC) -Iinclude -Iarbiter $(foreach d,$(FAISS_DIR) $(URING_DIR),-I$(d)/include) $< \
	  $(foreach d,$(FAISS_DIR) $(URING_DIR),-L$(d)/lib -Xlinker -rpath=$(d)/lib) -lfaiss -luring -lcublas -lcuda -o $@

build/arbiter/bench_multireader: arbiter/bench_multireader.cu $(wildcard arbiter/*.h include/xmem/*.h) | cccl
	@mkdir -p $(@D)
	$(NVCC) $(NVCCFLAGS) $(CCCL_INC) -Iinclude -Iarbiter $< -lcuda -lcublas -o $@

build/tests/conformance: tests/conformance.cpp $(wildcard include/xmem/*.h include/xmem/*/*.h tests/*.h) $(KIT_PLUGINS)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -Iinclude $(addprefix -include ,$(KIT_PLUGINS)) $< -o $@

check: check-host check-compile

# Element access needs elements of 1, 2, 4 or 8 bytes: tests/array.cu with 3- or 16-byte elements must not compile.
check-compile: cccl
	@for b in 3 16; do $(NVCC) $(NVCCFLAGS) $(CCCL_INC) -Iinclude -DELEMENT_BYTES=$$b -c tests/array.cu -o /dev/null 2>&1 | \
	  grep -q "elements of 1, 2, 4 or 8 bytes" || { echo "array of $$b-byte elements: no element-size error"; exit 1; }; done; \
	  echo "compile-fail cases ok"

clean:
	rm -rf build

# Linux with rdma-core and CUDA: path "rdma", its region exporter, and the kit with the path compiled in.
rdma: build/tools/rdma_export build/tests/conformance-rdma

build/tools/rdma_export: tools/rdma_export.cpp $(wildcard include/xmem/*.h include/xmem/paths/rdma_*.h)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -Iinclude $< -libverbs -o $@

build/tests/conformance-rdma: tests/conformance.cpp $(wildcard include/xmem/*.h include/xmem/paths/*.h) | cccl
	@mkdir -p $(@D)
	$(NVCC) -O2 -std=c++17 $(CCCL_INC) -x cu -DXMEM_KIT_CUDA=1 -Xcompiler -pthread -Iinclude -include xmem/paths/rdma.h $< --library ibverbs -lcuda -o $@

.PHONY: all host arbiter vsearch check check-host check-compile check-gpu check-gpu-arbiter check-tsan check-asan check-model cccl print-cccl rdma clean
