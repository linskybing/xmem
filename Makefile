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
PROGS := tests/kernel/pins tests/kernel/claim_node tests/cache/nvme_soft tests/cache/cache_soft tests/cache/cache_plain tests/cache/contract tests/store/store tests/store/array tests/split/split_run tests/paths/ring tests/store/stream tests/bench/io_verify bench/ssd bench/ssd_cpu bench/vm bench/bfs bench/store bench/ring
# Host-only (no CUDA): the repository's rules (tools/rules.sh), the claim limits of xmem.ko, the split policies, the path registry, the conformance kit,
# topology, the resource model and the benchmarks' latency summary; KIT_PLUGINS: plugin headers compiled into the kit.
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -pthread
HOST := tests/kernel/claim tests/split/split tests/paths/paths tests/paths/conformance tests/paths/rdma_core tests/paths/topology tests/split/model tests/paths/ring_pump tests/bench/latency tests/bench/verify arbiter/serve/test_serve arbiter/zerosm/test_wave_done arbiter/zerosm/test_wave_issuer arbiter/serve/test_extent arbiter/sched/test_wfq arbiter/serve/test_client arbiter/serve/test_stress arbiter/check/test_content_check arbiter/check/pattern_fill arbiter/serve/bench_serve apps/vsearch/vsearch_host apps/vsearch/test_formats apps/vsearch/pipeline/test_pipeline
KIT_PLUGINS ?=
# Every library header: a change to any of them rebuilds what includes the library.
LIB := $(wildcard include/xmem/*.h include/xmem/*.cuh include/xmem/*/*.h include/xmem/*/*.cuh)
# The arbiter's and the vector search's headers, included as "<feature>/<file>" with -Iarbiter or -Iapps/vsearch.
ARB := $(wildcard arbiter/*/*.h arbiter/*/*.cuh)
VS := $(wildcard apps/vsearch/*.h apps/vsearch/*/*.h apps/vsearch/*/*.cuh)

all: $(PROGS:%=build/%)

host: $(HOST:%=build/%)

check-host: host
	tools/rules.sh
	build/tests/kernel/claim
	build/tests/split/split
	build/tests/paths/paths
	build/tests/paths/rdma_core
	build/tests/paths/topology
	build/tests/split/model
	build/tests/paths/ring_pump
	build/tests/bench/latency
	build/tests/bench/verify
	build/arbiter/serve/test_serve
	build/arbiter/zerosm/test_wave_done
	CXX="$(CXX)" CXXFLAGS="$(CXXFLAGS)" tools/wave_mutants.sh
	build/arbiter/zerosm/test_wave_issuer
	build/arbiter/serve/test_extent
	build/arbiter/sched/test_wfq
	build/arbiter/serve/test_client
	build/arbiter/serve/test_stress
	build/arbiter/check/test_content_check
	build/arbiter/check/pattern_fill --selftest
	build/apps/vsearch/vsearch_host --selftest
	rm -rf build/vsearch-formats && build/apps/vsearch/test_formats build/vsearch-formats
	build/apps/vsearch/pipeline/test_pipeline
	XMEM_PATHS='emu:write=1;emu:pages=512,page=16384,slots=64,batch=32,lat_ns=50000,mbps=4000,write=1' build/tests/paths/conformance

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
	CUDA_MODULE_LOADING=EAGER build/tests/cache/nvme_soft
	CUDA_MODULE_LOADING=EAGER build/tests/cache/contract
	CUDA_MODULE_LOADING=EAGER build/tests/paths/ring
	CUDA_MODULE_LOADING=EAGER build/tests/cache/cache_soft
	CUDA_MODULE_LOADING=EAGER build/tests/cache/cache_plain
	CUDA_MODULE_LOADING=EAGER build/tests/store/store 65536
	CUDA_MODULE_LOADING=EAGER XMEM_EMU=1 build/tests/store/store 65536
	CUDA_MODULE_LOADING=EAGER build/tests/store/array
	CUDA_MODULE_LOADING=EAGER XMEM_EMU=1 build/tests/store/array
	CUDA_MODULE_LOADING=EAGER build/tests/store/stream
	CUDA_MODULE_LOADING=EAGER build/tests/split/split_run
	CUDA_MODULE_LOADING=EAGER build/tests/bench/io_verify
	$(MAKE) check-gpu-arbiter

# The arbiter's GPU-side tests: completion-time check, stream client ordering, per-wave done word, scatter by drive (no SSD needed).
GPU_ARB := arbiter/check/test_verify_now arbiter/serve/test_stream_client arbiter/zerosm/test_wave_channel apps/vsearch/read/test_scatter
check-gpu-arbiter: $(GPU_ARB:%=build/%)
	build/arbiter/check/test_verify_now
	build/arbiter/serve/test_stream_client
	build/arbiter/zerosm/test_wave_channel
	build/apps/vsearch/read/test_scatter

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

build/arbiter/%: arbiter/%.cu $(LIB) $(ARB) bench/latency.h | cccl
	@mkdir -p $(@D)
	$(NVCC) $(NVCCFLAGS) $(CCCL_INC) -Iinclude -Iarbiter $< -lcuda -o $@

build/apps/vsearch/%: apps/vsearch/%.cu $(LIB) $(VS) | cccl
	@mkdir -p $(@D)
	$(NVCC) $(NVCCFLAGS) $(CCCL_INC) -Iinclude -Iapps/vsearch $< -lcuda -o $@

build/%: %.cu $(LIB) $(wildcard tests/*.h bench/*.h bench/*.cuh) | cccl
	@mkdir -p $(@D)
	$(NVCC) $(NVCCFLAGS) $(CCCL_INC) -Iinclude $< -lcuda -o $@

build/tests/cache/cache_plain: tests/cache/cache_soft.cu
# pins borrows the arbiter's fd passing (serve/xproc.h).
build/tests/kernel/pins: NVCCFLAGS += -Iarbiter
build/tests/kernel/pins: $(ARB)

build/tests/kernel/claim: kernel/claim.h

build/tests/%: tests/%.cpp $(LIB) $(wildcard tests/*.h bench/*.h)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -Iinclude $< -o $@

build/arbiter/%: arbiter/%.cpp $(LIB) $(ARB) $(wildcard bench/*.h)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -Iinclude -Iarbiter $< -o $@

arbiter: build/arbiter/serve/test_serve build/arbiter/zerosm/bench_multireader build/arbiter/zerosm/bench_wave \
         build/arbiter/serve/arb_server build/arbiter/serve/arb_tenant build/arbiter/serve/bench_arbiter

build/apps/vsearch/%: apps/vsearch/%.cpp $(LIB) $(VS)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -Iinclude -Iapps/vsearch $< -o $@

# The vector-search application (apps/vsearch), not in all: FAISS (C++, GPU) and liburing. FAISS_DIR / URING_DIR: their
# install prefixes (include/, lib/) where they are not on the compiler's own paths.
vsearch: build/apps/vsearch/vsearch build/apps/vsearch/vsearch_host build/apps/vsearch/dataset/deep_exact

# The vector-search dataset tools' tests (Python 3 with numpy).
check-vsearch-py:
	cd apps/vsearch/dataset && python3 -m unittest test_prepare_dataset test_prepare_deep
	cd apps/vsearch/experiments && python3 -m unittest test_compare_results test_experiments

build/apps/vsearch/vsearch: apps/vsearch/vsearch.cu $(LIB) $(ARB) $(VS) bench/latency.h | cccl
	@mkdir -p $(@D)
	$(NVCC) $(NVCCFLAGS) $(CCCL_INC) -Iinclude -Iarbiter -Iapps/vsearch $(foreach d,$(FAISS_DIR) $(URING_DIR),-I$(d)/include) $< \
	  $(foreach d,$(FAISS_DIR) $(URING_DIR),-L$(d)/lib -Xlinker -rpath=$(d)/lib) -lfaiss -luring -lcublas -lcuda -o $@

build/arbiter/zerosm/bench_multireader: arbiter/zerosm/bench_multireader.cu $(LIB) $(ARB) | cccl
	@mkdir -p $(@D)
	$(NVCC) $(NVCCFLAGS) $(CCCL_INC) -Iinclude -Iarbiter $< -lcuda -lcublas -o $@

build/tests/paths/conformance: tests/paths/conformance.cpp $(LIB) $(wildcard tests/*.h) $(KIT_PLUGINS)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -Iinclude $(addprefix -include ,$(KIT_PLUGINS)) $< -o $@

check: check-host check-compile

# Element access needs elements of 1, 2, 4 or 8 bytes: tests/store/array.cu with 3- or 16-byte elements must not compile.
check-compile: cccl
	@for b in 3 16; do $(NVCC) $(NVCCFLAGS) $(CCCL_INC) -Iinclude -DELEMENT_BYTES=$$b -c tests/store/array.cu -o /dev/null 2>&1 | \
	  grep -q "elements of 1, 2, 4 or 8 bytes" || { echo "array of $$b-byte elements: no element-size error"; exit 1; }; done; \
	  echo "compile-fail cases ok"

clean:
	rm -rf build

# Linux with rdma-core and CUDA: path "rdma", its region exporter, and the kit with the path compiled in.
rdma: build/tools/rdma_export build/tests/paths/conformance-rdma

build/tools/rdma_export: tools/rdma_export.cpp $(LIB)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -Iinclude $< -libverbs -o $@

build/tests/paths/conformance-rdma: tests/paths/conformance.cpp $(LIB) | cccl
	@mkdir -p $(@D)
	$(NVCC) -O2 -std=c++17 $(CCCL_INC) -x cu -DXMEM_KIT_CUDA=1 -Xcompiler -pthread -Iinclude -include xmem/paths/rdma.h $< --library ibverbs -lcuda -o $@

.PHONY: all host arbiter vsearch check-vsearch-py check check-host check-compile check-gpu check-gpu-arbiter check-tsan check-asan check-model cccl print-cccl rdma clean
