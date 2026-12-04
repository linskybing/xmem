# Tests and benches into build/; the kernel modules are built by kernel/Makefile.
NVCC ?= nvcc
NVCCFLAGS ?= -O3 -arch=native
PROGS := tests/pins tests/nvme_soft tests/cache_soft tests/cache_plain tests/store tests/split_run bench/ssd bench/ssd_cpu bench/vm bench/bfs
# Host-only (no CUDA): the split policies, the path registry, the conformance kit, topology and the resource model; KIT_PLUGINS: plugin headers compiled into the kit.
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -pthread
HOST := tests/split tests/paths tests/conformance tests/rdma_core tests/topology tests/model
KIT_PLUGINS ?=

all: $(PROGS:%=build/%)

host: $(HOST:%=build/%)

check-host: host
	build/tests/split
	build/tests/paths
	build/tests/rdma_core
	build/tests/topology
	build/tests/model
	XMEM_PATHS='emu:write=1;emu:pages=512,page=16384,slots=64,batch=32,lat_ns=50000,mbps=4000,write=1' build/tests/conformance

build/%: %.cu $(wildcard include/xmem/* tests/*.h bench/*.cuh)
	@mkdir -p $(@D)
	$(NVCC) $(NVCCFLAGS) -Iinclude $< -lcuda -o $@

build/tests/cache_plain: tests/cache_soft.cu

build/tests/%: tests/%.cpp $(wildcard include/xmem/*.h include/xmem/*/*.h tests/*.h)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -Iinclude $< -o $@

build/tests/conformance: tests/conformance.cpp $(wildcard include/xmem/*.h include/xmem/*/*.h tests/*.h) $(KIT_PLUGINS)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -Iinclude $(addprefix -include ,$(KIT_PLUGINS)) $< -o $@

clean:
	rm -rf build

# Linux with rdma-core and CUDA: path "rdma", its region exporter, and the kit with the path compiled in.
rdma: build/tools/rdma_export build/tests/conformance-rdma

build/tools/rdma_export: tools/rdma_export.cpp $(wildcard include/xmem/*.h include/xmem/paths/rdma_*.h)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -Iinclude $< -libverbs -o $@

build/tests/conformance-rdma: tests/conformance.cpp $(wildcard include/xmem/*.h include/xmem/paths/*.h)
	@mkdir -p $(@D)
	$(NVCC) -O2 -std=c++17 -x cu -DXMEM_KIT_CUDA=1 -Xcompiler -pthread -Iinclude -include xmem/paths/rdma.h $< --library ibverbs -lcuda -o $@

.PHONY: all host check-host rdma clean
