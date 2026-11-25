# Tests and benches into build/; the kernel modules are built by kernel/Makefile.
NVCC ?= nvcc
NVCCFLAGS ?= -O3 -arch=native
PROGS := tests/pins tests/nvme_soft tests/cache_soft tests/store tests/split tests/split_run bench/ssd bench/vm bench/bfs

all: $(PROGS:%=build/%)

build/%: %.cu $(wildcard include/xmem/* tests/*.h bench/*.cuh)
	@mkdir -p $(@D)
	$(NVCC) $(NVCCFLAGS) -Iinclude $< -lcuda -o $@

clean:
	rm -rf build

.PHONY: all clean
