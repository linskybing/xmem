# Porting to other GPUs

NVIDIA is the target; another vendor's GPU (HIP / ROCm) is not ported. The layout follows
vLLM's: one CUDA source tree, the vendor-specific device spellings in one header (`include/xmem/core/cuda_compat.h`, CUDA
only today, which also holds the one vendor check), the inline PTX in a file of its own (`include/xmem/core/ptx.cuh`), and
HIP produced by hipify (hipify-perl or hipify-clang, see the
[HIP porting guide](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_porting_guide.html)) when a port is made. No HIP code is kept.

References: [HIP C++ extensions](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_cpp_language_extensions.html)
(cross-lane functions, `warpSize`, `wall_clock64`, fences),
[coherence control](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/memory_management/coherence_control.html),
[virtual memory](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/memory_management/virtual_memory.html),
and the HIP headers
[`hip_runtime_api.h`](https://github.com/ROCm/hip/blob/develop/include/hip/hip_runtime_api.h),
[`amd_device_functions.h`](https://github.com/ROCm/clr/blob/develop/hipamd/include/hip/amd_detail/amd_device_functions.h) and
[`amd_warp_functions.h`](https://github.com/ROCm/clr/blob/develop/hipamd/include/hip/amd_detail/amd_warp_functions.h).

## Device code

| Where | What | HIP / ROCm counterpart | Blocks a HIP port |
|---|---|---|---|
| `ptx.cuh` `lane_id`, `sm_id` | `%laneid`, `%smid` | `__lane_id()`, `__smid()` | no |
| `ptx.cuh` `warp_slot` (queue choice in `nvme_backend.cuh` `queue_index`) | `%warpid` | none; hash the block and warp index instead | no |
| `ptx.cuh` `now` (command timeouts, emu service times) | `%globaltimer`, nanoseconds | `wall_clock64()` at `hipDeviceAttributeWallClockRate` kHz: scale to ns | no |
| `ptx.cuh` `add_acquire` (`cache.cuh` `ref`) | `atom.acquire.gpu.add.u64` | `__hip_atomic_fetch_add(p, v, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)` | no |
| `ptx.cuh` `mmio_store` (`nvme.cuh` doorbells) | `st.mmio.relaxed.sys.global.u32` | `__hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)` into the BAR mapping (`hipHostRegisterIoMemory`) | yes, until one store is seen to reach the BAR as one write |
| `cache.cuh` `access`, `claim`, `l1_victim`, `l2_victim`, `evict_l1`, `copy_page`, `cursor`, `ahead`; `flush_l1` | 32-lane masks: `unsigned` from `__activemask`, `__ballot_sync`, `__match_any_sync`; `__popc`/`__ffs` on them, `1u << lane_id()`, `~0u` as the whole warp; `access` caps a round's reads at 32 (one mask bit each) and counts warps as threads / 32 | same intrinsic names in ROCm 7.0, masks 64-bit; `__popcll`, `__ffsll`; `warpSize` is 64 on gfx9 | yes: every mask and bit operation widens to 64 bits |
| `policy.cuh` `visit`, `cache.cuh` `static_assert` on `PROMOTE` | one access adds at most 32 L2 hits (one per lane); `PROMOTE - 1 + 32` must stay below the `L2_REF` bit | at 64 lanes `PROMOTE` <= 64 | no (the default is 64) |
| `emu.cuh` (GPU-played SSD) | one warp per queue, 4 lanes per 64-byte entry, 8 entries a round, shuffles over `~0u` | 16 entries a round at 64 lanes | yes, for the emulated benches |
| `bench/*.cu`, `tests/cache/cache_soft.cu` | warp index `thread / 32`, lane loops `k += 32` (`flush_l1` uses `WARP`) | `WARP` = 64 on gfx9 | yes, for those programs |
| `nvme.cuh`, `cache.cuh` `access` | `__nanosleep` | none in HIP; `__builtin_amdgcn_s_sleep(n)`, about 64 x n clocks | no |
| `cache.cuh` `copy_page`, `emu.cuh` | `__ldcg`, `__stcg` (L2 only), `__ldcv` (no caching) | none in HIP; `__builtin_nontemporal_load`/`_store`, or system-scope atomic loads for `__ldcv` | no |
| `nvme.cuh` completion queue, `vload` | `volatile` loads of a ring the SSD writes into VRAM while the kernel runs | coarse-grained device memory (gfx90a's default) is current only after a synchronization; the ring and L1 need fine-grained (`hipDeviceMallocFinegrained`) or uncached (`hipDeviceMallocUncached`) memory | yes: the coherence of P2P writes into VRAM during a kernel is unverified |
| `nvme.cuh`, `cache.cuh` | `__threadfence`, `__threadfence_system` before doorbells and after copies | same names (device and system scope) | no |
| `nvme/host.h` `check_write_ordering` | `cudaDevAttrGPUDirectRDMAWritesOrdering`: are peer writes seen in order | none; NVMe posts data before the completion, so the order of PCIe writes into VRAM must be checked | yes, until checked |

## Host code and the kernel module

| Where | What | HIP / ROCm counterpart | Blocks a HIP port |
|---|---|---|---|
| `host.h` | VRAM by `cuMemCreate` (`gpuDirectRDMACapable`), exported as a POSIX fd; `cuMemsetD8` | `hipMemCreate`, `hipMemExportToShareableHandle` (`hipMemHandleTypePosixFileDescriptor`) | no |
| `host.h` `nvme_wait` | `cuStreamWaitValue32` (AND / NOR on the phase bit) | `hipStreamWaitValue32` with a mask | no |
| `host.h` | doorbells: BAR0 by `cudaHostRegister(..., cudaHostRegisterIoMemory)`; queues and L2 in `cudaHostAlloc` mapped memory | `hipHostRegisterIoMemory`; `hipHostMalloc` (fine-grained) | the GPU's MMIO writes into the SSD's BAR are unverified |
| `kernel/xmem.c` `XMEM_PIN` | `nvidia_p2p_get_pages_fd` (0002 patch) or `nvidia_p2p_get_pages_persistent` (stock, data-center GPUs), then `nvidia_p2p_dma_map_pages` for the SSD; one bus address per 64 KiB | a dma-buf importer, below | yes: no VRAM pin for an SSD without it |
| `paths/rdma.h` | `cuFlushGPUDirectRDMAWrites`, `CU_POINTER_ATTRIBUTE_SYNC_MEMOPS`, `nvidia_peermem` for GPU slots | ROCm's peer-memory support for RDMA (dma-buf with the NIC driver) | for GPU slots only |
| `split_run.cuh`, `store.h`, the rest | runtime calls: streams, events, `cudaMalloc`, `cudaMemcpy`, `cudaHostAlloc` | `hip*` names, mapped by hipify | no |
| `Makefile` | `nvcc -arch=native` | `hipcc --offload-arch=gfx90a` | no |

`kernel/0001` (reserved NVMe queues) and the queue protocol are vendor neutral.

## A dma-buf pin beside `nvidia_p2p`

`XMEM_PIN` takes an fd (the stock-driver build, `XMEM_STOCK_P2P`, takes the CUDA virtual address instead), a length
and the PCI address of the device that will DMA, and returns one bus address per 64 KiB of VRAM; user space indexes
nothing else. A second pin path can sit behind the same ioctl:

1. User space exports the VRAM range as a dma-buf fd (`hipMemGetHandleForAddressRange` with
   `hipMemRangeHandleTypeDmaBufFd`; CUDA's `cuMemGetHandleForAddressRange` gives the same on NVIDIA's open kernel
   modules) and passes it as `fd`.
2. `xmem.ko` takes it with `dma_buf_get`, attaches the SSD with `dma_buf_dynamic_attach` and importer ops that set
   `allow_peer2peer` (VRAM has no `struct page`), pins it with `dma_buf_pin` (queues need addresses that never
   move) and maps it with `dma_buf_map_attachment`, which returns a scatter list in the SSD's address space
   ([dma-buf](https://docs.kernel.org/driver-api/dma-buf.html)).
3. It walks the list and writes one address per 64 KiB to `out`, refusing a list whose entries do not cover whole
   64 KiB pieces, so `host.h` stays as it is. Release unmaps, unpins, detaches and puts the buffer, after the queues
   are deleted, as today.

The exporter decides whether VRAM can be reached peer to peer at all: amdgpu checks the PCIe path between the GPU and
the SSD and otherwise leaves the buffer in system memory, which is not what `XMEM_PIN` promises; the ioctl must then
fail. Loading `xmem.ko` and the 0001 patch needs root on the host, so a GPU reached only through a container
scheduler can run the emulated benches but not the SSD path.
