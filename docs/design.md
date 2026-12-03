# Design

```mermaid
flowchart LR
    T["GPU threads"] -->|hit| L1["L1: VRAM"]
    L1 -->|miss| L2["L2: pinned host RAM"]
    L2 -->|"64 accesses: promote"| L1
    L1 -->|evict| L2
    L2 -->|"miss: NVMe read on a GPU-owned queue"| SSD[("NVMe SSD")]
    SSD -->|"DMA into VRAM"| L1
    L2 -->|"dirty: NVMe write"| SSD
```

- L2 pages are read and written in place over PCIe; after 64 accesses a page moves to L1 and keeps its L2 slot as a
  shadow, so evicting it again costs nothing unless it was written.
- On a miss, a GPU thread writes an NVMe read into its own submission queue and rings the doorbell; the SSD writes the
  page and the completion straight into VRAM, where the GPU polls for it.
- L2 evicts by clock with a second chance and frequency admission; dirty pages are written to the SSD from host RAM,
  or from VRAM when there is no L2.
- Which page the clocks pass, which page enters L2 and when an L2 page moves to L1 are a policy type
  (`xmem/policy.cuh`, default `clock_policy`). To plug another, derive from it, override the decisions that differ,
  and define `XMEM_POLICY` to the new type before including any other xmem header (`tests/cache_plain.cu`). The
  calls are resolved at compile time; one program has one policy.
- Submission queues are in host RAM and completion queues in VRAM, because root complexes route peer writes into GPU
  memory more widely than peer reads of it.
- `xmem::ahead` splits a miss in two: a warp sends the read of a page it will need, computes, and waits for it later;
  the page is then in L1 for the usual access. Such a read holds no command id past its completion: whoever takes the
  completion frees the id, and a thread that sends such reads takes completions while it waits to send, so no thread
  waits for something that only a thread waiting for it would free, and any number of reads may be sent ahead. Between kernels, a stream waits for completions on no SM
  (`nvme_wait`).
- Several SSDs hold the array striped by page: page p is page p / N of SSD p % N. Each SSD has its own queues and
  its own bus addresses of the cache's memory, and gets its own Flush.
- The CPU sets up memory and queues, then stays off the request path.

Kernel side:

- `kernel/0001-nvme-pci-reserve-io-queues.patch` (Linux 7.3 `nvme`): `reserved_queues=N` asks the controller for I/O queues Linux never uses; `nvme_pci_peer_queue()` creates a polled queue pair on one of them.
- `kernel/0002-nvidia-p2p-get-pages-fd.patch` (open-gpu-kernel-modules 595.112.07): `nvidia_p2p_get_pages_fd()` pins VRAM exported as an fd, which works on GeForce where `nvidia_p2p_get_pages_persistent()` returns `-EINVAL`.
- `kernel/xmem.c`: `/dev/xmem` pins VRAM and host pages for the SSD, creates queues only in memory the same file pinned, and deletes them when the file closes.
