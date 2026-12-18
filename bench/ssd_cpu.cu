// CPU-issued P2P reads: a host thread drives one NVMe queue whose data land in pinned VRAM, as xmem's GPU path does,
// but submits, rings the doorbell and polls completions itself (SQ and CQ in pinned host RAM). It separates what P2P
// gives (no DRAM traffic for the data) from what GPU initiation gives. Reads only. Run as root; environment as
// include/xmem/nvme/host.h: XMEM_PART (partition or namespace), XMEM_NVME / XMEM_QID where sysfs lacks them.
//   ssd_cpu BYTES DEPTH SECONDS FIRST LEN [DEST]
//        random BYTES-sized reads (4 KiB..64 KiB, a power of two) at DEPTH in flight (<= 63) from [FIRST, FIRST + LEN)
//        bytes of the device. DEST vram (default): by P2P into the pinned VRAM buffers. DEST host: the same queue reads
//        into pinned host RAM and each read is then copied to its VRAM buffer (cuMemcpyHtoDAsync on one stream), the
//        polled user-space queue + copy path; the only difference is that bounce. Neither flushes GPUDirect RDMA writes:
//        on a GPU without their ordering a vram read's completion may come before a kernel could see its bytes (arb_server
//        pays that flush), while a host read's copy is ordered by its stream. Prints CSV:
//        bytes,depth,seconds,reads,iops,gbps,errors,check,p50_us,p99_us,p999_us,host_bytes
// Latency per read of the timed run: from writing its SQ entry (its doorbell follows the batch) to its completion entry
// seen (vram) or its copy seen done (host), closed loop (XMEM_LAT_SAMPLES, XMEM_LAT_DUMP: bench/latency.h). host_bytes:
// bytes copied from host RAM to VRAM (each one also written into host RAM by the drive); 0 for vram.
// "check" compares 8 reads landed in VRAM with pread(O_DIRECT) of the same bytes (mismatching reads; 0 = all equal); the
// buffers start as a pattern, so a read that never landed is caught even where the device holds zeros.
#include <cuda.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "latency.h"
#include "xmem/nvme/host.h"
#include "xmem/nvme/queue_pair.h"
#include "xmem/main.h"

using namespace xmem;
[[noreturn]] static void fail(const std::string& s) { throw std::runtime_error(s); }

static int run(int argc, char** argv)
{
    if (argc != 6 && argc != 7)
        fail("usage: ssd_cpu BYTES DEPTH SECONDS FIRST LEN [vram|host]");
    const std::string dest = argc == 7 ? argv[6] : "vram";
    if (dest != "vram" && dest != "host")
        fail("DEST vram or host");
    const bool to_host = dest == "host";
    const uint64_t bytes = u64_in(argv[1], "BYTES", xmem::NVME_PAGE, 65536), first = u64_in(argv[4], "FIRST"), len = u64_in(argv[5], "LEN", bytes);
    const unsigned depth = u64_in(argv[2], "DEPTH", 1, IDS);
    const double seconds = f64_in(argv[3], "SECONDS", 0);
    if ((bytes & (bytes - 1)) || !(seconds > 0) || first % bytes || first + len < first)
        fail("BYTES a power of two, SECONDS > 0, FIRST a multiple of BYTES");
    const xmem::drive_options drives = xmem::options::from_env().drives;
    const std::vector<std::string> parts = checked_parts(drives.parts), &nvme = drives.nvme;
    if (parts.size() != 1 || nvme.size() > 1 || drives.qid.size() > 1)
        fail("set XMEM_PART to one partition or namespace, and at most one XMEM_NVME and XMEM_QID");
    const namespace_info ns = probe("/sys", parts[0], nvme.empty() ? "" : nvme[0]);
    const uint64_t lba = ns.lba_bytes, lba0 = ns.lba0;
    const uint32_t dma_dev = ns.pci;
    const std::string bdf = ns.bdf;
    if (first + len > ns.bytes || bytes % lba)
        fail("range past the end of the device, or BYTES not a multiple of its LBA size");
    const xmem::unique_fd blk(open(("/dev/" + parts[0]).c_str(), O_RDONLY | O_EXCL));  // closed last: refused while mounted or in use
    if (blk.get() < 0)
        fail("open /dev/" + parts[0] + " (O_EXCL): " + strerror(errno));
    const std::string qid_s = drives.qid.empty() ? "" : drives.qid[0];
    if (qid_s.empty())
        fail("set XMEM_QID to a reserved queue id clear of Linux's doorbells (docs/configuration.md)");
    const uint64_t qid = u64_in(qid_s, "XMEM_QID", 1, UINT16_MAX);
    const uint32_t nsid = ns.nsid;
    CUdevice cd; CUcontext ctx;  // the primary context: cuCtxCreate changed its arguments in CUDA 13
    if (cuInit(0) || cuDeviceGet(&cd, 0) || cuDevicePrimaryCtxRetain(&ctx, cd) || cuCtxSetCurrent(ctx))
        fail("CUDA context");

    // Host RAM: SQ page, CQ page, one PRP list page per buffer; for DEST host then the DEPTH read buffers.
    const size_t hpages = 2 + depth + (to_host ? depth * bytes / xmem::NVME_PAGE : 0), hlen = hpages * xmem::NVME_PAGE;
    const xmem::queue_memory hmem(hlen);
    uint8_t* const host = hmem.get();
    // VRAM: DEPTH read buffers of BYTES, exported and pinned as host.h does (works with the fd and the stock kernel paths).
    const xmem::vram_block vblock = xmem::alloc_p2p_vram(depth * bytes);
    const size_t vlen = vblock.len;
    const CUdeviceptr vram = vblock.ptr;
    const xmem::unique_fd vfd = vblock.export_fd();
    // Declared after the memory it pins, so closed first: that deletes the queue, then unpins.
    const xmem::unique_fd xm(open("/dev/xmem", O_RDWR));
    if (xm.get() < 0)
        fail("open /dev/xmem");
    std::vector<uint64_t> vbus(vlen / xmem::GPU_PAGE);
    xmem_pin pin{vfd.get(), 0, vlen, (uint64_t) vbus.data(), dma_dev, 0, (uint64_t) vram};
    if (ioctl(xm.get(), XMEM_PIN, &pin))
        fail("pin VRAM");
    if (cuMemsetD8(vram, 0xa5, vlen))  // a read that never lands keeps the pattern
        fail("fill VRAM");
    auto vaddr = [&](uint64_t off) { return xmem::bus_at(vbus, off); };

    std::vector<uint64_t> hbus(hpages);
    xmem_host hp{(uint64_t) host, hlen, (uint64_t) hbus.data(), dma_dev, 0};
    if (ioctl(xm.get(), XMEM_HOST, &hp))
        fail("pin host RAM");
    xmem::queue_pair<xmem::QD> qp;
    qp.sq = reinterpret_cast<uint32_t*>(host);
    qp.cq = reinterpret_cast<const uint32_t*>(host + xmem::NVME_PAGE);
    const unsigned pieces = bytes / xmem::NVME_PAGE;
    uint8_t* hbuf = host + xmem::NVME_PAGE * (2 + depth);
    if (to_host && cuMemHostRegister(hbuf, depth * bytes, 0))
        fail("register the host read buffers with CUDA");
    auto piece = [&](unsigned b, unsigned k) {  // bus address of 4 KiB piece k of buffer b
        return to_host ? hbus[2 + depth + (size_t) b * pieces + k] : vaddr((uint64_t) b * bytes + xmem::NVME_PAGE * k);
    };
    std::vector<uint64_t> prp2(depth);
    for (unsigned b = 0; b < depth; b++) {
        uint64_t* list = reinterpret_cast<uint64_t*>(host + xmem::NVME_PAGE * (2 + b));
        for (unsigned k = 1; k < pieces; k++)
            list[k - 1] = piece(b, k);
        prp2[b] = pieces == 1 ? 0 : pieces == 2 ? list[0] : hbus[2 + b];
    }

    // Doorbells: BAR0 from the host (uncached MMIO); the queue pair on the reserved id, CQ in host RAM, no interrupts.
    const std::string res = "/sys/bus/pci/devices/" + bdf + "/resource0";
    const xmem::doorbells db = xmem::map_doorbells(res, unsigned(qid) + 1);
    qp.sq_db = db.sq(unsigned(qid));
    qp.cq_db = db.cq(unsigned(qid));
    xmem_queue x{dma_dev, (uint16_t) qid, (uint16_t) QD, hbus[0], hbus[1]};
    if (ioctl(xm.get(), XMEM_QUEUE, &x))
        fail("create queue " + std::to_string(qid) + ": " + strerror(errno) +
             " (ERANGE: doorbells beside Linux's; EINVAL: reserved_queues too few?)");

    CUstream cs = nullptr;
    std::vector<CUevent> copied(to_host ? depth : 0);
    if (to_host && cuStreamCreate(&cs, CU_STREAM_NON_BLOCKING))
        fail("copy stream");
    for (CUevent& e : copied)
        if (cuEventCreate(&e, CU_EVENT_DISABLE_TIMING))
            fail("copy event");

    std::mt19937_64 rng(1);  // NOLINT(cert-msc32-c,cert-msc51-cpp): fixed seed, so runs read the same offsets
    const uint64_t slots = len / bytes;
    std::vector<uint64_t> at(depth);
    std::vector<double> sent(depth);
    xmem::bench::samples lat(xmem::bench::sample_room());
    auto now_us = [] { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    unsigned long long reads = 0, errors = 0;
    auto submit = [&](unsigned b) {  // buffer b doubles as the command id
        sent[b] = now_us();
        at[b] = first + rng() % slots * bytes;
        xmem::nvme_rw_entry(qp.entry(), NVME_READ, b, nsid, piece(b, 0), prp2[b], lba0 + at[b] / lba, uint32_t(bytes / lba));
    };
    auto run = [&](double secs, bool count) {
        for (unsigned b = 0; b < depth; b++)
            submit(b);
        qp.kick();
        unsigned inflight = depth, copying = 0, oldest = 0;
        std::vector<unsigned> fifo(depth);  // buffers being copied, oldest first: one stream finishes them in order
        const auto t0 = std::chrono::steady_clock::now();
        bool stop = false;
        auto landed = [&](unsigned b) {  // b's bytes are where the reader wants them: counted, and b reused
            reads += count;
            if (count)
                lat.add(float(now_us() - sent[b]));
            if (!stop)
                submit(b);
            else
                inflight--;
        };
        while (inflight) {
            unsigned n = 0, m = 0;
            uint32_t dw3 = 0;
            for (; qp.next(dw3); n++) {
                const unsigned b = dw3 & 0xffff;
                errors += (dw3 >> 17) != 0 || b >= depth;
                if (b >= depth)
                    reads += count, inflight--;
                else if (!to_host || dw3 >> 17)
                    landed(b);
                else if (cuMemcpyHtoDAsync(vram + (uint64_t) b * bytes, hbuf + (size_t) b * bytes, bytes, cs) ||
                         cuEventRecord(copied[b], cs))
                    fail("copy to VRAM");
                else
                    fifo[(oldest + copying++) % depth] = b;
            }
            for (; copying; m++, copying--, oldest = (oldest + 1) % depth) {
                const CUresult e = cuEventQuery(copied[fifo[oldest]]);
                if (e == CUDA_ERROR_NOT_READY)
                    break;
                if (e)
                    fail("copy to VRAM");
                landed(fifo[oldest]);
            }
            if (n)
                qp.ack();
            qp.kick();
            if (n || m)
                stop = stop || std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >= secs;
        }
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };
    run(0.5, false);  // warm-up
    const double t = run(seconds, true);

    // Check: the last reads' bytes in VRAM against the device read through Linux.
    unsigned check = 0;
    std::vector<uint8_t> a(bytes), d(bytes);
    const xmem::unique_fd dfd(open(("/dev/" + parts[0]).c_str(), O_RDONLY | O_DIRECT));
    const std::unique_ptr<void, decltype(&std::free)> buf(aligned_alloc(xmem::NVME_PAGE, bytes), &std::free);
    void* const al = buf.get();
    for (unsigned b = 0; b < std::min(depth, 8u); b++) {
        cuMemcpyDtoH(a.data(), vram + (uint64_t) b * bytes, bytes);
        check += dfd.get() < 0 || !al || pread(dfd.get(), al, bytes, static_cast<off_t>(at[b])) != static_cast<ssize_t>(bytes) || memcmp(al, a.data(), bytes) != 0;
    }
    const double n = static_cast<double>(reads), b = static_cast<double>(bytes);
    const xmem::bench::pct p = xmem::bench::summarize(lat, xmem::env_str("XMEM_LAT_DUMP"));
    printf("%llu,%u,%.2f,%llu,%.0f,%.3f,%llu,%u,%.1f,%.1f,%.1f,%llu\n", (unsigned long long) bytes, depth, t, reads, n / t,
           n * b / t / 1e9, errors, check, p.p50, p.p99, p.p999, to_host ? reads * bytes : 0ull);
    return errors || check;
}

int main(int argc, char** argv) { return xmem::guarded("ssd_cpu", run, argc, argv); }
