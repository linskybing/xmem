// Private to vsearch.cu, included after pipeline_cuda.cuh. Arm xcache: the xmem page cache (include/xmem/cache.cuh)
// under the re-rank. After the FAISS search, GPU threads take each candidate's page through an xmem::cursor: a page in
// the VRAM cache is used in place, a missing one is read from the SSD by the GPU (lanes of a warp that miss one page
// share its read). No candidate list to the host, no make_plan, no page list back: the CPU only launches kernels.
// The cache lives across batches, so pages used again are not read again (drive_bytes counts the SSD reads).
//
// Ordering: on a GPU without GPUDirect RDMA write ordering (xmem warns "peer writes may be seen out of order"; GeForce),
// data read in the same kernel as its completion may be stale. There a batch is two kernels: fetch (every candidate's
// page into L1, data unused), the host flush (cuFlushGPUDirectRDMAWrites, as the gpu arm), then the re-rank with
// try_page, which never starts a read; a page missing then (evicted) repeats the batch. With ordering (H200): one fused
// kernel with cursor::page, or with VSEARCH_SPLIT=1 the same two kernels without the flush.
//
// Reads only: the kernels never write a page, so no page is dirty; eviction drops clean pages (or copies them to L2, VSEARCH_L2_PAGES); nothing calls flush.
// Each batch checks that the cache's SSD_WRITES counter did not move, and stops otherwise.
//
// env: VSEARCH_CACHE_PAGES (L1 slots, 4 KiB each, pinned through BAR1; default the dataset's pages up to 2^20 = 4 GiB;
//      at least 2 x BATCH x R), XMEM_QUEUES, VSEARCH_FETCH_THREADS (2048; 0: one per candidate), VSEARCH_FETCH_BLOCK
//      (128; threads per block of the fetch kernel, a multiple of 32 up to 1024), VSEARCH_READ_PRIORITY
//      (high | normal: the cache stream's priority, opt/pipeline_gpu.cuh), VSEARCH_L2_PAGES (0: no L2, the payload
//      never passes through host RAM), VSEARCH_SPLIT (0; 1: fetch and re-rank as two kernels where no flush is needed). XMEM_PART=A,B,...: several drives, each holding the whole range (vsearch's replicated
//      layout), at FIRST or at its own offset (VSEARCH_FIRSTS); page r of the range is read from drive r % N (xcache_page).
// Rules followed (docs/design.md): the cache picks one queue per warp (NVMe queues); cursors are let go before any
// barrier and there is no L2 page held in place (Cursor); errors stop the run (a timed-out queue is dead).
// Stage columns: search as V0; pages 0 (no host plan); read = fetch (+ flush where needed) + exact re-rank (all on the GPU);
// rerank = the top 10 back to the host. pages = pages read from the SSD in the batch.
// VSEARCH_PIPELINE=2 (closed loop): batch k + 1's FAISS search runs on FAISS's stream while batch k's pages are
// fetched on a stream of ours (two candidate buffers); search_ms is then FAISS's GPU time (events), and a batch's
// latency counts from its search's launch, so it includes waiting behind the batch before it.
// VSEARCH_FETCH_OVERLAP=2 or 3 (with VSEARCH_PIPELINE=2; default 0: off): that many batches in flight, each with its own
// stream and buffers; a batch's fetch (with ordering: its fused re-rank) starts as soon as its own search ends, also
// while the batch before it still reads, so the SSD is not idle at a batch's end (nsys, 12/19, DEEP10M, two drives: the
// next search was ready a median 0.4-0.5 ms before its fetch started). A two_pass fetch has VSEARCH_FETCH_THREADS
// threads, a fused re-rank BATCH blocks. Then read_ms is GPU time (fetch start to the results copied), and a batch's
// pages are those read since the batch before it ended: their sum is exact, but a read may be counted in the batch
// before its own.
#pragma once
#include "xmem/default_cache.cuh"

// Build guard, as opt/pipeline_gpu.cuh: no gpu-hang fix (xmem::mmio_store), no build (~/README.md Safety Rules).
__device__ inline void xcache_requires_hang_fix(volatile uint32_t* p) { xmem::mmio_store(p, 0); }

// Several drives (XMEM_PART=A,B,...): vsearch's replicated layout, every drive holding the whole range, each at its own
// offset (VSEARCH_FIRSTS; pages.h drive_of). Page r of the range is read from drive d = r % nd (as uring), at that
// drive's page page0[d] + r. The cache stripes its logical page q over nd drives (drive q % nd, page q / nd of it:
// nvme_backend.cuh), so that page is cache page q = (page0[d] + r) * nd + d. One drive: q = page0 + r, as before.
struct xcache_map {
    uint64_t page0[xmem::DRIVES];  // FIRST / 4096 of each drive
    uint32_t nd;
};
__host__ __device__ inline uint64_t xcache_page(const xcache_map& m, uint64_t r)
{
    const uint32_t d = uint32_t(r % m.nd);
    return (m.page0[d] + r) * m.nd + d;
}

// Every candidate's page into the cache (L1); its data are not read here. failed: pages the warp gave up on.
__global__ void xcache_fetch(xmem::cache c, const int64_t* cand, uint64_t n, xcache_map m, unsigned per_page,
                             unsigned long long* failed)
{
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += uint64_t(gridDim.x) * blockDim.x) {
        const int64_t v = cand[i];
        if (v < 0) continue;
        xmem::cursor cur(c);
        if (!cur.page<float>(xcache_page(m, uint64_t(v) / per_page) * (PAGE / sizeof(float)))) atomicAdd(failed, 1ull);
    }  // each lane's cursor lets its page go here
}

// rerank (vsearch.cu) with each vector found through the cache. FETCH: cursor::page (reads a missing page); else
// try_page (L1 only), and a miss is counted in missed. Same arithmetic and selection as rerank, so the same results.
template <bool FETCH>
__global__ void xcache_rerank(xmem::cache c, const float* q, unsigned dim, const int64_t* cand, unsigned r, xcache_map m,
                              unsigned per_page, unsigned record, int64_t* top, float* top_d, unsigned long long* missed)
{
    extern __shared__ int64_t sm[];  // r ids, r distances, r taken flags
    int64_t* id = sm;
    float* d = reinterpret_cast<float*>(id + r);
    unsigned char* taken = reinterpret_cast<unsigned char*>(d + r);
    const float* x = q + uint64_t(blockIdx.x) * dim;
    for (unsigned k = threadIdx.x; k < r; k += blockDim.x) {
        const uint64_t at = uint64_t(blockIdx.x) * r + k;
        const int64_t v = cand[at];
        float s = INFINITY;
        if (v >= 0) {
            xmem::cursor cur(c);
            const uint64_t idx = xcache_page(m, uint64_t(v) / per_page) * (PAGE / sizeof(float));
            const float* pg = FETCH ? cur.page<float>(idx) : cur.try_page<float>(idx);
            if (pg) {
                const float* vec = pg + uint64_t(v) % per_page * (record / sizeof(float));
                s = 0;
                for (unsigned j = 0; j < dim; j++) { const float t = vec[j] - x[j]; s += t * t; }
            } else {
                atomicAdd(missed, 1ull);
            }
        }  // the cursor lets its page go before the barrier
        id[k] = v, d[k] = s, taken[k] = 0;
    }
    __syncthreads();
    if (threadIdx.x) return;
    for (unsigned k = 0; k < K; k++) {
        unsigned b = r;
        for (unsigned j = 0; j < r; j++)
            if (!taken[j] && (b == r || d[j] < d[b] || (d[j] == d[b] && id[j] < id[b]))) b = j;
        top[blockIdx.x * K + k] = b < r ? id[b] : -1;
        top_d[blockIdx.x * K + k] = b < r ? d[b] : INFINITY;
        if (b < r) taken[b] = 1;
    }
}

// The end check: up to n vectors copied out of the cache (lane i: id[i]), for a comparison with the drive's bytes.
__global__ void xcache_gather(xmem::cache c, const int64_t* ids, unsigned n, xcache_map m, unsigned per_page,
                              unsigned record, char* out, unsigned long long* missed)
{
    const unsigned i = threadIdx.x;
    if (i >= n) return;
    xmem::cursor cur(c);
    const uint64_t v = uint64_t(ids[i]);
    const float* pg = cur.try_page<float>(xcache_page(m, v / per_page) * (PAGE / sizeof(float)));
    if (!pg) { atomicAdd(missed, 1ull); return; }
    const char* src = reinterpret_cast<const char*>(pg) + v % per_page * record;
    for (unsigned j = 0; j < record; j++) out[size_t(i) * record + j] = src[j];
}

// VSEARCH_FETCH_OVERLAP: all that one batch in flight writes, on the GPU and on the host, so no two batches share a
// buffer, an event or a stream. The cache is shared: a page two batches miss is read once (its where[] word is locked).
struct xcache_slot {
    xmem::arbiter::StreamGuard stream;  // first: destroyed last
    xmem::arbiter::RtDeviceMem<int64_t> cand, top;
    xmem::arbiter::RtDeviceMem<float> dist, top_d;
    xmem::arbiter::RtDeviceMem<unsigned long long> cnt;  // [0] fetch gave up, [1] re-rank missed
    xmem::arbiter::PinnedHostGuard<int64_t> h_cand, h_top;
    xmem::arbiter::PinnedHostGuard<float> h_top_d;
    xmem::arbiter::PinnedHostGuard<unsigned long long> h_cnt, h_snap;
    xmem::arbiter::EventGuard search0{CU_EVENT_DEFAULT}, search1{CU_EVENT_DEFAULT}, fetch0{CU_EVENT_DEFAULT},
        fetched{CU_EVENT_DISABLE_TIMING}, copied{CU_EVENT_DEFAULT};
    double start = 0;

    xcache_slot(size_t cap, size_t top_count)
        : stream(read_stream(read_priority_high())), cand(device_buffer<int64_t>("xcache slot cand", cap)),
          top(device_buffer<int64_t>("xcache slot top", top_count)), dist(device_buffer<float>("xcache slot dist", cap)),
          top_d(device_buffer<float>("xcache slot top_d", top_count)),
          cnt(device_buffer<unsigned long long>("xcache slot counters", 2)),
          h_cand(pipeline_pinned<int64_t>("xcache slot host candidates", cap)),
          h_top(pipeline_pinned<int64_t>("xcache slot host result IDs", top_count)),
          h_top_d(pipeline_pinned<float>("xcache slot host result distances", top_count)),
          h_cnt(pipeline_pinned<unsigned long long>("xcache slot host counters", 2)),
          h_snap(pipeline_pinned<unsigned long long>("xcache slot counter snapshot", xmem::SHARDS * 4))
    {
    }
    cudaStream_t rt() const { return reinterpret_cast<cudaStream_t>(stream.s); }
};

static int run_xcache(const setup& s, const layout& l, uint64_t ntotal, const matrix& queries, const truth& gt,
                      faiss::Index& index, const float* d_q, uint64_t b, uint64_t r, uint64_t warm, uint64_t batches,
                      uint64_t nprobe, double qps, double tol, const std::string& verify_mode, const std::string& dump_path,
                      bool pipelined, cudaStream_t faiss_stream)
{
    if (s.dev.empty()) throw std::runtime_error("xcache: XMEM_PART names no drive");
    if (!verify_mode.empty()) throw std::runtime_error("xcache: VSEARCH_VERIFY is not supported (the end check runs)");
    const uint64_t dpages = l.pages(ntotal);
    const uint64_t n1 = xmem::env_u64("VSEARCH_CACHE_PAGES", std::min<uint64_t>(dpages, 1ull << 20), 1, UINT32_MAX);
    // docs/design.md, Cursor: L1 needs more slots than the distinct pages that lanes holding cursors keep (up to
    // BATCH x R at once here); twice that leaves the clock room to find free slots.
    if (n1 < 2 * s.cap) throw std::runtime_error("xcache: VSEARCH_CACHE_PAGES must be at least 2 x BATCH x R");
    const uint32_t nd = uint32_t(s.dev.size());
    if (nd > xmem::DRIVES || s.firsts.size() != nd) throw std::runtime_error("xcache: one FIRST per drive, at most xmem::DRIVES drives");
    xcache_map xm{};  // each drive's first page; cache pages below max (page0[d] + dpages) * nd (xcache_page)
    xm.nd = nd;
    uint64_t cache_pages = 0;
    for (uint32_t d = 0; d < nd; d++) {
        xm.page0[d] = s.firsts[d] / PAGE;
        cache_pages = std::max(cache_pages, (xm.page0[d] + dpages) * nd);
    }
    // The cache's logical range covers the largest offset on every drive, so xmem::device asks each partition to hold
    // max(FIRST) + LEN, not only its own FIRST + LEN: say so here, before the device's own, vaguer refusal. (Fine for
    // DEEP10M at 0 and 8 GiB; a 100M layout with far-apart offsets would need the drives' bases shifted instead.)
    const uint64_t max_first = *std::max_element(s.firsts.begin(), s.firsts.end());
    for (uint32_t d = 0; d < nd; d++)
        if (max_first + s.len > s.ns[d].bytes)
            throw std::runtime_error("xcache: with VSEARCH_FIRSTS every drive must hold max(FIRST) + LEN; " + s.dev[d] + " is smaller");
    // VSEARCH_L2_PAGES: 0, no host-RAM tier (BaM's design: VRAM cache over the SSD); else xmem's L2, pinned host RAM
    // that keeps pages evicted from L1 (a victim tier, cache.cuh), so a page used again comes from DRAM, not the SSD.
    const uint64_t n2 = xmem::env_u64("VSEARCH_L2_PAGES", 0, 0, UINT32_MAX);
    xmem::device hw(uint32_t(n1), uint32_t(n2), cache_pages, nullptr, s.o);
    if (hw.get().dev.nd != nd) throw std::logic_error("xcache: the cache's drive count differs from XMEM_PART's");
    if (xmem::page_bytes(hw.get()) != PAGE) throw std::runtime_error("xcache: XMEM_PAGE must be 4096");
    const xmem::cache& c = hw.get();
    // VSEARCH_SPLIT=1: the fetch as its own kernel also on a GPU that needs no flush (default there: one fused re-rank),
    // so its threads (VSEARCH_FETCH_THREADS) are set apart from the re-rank's. The host still waits for the fetch before
    // it starts the re-rank: GeForce's schedule without the flush.
    const bool need_flush = hw.needs_p2p_flush();
    const bool two_pass = need_flush || xmem::env_u64("VSEARCH_SPLIT", 0, 0, 1) == 1;
    const unsigned per_page = unsigned(l.per_page), record = unsigned(l.record), threads = std::min<unsigned>(256, unsigned(r + 31) / 32 * 32);
    // VSEARCH_FETCH_THREADS: threads of the fetch kernel (default 2048; 0: one per candidate); the kernel strides. Each
    // thread keeps one page read in flight, with the cache's lookup and slot work around it, so the SSD needs more
    // threads than raw reads do (ssd io saturates near 256); but one per candidate (about 6,000 at B=100, R=60) holds
    // SMs that FAISS's GEMM needs (nsys, 12/17). Measured 12/17: 2048 best at 10M and 100M, 3072 equal at 100M, 4096
    // slows the search past the read.
    const uint64_t fetch_env = xmem::env_u64("VSEARCH_FETCH_THREADS", 2048, 0, 1u << 20);
    // VSEARCH_FETCH_BLOCK: a block lives on one SM, so the same threads in larger blocks hold fewer SMs (2048 threads: 16
    // blocks of 128, 4 of 512). Measured 12/19 (100M, two drives): no effect on the search time, so 128 stays. The threads
    // are rounded up to whole blocks. Refused here, before any read, when the kernel's registers do not allow that many
    // threads per block (512 on the GeForce of sky-desktop).
    const unsigned fetch_block = unsigned(xmem::env_u64("VSEARCH_FETCH_BLOCK", 128, 32, 1024));
    if (fetch_block % 32) throw std::runtime_error("xcache: VSEARCH_FETCH_BLOCK must be a multiple of 32");
    cudaFuncAttributes fetch_attr{};
    check_rt(cudaFuncGetAttributes(&fetch_attr, xcache_fetch), "xcache fetch kernel attributes");
    if (fetch_block > unsigned(fetch_attr.maxThreadsPerBlock))
        throw std::runtime_error("xcache: VSEARCH_FETCH_BLOCK too large: this kernel allows " +
                                 std::to_string(fetch_attr.maxThreadsPerBlock) + " threads per block");
    const unsigned fetch_blocks = unsigned((std::min<uint64_t>(s.cap, fetch_env ? fetch_env : s.cap) + fetch_block - 1) / fetch_block);
    fprintf(stderr, "vsearch: xcache cache_pages=%llu l2_pages=%llu dataset_pages=%llu two_pass=%d need_flush=%d fetch_threads=%u fetch_block=%u fetch_regs=%d read_priority=%s\n",
            (unsigned long long) n1, (unsigned long long) n2, (unsigned long long) dpages, int(two_pass), int(need_flush), fetch_blocks * fetch_block,
            fetch_block, fetch_attr.numRegs,
            read_priority_high() ? "high" : "normal");

    const uint64_t overlap = xmem::env_u64("VSEARCH_FETCH_OVERLAP", 0, 0, 3);
    if (overlap) {
        if (overlap == 1) throw std::runtime_error("xcache: VSEARCH_FETCH_OVERLAP must be 0 (off), 2 or 3");
        // a later batch's fetch may copy a page to L2 before the flush of the fetch that read it: stale bytes in L2
        if (n2 && need_flush) throw std::runtime_error("xcache: VSEARCH_FETCH_OVERLAP with VSEARCH_L2_PAGES is not supported on a GPU that needs the P2P flush");
        if (!pipelined || qps > 0) throw std::runtime_error("xcache: VSEARCH_FETCH_OVERLAP needs VSEARCH_PIPELINE=2 and VSEARCH_QPS=0");
        if (n1 < 2 * overlap * s.cap)  // as above, for every batch in flight
            throw std::runtime_error("xcache: VSEARCH_CACHE_PAGES must be at least 2 x VSEARCH_FETCH_OVERLAP x BATCH x R");
    }

    auto d_cand = device_buffer<int64_t>("xcache d_cand", s.cap);
    auto d_dist = device_buffer<float>("xcache d_dist", s.cap);
    auto d_top = device_buffer<int64_t>("xcache d_top", b * K);
    auto d_top_d = device_buffer<float>("xcache d_top_d", b * K);
    auto d_cnt = device_buffer<unsigned long long>("xcache counters", 2);  // [0] fetch gave up, [1] re-rank missed
    std::vector<int64_t> cand(s.cap), top(b * K);
    std::vector<float> top_d(b * K);
    result_dump dump;
    if (!dump_path.empty()) dump.open(dump_path, warm, batches, b, queries.n / b, r, K);
    verification verified;
    run_measurements metrics(batches);
    unsigned long long retries = 0, before[4], after[4], first[4] = {};
    check_rt(xmem::counters(c, first), "xcache counters");

    if (overlap) {
        // OVERLAP-BEGIN (opt/test_overlap.sh compiles this block against a simulated GPU)
        fprintf(stderr, "vsearch: xcache pipeline_depth=2 fetch_overlap=%llu\n", (unsigned long long) overlap);
        const auto fs = reinterpret_cast<CUstream>(faiss_stream);
        std::vector<std::unique_ptr<xcache_slot>> slots;  // batch k in slot k % overlap
        for (uint64_t i = 0; i < overlap; i++) slots.push_back(std::make_unique<xcache_slot>(s.cap, b * K));
        const uint64_t blocks = queries.n / b;
        auto qblock = [&](uint64_t k) { return d_q + (k % blocks) * b * l.dim; };
        // Batch k's search on FAISS's stream, and behind it, on the slot's own stream, its fetch. The slot is free: batch
        // k - overlap's copies have ended on the host's side.
        auto launch = [&](uint64_t k) {
            xcache_slot& t = *slots[k % overlap];
            t.start = now_ms();
            xmem::arbiter::check_cu(cuEventRecord(t.search0.e, fs), "xcache search start event");
            allocation_stage("FAISS search (including GPU workspace)", 0, true, [&] {
                index.search(int64_t(b), qblock(k), int64_t(r), t.dist.ptr, t.cand.ptr);
            });
            xmem::arbiter::check_cu(cuEventRecord(t.search1.e, fs), "xcache search end event");
            xmem::arbiter::check_cu(cuStreamWaitEvent(t.stream.s, t.search1.e, 0), "xcache wait for search");
            xmem::arbiter::check_cu(cuEventRecord(t.fetch0.e, t.stream.s), "xcache fetch start event");
            check_rt(cudaMemsetAsync(t.cnt.ptr, 0, 2 * sizeof(unsigned long long), t.rt()), "xcache clear counters");
            if (two_pass)
                xcache_fetch<<<fetch_blocks, fetch_block, 0, t.rt()>>>(c, t.cand.ptr, s.cap, xm, per_page, t.cnt.ptr);
            else  // one fused kernel; a page it could not read counts in cnt[0], as the fetch's
                xcache_rerank<true><<<unsigned(b), threads, r * 13, t.rt()>>>(c, qblock(k), l.dim, t.cand.ptr, unsigned(r), xm,
                                                                            per_page, record, t.top.ptr, t.top_d.ptr, t.cnt.ptr);
            check_rt(cudaGetLastError(), "xcache fetch launch");
            xmem::arbiter::check_cu(cuEventRecord(t.fetched.e, t.stream.s), "xcache fetch event");
        };
        auto phase_overlap = [&](uint64_t a, uint64_t e) {  // warm-up, then measurement; nothing is in flight before or after
            unsigned long long prev[4];
            check_rt(xmem::counters(c, prev), "xcache counters");
            for (uint64_t k = a; k < e && k < a + overlap; k++) launch(k);
            for (uint64_t k = a; k < e; k++) {
                xcache_slot& t = *slots[k % overlap];
                // Every page of batch k (two_pass) is in L1 once its own fetch ends, also one another batch's fetch read: the
                // lane waits for where[] to say L1, which is set after that read's completion. So the flush here, after the
                // fetch, covers them all, and the re-rank, a later kernel, reads what the SSD wrote.
                if (two_pass) {
                    xmem::arbiter::check_cu(cuEventSynchronize(t.fetched.e), "xcache fetch");
                    if (need_flush) xmem::arbiter::check_cu(cuFlushGPUDirectRDMAWrites(CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TARGET_CURRENT_CTX,
                                                                       CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_OWNER), "xcache: flush peer writes");
                    xcache_rerank<false><<<unsigned(b), threads, r * 13, t.rt()>>>(c, qblock(k), l.dim, t.cand.ptr, unsigned(r), xm,
                                                                                 per_page, record, t.top.ptr, t.top_d.ptr, t.cnt.ptr + 1);
                    check_rt(cudaGetLastError(), "xcache re-rank launch");
                }
                check_rt(cudaMemcpyAsync(t.h_top.ptr, t.top.ptr, b * K * 8, cudaMemcpyDeviceToHost, t.rt()), "top 10 to the host");
                check_rt(cudaMemcpyAsync(t.h_top_d.ptr, t.top_d.ptr, b * K * 4, cudaMemcpyDeviceToHost, t.rt()), "top 10 to the host");
                check_rt(cudaMemcpyAsync(t.h_cand.ptr, t.cand.ptr, s.cap * 8, cudaMemcpyDeviceToHost, t.rt()), "candidates (scoring)");
                check_rt(cudaMemcpyAsync(t.h_cnt.ptr, t.cnt.ptr, 2 * sizeof(unsigned long long), cudaMemcpyDeviceToHost, t.rt()), "xcache counters");
                check_rt(cudaMemcpyAsync(t.h_snap.ptr, c.count, xmem::SHARDS * 4 * sizeof(unsigned long long), cudaMemcpyDeviceToHost, t.rt()),
                         "xcache counter snapshot");
                xmem::arbiter::check_cu(cuEventRecord(t.copied.e, t.stream.s), "xcache copies event");
                xmem::arbiter::check_cu(cuEventSynchronize(t.copied.e), "top 10 and candidates to the host");
                const double t4 = now_ms();
                if (t.h_cnt.ptr[0]) throw std::runtime_error("xcache: " + std::to_string(t.h_cnt.ptr[0]) + " pages not read");
                if (t.h_cnt.ptr[1])
                    throw std::runtime_error("xcache: " + std::to_string(t.h_cnt.ptr[1]) + " pages evicted before their re-rank; "
                                             "use a larger VSEARCH_CACHE_PAGES or VSEARCH_FETCH_OVERLAP=0");
                if (const unsigned err = xmem::error(c)) throw std::runtime_error("xcache: cache error " + std::to_string(err));
                unsigned long long now4[4] = {};  // all reads of batches up to k, and those so far of the ones after it
                for (unsigned h = 0; h < xmem::SHARDS; h++)
                    for (int i = 0; i < 4; i++) now4[i] += t.h_snap.ptr[h * 4 + i];
                if (now4[xmem::SSD_WRITES] != prev[xmem::SSD_WRITES])
                    throw std::runtime_error("xcache: the cache wrote to the SSD (it must only read); stopped");
                if (k >= warm || dump) {
                    const score sum = collect_score(queries, gt, dump, k, k < warm, b, r, tol, t.h_cand.ptr, t.h_top.ptr, t.h_top_d.ptr);
                    if (k >= warm) {
                        float search_ms = 0, read_ms = 0;
                        xmem::arbiter::check_cu(cuEventElapsedTime(&search_ms, t.search0.e, t.search1.e), "xcache search time");
                        xmem::arbiter::check_cu(cuEventElapsedTime(&read_ms, t.fetch0.e, t.copied.e), "xcache read time");
                        const uint64_t reads = now4[xmem::SSD_READS] - prev[xmem::SSD_READS];
                        const double times[4] = {double(search_ms), 0, double(read_ms), 0};
                        metrics.record(k - warm, t.start, t.start, t4, times, reads, reads * PAGE, 0, sum, b, true);
                    }
                }
                if (k + 1 == e) std::copy(t.h_cand.ptr, t.h_cand.ptr + s.cap, cand.begin());  // for the end check
                std::copy(now4, now4 + 4, prev);
                if (k + overlap < e) launch(k + overlap);  // the slot is free: its copies have ended and were used
            }
        };
        try {
            phase_overlap(0, warm);
            metrics.start();
            phase_overlap(warm, warm + batches);
        } catch (...) {  // nothing of ours may run on after an error: the slots, the device and its queues go next
            xmem::arbiter::log_rt_err(cudaDeviceSynchronize(), "xcache drain after failure");
            throw;
        }
        // OVERLAP-END
    } else if (pipelined) {  // VSEARCH_PIPELINE=2: batch k+1's FAISS search (FAISS's stream) overlaps batch k's fetch (stream xs)
        if (qps > 0) throw std::runtime_error("xcache: VSEARCH_PIPELINE=2 runs closed loop (VSEARCH_QPS=0)");
        fprintf(stderr, "vsearch: xcache pipeline_depth=2\n");
        xmem::arbiter::StreamGuard xs_guard = read_stream(read_priority_high());
        const auto xs = reinterpret_cast<cudaStream_t>(xs_guard.s);
        const auto fs = reinterpret_cast<CUstream>(faiss_stream);
        auto d_cand1 = device_buffer<int64_t>("xcache d_cand (second)", s.cap);
        auto d_dist1 = device_buffer<float>("xcache d_dist (second)", s.cap);
        int64_t* const dc[2] = {d_cand.ptr, d_cand1.ptr};  // batch k's candidates in dc[k % 2]: search k + 1 writes the other
        float* const dd[2] = {d_dist.ptr, d_dist1.ptr};
        xmem::arbiter::EventGuard e0[2] = {xmem::arbiter::EventGuard(CU_EVENT_DEFAULT), xmem::arbiter::EventGuard(CU_EVENT_DEFAULT)};
        xmem::arbiter::EventGuard e1[2] = {xmem::arbiter::EventGuard(CU_EVENT_DEFAULT), xmem::arbiter::EventGuard(CU_EVENT_DEFAULT)};
        const uint64_t blocks = queries.n / b;
        auto qblock = [&](uint64_t k) { return d_q + (k % blocks) * b * l.dim; };
        auto search = [&](uint64_t k) {  // on FAISS's stream, timed there by events
            xmem::arbiter::check_cu(cuEventRecord(e0[k % 2].e, fs), "xcache search start event");
            allocation_stage("FAISS search (including GPU workspace)", 0, true, [&] {
                index.search(int64_t(b), qblock(k), int64_t(r), dd[k % 2], dc[k % 2]);
            });
            xmem::arbiter::check_cu(cuEventRecord(e1[k % 2].e, fs), "xcache search end event");
        };
        auto fetch = [&](uint64_t k) {  // two_pass: the pages into L1; else the fused re-rank
            check_rt(cudaMemsetAsync(d_cnt.ptr, 0, 2 * sizeof(unsigned long long), xs), "xcache clear counters");
            if (two_pass)
                xcache_fetch<<<fetch_blocks, fetch_block, 0, xs>>>(c, dc[k % 2], s.cap, xm, per_page, d_cnt.ptr);
            else
                xcache_rerank<true><<<unsigned(b), threads, r * 13, xs>>>(c, qblock(k), l.dim, dc[k % 2], unsigned(r), xm,
                                                                        per_page, record, d_top.ptr, d_top_d.ptr, d_cnt.ptr + 1);
            check_rt(cudaGetLastError(), "xcache fetch launch");
        };
        auto finish = [&](uint64_t k) {  // after fetch(k): the flush and the re-rank from L1; returns the pages missed
            if (two_pass) {
                check_rt(cudaStreamSynchronize(xs), "xcache fetch");
                if (need_flush) xmem::arbiter::check_cu(cuFlushGPUDirectRDMAWrites(CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TARGET_CURRENT_CTX,
                                                                   CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_OWNER), "xcache: flush peer writes");
                xcache_rerank<false><<<unsigned(b), threads, r * 13, xs>>>(c, qblock(k), l.dim, dc[k % 2], unsigned(r), xm,
                                                                         per_page, record, d_top.ptr, d_top_d.ptr, d_cnt.ptr + 1);
                check_rt(cudaGetLastError(), "xcache re-rank launch");
            }
            unsigned long long cnt[2] = {0, 0};
            check_rt(cudaMemcpyAsync(cnt, d_cnt.ptr, sizeof cnt, cudaMemcpyDeviceToHost, xs), "xcache counters to host");
            check_rt(cudaStreamSynchronize(xs), "xcache re-rank");
            if (cnt[0]) throw std::runtime_error("xcache: " + std::to_string(cnt[0]) + " pages not read");
            return cnt[1];
        };
        // Batch k's results and candidates go to pinned host memory on xs ahead of batch k + 1's fetch, so that fetch is
        // sent as soon as batch k's re-rank ends and the SSD does not wait for the host's bookkeeping (nsys, 12/17:
        // 0.28 ms per batch between a re-rank and the next fetch). The copies run first in stream order: rerank k + 1
        // cannot overwrite d_top before they end; search k + 2 (which writes dc[k % 2]) waits for them on the host.
        auto h_cand = pipeline_pinned<int64_t>("xcache host candidates", s.cap);
        auto h_top = pipeline_pinned<int64_t>("xcache host result IDs", b * K);
        auto h_top_d = pipeline_pinned<float>("xcache host result distances", b * K);
        xmem::arbiter::EventGuard copied(CU_EVENT_DISABLE_TIMING);
        // One phase (warm-up, then measurement), drained at its end, as pipeline_cuda.cuh's phases.
        auto phase = [&](uint64_t a, uint64_t e) {
            if (a >= e) return;  // VSEARCH_WARM=0: no warm-up phase (nothing may be left in flight)
            double start[2] = {0, 0}, t_read[2] = {0, 0};  // per batch slot: its search launch, its fetch launch
            start[a % 2] = now_ms();
            search(a);
            check_rt(cudaStreamSynchronize(faiss_stream), "FAISS search");
            check_rt(xmem::counters(c, before), "xcache counters");
            t_read[a % 2] = now_ms();
            fetch(a);
            if (a + 1 < e) {  // runs on the GPU while batch a's pages arrive
                start[(a + 1) % 2] = now_ms();
                search(a + 1);
            }
            for (uint64_t k = a; k < e; k++) {
                for (unsigned attempt = 0; finish(k); attempt++) {  // a page evicted before its re-rank: again
                    if (attempt == 3) throw std::runtime_error("xcache: pages still missing after 4 attempts (cache too small?)");
                    retries++;
                    fetch(k);
                }
                const double t3 = now_ms();
                check_rt(xmem::counters(c, after), "xcache counters");  // batch k's reads only: k + 1's fetch is not sent yet
                float search_ms = 0;
                xmem::arbiter::check_cu(cuEventElapsedTime(&search_ms, e0[k % 2].e, e1[k % 2].e), "xcache search time");
                check_rt(cudaMemcpyAsync(h_top.ptr, d_top.ptr, b * K * 8, cudaMemcpyDeviceToHost, xs), "top 10 to the host");
                check_rt(cudaMemcpyAsync(h_top_d.ptr, d_top_d.ptr, b * K * 4, cudaMemcpyDeviceToHost, xs), "top 10 to the host");
                check_rt(cudaMemcpyAsync(h_cand.ptr, dc[k % 2], s.cap * 8, cudaMemcpyDeviceToHost, xs), "candidates (scoring)");
                xmem::arbiter::check_cu(cuEventRecord(copied.e, xs_guard.s), "xcache copies event");
                if (k + 1 < e) {
                    check_rt(cudaStreamSynchronize(faiss_stream), "FAISS search");  // batch k + 1's candidates are ready
                    t_read[(k + 1) % 2] = now_ms();
                    fetch(k + 1);  // the SSD reads batch k + 1 while the host finishes batch k
                }
                xmem::arbiter::check_cu(cuEventSynchronize(copied.e), "top 10 and candidates to the host");
                const double t4 = now_ms();
                if (const unsigned err = xmem::error(c)) throw std::runtime_error("xcache: cache error " + std::to_string(err));
                if (after[xmem::SSD_WRITES] != before[xmem::SSD_WRITES])
                    throw std::runtime_error("xcache: the cache wrote to the SSD (it must only read); stopped");
                if (k >= warm || dump) {
                    const score sum = collect_score(queries, gt, dump, k, k < warm, b, r, tol, h_cand.ptr, h_top.ptr, h_top_d.ptr);
                    if (k >= warm) {
                        const uint64_t reads = after[xmem::SSD_READS] - before[xmem::SSD_READS];
                        const double times[4] = {double(search_ms), 0, t3 - t_read[k % 2], t4 - t3};
                        metrics.record(k - warm, start[k % 2], start[k % 2], t4, times, reads, reads * PAGE, 0, sum, b, true);
                    }
                }
                std::copy(h_cand.ptr, h_cand.ptr + s.cap, cand.begin());  // the end check reads the last batch's
                std::copy(after, after + 4, before);                      // batch k + 1's reads count from here
                if (k + 2 < e) {  // dc[k % 2] is free: its copy has ended
                    start[k % 2] = now_ms();
                    search(k + 2);
                }
            }
        };
        // VSEARCH_XCACHE_CHAIN=gpu (default): batch k + 1's fetch is queued on the GPU right behind batch k's re-rank and
        // copies, after an event for search k + 1, so the SSD gets it without waiting for the host (v6/v7 left the
        // SSD idle about 0.24 ms per batch while the host waited and sent it; uring keeps the SSD busier). Batch k's SSD
        // counters are snapshotted on the stream between its re-rank and the next fetch, so they count k only. A page
        // evicted between a fetch and its re-rank cannot be read again here (the next fetch is already queued): the run
        // stops with an error instead (never seen: a 4 GiB cache never evicted in these runs). host: the v7 loop above.
        const std::string chain = xmem::env_str("VSEARCH_XCACHE_CHAIN", "gpu");
        if (chain != "gpu" && chain != "host") throw std::runtime_error("VSEARCH_XCACHE_CHAIN must be gpu or host");
        auto d_cnt2 = device_buffer<unsigned long long>("xcache counters (two slots)", 4);  // slot k % 2: [fetch gave up, missed]
        auto h_cnt = pipeline_pinned<unsigned long long>("xcache host counters", 2);
        auto h_snap = pipeline_pinned<unsigned long long>("xcache counter snapshot", xmem::SHARDS * 4);
        xmem::arbiter::EventGuard fetched[2] = {xmem::arbiter::EventGuard(CU_EVENT_DISABLE_TIMING),
                                                xmem::arbiter::EventGuard(CU_EVENT_DISABLE_TIMING)};
        auto total = [&](int k) {  // a snapshot's sum over the shards of counter k
            unsigned long long t = 0;
            for (unsigned h = 0; h < xmem::SHARDS; h++) t += h_snap.ptr[h * 4 + k];
            return t;
        };
        auto snapshot = [&] {  // the cache's counters, in stream order on xs
            check_rt(cudaMemcpyAsync(h_snap.ptr, c.count, xmem::SHARDS * 4 * sizeof(unsigned long long), cudaMemcpyDeviceToHost, xs),
                     "xcache counter snapshot");
        };
        auto fetch2 = [&](uint64_t k) {  // fetch k (fused re-rank without two_pass), its counters in slot k % 2
            unsigned long long* cnt = d_cnt2.ptr + 2 * (k % 2);
            check_rt(cudaMemsetAsync(cnt, 0, 2 * sizeof(unsigned long long), xs), "xcache clear counters");
            if (two_pass)
                xcache_fetch<<<fetch_blocks, fetch_block, 0, xs>>>(c, dc[k % 2], s.cap, xm, per_page, cnt);
            else
                xcache_rerank<true><<<unsigned(b), threads, r * 13, xs>>>(c, qblock(k), l.dim, dc[k % 2], unsigned(r), xm,
                                                                        per_page, record, d_top.ptr, d_top_d.ptr, cnt + 1);
            check_rt(cudaGetLastError(), "xcache fetch launch");
            xmem::arbiter::check_cu(cuEventRecord(fetched[k % 2].e, xs_guard.s), "xcache fetch event");
        };
        auto phase_chain = [&](uint64_t a, uint64_t e) {
            if (a >= e) return;
            double start[2] = {0, 0}, t_read[2] = {0, 0};
            unsigned long long prev_reads = 0, prev_writes = 0;
            try {
                start[a % 2] = now_ms();
                search(a);
                check_rt(cudaStreamSynchronize(faiss_stream), "FAISS search");
                snapshot();
                check_rt(cudaStreamSynchronize(xs), "xcache counter snapshot");
                prev_reads = total(xmem::SSD_READS), prev_writes = total(xmem::SSD_WRITES);
                t_read[a % 2] = now_ms();
                fetch2(a);
                if (a + 1 < e) {
                    start[(a + 1) % 2] = now_ms();
                    search(a + 1);
                }
                for (uint64_t k = a; k < e; k++) {
                    unsigned long long* cnt = d_cnt2.ptr + 2 * (k % 2);
                    if (two_pass) {  // the pages must be in VRAM and visible before the re-rank reads them
                        xmem::arbiter::check_cu(cuEventSynchronize(fetched[k % 2].e), "xcache fetch");
                        if (need_flush) xmem::arbiter::check_cu(cuFlushGPUDirectRDMAWrites(CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TARGET_CURRENT_CTX,
                                                                           CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_OWNER), "xcache: flush peer writes");
                        xcache_rerank<false><<<unsigned(b), threads, r * 13, xs>>>(c, qblock(k), l.dim, dc[k % 2], unsigned(r), xm,
                                                                                 per_page, record, d_top.ptr, d_top_d.ptr, cnt + 1);
                        check_rt(cudaGetLastError(), "xcache re-rank launch");
                    }
                    // Batch k's results, candidates, counters and the cache's SSD counters, ahead of fetch k + 1.
                    check_rt(cudaMemcpyAsync(h_top.ptr, d_top.ptr, b * K * 8, cudaMemcpyDeviceToHost, xs), "top 10 to the host");
                    check_rt(cudaMemcpyAsync(h_top_d.ptr, d_top_d.ptr, b * K * 4, cudaMemcpyDeviceToHost, xs), "top 10 to the host");
                    check_rt(cudaMemcpyAsync(h_cand.ptr, dc[k % 2], s.cap * 8, cudaMemcpyDeviceToHost, xs), "candidates (scoring)");
                    check_rt(cudaMemcpyAsync(h_cnt.ptr, cnt, 2 * sizeof(unsigned long long), cudaMemcpyDeviceToHost, xs), "xcache counters");
                    snapshot();
                    xmem::arbiter::check_cu(cuEventRecord(copied.e, xs_guard.s), "xcache copies event");
                    if (k + 1 < e) {  // queued now: it starts on the GPU as soon as the copies and search k + 1 end
                        xmem::arbiter::check_cu(cuStreamWaitEvent(xs_guard.s, e1[(k + 1) % 2].e, 0), "xcache wait for search");
                        t_read[(k + 1) % 2] = now_ms();
                        fetch2(k + 1);
                    }
                    xmem::arbiter::check_cu(cuEventSynchronize(copied.e), "top 10 and candidates to the host");
                    const double t4 = now_ms();
                    if (h_cnt.ptr[0]) throw std::runtime_error("xcache: " + std::to_string(h_cnt.ptr[0]) + " pages not read");
                    if (h_cnt.ptr[1])
                        throw std::runtime_error("xcache: " + std::to_string(h_cnt.ptr[1]) + " pages evicted before their re-rank; "
                                                 "use VSEARCH_XCACHE_CHAIN=host (re-reads them) or a larger VSEARCH_CACHE_PAGES");
                    if (const unsigned err = xmem::error(c)) throw std::runtime_error("xcache: cache error " + std::to_string(err));
                    const unsigned long long reads_now = total(xmem::SSD_READS), writes_now = total(xmem::SSD_WRITES);
                    if (writes_now != prev_writes) throw std::runtime_error("xcache: the cache wrote to the SSD (it must only read); stopped");
                    float search_ms = 0;
                    xmem::arbiter::check_cu(cuEventElapsedTime(&search_ms, e0[k % 2].e, e1[k % 2].e), "xcache search time");
                    if (k >= warm || dump) {
                        const score sum = collect_score(queries, gt, dump, k, k < warm, b, r, tol, h_cand.ptr, h_top.ptr, h_top_d.ptr);
                        if (k >= warm) {
                            const uint64_t reads = reads_now - prev_reads;
                            const double times[4] = {double(search_ms), 0, t4 - t_read[k % 2], 0};
                            metrics.record(k - warm, start[k % 2], start[k % 2], t4, times, reads, reads * PAGE, 0, sum, b, true);
                        }
                    }
                    std::copy(h_cand.ptr, h_cand.ptr + s.cap, cand.begin());  // the end check reads the last batch's
                    prev_reads = reads_now, prev_writes = writes_now;
                    if (k + 2 < e) {  // dc[k % 2] is free: its copy has ended
                        start[k % 2] = now_ms();
                        search(k + 2);
                    }
                }
            } catch (...) {  // nothing of ours may run on after an error: the device and its queues go next
                xmem::arbiter::log_rt_err(cudaStreamSynchronize(xs), "xcache drain after failure");
                throw;
            }
        };
        fprintf(stderr, "vsearch: xcache chain=%s\n", chain.c_str());
        if (chain == "gpu") {
            phase_chain(0, warm);
            metrics.start();
            phase_chain(warm, warm + batches);
        } else {
            phase(0, warm);
            metrics.start();
            phase(warm, warm + batches);
        }
    }

    for (uint64_t k = 0; !pipelined && k < warm + batches; k++) {
        if (k == warm) metrics.start();
        const uint64_t qb = k % (queries.n / b);
        const double arrival = k >= warm && qps > 0 ? metrics.start_ms + double(k - warm) * b * 1e3 / qps : now_ms();
        while (now_ms() < arrival) std::this_thread::yield();
        check_rt(xmem::counters(c, before), "xcache counters");
        const double t_start = now_ms();
        allocation_stage("FAISS search (including GPU workspace)", 0, true, [&] {
            index.search(int64_t(b), d_q + qb * b * l.dim, int64_t(r), d_dist.ptr, d_cand.ptr);
            check_rt(cudaDeviceSynchronize(), "search");
        });
        const double t1 = now_ms();
        const float* qblock = d_q + qb * b * l.dim;
        for (unsigned attempt = 0;; attempt++) {
            unsigned long long cnt[2] = {0, 0};
            check_rt(cudaMemset(d_cnt.ptr, 0, sizeof cnt), "xcache clear counters");
            if (two_pass) {
                xcache_fetch<<<fetch_blocks, fetch_block>>>(c, d_cand.ptr, s.cap, xm, per_page, d_cnt.ptr);
                check_rt(cudaGetLastError(), "xcache fetch launch");
                check_rt(cudaDeviceSynchronize(), "xcache fetch");
                if (need_flush) xmem::arbiter::check_cu(cuFlushGPUDirectRDMAWrites(CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TARGET_CURRENT_CTX,
                                                                   CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_OWNER), "xcache: flush peer writes");
                xcache_rerank<false><<<unsigned(b), threads, r * 13>>>(c, qblock, l.dim, d_cand.ptr, unsigned(r), xm,
                                                                     per_page, record, d_top.ptr, d_top_d.ptr, d_cnt.ptr + 1);
            } else {
                xcache_rerank<true><<<unsigned(b), threads, r * 13>>>(c, qblock, l.dim, d_cand.ptr, unsigned(r), xm,
                                                                    per_page, record, d_top.ptr, d_top_d.ptr, d_cnt.ptr + 1);
            }
            check_rt(cudaGetLastError(), "xcache re-rank launch");
            check_rt(cudaMemcpy(cnt, d_cnt.ptr, sizeof cnt, cudaMemcpyDeviceToHost), "xcache counters to host");
            if (cnt[0] || xmem::error(c))
                throw std::runtime_error("xcache: " + std::to_string(cnt[0]) + " pages not read, cache error " + std::to_string(xmem::error(c)));
            if (!cnt[1]) break;
            if (attempt == 3) throw std::runtime_error("xcache: pages still missing after 4 attempts (cache too small?)");
            retries++;
        }
        const double t3 = now_ms();
        check_rt(cudaMemcpy(top.data(), d_top.ptr, b * K * 8, cudaMemcpyDeviceToHost), "top 10 to the host");
        check_rt(cudaMemcpy(top_d.data(), d_top_d.ptr, b * K * 4, cudaMemcpyDeviceToHost), "top 10 to the host");
        const double t4 = now_ms();
        check_rt(xmem::counters(c, after), "xcache counters");
        if (after[xmem::SSD_WRITES] != before[xmem::SSD_WRITES])
            throw std::runtime_error("xcache: the cache wrote to the SSD (it must only read); stopped");
        // Recall needs the candidates on the host; not timed (V0 needs them for its plan, xcache does not).
        check_rt(cudaMemcpy(cand.data(), d_cand.ptr, s.cap * 8, cudaMemcpyDeviceToHost), "candidates to the host (scoring)");
        if (k < warm && !dump) continue;
        const score sum = collect_score(queries, gt, dump, k, k < warm, b, r, tol, cand.data(), top.data(), top_d.data());
        if (k < warm) continue;
        const uint64_t reads = after[xmem::SSD_READS] - before[xmem::SSD_READS];
        const double times[4] = {t1 - t_start, 0, t3 - t1, t4 - t3};
        metrics.record(k - warm, arrival, t_start, t4, times, reads, reads * PAGE, 0, sum, b, true);
    }
    const double secs = (now_ms() - metrics.start_ms) / 1e3;
    check_rt(xmem::counters(c, after), "xcache counters");
    fprintf(stderr, "vsearch: xcache l1_hits=%llu l2_hits=%llu ssd_reads=%llu ssd_writes=%llu retries=%llu\n",
            after[xmem::L1_HITS] - first[xmem::L1_HITS], after[xmem::L2_HITS] - first[xmem::L2_HITS],
            after[xmem::SSD_READS] - first[xmem::SSD_READS],
            after[xmem::SSD_WRITES] - first[xmem::SSD_WRITES], retries);

    // End check, as check(): up to 8 candidates of the last batch, their vectors in the cache against the drive's bytes.
    int bad = 0;
    {
        std::vector<int64_t> ids;
        for (size_t i = 0; i < s.cap && ids.size() < 8; i += std::max<uint64_t>(1, s.cap / 8))
            if (cand[i] >= 0) ids.push_back(cand[i]);
        std::vector<xmem::arbiter::FdGuard> fd;  // one per drive: a vector is checked on the drive it was read from
        fd.reserve(s.dev.size());
        for (const std::string& d : s.dev) {
            const int f = open(d.c_str(), O_RDONLY | O_DIRECT), e = errno;
            if (f < 0 && (e == EACCES || e == EPERM)) { bad = -1; break; }
            if (f < 0) throw std::runtime_error("xcache check: open " + d + ": " + strerror(e));
            fd.emplace_back(f);
        }
        if (bad == 0 && !ids.empty()) {
            auto d_ids = device_buffer<int64_t>("xcache check ids", ids.size());
            auto d_out = device_buffer<char>("xcache check vectors", ids.size() * record);
            check_rt(cudaMemcpy(d_ids.ptr, ids.data(), ids.size() * 8, cudaMemcpyHostToDevice), "xcache check ids");
            check_rt(cudaMemset(d_cnt.ptr, 0, 16), "xcache check counters");
            xcache_gather<<<1, 32>>>(c, d_ids.ptr, unsigned(ids.size()), xm, per_page, record, d_out.ptr, d_cnt.ptr);
            check_rt(cudaGetLastError(), "xcache gather launch");
            check_rt(cudaDeviceSynchronize(), "xcache gather");
            unsigned long long missed = 0;
            check_rt(cudaMemcpy(&missed, d_cnt.ptr, 8, cudaMemcpyDeviceToHost), "xcache check missed");
            std::vector<char> got(ids.size() * record);
            check_rt(cudaMemcpy(got.data(), d_out.ptr, got.size(), cudaMemcpyDeviceToHost), "xcache check vectors");
            std::unique_ptr<char, decltype(&free)> page(static_cast<char*>(aligned_alloc(PAGE, PAGE)), &free);
            if (!page) throw std::runtime_error("xcache check: host memory");
            bad += int(missed);  // a vector no longer in the cache counts as not checked: bad
            for (size_t i = 0; i < ids.size(); i++) {
                const uint64_t pg = l.page_of(uint64_t(ids[i]));
                bad += pread(fd[pg % nd].fd, page.get(), PAGE, off_t(s.firsts[pg % nd] + pg * PAGE)) != ssize_t(PAGE) ||
                       memcmp(page.get() + uint64_t(ids[i]) % per_page * record, got.data() + i * record, record);
            }
        }
    }
    return metrics.finish(secs, s, place::pages, b, r, nprobe, true, verify_mode, verified, bad, dump);
}
