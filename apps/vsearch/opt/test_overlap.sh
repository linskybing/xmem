#!/usr/bin/env bash
# Host-only test of the VSEARCH_FETCH_OVERLAP schedule (opt/xcache.cuh), on both paths (two_pass 1: fetch, flush,
# re-rank; 0: the fused re-rank of a GPU with RDMA write ordering): no GPU, no SSD, no CUDA. It cuts the real block
# out of xcache.cuh and compiles it against a simulated GPU (one thread per stream, random delays, events as CUDA
# defines them), with ThreadSanitizer. Every batch must be searched, fetched, flushed, re-ranked and scored with its own
# data. Then it breaks the block on purpose (MUTANTS); each broken one must fail, or the test proves nothing.
# It does not test the GPU cache, the NVMe queues or FAISS: twossd.sh compares real results (A2, A3).
#   bash apps/vsearch/opt/test_overlap.sh        (needs g++ with -fsanitize=thread, and python3)
set -eu
here=$(cd "$(dirname "$0")" && pwd); T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
cat > "$T/mock.h" <<'CPP'
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
static std::atomic<int> faults{0};
static std::atomic<int> evict_at{-1};
#define EXPECT(x) do { if (!(x)) { if (!faults++) fprintf(stderr, "FAULT line %d: %s\n", __LINE__, #x); } } while (0)
static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void nap(int max_us) { thread_local std::mt19937 g(std::random_device{}()); std::this_thread::sleep_for(std::chrono::microseconds(g() % (max_us + 1))); }
struct Stream {
    std::mutex m; std::condition_variable cv; std::deque<std::function<void()>> q; bool stop = false, busy = false; std::thread t;
    Stream() : t([this] { for (;;) { std::function<void()> f; { std::unique_lock<std::mutex> l(m); cv.wait(l, [&] { return stop || !q.empty(); });
        if (q.empty()) return; f = std::move(q.front()); q.pop_front(); busy = true; } f(); { std::lock_guard<std::mutex> l(m); busy = false; } cv.notify_all(); } }) {}
    ~Stream() { { std::lock_guard<std::mutex> l(m); stop = true; } cv.notify_all(); t.join(); }
    void push(std::function<void()> f) { { std::lock_guard<std::mutex> l(m); q.push_back(std::move(f)); } cv.notify_all(); }
    void drain() { std::unique_lock<std::mutex> l(m); cv.wait(l, [&] { return q.empty() && !busy; }); }
};
struct Event { std::mutex m; std::condition_variable cv; uint64_t sent = 0, done = 0; double at = 0;
    void wait(uint64_t n) { std::unique_lock<std::mutex> l(m); cv.wait(l, [&] { return done >= n; }); } };
typedef Stream* CUstream; typedef Stream* cudaStream_t; typedef Event* CUevent; typedef int CUresult; typedef int cudaError_t;
enum { CU_EVENT_DEFAULT, CU_EVENT_DISABLE_TIMING, cudaMemcpyDeviceToHost, CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TARGET_CURRENT_CTX, CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_OWNER };
static std::mutex reg_m; static std::vector<Stream*> streams;
static int cuEventRecord(CUevent e, CUstream s) { uint64_t n; { std::lock_guard<std::mutex> l(e->m); n = ++e->sent; }
    s->push([=] { std::lock_guard<std::mutex> l(e->m); e->done = n; e->at = now_ms(); e->cv.notify_all(); }); return 0; }  // notify under the lock: e may be destroyed right after
static int cuStreamWaitEvent(CUstream s, CUevent e, int) { uint64_t n; { std::lock_guard<std::mutex> l(e->m); n = e->sent; } s->push([=] { e->wait(n); }); return 0; }
static int cuEventSynchronize(CUevent e) { uint64_t n; { std::lock_guard<std::mutex> l(e->m); n = e->sent; } e->wait(n); return 0; }
static int cuEventElapsedTime(float* o, CUevent a, CUevent b) { double x, y;
    { std::lock_guard<std::mutex> l(a->m); EXPECT(a->done == a->sent); x = a->at; } { std::lock_guard<std::mutex> l(b->m); EXPECT(b->done == b->sent); y = b->at; } EXPECT(y >= x); *o = float(y - x); return 0; }
static int cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t s) { s->push([=] { memset(p, v, n); }); return 0; }
static int cudaGetLastError() { return 0; }
static int cudaDeviceSynchronize() { for (Stream* s : streams) s->drain(); return 0; }
static void check_rt(int, const char*) {}
template <class F> static void allocation_stage(const char*, size_t, bool, F f) { f(); }
// The cache: pages posted (read) and visible (flushed). counters are atomics, as atomicAdd on the GPU.
enum { B = 4, R = 6, K = 3, PAGES = 400 };
static std::atomic<int> posted[PAGES], visible[PAGES]; static std::atomic<unsigned long long> counts[8];
static int cuFlushGPUDirectRDMAWrites(int, int) { for (int i = 0; i < PAGES; i++) if (posted[i]) visible[i] = 1; return 0; }
namespace xmem {
enum { L1_HITS, L2_HITS, SSD_READS, SSD_WRITES }; constexpr unsigned SHARDS = 2;
struct cache { std::atomic<unsigned long long>* count = counts; };
static int counters(const cache&, unsigned long long o[4]) { for (int i = 0; i < 4; i++) o[i] = counts[i] + counts[4 + i]; return 0; }
static unsigned error(const cache&) { return 0; }
namespace arbiter {
static void check_cu(int, const char*) {} static void log_rt_err(int, const char*) {}
struct StreamGuard { Stream* s = new Stream; StreamGuard() { streams.push_back(s); } StreamGuard(StreamGuard&& o) : s(o.s) { o.s = nullptr; }
    ~StreamGuard() { if (s) { streams.erase(std::find(streams.begin(), streams.end(), s)); delete s; } } };
struct EventGuard { Event* e; explicit EventGuard(int) : e(new Event) {} ~EventGuard() { delete e; } };
template <class T> struct Mem { T* ptr; explicit Mem(size_t n) : ptr(new T[n]()) {} Mem(Mem&& o) : ptr(o.ptr) { o.ptr = nullptr; } ~Mem() { delete[] ptr; } };
template <class T> using RtDeviceMem = Mem<T>; template <class T> using PinnedHostGuard = Mem<T>;
} }
template <class T> static int cudaMemcpyAsync(T* d, const T* src, size_t n, int, cudaStream_t s) { s->push([=] { nap(30); memcpy(d, src, n); }); return 0; }
static int cudaMemcpyAsync(unsigned long long* d, const std::atomic<unsigned long long>* src, size_t n, int, cudaStream_t s) { s->push([=] { for (size_t i = 0; i < n / 8; i++) d[i] = src[i]; }); return 0; }
template <class T> static xmem::arbiter::Mem<T> device_buffer(const char*, size_t n) { return xmem::arbiter::Mem<T>(n); }
template <class T> static xmem::arbiter::Mem<T> pipeline_pinned(const char*, size_t n) { return xmem::arbiter::Mem<T>(n); }
static bool read_priority_high() { return true; } static xmem::arbiter::StreamGuard read_stream(bool) { return {}; }
constexpr size_t PAGE = 4096;
struct setup { uint64_t cap = B * R; }; struct layout { unsigned dim = 1; }; struct matrix { uint64_t n = B * 1000; }; struct truth {}; struct xcache_map {};
struct score {}; struct result_dump { explicit operator bool() const { return true; } };
static int64_t want(uint64_t k, uint64_t i) { return int64_t((k * 7919 + i * 131) % PAGES) + int64_t(k) * PAGES; }
static Stream* faiss_s;
struct Index { void search(int64_t, const float* q, int64_t, float* d, int64_t* c) { const uint64_t k = uint64_t(*q);
    faiss_s->push([=] { for (int i = 0; i < B * R; i++) { if (i % 8 == 0) nap(60); c[i] = want(k, i); d[i] = float(i); } }); } };
static void xcache_fetch(Stream* s, xmem::cache, const int64_t* c, uint64_t n, xcache_map, unsigned, unsigned long long*) {
    s->push([=] { for (uint64_t i = 0; i < n; i++) { if (i % 6 == 0) nap(120); if (!posted[c[i] % PAGES].exchange(1)) counts[2 + 4 * (i & 1)]++; } }); }
static void xcache_rerank(Stream* s, xmem::cache, const float* q, unsigned, const int64_t* c, unsigned, xcache_map, unsigned, unsigned, int64_t* top, float* td, unsigned long long* missed) {
    const uint64_t k = uint64_t(*q);
    s->push([=] { nap(50); for (int i = 0; i < B * R; i++) { EXPECT(c[i] == want(k, i)); EXPECT(visible[c[i] % PAGES]); }
        for (int i = 0; i < B * K; i++) top[i] = want(k, i) + 1, td[i] = float(k); if (int(k) == evict_at) ++*missed; }); }
static void xcache_rerank_fused(Stream* s, xmem::cache, const float* q, unsigned, const int64_t* c, unsigned, xcache_map, unsigned, unsigned, int64_t* top, float* td, unsigned long long* failed) {
    const uint64_t k = uint64_t(*q);  // with ordering, a lane reads the page its read brought in: no flush, nothing to check in visible[]
    s->push([=] { for (int i = 0; i < B * R; i++) { if (i % 6 == 0) nap(120); EXPECT(c[i] == want(k, i)); if (!posted[c[i] % PAGES].exchange(1)) counts[2 + 4 * (i & 1)]++; }
        nap(50); for (int i = 0; i < B * K; i++) top[i] = want(k, i) + 1, td[i] = float(k); if (int(k) == evict_at) ++*failed; }); }
static uint64_t next_k; static bool two_pass_mode;
static score collect_score(const matrix&, const truth&, result_dump&, uint64_t k, bool, uint64_t, uint64_t, double, const int64_t* c, const int64_t* top, const float* td) {
    EXPECT(k == next_k); next_k++; nap(40);
    for (int i = 0; i < B * R; i++) EXPECT(c[i] == want(k, i)); for (int i = 0; i < B * K; i++) EXPECT(top[i] == want(k, i) + 1 && td[i] == float(k)); return {}; }
struct Metrics { uint64_t n = 0, pages = 0; unsigned long long at_start = 0; void start() { at_start = counts[2] + counts[6]; }
    void record(uint64_t id, double a, double, double e, const double (&t)[4], uint64_t p, uint64_t, uint64_t, score, uint64_t, bool) { EXPECT(id == n); n++; pages += p; EXPECT(p < 1u << 30 && e >= a && t[0] >= 0 && t[2] >= 0); } };
CPP
cat > "$T/cut.py" <<'PY'
import re, sys
t = open(sys.argv[1], encoding="utf8").read(); m = int(sys.argv[2])
slot = re.search(r"^struct xcache_slot \{.*?^\};", t, re.M | re.S).group(0)
body = re.search(r"// OVERLAP-BEGIN[^\n]*\n(.*?)// OVERLAP-END", t, re.S).group(1)
def cut(a, b=""):
    global body
    assert body.count(a) == 1, a
    body = body.replace(a, b)
flush = re.search(r"xmem::arbiter::check_cu\(cuFlushGPUDirectRDMAWrites.*?;", body, re.S).group(0)
relaunch = re.search(r"if \(k \+ overlap < e\) launch\(k \+ overlap\);", body).group(0)
if m == 1: cut('xmem::arbiter::check_cu(cuStreamWaitEvent(t.stream.s, t.search1.e, 0), "xcache wait for search");')
if m == 2: cut(flush)
if m == 3: cut('xmem::arbiter::check_cu(cuEventSynchronize(t.fetched.e), "xcache fetch");')
if m == 4: cut('xmem::arbiter::check_cu(cuEventSynchronize(t.copied.e), "top 10 and candidates to the host");')
if m == 5: cut(relaunch); cut("xcache_slot& t = *slots[k % overlap];\n                // Every", relaunch + "\nxcache_slot& t = *slots[k % overlap];\n                // Every")
if m == 6: body = body.replace("slots[k % overlap]", "slots[0]")
body, n = re.subn(r"(xcache_fetch|xcache_rerank<(?:false|true)>)<<<(.*?), (t\.rt\(\))>>>\(",
                  lambda x: x[1].replace("<false>", "").replace("<true>", "_fused") + "(" + x[3] + ", ", body, flags=re.S)
assert n == 3, n
print('#include "mock.h"\n' + slot + '''
static void go(uint64_t overlap, uint64_t warm, uint64_t batches) {
    for (auto& x : posted) x = 0; for (auto& x : visible) x = 0; for (auto& x : counts) x = 0; next_k = 0;
    setup s; layout l; matrix queries; truth gt; Index index; result_dump dump; Metrics metrics; xmem::cache c; xcache_map xm;
    const uint64_t b = B, r = R; const double tol = 0; const unsigned per_page = 1, record = 1; const bool two_pass = two_pass_mode, need_flush = two_pass;  // the split without a flush (VSEARCH_SPLIT) is the same schedule
    std::vector<float> q(B * 1000); for (size_t i = 0; i < q.size(); i++) q[i] = float(i / B); const float* d_q = q.data();
    std::vector<int64_t> cand(s.cap); xmem::arbiter::StreamGuard fg; faiss_s = fg.s; cudaStream_t faiss_stream = fg.s;
''' + body + '''
    EXPECT(next_k == warm + batches && metrics.n == batches);
    EXPECT(metrics.at_start + metrics.pages == counts[2] + counts[6]);
    if (warm + batches) for (int i = 0; i < B * R; i++) EXPECT(cand[i] == want(warm + batches - 1, i));
}
int main(int argc, char** argv) {
    two_pass_mode = argc > 1 && argv[1][0] == '1';
    for (uint64_t d = 2; d <= 3; d++) { for (int rep = 0; rep < 8; rep++) go(d, 5, 40); for (uint64_t w = 0; w < 4; w++) for (uint64_t n = 1; n < 5; n++) go(d, w, n); }
    if (faults) return 1;
    for (int at : {0, 4, 7}) { evict_at = at; bool threw = false; try { go(3, 2, 12); } catch (const std::runtime_error& e) { threw = true;
        EXPECT(std::string(e.what()).find(two_pass_mode ? "evicted before" : "not read") != std::string::npos); } EXPECT(threw); EXPECT(next_k == uint64_t(at)); EXPECT(streams.empty()); }
    return faults ? 1 : 0;
}''')
PY
build() { python3 "$T/cut.py" "$here/xcache.cuh" "$1" > "$T/m$1.cpp" && g++ -std=c++20 -g -O1 -w -fsanitize=thread -pthread -I"$T" "$T/m$1.cpp" -o "$T/m$1"; }
pids=(); for m in 0 1 2 3 4 5 6; do build $m & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done
export TSAN_OPTIONS="halt_on_error=1 exitcode=66"
go() { setarch "$(uname -m)" -R timeout "$1" "$T/m$2" "$3" > /dev/null 2> "$T/$2-$3.err"; }  # -R: TSan needs ASLR off on some kernels
for p in 1 0; do go 300 0 $p || { tail -40 "$T/0-$p.err"; echo "FAIL: the real schedule, two_pass $p"; exit 1; }; done
echo "real schedule: OK (two_pass 1 and 0, 2 and 3 batches in flight, no fault, no data race)"
cases="1:1 1:0 2:1 3:1 4:1 4:0 5:1 5:0 6:1 6:0"  # mutant:two_pass; 2 and 3 break the flush path, which only two_pass runs
pids=(); for c in $cases; do go 60 ${c%:*} ${c#*:} & pids+=($!); done
i=0; for c in $cases; do
    rc=0; wait "${pids[$i]}" || rc=$?; i=$((i + 1))
    why=$(grep -m1 -oE 'FAULT line.*|WARNING: ThreadSanitizer: data race' "$T/${c%:*}-${c#*:}.err" || true)
    [ "$rc" != 0 ] && [ -n "$why" ] || { echo "FAIL: mutant ${c%:*}, two_pass ${c#*:}, not caught, exit $rc"; tail -5 "$T/${c%:*}-${c#*:}.err"; exit 1; }
    echo "mutant ${c%:*}, two_pass ${c#*:}: caught ($why)"
done
echo PASS
