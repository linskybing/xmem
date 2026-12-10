// The vector-search application's host-only half: no GPU, no drive.
//   vsearch_host repack DIM      float32 rows of DIM from stdin to stdout, packed for the drive (data.h); the vector
//                                count goes to stderr. It writes only stdout: the caller puts the pages in place.
//   vsearch_host --selftest      the packing, the page list and its way back to every candidate, and recall scoring on
//                                a tiny synthetic dataset, each with a case that must fail (make check-host)
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "data.h"
#include "pages.h"
#include "recall.h"
#include "xmem/main.h"
#include "xmem/options.h"

using namespace vsearch;
static int fails = 0;
static void check(bool ok, const char* what) { printf("  %s %s\n", ok ? "PASS" : "FAIL", what); fails += !ok; }
template <class F> static bool throws(F&& f) { try { f(); } catch (const std::exception&) { return true; } return false; }

static detail::file temp() { detail::file f(std::tmpfile(), &std::fclose); if (!f) throw std::runtime_error("tmpfile"); return f; }

static float value(uint64_t id, unsigned k) { return float(id) + float(k) / 1024; }

// Every candidate's bytes at base + off are its vector; returns the candidates that are not.
static unsigned wrong(const plan& p, const std::vector<int64_t>& cand, const std::vector<uint64_t>& off, const char* base, const layout& l)
{
    unsigned bad = 0;
    for (size_t c = 0; c < cand.size(); c++) {
        if (cand[c] < 0) { bad += off[c] != NONE || p.rank[c] != -1; continue; }
        for (unsigned k = 0; k < l.dim; k++) {
            float v;
            memcpy(&v, base + off[c] + 4ull * k, 4);
            if (v != value(uint64_t(cand[c]), k)) { bad++; break; }
        }
    }
    return bad;
}

static int selftest()
{
    puts("layout");
    const layout l(96);
    check(l.per_page == 10 && l.record == 384 && l.offset(23) == 2 * PAGE + 3 * 384, "96 dims: 10 vectors of 384 B per page, id 23 at page 2, slot 3");
    check(l.pages(25) == 3 && l.pages(30) == 3 && l.pages(31) == 4 && l.offset(24) + l.record <= 3 * PAGE, "a partial last page counts, its vectors inside the range");
    check(layout(1024).per_page == 1 && throws([] { layout(1025); }) && throws([] { layout(0); }), "a vector larger than a page is refused");

    puts("repack");
    const uint64_t n = 25;
    detail::file in = temp(), out = temp();
    for (uint64_t id = 0; id < n; id++)
        for (unsigned k = 0; k < l.dim; k++) { const float v = value(id, k); std::fwrite(&v, 4, 1, in.get()); }
    std::rewind(in.get());
    const uint64_t wrote = repack(in.get(), out.get(), l);
    std::vector<char> packed(l.pages(n) * PAGE + 1);
    std::rewind(out.get());
    const size_t got = std::fread(packed.data(), 1, packed.size(), out.get());
    packed.resize(l.pages(n) * PAGE);
    bool at = true, zero = true;
    for (uint64_t id = 0; id < n; id++)
        for (unsigned k = 0; k < l.dim; k++) { float v; memcpy(&v, &packed[l.offset(id) + 4 * k], 4); at = at && v == value(id, k); }
    for (uint64_t pg = 0; pg < l.pages(n); pg++)
        for (uint64_t b = pg == 2 ? 5 * l.record : l.per_page * l.record; b < PAGE; b++) zero = zero && packed[pg * PAGE + b] == 0;
    check(wrote == n && got == 3 * PAGE, "25 vectors become 3 pages");
    check(at, "every vector lands at offset(id)");
    check(zero, "page tails and the last page's empty slots are zero");
    detail::file cut = temp(), sink = temp();
    std::fwrite(packed.data(), 1, 2 * l.record + 100, cut.get());
    std::rewind(cut.get());
    check(throws([&] { repack(cut.get(), sink.get(), l); }), "input ending inside a vector is refused");

    puts("page list");
    const std::vector<int64_t> cand = {23, 2, 7, -1, 2, 24, 8, 3, 20, 21, 22, 9};  // 3 queries x 4; id 2 twice; pages 0 and 2
    plan p;
    make_plan(cand.data(), cand.size(), n, l, p);
    check(p.page == std::vector<uint64_t>{0, 2}, "distinct pages, ascending (page 2 in slot 1)");
    check(p.id == std::vector<int64_t>{2, 3, 7, 8, 9, 20, 21, 22, 23, 24}, "distinct ids, ascending");
    check(p.rank[3] == -1 && p.rank[1] == p.rank[4] && p.id[p.rank[0]] == 23, "a missing candidate has no rank; one id, one rank");
    check(throws([&] { const int64_t bad[] = {25}; make_plan(bad, 1, n, l, p); }) &&
          throws([&] { const int64_t bad[] = {-2}; make_plan(bad, 1, n, l, p); }), "an id outside the dataset is refused");
    make_plan(cand.data(), cand.size(), n, l, p);
    std::vector<char> slots(p.page.size() * PAGE);  // what a read of the list leaves in VRAM
    for (size_t j = 0; j < p.page.size(); j++) memcpy(&slots[j * PAGE], &packed[p.page[j] * PAGE], PAGE);
    std::vector<char> records(p.id.size() * l.record);  // what the records copy leaves
    for (size_t k = 0; k < p.id.size(); k++) memcpy(&records[k * l.record], &slots[in_slots(p, l, k)], l.record);
    std::vector<uint64_t> off;
    offsets(p, l, place::pages, off);
    check(wrong(p, cand, off, slots.data(), l) == 0, "pages: every candidate finds its vector in the slots");
    check(wrong(p, cand, off, packed.data(), l) > 0, "negative control: slot offsets over the packed range miss");
    offsets(p, l, place::records, off);
    check(wrong(p, cand, off, records.data(), l) == 0, "records: every candidate finds its vector among the records");
    offsets(p, l, place::packed, off);
    check(wrong(p, cand, off, packed.data(), l) == 0, "packed: every candidate finds its vector in the whole range");
    std::vector<uint32_t> first;
    chunk_firsts(p, 1, first);
    check(first == std::vector<uint32_t>{0, 5, 10}, "chunks of one page: ids 2..9, then 20..24");
    chunk_firsts(p, 2, first);
    check(first == std::vector<uint32_t>{0, 10}, "a chunk of two pages holds all ids");

    puts("drives");  // replicated layout: every drive holds the packed range; page pg from drive pg % n, into slot j
    std::vector<int64_t> all(n);  // one query whose candidates are every id: pages 0, 1, 2
    for (uint64_t id = 0; id < n; id++) all[id] = int64_t(n - 1 - id);
    plan pa;
    make_plan(all.data(), all.size(), n, l, pa);
    std::vector<uint64_t> offa;
    offsets(pa, l, place::pages, offa);
    const auto read_all = [&](const std::vector<std::vector<char>>& drive, std::vector<size_t>& served) {
        std::vector<char> got_slots(pa.page.size() * PAGE);
        served.assign(drive.size(), 0);
        for (size_t j = 0; j < pa.page.size(); j++) {
            const unsigned d = drive_of(pa.page[j], drive.size());
            served[d]++;
            memcpy(&got_slots[j * PAGE], &drive[d][pa.page[j] * PAGE], PAGE);
        }
        return wrong(pa, all, offa, got_slots.data(), l);
    };
    for (size_t nd : {size_t(1), size_t(2), size_t(3), size_t(4)}) {
        std::vector<std::vector<char>> drive(nd, packed);
        std::vector<size_t> served, want(nd, 0);
        for (uint64_t pg : pa.page) want[pg % nd]++;
        check(read_all(drive, served) == 0 && served == want,
              ("n = " + std::to_string(nd) + ": each page read once, from drive page % n; every candidate finds its vector").c_str());
        drive[drive_of(1, nd)].assign(packed.size(), 0);  // negative control: the drive that serves page 1 lacks the data
        check(read_all(drive, served) > 0, ("n = " + std::to_string(nd) + ", negative control: a drive without the data is seen").c_str());
        std::vector<uint32_t> cnt, off;
        drive_partition(pa.page, nd, cnt, off);
        std::vector<uint32_t> cur = off;
        std::vector<uint64_t> part_pg(pa.page.size());
        std::vector<uint32_t> part_slot(pa.page.size());
        for (size_t j = 0; j < pa.page.size(); j++) {
            const uint32_t pos = cur[drive_of(pa.page[j], nd)]++;
            part_pg[pos] = pa.page[j], part_slot[pos] = uint32_t(j);
        }
        std::vector<char> got_part(pa.page.size() * PAGE, 0);
        bool part_ok = true;
        for (size_t r = 0; r < nd; r++) {
            part_ok = part_ok && cur[r] == off[r] + cnt[r] && cnt[r] == want[r];
            for (uint32_t i = 0; i < cnt[r]; i++) {
                const uint64_t pg = part_pg[off[r] + i];
                const uint32_t sl = part_slot[off[r] + i];
                part_ok = part_ok && drive_of(pg, nd) == r;
                memcpy(&got_part[uint64_t(sl) * PAGE], &packed[pg * PAGE], PAGE);
            }
        }
        check(part_ok && wrong(pa, all, offa, got_part.data(), l) == 0,
              ("n = " + std::to_string(nd) + ": drive_partition scatters pages to drive buckets and restores every vector slot").c_str());
    }
    bool cover = true;
    for (size_t nn : {size_t(0), size_t(1), size_t(7), size_t(60000), size_t(262144) * 1024})
        for (size_t t = 1; t <= 16; t++) {
            cover = cover && share(nn, 0, t) == 0 && share(nn, t, t) == nn;
            for (size_t r = 0; r < t; r++) cover = cover && share(nn, r, t) <= share(nn, r + 1, t) && share(nn, r + 1, t) - share(nn, r, t) <= nn / t + 1;
        }
    check(cover, "ring shares cover every slot once, in order, sizes within one");

    puts("recall");
    const uint32_t truth_id[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    const int64_t same[10] = {9, 8, 7, 6, 5, 4, 3, 2, 1, 0}, other[10] = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19};
    const int64_t tie[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 50}, short_[10] = {0, 1, 2, 3, 4, 5, 6, 7, -1, -1};
    const float near[10] = {.1f, .2f, .3f, .4f, .5f, .6f, .7f, .8f, .9f, 1.f}, far[10] = {2, 2, 2, 2, 2, 2, 2, 2, 2, 2};
    float beyond[10];
    memcpy(beyond, near, sizeof near), beyond[9] = 1.001f;
    const score s1 = recall_at(same, near, truth_id, 1.f, 10, 1e-5), s0 = recall_at(other, far, truth_id, 1.f, 10, 1e-5);
    const score st = recall_at(tie, near, truth_id, 1.f, 10, 1e-5), sb = recall_at(tie, beyond, truth_id, 1.f, 10, 1e-5);
    const score ss = recall_at(short_, near, truth_id, 1.f, 10, 1e-5);
    check(s1.by_id == 1 && s1.with_ties == 1, "the true neighbours in any order: 1.0");
    check(s0.by_id == 0 && s0.with_ties == 0, "negative control: farther vectors only: 0");
    check(st.by_id == .9 && st.with_ties == 1, "a duplicate at the 10th distance counts with ties, not by id");
    check(sb.by_id == .9 && sb.with_ties == .9, "a vector beyond the tolerance does not count");
    check(ss.by_id == .8 && ss.with_ties == .8, "missing results count as misses");

    puts("files");
    detail::file q = temp(), t = temp();
    const uint32_t qh[2] = {2, 3}, th[2] = {2, 1};
    const float qv[6] = {1, 2, 3, 4, 5, 6}, td[2] = {.5f, .25f};
    const uint32_t ti[2] = {7, 9};
    std::fwrite(qh, 4, 2, q.get()), std::fwrite(qv, 4, 6, q.get()), std::fflush(q.get());
    std::fwrite(th, 4, 2, t.get()), std::fwrite(ti, 4, 2, t.get()), std::fwrite(td, 4, 2, t.get()), std::fflush(t.get());
    const std::string qp = "/dev/fd/" + std::to_string(fileno(q.get())), tp = "/dev/fd/" + std::to_string(fileno(t.get()));
    const matrix m = read_fbin(qp);
    const truth tr = read_truth(tp);
    check(m.n == 2 && m.dim == 3 && m.v[5] == 6 && tr.nq == 2 && tr.k == 1 && tr.id[1] == 9 && tr.dist[1] == .25f, ".fbin and .bin read back");
    std::fwrite(qv, 4, 1, q.get()), std::fflush(q.get());
    check(throws([&] { read_fbin(qp); }), "a file longer than its header says is refused");
    printf("%s\n", fails ? "VSEARCH SELFTEST FAILED" : "VSEARCH SELFTEST OK");
    return fails ? 1 : 0;
}

static int run(int argc, char** argv)
{
    if (argc == 2 && !strcmp(argv[1], "--selftest")) return selftest();
    if (argc != 3 || strcmp(argv[1], "repack")) throw std::runtime_error("usage: vsearch_host repack DIM | --selftest");
    const layout l(xmem::u64_in(argv[2], "DIM", 1, PAGE / 4));
    const uint64_t n = repack(stdin, stdout, l);
    if (std::fflush(stdout)) throw std::runtime_error("repack: write failed");
    fprintf(stderr, "%llu vectors, %llu pages of %llu B\n", (unsigned long long) n, (unsigned long long) l.pages(n), (unsigned long long) PAGE);
    return 0;
}

int main(int argc, char** argv) { return xmem::guarded("vsearch_host", run, argc, argv); }
