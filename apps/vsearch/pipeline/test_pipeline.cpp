#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <future>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "pipeline/pipeline_schedule.h"
#include "pipeline/pipeline_worker.h"

using namespace vsearch;

static void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

template <class Operation>
static void expect_error(Operation operation, const std::string& message)
{
    try {
        operation();
    } catch (const std::exception& error) {
        if (std::string(error.what()).find(message) != std::string::npos) return;
        throw;
    }
    throw std::runtime_error("expected error: " + message);
}

enum class step {
    none, search_launch, search, candidate_launch, candidate_done, plan, metadata,
    read_launch, read, short_read, payload, rerank_launch, rerank, result, retirement
};

class mock_backend {
public:
    struct slot {
        uint64_t id = 0, generation = 0, block = 0, payload = 0, result = 0, bytes = 0;
        bool occupied = false, reranking = false, search_done = false, candidates_done = false;
        bool metadata_done = false, ssd_done = false, payload_done = false, kernel_done = false;
        double search_at = 0, candidates_at = 0, metadata_at = 0, ssd_at = 0, payload_at = 0;
        double kernel_at = 0, result_at = 0;
    };

    std::array<slot, 2> slots{};
    std::vector<batch_ticket> admitted, retired;
    std::vector<double> starts, completions, retires;
    double clock = 0;
    double read_delay = 6, h2d_delay = 4;
    unsigned max_live = 0, blocks = 3;
    bool staging_in_use = false, searched_during_read = false, read_during_rerank = false;
    bool completed_out_of_order = false;
    uint64_t fail_id = 0;
    step failure = step::none;
    uint64_t slow_id = 0;

    double now() const { return clock; }

    void wait(double next, bool pending)
    {
        require(clock < 100000, "scheduler failed to make progress");
        if (pending) ++clock;
        else {
            require(next > clock && next < 100000, "idle scheduler lost its next arrival");
            clock = next;
        }
    }

    void search(batch_ticket t)
    {
        auto& s = slots.at(t.slot);
        require(!s.occupied && t.generation == s.generation + 1, "search would overwrite a live or stale slot");
        require(clock >= t.arrival, "batch started before arrival");
        searched_during_read |= staging_in_use;
        s = {};
        s.occupied = true;
        s.id = t.id;
        s.generation = t.generation;
        s.block = pipeline_query_block(t, blocks);
        s.search_at = clock + 2;
        admitted.push_back(t);
        starts.push_back(clock);
        max_live = std::max(max_live, unsigned(slots[0].occupied) + unsigned(slots[1].occupied));
        inject(t, step::search_launch);
    }

    bool search_ready(batch_ticket t)
    {
        auto& s = lookup(t);
        if (clock < s.search_at) return false;
        inject(t, step::search);
        return s.search_done = true;
    }

    void copy_candidates(batch_ticket t)
    {
        auto& s = lookup(t);
        require(s.search_done, "candidate transfer preceded FAISS completion");
        inject(t, step::candidate_launch);
        s.candidates_at = clock + 1 + t.id % 2;
    }

    bool candidates_ready(batch_ticket t)
    {
        auto& s = lookup(t);
        if (clock < s.candidates_at) return false;
        inject(t, step::candidate_done);
        return s.candidates_done = true;
    }

    void plan(batch_ticket t)
    {
        auto& s = lookup(t);
        require(s.candidates_done, "planning preceded candidate transfer");
        inject(t, step::plan);
        s.metadata_at = clock + 2;
    }

    bool metadata_ready(batch_ticket t)
    {
        auto& s = lookup(t);
        if (clock < s.metadata_at) return false;
        inject(t, step::metadata);
        return s.metadata_done = true;
    }

    void read(batch_ticket t)
    {
        auto& s = lookup(t);
        require(!staging_in_use && s.metadata_done, "read reused active staging or preceded metadata");
        read_during_rerank |= slots[0].reranking || slots[1].reranking;
        staging_in_use = true;
        s.ssd_at = clock + read_delay + t.id % 3;
        s.payload_at = s.ssd_at + h2d_delay;
        inject(t, step::read_launch);
    }

    bool read_ready(batch_ticket t)
    {
        auto& s = lookup(t);
        if (clock < s.ssd_at) return false;
        if (!s.ssd_done) {
            inject(t, step::read);
            inject(t, step::short_read);
            s.ssd_done = true;
        }
        if (clock < s.payload_at) {
            require(staging_in_use, "SSD completion prematurely released H2D source");
            return false;
        }
        inject(t, step::payload);
        s.payload = 79 + t.id;
        s.bytes = 4096 * (1 + t.id % 11);
        require(staging_in_use, "transfer lost staging lease");
        staging_in_use = false;
        return s.payload_done = true;
    }

    void rerank(batch_ticket t)
    {
        auto& s = lookup(t);
        require(s.metadata_done && s.payload_done && s.payload == 79 + t.id, "rerank prerequisites or payload are wrong");
        inject(t, step::rerank_launch);
        s.reranking = true;
        s.kernel_at = clock + (t.id == slow_id ? 35 : 5);
        s.result_at = s.kernel_at + 4;
    }

    bool results_ready(batch_ticket t)
    {
        auto& s = lookup(t);
        require(s.reranking, "result collection preceded rerank dispatch");
        if (clock < s.kernel_at) return false;
        if (!s.kernel_done) {
            inject(t, step::rerank);
            s.kernel_done = true;
        }
        if (clock < s.result_at) return false;
        inject(t, step::result);
        s.result = s.payload * 13 + s.block;
        s.reranking = false;
        completed_out_of_order |= t.id != retired.size();
        return true;
    }

    void retire(batch_ticket t)
    {
        auto& s = lookup(t);
        require(t.id == retired.size() && s.kernel_done && !s.reranking, "results retired early or out of order");
        require(s.block == t.id % blocks && s.result == (79 + t.id) * 13 + s.block, "wrong query block or result");
        require(s.payload == 79 + t.id && s.bytes == 4096 * (1 + t.id % 11), "slot reuse changed bytes or final payload");
        inject(t, step::retirement);
        retired.push_back(t);
        completions.push_back(s.result_at);
        retires.push_back(clock);
        s.occupied = false;
    }

private:
    slot& lookup(batch_ticket t)
    {
        auto& s = slots.at(t.slot);
        require(s.occupied && s.id == t.id && s.generation == t.generation, "stale slot argument");
        return s;
    }

    void inject(batch_ticket t, step current) const
    {
        if (t.id == fail_id && current == failure)
            throw std::runtime_error(current == step::short_read ? "injected short read" : "injected failure");
    }
};

static void scheduling_matrix()
{
    unsigned cases = 0;
    for (unsigned depth : {1u, 2u}) {
        for (uint64_t warm : {0u, 1u, 4u}) {
            for (uint64_t measured : {1u, 2u, 3u, 7u, 48u, 65u}) {
                for (double interval : {0., 1., 70.}) {
                    pipeline_schedule scheduler(depth);
                    mock_backend backend;
                    run_pipeline_phase(scheduler, warm, 0, 0, backend);
                    require(backend.retired.size() == warm && scheduler.empty() && !backend.staging_in_use,
                            "warm-up was not drained before measurement");
                    const double origin = backend.now();
                    run_pipeline_phase(scheduler, warm + measured, origin, interval, backend);
                    require(backend.retired.size() == warm + measured && scheduler.empty() && !backend.staging_in_use,
                            "run dropped a batch or failed to drain");
                    require(backend.max_live <= depth, "depth exceeded");
                    const uint64_t final = warm + measured - 1;
                    require(backend.slots[final % depth].payload == 79 + final,
                            "final verification cannot access its device destination");
                    for (uint64_t id = warm; id <= final; ++id) {
                        const auto& t = backend.retired.at(id);
                        require(t.generation == id / depth + 1 && backend.completions[id] <= backend.retires[id],
                                "generation or result completion was wrong");
                        if (interval > 0) {
                            require(t.arrival == origin + (id - warm) * interval && backend.starts[id] >= t.arrival,
                                    "open-loop intended arrival or start was wrong");
                        } else {
                            require(t.arrival == backend.starts[id], "closed-loop arrival did not follow admission");
                        }
                    }
                    if (interval == 70 && measured >= 2)
                        require(backend.retires[warm] < backend.starts[warm + 1], "future arrival blocked completion processing");
                    ++cases;
                }
            }
        }
    }
    printf("PASS %u scheduler matrix cases\n", cases);
}

static void overlap_and_backpressure()
{
    pipeline_schedule scheduler(2);
    mock_backend backend;
    run_pipeline_phase(scheduler, 7, 0, 1, backend);
    require(backend.max_live == 2 && backend.searched_during_read && backend.read_during_rerank,
            "scheduler did not exercise both opportunities for overlap");
    require(backend.completed_out_of_order && backend.retires[0] == backend.retires[1],
            "out-of-order completion did not exercise ordered retirement");
    require(backend.starts[2] > backend.admitted[2].arrival && backend.starts[2] >= backend.retires[0],
            "backpressure was not charged to intended arrival");
    puts("PASS overlap, out-of-order completion and backpressure");
}

static void stale_and_invalid_transitions()
{
    pipeline_schedule scheduler(2);
    expect_error([&] { scheduler.admit(2, 1); }, "admission");
    expect_error([] { pipeline_schedule invalid(3); }, "depth");
    auto first = scheduler.admit(0, 0);
    auto second = scheduler.admit(0, 0);
    expect_error([&] { scheduler.admit(0, 0); }, "admission");
    expect_error([&] { scheduler.advance(first, batch_stage::reading); }, "stage");
    expect_error([&] { scheduler.retire(second); }, "retirement");
    for (const auto t : {first, second}) {
        for (const auto from : {batch_stage::searching, batch_stage::candidates_pending, batch_stage::metadata_pending})
            scheduler.advance(t, from);
    }
    scheduler.advance(first, batch_stage::planned);
    expect_error([&] { scheduler.advance(second, batch_stage::planned); }, "shared staging");
    for (const auto from : {batch_stage::reading, batch_stage::vectors, batch_stage::reranking})
        scheduler.advance(first, from);
    scheduler.retire(first);
    const auto third = scheduler.admit(2, 2);
    require(third.slot == first.slot && third.generation == first.generation + 1, "slot did not rotate its generation");
    expect_error([&] { scheduler.advance(first, batch_stage::searching); }, "inactive");
    auto stale = third;
    stale.generation = first.generation;
    expect_error([&] { scheduler.advance(stale, batch_stage::searching); }, "generation");
    puts("PASS invalid transitions, stale generations and staging ownership");
}

static void failures()
{
    const std::pair<step, const char*> scenarios[] = {
        {step::search_launch, "search launch"}, {step::search, "search"},
        {step::candidate_launch, "candidate transfer"}, {step::candidate_done, "candidate transfer"},
        {step::plan, "planning and metadata"}, {step::metadata, "metadata transfer"},
        {step::read_launch, "read dispatch"}, {step::read, "read and payload transfer"},
        {step::short_read, "injected short read"}, {step::payload, "read and payload transfer"},
        {step::rerank_launch, "rerank launch"}, {step::rerank, "rerank and result transfer"},
        {step::result, "rerank and result transfer"}, {step::retirement, "retirement"},
    };
    unsigned cases = 0;
    for (const auto scenario : scenarios) {
        for (uint64_t failing : {0u, 1u, 4u}) {
            pipeline_schedule scheduler(2);
            mock_backend backend;
            backend.fail_id = failing;
            backend.failure = scenario.first;
            expect_error([&] { run_pipeline_phase(scheduler, 5, 0, 0, backend); }, scenario.second);
            require(backend.retired.size() <= failing && scheduler.retired() == backend.retired.size(),
                    "partial batch retired successfully");
            const auto ticket = scheduler.ticket(failing);
            require(backend.slots[ticket.slot].occupied &&
                    backend.slots[ticket.slot].generation == ticket.generation, "failed slot was recycled");
            if (failing == 1 && scenario.first == step::search_launch)
                require(backend.staging_in_use, "failure did not exercise another slot with live I/O");
            ++cases;
        }
    }
    pipeline_schedule scheduler(2);
    mock_backend backend;
    run_pipeline_phase(scheduler, 3, 0, 0, backend);
    backend.fail_id = 3;
    backend.failure = step::result;
    expect_error([&] { run_pipeline_phase(scheduler, 4, backend.now(), 1, backend); }, "pipeline batch 3 generation 2");
    require(scheduler.retired() == 3, "warm-up failure boundary corrupted measured count");
    printf("PASS %u injected scheduler failures and warm-up boundary\n", cases);
}

static void worker_tests()
{
    std::promise<void> started, release;
    auto unblocked = release.get_future();
    pipeline_worker<int, int> worker([&](const int& value) {
        if (value == 11) {
            started.set_value();
            unblocked.wait();
            return value * 2;
        }
        throw std::runtime_error("injected worker failure");
    });

    const batch_ticket first{0, 0, 1, 0}, second{0, 2, 2, 0};
    worker.start(first, 11);
    auto signal = started.get_future();
    const auto status = signal.wait_for(std::chrono::seconds(2));
    int output = 0;
    bool premature = false, busy = false;
    if (status == std::future_status::ready) {
        try { worker.start(second, 22); } catch (const std::logic_error&) { busy = true; }
        premature = worker.collect(first, output);
    }
    release.set_value();
    require(status == std::future_status::ready && busy && !premature, "worker reused an active request");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!worker.collect(first, output)) {
        require(std::chrono::steady_clock::now() < deadline, "worker did not publish completion");
        std::this_thread::yield();
    }
    require(output == 22, "worker returned the wrong result");
    expect_error([&] { worker.collect(first, output); }, "wrong slot generation");
    worker.start(second, 22);
    expect_error([&] { worker.collect(first, output); }, "wrong slot generation");
    worker.join();
    expect_error([&] { worker.collect(second, output); }, "injected worker failure");
    expect_error([&] { worker.start(first, 11); }, "stopped");

    std::atomic<int> finished{0};
    {
        pipeline_worker<int, int> draining([&](const int& value) { finished = value; return value; });
        draining.start(first, 27);
    }
    require(finished == 27, "worker destructor discarded queued I/O");
    puts("PASS worker completion, exception publication, stale ticket and shutdown");
}

int main()
{
    try {
        scheduling_matrix();
        overlap_and_backpressure();
        stale_and_invalid_transitions();
        failures();
        worker_tests();
    } catch (const std::exception& error) {
        fprintf(stderr, "FAIL %s\n", error.what());
        return 1;
    }
}
