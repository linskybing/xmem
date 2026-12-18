#pragma once
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace vsearch {

enum class batch_stage {
    free, searching, candidates_pending, metadata_pending, planned, reading, vectors, reranking, results
};

struct batch_ticket {
    unsigned slot;
    uint64_t id, generation;
    double arrival;
};

inline uint64_t pipeline_query_block(const batch_ticket& ticket, uint64_t blocks) { return ticket.id % blocks; }

class pipeline_schedule {
public:
    explicit pipeline_schedule(unsigned depth) : depth_(depth)
    {
        if (depth != 1 && depth != 2) throw std::invalid_argument("pipeline depth must be one or two");
    }

    bool has_room() const { return admitted_ - retired_ < depth_; }
    bool empty() const { return admitted_ == retired_; }
    uint64_t next_id() const { return admitted_; }
    uint64_t retired() const { return retired_; }
    uint64_t next_read() const { return read_; }

    batch_ticket admit(double arrival, double now)
    {
        if (!has_room() || now < arrival) throw std::logic_error("pipeline admission before slot or arrival");
        const unsigned slot = unsigned(admitted_ % depth_);
        entry& current = entries_[slot];
        current.ticket = {slot, admitted_++, current.ticket.generation + 1, arrival};
        current.stage = batch_stage::searching;
        return current.ticket;
    }

    batch_ticket ticket(uint64_t id) const
    {
        if (id < retired_ || id >= admitted_) throw std::logic_error("pipeline batch is inactive");
        return entries_[id % depth_].ticket;
    }

    batch_stage stage(uint64_t id) const { return entries_[ticket(id).slot].stage; }

    void advance(const batch_ticket& ticket, batch_stage from)
    {
        if (ticket.slot >= depth_ || ticket.id < retired_ || ticket.id >= admitted_)
            throw std::logic_error("completion for an inactive pipeline slot");
        entry& current = entries_[ticket.slot];
        if (current.ticket.id != ticket.id || current.ticket.generation != ticket.generation || current.stage != from)
            throw std::logic_error("pipeline completion does not match slot generation or stage");
        if (from == batch_stage::free || from == batch_stage::results)
            throw std::logic_error("invalid pipeline transition");
        if (from == batch_stage::planned && ticket.id != read_)
            throw std::logic_error("pipeline read would reuse shared staging");
        if (from == batch_stage::reading) ++read_;
        current.stage = static_cast<batch_stage>(static_cast<unsigned>(from) + 1);
    }

    void retire(const batch_ticket& ticket)
    {
        if (ticket.id != retired_ || stage(retired_) != batch_stage::results ||
            entries_[retired_ % depth_].ticket.generation != ticket.generation ||
            entries_[retired_ % depth_].ticket.slot != ticket.slot)
            throw std::logic_error("pipeline retirement out of order or incomplete");
        entries_[ticket.slot].stage = batch_stage::free;
        ++retired_;
    }

private:
    struct entry {
        batch_ticket ticket{};
        batch_stage stage = batch_stage::free;
    };

    std::array<entry, 2> entries_{};
    unsigned depth_;
    uint64_t admitted_ = 0, retired_ = 0, read_ = 0;
};

template <class Operation>
auto pipeline_operation(const batch_ticket& ticket, const char* name, Operation operation) -> decltype(operation())
{
    try {
        return operation();
    } catch (const std::exception& error) {
        throw std::runtime_error("pipeline batch " + std::to_string(ticket.id) + " generation " +
                                 std::to_string(ticket.generation) + " " + name + ": " + error.what());
    } catch (...) {
        throw std::runtime_error("pipeline batch " + std::to_string(ticket.id) + " " + name + ": unknown exception");
    }
}

// One scheduler is reused across warm-up and measurement so slot generations stay monotonic.
// Callbacks which start work may enqueue it. Readiness callbacks establish the completion barriers.
template <class Backend>
void run_pipeline_phase(pipeline_schedule& schedule, uint64_t end, double origin, double interval, Backend& ops)
{
    const uint64_t first = schedule.next_id();
    while (schedule.retired() < end) {
        bool progressed = false;
        for (uint64_t id = schedule.retired(); id < schedule.next_id(); ++id) {
            const auto ticket = schedule.ticket(id);
            const auto stage = schedule.stage(id);
            bool ready = false;
            switch (stage) {
            case batch_stage::searching:
                ready = pipeline_operation(ticket, "search", [&] { return ops.search_ready(ticket); });
                if (ready) pipeline_operation(ticket, "candidate transfer", [&] { ops.copy_candidates(ticket); });
                break;
            case batch_stage::candidates_pending:
                ready = pipeline_operation(ticket, "candidate transfer", [&] { return ops.candidates_ready(ticket); });
                if (ready) pipeline_operation(ticket, "planning and metadata", [&] { ops.plan(ticket); });
                break;
            case batch_stage::metadata_pending:
                ready = pipeline_operation(ticket, "metadata transfer", [&] { return ops.metadata_ready(ticket); });
                break;
            case batch_stage::reading:
                ready = pipeline_operation(ticket, "read and payload transfer", [&] { return ops.read_ready(ticket); });
                break;
            case batch_stage::reranking:
                ready = pipeline_operation(ticket, "rerank and result transfer", [&] { return ops.results_ready(ticket); });
                break;
            default:
                break;
            }
            if (ready) {
                schedule.advance(ticket, stage);
                progressed = true;
            }
        }
        while (!schedule.empty() && schedule.stage(schedule.retired()) == batch_stage::results) {
            const auto ticket = schedule.ticket(schedule.retired());
            pipeline_operation(ticket, "retirement", [&] { ops.retire(ticket); });
            schedule.retire(ticket);
            progressed = true;
        }

        // Submit rerank for a newly completed payload before dispatching the next read.
        if (schedule.next_read() > schedule.retired()) {
            const uint64_t id = schedule.next_read() - 1;
            if (schedule.stage(id) == batch_stage::vectors) {
                const auto ticket = schedule.ticket(id);
                pipeline_operation(ticket, "rerank launch", [&] { ops.rerank(ticket); });
                schedule.advance(ticket, batch_stage::vectors);
                progressed = true;
            }
        }
        if (schedule.next_read() < schedule.next_id() && schedule.stage(schedule.next_read()) == batch_stage::planned) {
            const auto ticket = schedule.ticket(schedule.next_read());
            schedule.advance(ticket, batch_stage::planned);
            pipeline_operation(ticket, "read dispatch", [&] { ops.read(ticket); });
            progressed = true;
        }

        const double now = ops.now();
        double next = std::numeric_limits<double>::infinity();
        // Let the previous batch reach the reader before preparing the next batch.
        const bool can_prepare = schedule.empty() ||
                                 schedule.stage(schedule.next_id() - 1) >= batch_stage::reading;
        if (schedule.next_id() < end && schedule.has_room() && can_prepare) {
            next = interval > 0 ? origin + double(schedule.next_id() - first) * interval : now;
            if (now >= next) {
                const auto ticket = schedule.admit(next, now);
                pipeline_operation(ticket, "search launch", [&] { ops.search(ticket); });
                progressed = true;
            }
        }
        if (!progressed) ops.wait(next, !schedule.empty());
    }
}

}  // namespace vsearch
