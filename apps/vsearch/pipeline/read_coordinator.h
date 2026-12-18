#pragma once
#include <chrono>

#include "pipeline/pipeline_worker.h"
#include "read/reader.h"

namespace vsearch {

inline double now_ms()
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// The pipeline's read thread: one batch at a time, into its slot of the reader.
class read_coordinator {
public:
    struct result {
        slotted_reader::read_bytes bytes;
        double elapsed_ms;
    };

    read_coordinator(slotted_reader& reader, CUcontext context)
        : worker_([&reader, context](const request& work) {
            xmem::arbiter::check_cu(cuCtxSetCurrent(context), "bind CUDA context on the read thread");
            const double start = now_ms();
            const auto bytes = reader.read_slot(*work.pages, work.dev_page, work.slot);
            return result{bytes, now_ms() - start};
        }) {}

    void start(batch_ticket ticket, const plan& pages, const uint64_t* dev_page, unsigned slot)
    {
        worker_.start(ticket, {&pages, dev_page, slot});
    }

    bool collect(batch_ticket ticket, result& output) { return worker_.collect(ticket, output); }

    void join() { worker_.join(); }

private:
    struct request {
        const plan* pages = nullptr;
        const uint64_t* dev_page = nullptr;
        unsigned slot = 0;
    };

    pipeline_worker<request, result> worker_;
};

}  // namespace vsearch
