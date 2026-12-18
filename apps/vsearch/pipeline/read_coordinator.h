#pragma once
#include <chrono>

#include "pipeline/pipeline_worker.h"
#include "read/read_uring.h"

namespace vsearch {

inline double now_ms()
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

class uring_coordinator {
public:
    struct result {
        uring_reader::read_bytes bytes;
        double elapsed_ms;
    };

    uring_coordinator(uring_reader& reader, CUcontext context)
        : worker_([&reader, context](const request& work) {
            xmem::arbiter::check_cu(cuCtxSetCurrent(context), "bind CUDA context on uring coordinator");
            const double start = now_ms();
            const auto bytes = reader.read_into(*work.pages, work.destination);
            return result{bytes, now_ms() - start};
        }) {}

    void start(batch_ticket ticket, const plan& pages, char* destination)
    {
        worker_.start(ticket, {&pages, destination});
    }

    bool collect(batch_ticket ticket, result& output) { return worker_.collect(ticket, output); }

    void join() { worker_.join(); }

private:
    struct request {
        const plan* pages = nullptr;
        char* destination = nullptr;
    };

    pipeline_worker<request, result> worker_;
};

}  // namespace vsearch
