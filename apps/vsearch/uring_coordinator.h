#pragma once
#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>

#include "pipeline_schedule.h"
#include "read_uring.h"

namespace vsearch {

inline double now_ms()
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

class uring_coordinator {
public:
    struct result {
        uring_reader::read_bytes bytes{};
        double elapsed_ms = 0;
    };

    uring_coordinator(uring_reader& reader, CUcontext context)
        : reader_(reader), context_(context), thread_([this] { work(); }) {}

    ~uring_coordinator() { join(); }

    void join()
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        changed_.notify_one();
        if (thread_.joinable()) thread_.join();
    }

    void start(batch_ticket ticket, const plan& pages, char* destination)
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (state_ != state::idle || stopping_) throw std::logic_error("uring coordinator is busy or stopped");
            ticket_ = ticket;
            pages_ = &pages;
            destination_ = destination;
            state_ = state::queued;
        }
        changed_.notify_one();
    }

    bool collect(batch_ticket ticket, result& output)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (ticket.slot != ticket_.slot || ticket.id != ticket_.id || ticket.generation != ticket_.generation)
            throw std::logic_error("uring completion has the wrong slot generation");
        if (state_ != state::done) return false;
        if (error_) std::rethrow_exception(error_);
        output = result_;
        state_ = state::idle;
        return true;
    }

private:
    enum class state { idle, queued, running, done };

    void work()
    {
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(mutex_);
                changed_.wait(lock, [&] { return stopping_ || state_ == state::queued; });
                if (state_ != state::queued) return;
                state_ = state::running;
            }

            result output;
            std::exception_ptr error;
            try {
                xmem::arbiter::check_cu(cuCtxSetCurrent(context_), "bind CUDA context on uring coordinator");
                const double start = now_ms();
                output.bytes = reader_.read_into(*pages_, destination_);
                output.elapsed_ms = now_ms() - start;
            } catch (...) {
                error = std::current_exception();
            }

            {
                std::lock_guard<std::mutex> lock(mutex_);
                result_ = output;
                error_ = error;
                state_ = state::done;
            }
        }
    }

    uring_reader& reader_;
    CUcontext context_;
    std::mutex mutex_;
    std::condition_variable changed_;
    state state_ = state::idle;
    bool stopping_ = false;
    batch_ticket ticket_{};
    const plan* pages_ = nullptr;
    char* destination_ = nullptr;
    result result_;
    std::exception_ptr error_;
    std::thread thread_;
};

}  // namespace vsearch
