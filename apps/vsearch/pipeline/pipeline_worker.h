#pragma once
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>

#include "pipeline/pipeline_schedule.h"

namespace vsearch {

template <class Request, class Result>
class pipeline_worker {
public:
    using operation = std::function<Result(const Request&)>;
    static_assert(std::is_nothrow_default_constructible<Result>::value &&
                  std::is_nothrow_copy_assignable<Result>::value, "worker result publication must not throw");

    explicit pipeline_worker(operation execute)
        : execute_(std::move(execute)), thread_([this] { work(); }) {}

    ~pipeline_worker() { join(); }

    void join()
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        changed_.notify_one();
        if (thread_.joinable()) thread_.join();
    }

    void start(batch_ticket ticket, Request request)
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (state_ != state::idle || stopping_) throw std::logic_error("pipeline worker is busy or stopped");
            ticket_ = ticket;
            request_ = std::move(request);
            state_ = state::queued;
        }
        changed_.notify_one();
    }

    bool collect(batch_ticket ticket, Result& output)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (state_ == state::idle || ticket.slot != ticket_.slot ||
            ticket.id != ticket_.id || ticket.generation != ticket_.generation)
            throw std::logic_error("pipeline worker completion has the wrong slot generation");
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

            Result output{};
            std::exception_ptr error;
            try {
                output = execute_(request_);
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

    operation execute_;
    std::mutex mutex_;
    std::condition_variable changed_;
    state state_ = state::idle;
    bool stopping_ = false;
    batch_ticket ticket_{};
    Request request_{};
    Result result_{};
    std::exception_ptr error_;
    std::thread thread_;
};

}  // namespace vsearch
