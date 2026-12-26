// Worker threads for shader builds (WWHD_VK_ASYNC_SHADERS). No renderer or Vulkan types here.
//
// A Job owns everything run() reads, or points only at data that no longer changes. The thread that
// submits reads the results after done() or wait(). wait() runs a job that no worker has started yet
// on the calling thread, so waiting never costs more than doing the work directly, whatever is queued.
#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace gfxvk {

struct Job {
    virtual ~Job() = default;
    virtual void run() = 0;  // must not throw
    bool done() const { return state.load(std::memory_order_acquire) == kDone; }
    enum State : int { kQueued, kRunning, kDone };
    std::atomic<int> state{kQueued};
    bool waitedShort = false;  // the submitting thread's: it has had its bounded wait
};

class WorkQueue {
public:
    explicit WorkQueue(unsigned threads) {
        for (unsigned i = 0; i < threads; ++i) workers_.emplace_back([this] { work(); });
    }
    ~WorkQueue() { stop(); }

    // After stop() a job is only run by wait().
    void submit(std::shared_ptr<Job> job) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stopping_) return;
            queue_.push_back(std::move(job));
        }
        wake_.notify_one();
    }

    void wait(Job& job) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (job.state.load() == Job::kQueued) {
            // claimed here: the worker that pops it later skips it
            job.state.store(Job::kRunning);
            lock.unlock();
            job.run();
            lock.lock();
            job.state.store(Job::kDone, std::memory_order_release);
            finished_.notify_all();
        } else
            finished_.wait(lock, [&] { return job.done(); });
    }

    // Waits up to `limit` for a worker to finish the job, moving it to the front of the queue if none
    // has started it. Never runs it on this thread. True if done.
    bool wait_for(Job& job, std::chrono::nanoseconds limit) {
        std::unique_lock<std::mutex> lock(mutex_);
        for (auto it = queue_.begin(); it != queue_.end(); ++it)
            if (it->get() == &job) {
                auto urgent = std::move(*it);
                queue_.erase(it);
                queue_.push_front(std::move(urgent));
                break;
            }
        return finished_.wait_for(lock, limit, [&] { return job.done(); });
    }

    // Drops the queued jobs and joins the workers once their current job ends. Returns the number
    // dropped. Safe to call twice.
    size_t stop() {
        size_t dropped = 0;
        std::vector<std::thread> joining;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
            for (const auto& job : queue_) dropped += job->state.load() == Job::kQueued;
            queue_.clear();
            joining.swap(workers_);
        }
        wake_.notify_all();
        for (auto& worker : joining) worker.join();
        return dropped;
    }

    size_t queued() {
        std::lock_guard<std::mutex> lock(mutex_);
        return queue_.size();
    }

private:
    void work() {
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            wake_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
            if (stopping_) return;
            auto job = std::move(queue_.front());
            queue_.pop_front();
            if (job->state.load() != Job::kQueued) continue;
            job->state.store(Job::kRunning);
            lock.unlock();
            job->run();
            lock.lock();
            job->state.store(Job::kDone, std::memory_order_release);
            finished_.notify_all();
        }
    }

    std::mutex mutex_;
    std::condition_variable wake_, finished_;
    std::deque<std::shared_ptr<Job>> queue_;
    std::vector<std::thread> workers_;
    bool stopping_ = false;
};

}  // namespace gfxvk
