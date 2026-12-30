// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

// Persistent A78/A55 worker pool for AttnCoreNode.
#include "attn_worker_pool.h"

#include "kernel_neon_attn.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <sched.h>
#include <unistd.h>
#endif

namespace ggml_adla::graph {

namespace {

bool detect_cpus(std::vector<int> &cpus, std::vector<uint8_t> &is_big)
{
#if defined(__aarch64__) && defined(__ARM_NEON)
    const long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n <= 0 || n > 64) return false;
    long freq[64] = {0};
    long best = 0;
    int have = 0;
    for (long i = 0; i < n; i++) {
        char path[96];
        snprintf(path, sizeof(path),
                 "/sys/devices/system/cpu/cpu%ld/cpufreq/cpuinfo_max_freq", i);
        FILE *f = fopen(path, "r");
        long v = 0;
        if (f) {
            if (fscanf(f, "%ld", &v) != 1) v = 0;
            fclose(f);
        }
        if (v <= 0) continue;
        freq[i] = v;
        have++;
        if (v > best) best = v;
    }
    if (have < 2 || best <= 0) return false;
    // Keep the big workers first: the scheduler indexes 0..n_big-1 as big.
    for (long i = 0; i < n; i++) {
        if (freq[i] == best) {
            cpus.push_back((int) i);
            is_big.push_back(1);
        }
    }
    for (long i = 0; i < n; i++) {
        if (freq[i] > 0 && freq[i] != best) {
            cpus.push_back((int) i);
            is_big.push_back(0);
        }
    }
    return !cpus.empty();
#else
    (void) cpus;
    (void) is_big;
    return false;
#endif
}

void pin_worker(int cpu)
{
#if defined(__aarch64__) && defined(__ARM_NEON)
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    sched_setaffinity(0, sizeof(set), &set);
#else
    (void) cpu;
#endif
}

}  // namespace

struct AttnWorkerPool::Impl {
    std::mutex run_mutex;
    std::mutex m;
    std::condition_variable cv_big;
    std::condition_variable cv_little;
    std::condition_variable cv_main;
    std::vector<std::thread> threads;
    std::vector<int> cpus;
    std::vector<uint8_t> is_big;
    int n_big = 0;
    int n_workers = 0;
    int refs = 0;
    bool started = false;
    bool stop = false;
    std::atomic<bool> active_flag{false};
    std::atomic<int> workers{0};
    std::atomic<int> big_workers{0};

    uint64_t gen = 0;
    const std::vector<AttnWorkerTask> *tasks = nullptr;
    std::vector<std::vector<int>> lists;
    int ack = 0;
    int ack_need = 0;
    int completed = 0;
    int n_tasks = 0;

    void worker_loop(int id) {
        pin_worker(cpus[(size_t) id]);
        adla_attn_set_worker(1);
        uint64_t seen = 0;
        for (;;) {
            std::vector<int> list;
            {
                std::unique_lock<std::mutex> lk(m);
                std::condition_variable &cv = is_big[(size_t) id] ? cv_big : cv_little;
                cv.wait(lk, [&] { return stop || gen != seen; });
                if (stop) break;
                seen = gen;
                list = lists[(size_t) id];
                ack++;
                cv.notify_all();
                cv_main.notify_all();
            }
            for (int idx : list) {
                try {
                    tasks->at((size_t) idx).fn(id);
                } catch (...) {
                }
            }
            if (!list.empty()) {
                std::lock_guard<std::mutex> lk(m);
                completed += (int) list.size();
                if (completed >= n_tasks) cv_main.notify_all();
            }
        }
    }

    bool start_locked() {
        if (started) return true;
        std::vector<int> c;
        std::vector<uint8_t> b;
        if (!detect_cpus(c, b)) return false;
        cpus = std::move(c);
        is_big = std::move(b);
        n_workers = (int) cpus.size();
        n_big = 0;
        for (uint8_t v : is_big) n_big += v ? 1 : 0;
        if (n_workers <= 0 || n_big <= 1) return false;
        stop = false;
        gen = 0;
        lists.assign((size_t) n_workers, {});
        threads.clear();
        threads.reserve((size_t) n_workers);
        try {
            for (int i = 0; i < n_workers; i++) {
                threads.emplace_back([this, i] { worker_loop(i); });
            }
        } catch (...) {
            stop = true;
            gen++;
            cv_big.notify_all();
            cv_little.notify_all();
            for (auto &t : threads) {
                if (t.joinable()) t.join();
            }
            threads.clear();
            return false;
        }
        started = true;
        active_flag.store(true, std::memory_order_release);
        workers.store(n_workers, std::memory_order_release);
        big_workers.store(n_big, std::memory_order_release);
        return true;
    }

    void stop_and_join() {
        std::vector<std::thread> join_list;
        {
            std::lock_guard<std::mutex> lk(m);
            if (!started) return;
            stop = true;
            gen++;
            cv_big.notify_all();
            cv_little.notify_all();
            join_list.swap(threads);
            started = false;
            active_flag.store(false, std::memory_order_release);
        }
        for (auto &t : join_list) {
            if (t.joinable()) t.join();
        }
        std::lock_guard<std::mutex> lk(m);
        stop = false;
        gen = 0;
        lists.clear();
        tasks = nullptr;
        ack = ack_need = completed = n_tasks = 0;
    }
};

AttnWorkerPool &AttnWorkerPool::instance()
{
    // Deliberately leaked: the pool is constructed after the Graph singleton, so
    // a static destructor would run before Graph destroys its AttnCore nodes and
    // their release() would touch a destroyed pool. Normal Reset/destructor
    // paths drop the count to zero and stop the threads; process exit handles
    // the rest.
    static AttnWorkerPool *pool = new AttnWorkerPool();
    return *pool;
}

AttnWorkerPool::AttnWorkerPool() : impl_(new Impl()) {}

AttnWorkerPool::~AttnWorkerPool()
{
    std::lock_guard<std::mutex> rg(impl_->run_mutex);
    impl_->stop_and_join();
}

bool AttnWorkerPool::acquire()
{
    std::lock_guard<std::mutex> rg(impl_->run_mutex);
    std::lock_guard<std::mutex> lk(impl_->m);
    if (impl_->refs == 0) {
        if (!impl_->start_locked()) return false;
    }
    impl_->refs++;
    return true;
}

void AttnWorkerPool::release()
{
    std::lock_guard<std::mutex> rg(impl_->run_mutex);
    {
        std::lock_guard<std::mutex> lk(impl_->m);
        if (impl_->refs <= 0) return;
        impl_->refs--;
        if (impl_->refs > 0) return;
    }
    impl_->stop_and_join();
}

bool AttnWorkerPool::active() const
{
    return impl_->active_flag.load(std::memory_order_acquire);
}

int AttnWorkerPool::worker_count() const
{
    return impl_->workers.load(std::memory_order_acquire);
}

int AttnWorkerPool::big_worker_count() const
{
    return impl_->big_workers.load(std::memory_order_acquire);
}

bool AttnWorkerPool::run(const std::vector<AttnWorkerTask> &tasks, double big_share,
                         bool big_only)
{
    if (tasks.empty()) return true;
    if (!active()) return false;
    if (big_share < 0.0) big_share = 0.0;
    if (big_share > 1.0) big_share = 1.0;

    std::lock_guard<std::mutex> rg(impl_->run_mutex);
    std::unique_lock<std::mutex> lk(impl_->m);
    if (!impl_->started || impl_->stop) return false;
    const int nw = impl_->n_workers;
    const int nb = impl_->n_big;
    const int nl = nw - nb;
    if (nb <= 0 || nw <= 0) return false;
    if (big_only && nb <= 0) return false;

    double total = 0.0;
    for (const auto &t : tasks) total += std::max(1e-9, t.cost);
    std::vector<double> target((size_t) nw, 0.0);
    if (big_only) {
        for (int w = 0; w < nb; w++) target[w] = total / (double) nb;
    } else {
        const double big_total = total * big_share;
        const double lit_total = total - big_total;
        for (int w = 0; w < nb; w++) target[w] = nb > 0 ? big_total / (double) nb : 0.0;
        for (int w = nb; w < nw; w++) target[w] = nl > 0 ? lit_total / (double) nl : 0.0;
    }
    bool any_target = false;
    for (int w = 0; w < nw; w++) any_target = any_target || target[w] > 0.0;
    if (!any_target) return false;

    std::vector<int> order(tasks.size());
    for (size_t i = 0; i < order.size(); i++) order[i] = (int) i;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return tasks[(size_t) a].cost > tasks[(size_t) b].cost;
    });
    impl_->lists.assign((size_t) nw, {});
    std::vector<double> load((size_t) nw, 0.0);
    for (int idx : order) {
        const double cost = std::max(1e-9, tasks[(size_t) idx].cost);
        int best = -1;
        double best_ratio = 1e300;
        for (int w = 0; w < nw; w++) {
            if (target[w] <= 0.0) continue;
            const double ratio = (load[w] + cost) / target[w];
            if (ratio < best_ratio) {
                best_ratio = ratio;
                best = w;
            }
        }
        if (best < 0) return false;
        impl_->lists[(size_t) best].push_back(idx);
        load[best] += cost;
    }

    bool use_big = false, use_little = false;
    for (int w = 0; w < nw; w++) {
        if (target[(size_t) w] <= 0.0) continue;
        if (impl_->is_big[(size_t) w]) use_big = true;
        else use_little = true;
    }
    impl_->tasks = &tasks;
    impl_->n_tasks = (int) tasks.size();
    impl_->ack = 0;
    impl_->ack_need = (use_big ? nb : 0) + (use_little ? nl : 0);
    impl_->completed = 0;
    impl_->gen++;
    if (use_big) impl_->cv_big.notify_all();
    if (use_little) impl_->cv_little.notify_all();
    impl_->cv_main.wait(lk, [&] {
        return impl_->ack >= impl_->ack_need && impl_->completed >= impl_->n_tasks;
    });
    impl_->tasks = nullptr;
    return true;
}

}  // namespace ggml_adla::graph
