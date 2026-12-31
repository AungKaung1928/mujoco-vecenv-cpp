// The threaded layer must be invisible: the same numbers at any thread count,
// and the same numbers as N environments stepped one after another.
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <vector>

#include <dlfcn.h>
#include <pthread.h>

#include "doctest.h"
#include "helpers.hpp"
#include "vecenv/vecenv.hpp"

using namespace vecenv;

namespace {
struct Trace {
    std::vector<float> obs, term;
    std::vector<double> rew;
    std::vector<std::uint8_t> done;
};

Trace run(VecEnv& v, int steps, std::uint64_t seed) {
    const int n = v.num_envs();
    PCG64 r(seed);
    std::vector<double> a(static_cast<std::size_t>(n) * kNAct);
    Trace t;
    v.reset();
    for (int k = 0; k < steps; ++k) {
        for (auto& x : a) x = r.uniform(-1.0, 1.0);
        v.step(a.data());
        t.obs.insert(t.obs.end(), v.obs(), v.obs() + static_cast<std::size_t>(n) * kObsDim);
        t.rew.insert(t.rew.end(), v.rewards(), v.rewards() + n);
        t.done.insert(t.done.end(), v.dones(), v.dones() + n);
        for (int i = 0; i < n; ++i)
            if (v.dones()[i]) t.term.insert(t.term.end(), v.terminal_obs() + static_cast<std::size_t>(i) * kObsDim,
                                            v.terminal_obs() + static_cast<std::size_t>(i + 1) * kObsDim);
    }
    return t;
}
}  // namespace

TEST_CASE("1, 2 and 4 threads produce identical observations, rewards, dones and terminal observations") {
    const auto c = th::cfg();
    VecEnv v1(c, 4, 100, 1), v2(c, 4, 100, 2), v4(c, 4, 100, 4);
    const auto t1 = run(v1, 300, 9), t2 = run(v2, 300, 9), t4 = run(v4, 300, 9);
    CHECK(t1.obs == t2.obs);
    CHECK(t2.obs == t4.obs);
    CHECK(t1.rew == t4.rew);
    CHECK(t1.done == t4.done);
    CHECK(t1.term == t4.term);
    CHECK(!t1.term.empty());          // 300 steps crossed an episode boundary
    CHECK(v1.num_threads() == 1);
    CHECK(v4.num_threads() == 4);
}

TEST_CASE("8 envs on 8 threads equal 8 envs on 1 thread, autoreset included") {
    // The full pool: one env per thread, more threads than a 4-core CI runner has cores.
    const auto c = th::cfg();
    VecEnv v1(c, 8, 100, 1), v8(c, 8, 100, 8);
    const auto t1 = run(v1, 260, 9), t8 = run(v8, 260, 9);
    CHECK(t1.obs == t8.obs);
    CHECK(t1.rew == t8.rew);
    CHECK(t1.done == t8.done);
    CHECK(t1.term == t8.term);
    CHECK(t1.term.size() == 8 * static_cast<std::size_t>(kObsDim));   // each env ended once
    CHECK(v8.num_threads() == 8);
}

TEST_CASE("N threaded envs reproduce N sequential envs seeded seed+i, autoreset included") {
    const auto c = th::cfg();
    const int n = 3, steps = 260;
    VecEnv v(c, n, 100, 3);
    const auto tv = run(v, steps, 21);

    std::vector<Env> seq;
    seq.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) seq.emplace_back(c, th::proto(), 100 + static_cast<std::uint64_t>(i));
    for (auto& e : seq) e.reset();
    PCG64 r(21);
    std::vector<double> a(static_cast<std::size_t>(n) * kNAct);
    Trace ts;
    for (int k = 0; k < steps; ++k) {
        for (auto& x : a) x = r.uniform(-1.0, 1.0);
        for (int i = 0; i < n; ++i) {
            float o[kObsDim];
            StepInfo info;
            Env& e = seq[static_cast<std::size_t>(i)];
            e.step(a.data() + static_cast<std::size_t>(i) * kNAct, o, &info);
            ts.rew.push_back(info.reward);
            ts.done.push_back(e.done() ? 1 : 0);
            if (e.done()) {
                ts.term.insert(ts.term.end(), o, o + kObsDim);
                e.reset();
                e.observe(o);
            }
            ts.obs.insert(ts.obs.end(), o, o + kObsDim);
        }
    }
    CHECK(tv.obs == ts.obs);
    CHECK(tv.rew == ts.rew);
    CHECK(tv.done == ts.done);
    CHECK(tv.term == ts.term);
}

TEST_CASE("thread budget: more than 8 threads is refused unless overcommit is explicit; 0 means one per env, capped") {
    const auto c = th::cfg();
    CHECK_THROWS_AS(VecEnv(c, 9, 0, 9), std::invalid_argument);
    VecEnv v(c, 9, 0, 0);
    CHECK(v.num_threads() == 8);
    CHECK(v.num_envs() == 9);
    VecEnv w(c, 2, 0, 0);
    CHECK(w.num_threads() == 2);
    // more threads than envs: capped to one per env before the budget check, so 9 for 3 envs is accepted
    VecEnv x(c, 3, 0, 9);
    CHECK(x.num_threads() == 3);
}

TEST_CASE("reset clears the dones and rewards left by the last step") {
    const auto c = th::cfg();
    VecEnv v(c, 4, 100, 2);
    v.reset();
    PCG64 r(9);
    std::vector<double> a(4 * kNAct);
    bool any_done = false;
    for (int k = 0; k < 300 && !any_done; ++k) {
        for (auto& x : a) x = r.uniform(-1.0, 1.0);
        v.step(a.data());
        for (int i = 0; i < 4; ++i) any_done = any_done || v.dones()[i] != 0;
    }
    REQUIRE(any_done);                // same seeds and actions as the parity test, which crosses an episode end in 300 steps
    v.reset();
    for (int i = 0; i < 4; ++i) {
        CHECK(v.dones()[i] == 0);
        CHECK(v.rewards()[i] == 0.0);
    }
}

TEST_CASE("close is idempotent and stepping a closed VecEnv throws") {
    const auto c = th::cfg();
    VecEnv v(c, 2, 0, 2);
    v.reset();
    v.close();
    v.close();
    std::vector<double> a(2 * kNAct, 0.0);
    CHECK_THROWS_AS(v.step(a.data()), std::runtime_error);
}

TEST_CASE("close from another thread lets the running step finish, and the next step throws") {
    // Python can do this: step() releases the GIL, so Ctrl-C in the main thread can close the
    // VecEnv under a rollout thread. A worker that saw the stop flag before its envs left the
    // caller waiting for it for ever.
    const auto c = th::cfg();
    const std::vector<double> a(2 * kNAct, 0.0);
    for (int trial = 0; trial < 8; ++trial) {
        VecEnv v(c, 2, 0, 2);
        v.reset();
        std::atomic<bool> about_to_step{false}, threw{false};
        std::thread rollout([&] {
            try {
                v.step(a.data());
                // The policy thinks: longer than the workers spin, so they block and need tens of
                // microseconds to wake up. close() lands inside that time.
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                about_to_step = true;
                while (true) v.step(a.data());
            } catch (const std::runtime_error&) { threw = true; }
        });
        while (!about_to_step) {}
        const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(trial);
        while (std::chrono::steady_clock::now() < until) {}
        v.close();
        for (int ms = 0; ms < 5000 && !threw; ++ms) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (!threw) {   // the thread cannot be joined: end the run instead of hanging it
            std::fprintf(stderr, "step() still waiting 5 s after close(), trial %d\n", trial);
            std::_Exit(1);
        }
        rollout.join();
    }
    CHECK(true);
}

TEST_CASE("stepping before reset throws on the calling thread, also with worker threads") {
    const auto c = th::cfg();
    std::vector<double> a(4 * kNAct, 0.0);
    for (int threads : {1, 4}) {
        VecEnv v(c, 4, 0, threads);
        CHECK_THROWS_AS(v.step(a.data()), std::runtime_error);
        v.reset();
        CHECK_NOTHROW(v.step(a.data()));
    }
}

TEST_CASE("an exception in one env reaches the caller of step() from any thread, and reset() recovers") {
    // An Env that was never reset throws in step(). Env 0 runs on the caller's thread, env 1 and 3
    // on pool threads when there are 2 or 4 threads.
    const auto c = th::cfg();
    const std::vector<double> a(4 * kNAct, 0.0);
    for (int threads : {1, 2, 4}) {
        for (int bad : {0, 1, 3}) {
            VecEnv v(c, 4, 100, threads);
            v.reset();
            v.step(a.data());
            v.env(bad) = Env(c, th::proto(), 100 + static_cast<std::uint64_t>(bad));
            CHECK_THROWS_WITH_AS(v.step(a.data()), doctest::Contains("freshly constructed env"), std::runtime_error);
            // The other envs may have taken the step: the batch is mixed until the next reset().
            CHECK_THROWS_WITH_AS(v.step(a.data()), "call reset() before step()", std::runtime_error);
            v.reset();
            for (int k = 0; k < 3; ++k) CHECK_NOTHROW(v.step(a.data()));
            for (int i = 0; i < 4; ++i) CHECK(v.env(i).t() == 3);
        }
    }
}

TEST_CASE("5 envs on 1, 2 and 3 threads (not divisible), DR and sensor noise on: identical, autoreset included") {
    // The parity case above runs 4 envs with the default config, where no worker draws a
    // random number after the first reset. Here every autoreset samples DR on a worker
    // thread and every observation draws sensor noise, from that env's own generator.
    auto c = th::cfg();
    c.dr = true;
    c.sensor_noise = true;
    VecEnv v1(c, 5, 7, 1), v2(c, 5, 7, 2), v3(c, 5, 7, 3);
    const auto t1 = run(v1, 260, 5), t2 = run(v2, 260, 5), t3 = run(v3, 260, 5);
    CHECK(t1.obs == t2.obs);
    CHECK(t1.obs == t3.obs);
    CHECK(t1.rew == t2.rew);
    CHECK(t1.rew == t3.rew);
    CHECK(t1.done == t2.done);
    CHECK(t1.done == t3.done);
    CHECK(t1.term == t2.term);
    CHECK(t1.term == t3.term);
    CHECK(t1.term.size() == 5 * static_cast<std::size_t>(kObsDim));   // each env ended once
    CHECK(v3.num_threads() == 3);
}

TEST_CASE("one env: any thread request runs on the caller's thread and equals a bare Env") {
    const auto c = th::cfg();
    VecEnv v(c, 1, 42, 4);
    CHECK(v.num_threads() == 1);
    Env e(c, th::proto(), 42);
    v.reset();
    e.reset();
    float o[kObsDim];
    e.observe(o);
    CHECK(std::equal(o, o + kObsDim, v.obs()));
    PCG64 r(3);
    double a[kNAct];
    for (int k = 0; k < 30; ++k) {
        for (auto& x : a) x = r.uniform(-1.0, 1.0);
        StepInfo info;
        e.step(a, o, &info);
        v.step(a);
        CHECK(std::equal(o, o + kObsDim, v.obs()));
        CHECK(info.reward == v.rewards()[0]);
    }
}

TEST_CASE("reset with no step in between is a new draw; a reset mid-episode restarts the clock") {
    const auto c = th::cfg();
    const int n = 3;
    const auto len = static_cast<std::size_t>(n) * kObsDim;
    VecEnv v1(c, n, 11, 1), v2(c, n, 11, 2);
    v1.reset();
    v2.reset();
    const std::vector<float> first(v1.obs(), v1.obs() + len);
    CHECK(std::equal(first.begin(), first.end(), v2.obs()));
    v1.reset();
    v2.reset();
    const std::vector<float> second(v1.obs(), v1.obs() + len);
    CHECK(first != second);                                   // the initial noise was drawn again
    CHECK(std::equal(second.begin(), second.end(), v2.obs()));

    std::vector<double> a(static_cast<std::size_t>(n) * kNAct, 0.0);
    for (int k = 0; k < 100; ++k) v2.step(a.data());
    v2.reset();
    for (int i = 0; i < n; ++i) CHECK(v2.env(i).t() == 0);
    for (int k = 0; k < c.episode_steps - 1; ++k) {
        v2.step(a.data());
        for (int i = 0; i < n; ++i) REQUIRE(v2.dones()[i] == 0);
    }
    v2.step(a.data());                                         // step 250 of the new episode, not 150
    for (int i = 0; i < n; ++i) CHECK(v2.dones()[i] == 1);
}

TEST_CASE("a NaN action stays in its own env: two NaN rewards, one NaN observation, the neighbour untouched") {
    // np.clip keeps a NaN and so does np::clip, so the Python env does the same. MuJoCo zeroes a
    // bad ctrl for that step, the state stays finite; the NaN lives in prev_action for one step
    // (observation slots 28..41) and in the action-rate term for two.
    // MuJoCo's default warning handler prints and appends to MUJOCO_LOG.TXT in the working
    // directory; the bad-ctrl warning is expected here, so it is counted instead.
    static std::atomic<int> warnings{0};
    struct Quiet {
        void (*old)(const char*) = mju_user_warning;
        Quiet() { mju_user_warning = [](const char*) { warnings.fetch_add(1); }; }
        ~Quiet() { mju_user_warning = old; }
    } quiet;
    const auto c = th::cfg();
    VecEnv clean(c, 2, 100, 2), dirty(c, 2, 100, 2);
    clean.reset();
    dirty.reset();
    PCG64 r(0);
    std::vector<double> a(2 * kNAct), b;
    for (int k = 0; k < 20; ++k) {
        for (auto& x : a) x = r.uniform(-1.0, 1.0);
        b = a;
        if (k == 5) b[3] = std::nan("");                       // env 0, joint 3
        clean.step(a.data());
        dirty.step(b.data());
        CHECK(std::equal(clean.obs() + kObsDim, clean.obs() + 2 * kObsDim, dirty.obs() + kObsDim));
        CHECK(clean.rewards()[1] == dirty.rewards()[1]);
        CHECK(std::isnan(dirty.rewards()[0]) == (k == 5 || k == 6));
        int nan_slots = 0;
        for (int j = 0; j < kObsDim; ++j) nan_slots += std::isnan(dirty.obs()[j]) ? 1 : 0;
        CHECK(nan_slots == (k == 5 ? 1 : 0));
        if (k == 5) CHECK(std::isnan(dirty.obs()[28 + 3]));
    }
    CHECK(warnings.load() == 1);                               // MuJoCo saw the bad ctrl once
}

#if !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
// Sanitizers interpose pthread_create themselves, so this seam runs in the plain build only.
// The test binary's own pthread_create wins over libc's (symbol interposition), also for
// calls from libstdc++. It fails std::thread starts once armed; MuJoCo's internal pool
// (libc++ inside libmujoco) is told apart by where its start routine lives.
namespace {
std::atomic<int> g_std_threads_left{-1};   // -1 = disarmed
}
extern "C" int pthread_create(pthread_t* t, const pthread_attr_t* a, void* (*f)(void*), void* arg) {
    using Fn = int (*)(pthread_t*, const pthread_attr_t*, void* (*)(void*), void*);
    static const Fn real = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "pthread_create"));
    Dl_info info{};
    const bool from_std_thread = dladdr(reinterpret_cast<void*>(f), &info) && info.dli_fname &&
                                 std::strstr(info.dli_fname, "libstdc++");
    if (from_std_thread && g_std_threads_left.load() >= 0 && g_std_threads_left.fetch_sub(1) == 0) return EAGAIN;
    return real(t, a, f, arg);
}

TEST_CASE("a worker thread that cannot be started is an exception, not std::terminate") {
    const auto c = th::cfg();
    g_std_threads_left = 1;                     // the 1st pool thread starts, the 2nd fails
    CHECK_THROWS_AS(VecEnv(c, 4, 0, 4), std::system_error);
    g_std_threads_left = -1;
    VecEnv ok(c, 4, 0, 4);                      // disarmed: the pool starts normally
    CHECK(ok.num_threads() == 4);
}
#endif
