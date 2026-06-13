// ─────────────────────────────────────────────────────────────────────────────
// train_hover.cpp   —   the capstone of Lesson 3: train a hover policy for real.
//
// Runs the full TD3 loop on the Lesson-1 simulator: collect experience with an
// exploring actor, store it, and call train_step() every control tick. Every few
// thousand steps it evaluates the greedy policy and prints how well it hovers.
// At the end it saves the actor to a text file the controller / UI can load.
//
// Build & run:
//     ./train.sh                       # your TD3 (quadsim/) — needs Lesson 3 done
//     ./train.sh solution              # the reference implementation
//     ./train.sh solution 60000 actor.txt   # steps + output path
//
// This is NOT a unit test — it takes minutes. Watch "eval return" climb toward 0
// and "hover dist" fall toward a few centimeters.
// ─────────────────────────────────────────────────────────────────────────────

#include "quadsim/rl.h"

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <random>
#include <string>

using T = float;                          // float = ~4x faster than double here
using namespace quadsim;
using namespace quadsim::rl;

static constexpr int O = Environment<T>::OBS_DIM;     // 18
static constexpr int A = Environment<T>::ACTION_DIM;  // 4

// Greedy evaluation: average episode return and final distance-to-origin.
static void evaluate(TD3<T, O, A>& agent, std::mt19937& rng, int episodes,
                     double& avg_return, double& avg_mean_dist, double& survival) {
    Environment<T> env;
    avg_return = 0; avg_mean_dist = 0; survival = 0;
    for (int e = 0; e < episodes; e++) {
        T obs[O]; reset(env, rng, obs);
        double ep_ret = 0, sum_d = 0;
        bool done = false;
        int t = 0;
        for (; t < env.max_steps && !done; t++) {
            T a[A]; act(agent, obs, a);
            T next_obs[O];
            ep_ret += step(env, a, next_obs, done);
            for (int i = 0; i < O; i++) obs[i] = next_obs[i];
            sum_d += std::sqrt(env.state.position[0]*env.state.position[0]
                             + env.state.position[1]*env.state.position[1]
                             + env.state.position[2]*env.state.position[2]);
        }
        avg_return += ep_ret;
        avg_mean_dist += sum_d / std::max(1, t);
        survival += (t >= env.max_steps) ? 1.0 : 0.0;   // reached full length = stable
    }
    avg_return /= episodes; avg_mean_dist /= episodes; survival /= episodes;
}

int main(int argc, char** argv) {
    const long total_steps = argc > 1 ? std::atol(argv[1]) : 1000000;
    const std::string out_path = argc > 2 ? argv[2] : "actor.txt";

    std::mt19937 rng(42);
    Environment<T> env;
    TD3<T, O, A> agent;
    init(agent, rng);
    // hyperparameters copied from the real l2f config (src/config/config.h):
    //   lr 1e-3 (Adam default), gamma 0.99, polyak 0.005, batch 256,
    //   target noise 0.2 / clip 0.5, policy delay 2 — all already the TD3 defaults.
    ReplayBuffer<T, O, A> buffer(500000);   // REPLAY_BUFFER_CAP

    const int warmup = 5000;              // random actions to seed the buffer
    const int train_interval = 10;        // TRAINING_INTERVAL: one update / 10 env steps
    const T expl_noise = (T)0.1;          // off_policy_runner exploration_noise
    std::normal_distribution<double> noise(0.0, (double)expl_noise);
    std::uniform_real_distribution<double> Urand(-1, 1);

    T obs[O]; reset(env, rng, obs);
    int ep_step = 0;
    double ep_return = 0;
    double best_return = -1e9;

    std::printf("Training TD3 hover for %ld steps (warmup %d)...\n", total_steps, warmup);
    std::printf("%8s | %12s | %10s | %9s\n", "step", "eval return", "mean dist", "survival");

    for (long s = 0; s < total_steps; s++) {
        // ── select action ──
        T a[A];
        if (s < warmup) {
            for (int k = 0; k < A; k++) a[k] = (T)Urand(rng);
        } else {
            act(agent, obs, a);
            for (int k = 0; k < A; k++)
                a[k] = std::max((T)-1, std::min((T)1, a[k] + (T)noise(rng)));
        }

        // ── step env, store transition ──
        T next_obs[O]; bool done = false;
        T r = step(env, a, next_obs, done);
        ep_return += r; ep_step++;
        bool timeout = ep_step >= env.max_steps;
        // bootstrap on timeout (store done=false), terminate on real failure
        buffer.add(obs, a, r, next_obs, done);
        for (int i = 0; i < O; i++) obs[i] = next_obs[i];

        if (done || timeout) {
            reset(env, rng, obs);
            ep_step = 0; ep_return = 0;
        }

        // ── learn (one update every train_interval env steps) ──
        if (s >= warmup && s % train_interval == 0) train_step(agent, buffer, rng);

        // ── report ──
        if (s % 5000 == 0 && s > 0) {
            double ret, md, surv;
            evaluate(agent, rng, 10, ret, md, surv);
            // Save the BEST policy by RETURN (which captures stability — an
            // unstable policy blows up early and scores low), not the final one.
            const char* mark = "";
            if (ret > best_return) { best_return = ret; save_actor(agent, out_path); mark = "  <- saved (best)"; }
            std::printf("%8ld | %12.2f | %10.3f | %8.0f%%%s\n", s, ret, md, surv*100, mark);
            std::fflush(stdout);
        }
    }

    double ret, md, surv;
    evaluate(agent, rng, 20, ret, md, surv);
    std::printf("\nFinal policy: return %.2f, mean dist %.3f m, survival %.0f%%\n", ret, md, surv*100);
    std::printf("Best policy (by return) saved to %s\n", out_path.c_str());
    return 0;
}
