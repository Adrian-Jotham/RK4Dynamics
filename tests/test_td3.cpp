// ─────────────────────────────────────────────────────────────────────────────
// tests/test_td3.cpp
//
// FAST verification of the TD3 update (Lesson 3) — runs in ~1 s, no training.
// It checks the two learning steps do what they must on a fixed synthetic batch:
//   • update_critics drives the TD error (Q − target)² down,
//   • update_actor raises the critic's score of the policy's actions,
// plus the replay buffer and the Polyak soft-update.
//
// The real "does it learn to fly?" demo is ./train.sh (separate, minutes long).
//
//   ./build.sh td3            (your code)   |   ./build.sh solution td3   (reference)
// ─────────────────────────────────────────────────────────────────────────────

#include "quadsim/rl.h"

#include <cstdio>
#include <cmath>
#include <random>
#include <string>

using T = double;
using namespace quadsim;
using namespace quadsim::rl;

static constexpr int O = 18, A = 4, H = 64;
using Agent = TD3<T, O, A, H>;
using TestBatch = Batch<T, O, A>;

static int g_failures = 0;
static void check(bool ok, const std::string& name, const std::string& detail = "") {
    std::printf("  [%s] %s%s%s\n", ok ? "PASS" : "FAIL", name.c_str(),
                detail.empty() ? "" : "  — ", detail.c_str());
    if (!ok) g_failures++;
}

// Mean squared TD error of critic1 on the batch (noise-free target).
static T td_error(Agent& agent, const TestBatch& b) {
    T s = 0;
    for (int j = 0; j < TestBatch::N; j++) {
        T a_next[A];
        nn::evaluate(agent.actor_target, b.next_obs[j], a_next);
        for (int k = 0; k < A; k++) a_next[k] = std::max((T)-1, std::min((T)1, a_next[k]));
        T cin_next[O + A];
        for (int i = 0; i < O; i++) cin_next[i] = b.next_obs[j][i];
        for (int k = 0; k < A; k++) cin_next[O + k] = a_next[k];
        T q1n[1], q2n[1];
        nn::evaluate(agent.critic1_target, cin_next, q1n);
        nn::evaluate(agent.critic2_target, cin_next, q2n);
        T y = b.reward[j] + agent.gamma * (1 - b.done[j]) * std::min(q1n[0], q2n[0]);
        T cin[O + A];
        for (int i = 0; i < O; i++) cin[i] = b.obs[j][i];
        for (int k = 0; k < A; k++) cin[O + k] = b.action[j][k];
        T q1[1]; nn::evaluate(agent.critic1, cin, q1);
        s += (q1[0] - y) * (q1[0] - y);
    }
    return s / TestBatch::N;
}

// Mean critic1 value of the actor's chosen actions (the actor objective).
static T mean_policy_q(Agent& agent, const TestBatch& b) {
    T s = 0;
    for (int j = 0; j < TestBatch::N; j++) {
        T a[A]; nn::evaluate(agent.actor, b.obs[j], a);
        T cin[O + A];
        for (int i = 0; i < O; i++) cin[i] = b.obs[j][i];
        for (int k = 0; k < A; k++) cin[O + k] = a[k];
        T q[1]; nn::evaluate(agent.critic1, cin, q);
        s += q[0];
    }
    return s / TestBatch::N;
}

int main() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> U(-1, 1);

    // ── Check 1: replay buffer stores and samples ────────────────────────────
    {
        ReplayBuffer<T, O, A> buf(1000);
        T o[O], a[A], no[O];
        for (int n = 0; n < 500; n++) {
            for (int i = 0; i < O; i++) { o[i] = U(rng); no[i] = U(rng); }
            for (int k = 0; k < A; k++) a[k] = U(rng);
            buf.add(o, a, (T)U(rng), no, false);
        }
        TestBatch b; buf.sample(b, rng);
        bool ok = buf.size == 500 && std::isfinite(b.obs[0][0]) && std::isfinite(b.reward[255]);
        check(ok, "replay buffer add + sample", "size = " + std::to_string(buf.size));
    }

    // Build a fixed synthetic batch for the learning checks.
    TestBatch batch;
    for (int j = 0; j < TestBatch::N; j++) {
        for (int i = 0; i < O; i++) { batch.obs[j][i] = U(rng); batch.next_obs[j][i] = U(rng); }
        for (int k = 0; k < A; k++) batch.action[j][k] = U(rng);
        batch.reward[j] = (T)U(rng);
        batch.done[j] = 0;
    }

    Agent agent;
    init(agent, rng);
    agent.policy_noise = 0;           // deterministic targets → clean regression check
    agent.noise_clip   = 0;

    // ── Check 2: Polyak soft-update moves target toward online ───────────────
    {
        T before = agent.actor_target.l0.weights[0][0];
        T online = agent.actor.l0.weights[0][0];
        // force a difference, then soft-update
        agent.actor.l0.weights[0][0] = online + (T)1.0;
        soft_update_targets(agent);
        T after = agent.actor_target.l0.weights[0][0];
        T expected = agent.tau * (online + 1) + (1 - agent.tau) * before;
        agent.actor.l0.weights[0][0] = online;       // restore
        check(std::abs(after - expected) < 1e-9, "Polyak soft-update (target = tau*online + (1-tau)*target)",
              "moved by " + std::to_string(after - before));
    }

    // ── Check 3: critic update reduces TD error ──────────────────────────────
    {
        T before = td_error(agent, batch);
        for (int it = 0; it < 300; it++) update_critics(agent, batch, rng);
        T after = td_error(agent, batch);
        check(after < before * (T)0.2, "update_critics drives TD error down",
              "TD error " + std::to_string(before) + " -> " + std::to_string(after));
    }

    // ── Check 4: actor update raises the policy's Q ───────────────────────────
    {
        T before = mean_policy_q(agent, batch);
        for (int it = 0; it < 200; it++) update_actor(agent, batch);
        T after = mean_policy_q(agent, batch);
        check(after > before + (T)1e-3, "update_actor raises mean Q(s, pi(s))",
              "mean Q " + std::to_string(before) + " -> " + std::to_string(after));
    }

    std::printf("\n%s (%d failure%s)\n", g_failures == 0 ? "ALL CHECKS PASSED" : "SOME CHECKS FAILED",
                g_failures, g_failures == 1 ? "" : "s");
    return g_failures == 0 ? 0 : 1;
}
