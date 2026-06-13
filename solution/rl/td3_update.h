#ifndef QUADSIM_RL_TD3_UPDATE_H
#define QUADSIM_RL_TD3_UPDATE_H
// REFERENCE SOLUTION — the TD3 critic & actor updates.
#include "../../quadsim/rl/td3_agent.h"
#include <algorithm>
#include <random>
#include <cmath>

namespace quadsim::rl {

    template <typename T, int O, int A, int H, typename RNG>
    void update_critics(TD3<T, O, A, H>& agent, const Batch<T, O, A>& batch, RNG& rng) {
        constexpr int N = Batch<T, O, A>::N;
        constexpr int CIN = O + A;
        const T invN = (T)1 / N;
        std::normal_distribution<double> noise(0.0, (double)agent.policy_noise);

        nn::zero_gradients(agent.critic1);
        nn::zero_gradients(agent.critic2);

        for (int j = 0; j < N; j++) {
            // smoothed target action
            T a_next[A];
            nn::evaluate(agent.actor_target, batch.next_obs[j], a_next);
            for (int k = 0; k < A; k++) {
                T n = (T)noise(rng);
                n = std::max(-agent.noise_clip, std::min(agent.noise_clip, n));
                a_next[k] = std::max((T)-1, std::min((T)1, a_next[k] + n));
            }
            // clipped double-Q target
            T cin_next[CIN];
            for (int i = 0; i < O; i++) cin_next[i] = batch.next_obs[j][i];
            for (int k = 0; k < A; k++) cin_next[O + k] = a_next[k];
            T q1n[1], q2n[1];
            nn::evaluate(agent.critic1_target, cin_next, q1n);
            nn::evaluate(agent.critic2_target, cin_next, q2n);
            T y = batch.reward[j] + agent.gamma * (1 - batch.done[j]) * std::min(q1n[0], q2n[0]);

            // current Q and MSE gradient (averaged over batch)
            T cin[CIN];
            for (int i = 0; i < O; i++) cin[i] = batch.obs[j][i];
            for (int k = 0; k < A; k++) cin[O + k] = batch.action[j][k];
            T d_cin[CIN];

            T q1[1]; nn::evaluate(agent.critic1, cin, q1);
            T d1 = (q1[0] - y) * invN; nn::backward(agent.critic1, &d1, d_cin);
            T q2[1]; nn::evaluate(agent.critic2, cin, q2);
            T d2 = (q2[0] - y) * invN; nn::backward(agent.critic2, &d2, d_cin);
        }
        agent.critic_steps++;
        nn::adam_update(agent.critic1, agent.critic_opt, agent.critic_steps);
        nn::adam_update(agent.critic2, agent.critic_opt, agent.critic_steps);
    }

    template <typename T, int O, int A, int H>
    void update_actor(TD3<T, O, A, H>& agent, const Batch<T, O, A>& batch) {
        constexpr int N = Batch<T, O, A>::N;
        constexpr int CIN = O + A;
        const T invN = (T)1 / N;

        nn::zero_gradients(agent.actor);
        for (int j = 0; j < N; j++) {
            T a[A];
            nn::evaluate(agent.actor, batch.obs[j], a);
            T cin[CIN];
            for (int i = 0; i < O; i++) cin[i] = batch.obs[j][i];
            for (int k = 0; k < A; k++) cin[O + k] = a[k];
            T q[1]; nn::evaluate(agent.critic1, cin, q);
            T d_q = -invN;                      // minimize -Q1
            T d_cin[CIN];
            nn::backward(agent.critic1, &d_q, d_cin);
            T d_a[A];
            for (int k = 0; k < A; k++) d_a[k] = d_cin[O + k];
            T d_in[O];
            nn::backward(agent.actor, d_a, d_in);
        }
        agent.actor_steps++;
        nn::adam_update(agent.actor, agent.actor_opt, agent.actor_steps);
        nn::zero_gradients(agent.critic1);      // discard the grads used to read dQ/da
    }
}

#endif
