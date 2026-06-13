#ifndef QUADSIM_RL_TD3_UPDATE_H
#define QUADSIM_RL_TD3_UPDATE_H

// ═════════════════════════════════════════════════════════════════════════════
// quadsim/rl/td3_update.h   —   TODO #5 (YOU IMPLEMENT THIS)
//
// The two learning steps that ARE TD3. Everything else (networks, buffer, env,
// orchestration) is scaffolding around these. Read lesson_03 §4–§6 alongside.
//
// You implement:
//   update_critics(agent, batch, rng)   make Q1,Q2 predict the bootstrapped return
//   update_actor (agent, batch)          push the policy toward higher-Q actions
//
// Helpers you'll want (plain C++; write them inline):
//   • concatenate obs(O) and action(A) into a critic input of size O+A.
//   • clip(x, lo, hi).
// The networks expose nn::evaluate(net, in, out) and nn::backward(net, d_out,
// d_in), and nn::zero_gradients / nn::adam_update — same API as Lesson 2.
// ═════════════════════════════════════════════════════════════════════════════

#include "td3_agent.h"
#include <algorithm>
#include <random>
#include <cmath>

namespace quadsim::rl {

    // ── TODO 5a — CRITIC UPDATE ──────────────────────────────────────────────
    // For every transition j in the batch, build the regression target
    //     a'  = clip( actor_target(next_obs) + clip(noise, -c, c), -1, 1 )   // smoothing
    //     y   = reward + gamma · (1 - done) · min( Q1_target(next_obs,a'),    // clipped
    //                                              Q2_target(next_obs,a') )   //  double-Q
    // then take a gradient step that pulls Q1(obs,act) and Q2(obs,act) toward y
    // (MSE loss). dL/dQ for one sample = (Q - y); average over the batch (× 1/N).
    //
    // STEPS:
    //   zero_gradients(critic1); zero_gradients(critic2);
    //   for j in [0, N):
    //       evaluate(actor_target, next_obs[j], a_next)          // target action
    //       add clipped gaussian noise (std=policy_noise, clip=±noise_clip), then
    //         clip a_next into [-1, 1]
    //       build cin_next = [next_obs[j], a_next]               // size O+A
    //       evaluate(critic1_target, cin_next, q1n);  evaluate(critic2_target, cin_next, q2n)
    //       y = reward[j] + gamma*(1-done[j])*min(q1n, q2n)
    //       build cin = [obs[j], action[j]]
    //       evaluate(critic1, cin, q1);  d = (q1 - y)/N;  backward(critic1, &d, d_cin_scratch)
    //       evaluate(critic2, cin, q2);  d = (q2 - y)/N;  backward(critic2, &d, d_cin_scratch)
    //   adam_update(critic1, critic_opt, ++critic_steps)   // one shared step index
    //   adam_update(critic2, critic_opt,   critic_steps)
    //
    // CLUE: target networks are only ever forwarded — never call backward on them.
    template <typename T, int O, int A, int H, typename RNG>
    void update_critics(TD3<T, O, A, H>& agent, const Batch<T, O, A>& batch, RNG& rng) {
        // TODO: implement the critic update described above.
        (void)agent; (void)batch; (void)rng;
    }

    // ── TODO 5b — ACTOR UPDATE ───────────────────────────────────────────────
    // The actor should pick actions the critic rates highly. Maximize Q1(obs,
    // actor(obs))  ⇔  minimize  -Q1(obs, actor(obs)).
    //
    // The gradient flows: loss → through critic1 (to get dQ/d action) → into the
    // actor. We DON'T want to change the critic here, so we backward THROUGH it
    // only to read d_cin, then discard those critic grads.
    //
    // STEPS:
    //   zero_gradients(actor)
    //   for j in [0, N):
    //       evaluate(actor, obs[j], a)                  // a = π(s)
    //       build cin = [obs[j], a]
    //       evaluate(critic1, cin, q)                   // forward (fills critic1 caches)
    //       d_q = -1/N                                  // d(-Q)/dQ, averaged
    //       backward(critic1, &d_q, d_cin)              // d_cin[O+A]; pollutes critic1 grads
    //       d_a[k] = d_cin[O + k]                        // gradient wrt the action part
    //       backward(actor, d_a, d_in_scratch)          // accumulate actor grads
    //   adam_update(actor, actor_opt, ++actor_steps)
    //   zero_gradients(critic1)                          // clean the pollution
    template <typename T, int O, int A, int H>
    void update_actor(TD3<T, O, A, H>& agent, const Batch<T, O, A>& batch) {
        // TODO: implement the actor update described above.
        (void)agent; (void)batch;
    }
}

#endif
