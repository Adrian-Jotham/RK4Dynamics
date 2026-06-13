#ifndef QUADSIM_NN_DENSE_H
#define QUADSIM_NN_DENSE_H

// ═════════════════════════════════════════════════════════════════════════════
// quadsim/nn/dense.h   —   TODO #4 (YOU IMPLEMENT THIS)
//
// A fully-connected ("dense") layer is the atom of an MLP. It computes:
//     z = W·x + b          (linear part)        z, b ∈ R^OUT, W ∈ R^{OUT×IN}, x ∈ R^IN
//     a = activation(z)    (nonlinear part)     a ∈ R^OUT
//
// You implement TWO functions — the same two every deep-learning framework is
// built on:
//   • evaluate(layer, x, out)            the forward pass (and cache for backward)
//   • backward(layer, d_out, d_in)       the backward pass (gradients via chain rule)
//
// Everything else (struct fields, zeroing, init, Adam) is given.
// ═════════════════════════════════════════════════════════════════════════════

#include "activations.h"

namespace quadsim::nn {

    template <typename T_T, int INPUT_DIM, int OUTPUT_DIM, typename T_ACTIVATION>
    struct Dense {
        using T = T_T;
        using ACTIVATION = T_ACTIVATION;
        static constexpr int IN  = INPUT_DIM;
        static constexpr int OUT = OUTPUT_DIM;

        // ── parameters (the things we learn) ──
        T weights[OUTPUT_DIM][INPUT_DIM];
        T biases[OUTPUT_DIM];

        // ── forward caches (evaluate() fills these; backward() reads them) ──
        T input_cache[INPUT_DIM];     // x   — what came in
        T pre_activation[OUTPUT_DIM]; // z   — before the nonlinearity
        T output[OUTPUT_DIM];         // a   — after the nonlinearity

        // ── gradient accumulators (backward() adds into these) ──
        T d_weights[OUTPUT_DIM][INPUT_DIM];
        T d_biases[OUTPUT_DIM];

        // ── Adam optimizer moments (used by adam.h) ──
        T m_w[OUTPUT_DIM][INPUT_DIM], v_w[OUTPUT_DIM][INPUT_DIM];
        T m_b[OUTPUT_DIM],            v_b[OUTPUT_DIM];
    };

    // ── GIVEN: reset gradient accumulators to zero (call before each backward) ──
    template <typename T, int IN, int OUT, typename ACT>
    void zero_gradients(Dense<T, IN, OUT, ACT>& l) {
        for (int o = 0; o < OUT; o++) {
            l.d_biases[o] = 0;
            for (int i = 0; i < IN; i++) l.d_weights[o][i] = 0;
        }
    }

    // ── GIVEN: reset Adam moments to zero (call once, after init) ──
    template <typename T, int IN, int OUT, typename ACT>
    void zero_optimizer_state(Dense<T, IN, OUT, ACT>& l) {
        for (int o = 0; o < OUT; o++) {
            l.m_b[o] = l.v_b[o] = 0;
            for (int i = 0; i < IN; i++) l.m_w[o][i] = l.v_w[o][i] = 0;
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // TODO: FORWARD PASS.   out = activation(W·x + b),  and cache x, z, a.
    //
    //   for each output unit o in [0, OUT):
    //       z = biases[o] + Σ_i weights[o][i] * x[i]
    //       pre_activation[o] = z                       (cache z for backward)
    //       output[o] = ACTIVATION::forward(z)          (apply nonlinearity)
    //       out[o] = output[o]                          (hand result to caller)
    //   also copy x into input_cache[] (backward needs it).
    //
    // CLUE: ACTIVATION is a type — call its static method as
    //       Dense<...>::ACTIVATION::forward(z), or just `ACTIVATION::forward(z)`
    //       using the template parameter name in scope (see signature below).
    // ─────────────────────────────────────────────────────────────────────────
    template <typename T, int IN, int OUT, typename ACTIVATION>
    void evaluate(Dense<T, IN, OUT, ACTIVATION>& l, const T* x, T* out) {
        // TODO: implement the forward pass described above.
        for (int o = 0; o < OUT; o++) out[o] = 0;   // placeholder (no signal yet)
        (void)l; (void)x;
    }

    // ─────────────────────────────────────────────────────────────────────────
    // TODO: BACKWARD PASS.   Given dL/da (= d_out), accumulate parameter gradients
    // and compute dL/dx (= d_in) to pass to the previous layer.
    //
    //   First turn dL/da into dL/dz with the activation slope (chain rule):
    //       dz[o] = d_out[o] * ACTIVATION::derivative(pre_activation[o], output[o])
    //
    //   Parameter gradients (ACCUMULATE with += — a batch sums many samples):
    //       d_biases[o]      += dz[o]
    //       d_weights[o][i]  += dz[o] * input_cache[i]
    //
    //   Input gradient (to send upstream) — note the TRANSPOSE of W:
    //       d_in[i] = Σ_o weights[o][i] * dz[o]
    //
    // CLUE: compute all dz[o] first (a small local array), then do the two
    //       accumulations and the d_in sum. Watch the index order on the
    //       transpose: you sum over o (outputs) for each i (input).
    // ─────────────────────────────────────────────────────────────────────────
    template <typename T, int IN, int OUT, typename ACTIVATION>
    void backward(Dense<T, IN, OUT, ACTIVATION>& l, const T* d_out, T* d_in) {
        // TODO: implement the backward pass described above.
        for (int i = 0; i < IN; i++) d_in[i] = 0;   // placeholder (no gradient yet)
        (void)l; (void)d_out;
    }
}

#endif
