#ifndef QUADSIM_NN_DENSE_H
#define QUADSIM_NN_DENSE_H
// REFERENCE SOLUTION — dense layer forward + backward.
#include "../../quadsim/nn/activations.h"

namespace quadsim::nn {

    template <typename T_T, int INPUT_DIM, int OUTPUT_DIM, typename T_ACTIVATION>
    struct Dense {
        using T = T_T;
        using ACTIVATION = T_ACTIVATION;
        static constexpr int IN  = INPUT_DIM;
        static constexpr int OUT = OUTPUT_DIM;
        T weights[OUTPUT_DIM][INPUT_DIM];
        T biases[OUTPUT_DIM];
        T input_cache[INPUT_DIM];
        T pre_activation[OUTPUT_DIM];
        T output[OUTPUT_DIM];
        T d_weights[OUTPUT_DIM][INPUT_DIM];
        T d_biases[OUTPUT_DIM];
        T m_w[OUTPUT_DIM][INPUT_DIM], v_w[OUTPUT_DIM][INPUT_DIM];
        T m_b[OUTPUT_DIM],            v_b[OUTPUT_DIM];
    };

    template <typename T, int IN, int OUT, typename ACT>
    void zero_gradients(Dense<T, IN, OUT, ACT>& l) {
        for (int o = 0; o < OUT; o++) {
            l.d_biases[o] = 0;
            for (int i = 0; i < IN; i++) l.d_weights[o][i] = 0;
        }
    }

    template <typename T, int IN, int OUT, typename ACT>
    void zero_optimizer_state(Dense<T, IN, OUT, ACT>& l) {
        for (int o = 0; o < OUT; o++) {
            l.m_b[o] = l.v_b[o] = 0;
            for (int i = 0; i < IN; i++) l.m_w[o][i] = l.v_w[o][i] = 0;
        }
    }

    template <typename T, int IN, int OUT, typename ACTIVATION>
    void evaluate(Dense<T, IN, OUT, ACTIVATION>& l, const T* x, T* out) {
        for (int i = 0; i < IN; i++) l.input_cache[i] = x[i];
        for (int o = 0; o < OUT; o++) {
            T z = l.biases[o];
            for (int i = 0; i < IN; i++) z += l.weights[o][i] * x[i];
            l.pre_activation[o] = z;
            l.output[o] = ACTIVATION::forward(z);
            out[o] = l.output[o];
        }
    }

    template <typename T, int IN, int OUT, typename ACTIVATION>
    void backward(Dense<T, IN, OUT, ACTIVATION>& l, const T* d_out, T* d_in) {
        T dz[OUT];
        for (int o = 0; o < OUT; o++) {
            dz[o] = d_out[o] * ACTIVATION::derivative(l.pre_activation[o], l.output[o]);
            l.d_biases[o] += dz[o];
            for (int i = 0; i < IN; i++) l.d_weights[o][i] += dz[o] * l.input_cache[i];
        }
        for (int i = 0; i < IN; i++) {
            T s = 0;
            for (int o = 0; o < OUT; o++) s += l.weights[o][i] * dz[o];
            d_in[i] = s;
        }
    }
}

#endif
