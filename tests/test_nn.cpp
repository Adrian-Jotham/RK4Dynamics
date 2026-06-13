// ─────────────────────────────────────────────────────────────────────────────
// tests/test_nn.cpp
//
// Verifies the neural network from Lesson 2. The decisive check is a
// FINITE-DIFFERENCE GRADIENT CHECK: the gold standard for "is my backprop right?"
//
// Idea: backward() claims dL/dw for every weight w. We verify that claim
// numerically — nudge w by ±ε, measure how the loss actually changes, and compare
//     (L(w+ε) − L(w−ε)) / (2ε)   ≈   dL/dw  (analytic)
// If forward OR backward has a bug, they won't agree.
//
//   g++ -std=c++17 -O2 -I. tests/test_nn.cpp -o /tmp/nntest && /tmp/nntest
//   (or ./build.sh   — runs every test in tests/)
// ─────────────────────────────────────────────────────────────────────────────

#include "quadsim/nn.h"

#include <cstdio>
#include <cmath>
#include <random>
#include <string>

using T = double;                 // double → clean finite differences
using namespace quadsim::nn;

static int g_failures = 0;
static void check(bool ok, const std::string& name, const std::string& detail = "") {
    std::printf("  [%s] %s%s%s\n", ok ? "PASS" : "FAIL", name.c_str(),
                detail.empty() ? "" : "  — ", detail.c_str());
    if (!ok) g_failures++;
}

// A concrete network: 4 inputs → 8 → 8 → 3, ReLU hidden, linear output.
using Net = MLP<T, 4, 8, 3, ReLU, Identity>;

// Loss = 1/2 Σ (y - target)²; its gradient wrt the output is simply (y - target).
static T loss_and_grad(Net& net, const T* x, const T* target, T* d_out) {
    T y[Net::OUT];
    evaluate(net, x, y);
    T loss = 0;
    for (int i = 0; i < Net::OUT; i++) {
        T e = y[i] - target[i];
        loss += (T)0.5 * e * e;
        d_out[i] = e;
    }
    return loss;
}
static T loss_only(Net& net, const T* x, const T* target) {
    T y[Net::OUT];
    evaluate(net, x, y);
    T loss = 0;
    for (int i = 0; i < Net::OUT; i++) { T e = y[i] - target[i]; loss += (T)0.5 * e * e; }
    return loss;
}

int main() {
    std::mt19937 rng(12345);
    Net net;
    randomize(net, rng);

    std::uniform_real_distribution<double> U(-1, 1);
    T x[Net::IN], target[Net::OUT];
    for (int i = 0; i < Net::IN;  i++) x[i] = U(rng);
    for (int i = 0; i < Net::OUT; i++) target[i] = U(rng);

    // ── Check 1: output shape/finiteness ─────────────────────────────────────
    {
        T y[Net::OUT];
        evaluate(net, x, y);
        bool finite = std::isfinite(y[0]) && std::isfinite(y[1]) && std::isfinite(y[2]);
        bool nonzero = std::abs(y[0]) + std::abs(y[1]) + std::abs(y[2]) > 0;
        check(finite && nonzero, "forward produces a finite, non-zero output",
              "y = [" + std::to_string(y[0]) + ", " + std::to_string(y[1]) + ", " + std::to_string(y[2]) + "]");
    }

    // ── Check 2: analytic gradient == numerical gradient ─────────────────────
    {
        T d_out[Net::OUT], d_in[Net::IN];
        zero_gradients(net);
        loss_and_grad(net, x, target, d_out);
        backward(net, d_out, d_in);     // fills net.l*.d_weights analytically

        const T eps = 1e-6;
        T max_rel_err = 0, grad_mag = 0;
        // Probe every weight in the first hidden layer (covers forward+backward
        // through the whole net, since l0's grad depends on all downstream layers).
        for (int o = 0; o < Net::HIDDEN; o++) {
            for (int i = 0; i < Net::IN; i++) {
                T& w = net.l0.weights[o][i];
                T saved = w;
                w = saved + eps; T Lp = loss_only(net, x, target);
                w = saved - eps; T Lm = loss_only(net, x, target);
                w = saved;
                T numeric  = (Lp - Lm) / (2 * eps);
                T analytic = net.l0.d_weights[o][i];
                grad_mag += std::abs(analytic);
                T denom = std::max((T)1e-8, std::abs(numeric) + std::abs(analytic));
                max_rel_err = std::max(max_rel_err, std::abs(numeric - analytic) / denom);
            }
        }
        // grad_mag > 0 guards against a do-nothing backward "passing" 0 ≈ 0.
        check(max_rel_err < 1e-5 && grad_mag > 1e-6, "backprop matches finite differences (hidden layer)",
              "max relative error = " + std::to_string(max_rel_err) + ", |grad| = " + std::to_string(grad_mag));
    }

    // ── Check 3: same, but probe the OUTPUT layer weights ────────────────────
    {
        T d_out[Net::OUT], d_in[Net::IN];
        zero_gradients(net);
        loss_and_grad(net, x, target, d_out);
        backward(net, d_out, d_in);

        const T eps = 1e-6;
        T max_rel_err = 0, grad_mag = 0;
        for (int o = 0; o < Net::OUT; o++) {
            for (int i = 0; i < Net::HIDDEN; i++) {
                T& w = net.l2.weights[o][i];
                T saved = w;
                w = saved + eps; T Lp = loss_only(net, x, target);
                w = saved - eps; T Lm = loss_only(net, x, target);
                w = saved;
                T numeric  = (Lp - Lm) / (2 * eps);
                T analytic = net.l2.d_weights[o][i];
                grad_mag += std::abs(analytic);
                T denom = std::max((T)1e-8, std::abs(numeric) + std::abs(analytic));
                max_rel_err = std::max(max_rel_err, std::abs(numeric - analytic) / denom);
            }
        }
        check(max_rel_err < 1e-5 && grad_mag > 1e-6, "backprop matches finite differences (output layer)",
              "max relative error = " + std::to_string(max_rel_err) + ", |grad| = " + std::to_string(grad_mag));
    }

    // ── Check 4: one Adam step reduces the loss ──────────────────────────────
    {
        T before = loss_only(net, x, target);
        AdamParameters<T> opt; opt.learning_rate = 1e-2;
        T d_out[Net::OUT], d_in[Net::IN];
        for (int step = 1; step <= 50; step++) {
            zero_gradients(net);
            loss_and_grad(net, x, target, d_out);
            backward(net, d_out, d_in);
            adam_update(net, opt, step);
        }
        T after = loss_only(net, x, target);
        check(after < before * 1e-2, "50 Adam steps drive the loss down",
              "loss " + std::to_string(before) + " -> " + std::to_string(after));
    }

    std::printf("\n%s (%d failure%s)\n", g_failures == 0 ? "ALL CHECKS PASSED" : "SOME CHECKS FAILED",
                g_failures, g_failures == 1 ? "" : "s");
    return g_failures == 0 ? 0 : 1;
}
