// One forward-backward pass of the project's two-state step model (hmm.cpp: radial emission exp(-r2/2v)/2v, both states equally likely at the start of a track).
// out: expected transitions 00 01 10 11, expected steps in state 0 1, sum of posterior*r2/2 in state 0 1, log likelihood. Claude, 2026-12-25.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
extern "C" void estep(const uint32_t* off, const float* y, uint32_t tracks, const double* v, const double* T, double* out) {
    uint32_t longest = 1;
    for (uint32_t t = 0; t < tracks; ++t) longest = std::max(longest, off[t+1]-off[t]);
    std::vector<double> A(2*longest), E(2*longest), S(longest);
    double N[4]{}, m[2]{}, w[2]{}, ll = 0; const double h0 = -.5/v[0], h1 = -.5/v[1], n0 = .5/v[0], n1 = .5/v[1];
    for (uint32_t t = 0; t < tracks; ++t) {
        const uint32_t b = off[t], L = off[t+1]-b; if (!L) continue;
        for (uint32_t k = 0; k < L; ++k) { const double r = y[b+k]; E[2*k] = std::exp(r*h0)*n0; E[2*k+1] = std::exp(r*h1)*n1; }
        double a0 = .5, a1 = .5;
        for (uint32_t k = 0; k < L; ++k) {
            const double p0 = E[2*k]*(k ? a0*T[0]+a1*T[2] : a0), p1 = E[2*k+1]*(k ? a0*T[1]+a1*T[3] : a1), s = p0+p1;
            S[k] = s; A[2*k] = a0 = p0/s; A[2*k+1] = a1 = p1/s; ll += std::log(s);
        }
        double b0 = 1, b1 = 1;
        for (uint32_t k = L; k-- > 0;) {
            const double q0 = A[2*k]*b0, q1 = A[2*k+1]*b1, r = y[b+k]*.5; m[0] += q0; m[1] += q1; w[0] += q0*r; w[1] += q1*r;
            if (!k) break;
            const double x0 = E[2*k]*b0/S[k], x1 = E[2*k+1]*b1/S[k], c0 = A[2*k-2], c1 = A[2*k-1];
            N[0] += c0*T[0]*x0; N[1] += c0*T[1]*x1; N[2] += c1*T[2]*x0; N[3] += c1*T[3]*x1;
            b0 = T[0]*x0+T[1]*x1; b1 = T[2]*x0+T[3]*x1;
        }
    }
    for (int i = 0; i < 4; ++i) out[i] = N[i];
    out[4] = m[0]; out[5] = m[1]; out[6] = w[0]; out[7] = w[1]; out[8] = ll;
}
