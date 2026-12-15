// Unit tests for STORM::ddmc::SolveCoupledComptonAbsorptionBand and
// SolveCoupledComptonAbsorptionDistribution (DDMCComptonStep.hpp):
//  1. M-matrix positivity, survival in [0, 1], and adaptive m = 2^k substeps
//     across stiff absorption + Compton regimes.
//  2. Exact discrete detailed-balance Planck / Bose-Einstein stationarity for
//     arbitrary step size dt (both photon number N_g and energy E_g = N_g C_g
//     preserved to < 1e-13).
//  3. Coupled absorption + Compton upscattering: strong low-group sigma_{a,0}
//     with upscatter into transparent group 1 yields strictly higher survival
//     than pure absorption exp(-c f sigma_{a,0} dt) and matches fine-step ODE.
//  4. Stochastic sampling parity of SolveCoupledComptonAbsorptionBand against
//     the exact M-matrix distribution prob[g] / survival.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <random>
#include <stdexcept>

#include <units/units.hpp>
#include "radiation/ddmc/DDMCComptonStep.hpp"

namespace {

void require(bool cond, char const *msg)
{
    if(!cond)
    {
        throw std::runtime_error(msg);
    }
}

void testStiffPositivityAndSubsteps()
{
    constexpr std::size_t G = 10;
    std::array<double, G> sigmaAbs{};
    std::array<std::array<double, G>, G> qBand{};
    sigmaAbs[0] = 1.0e-4;
    sigmaAbs[1] = 1.0e-6;
    sigmaAbs[2] = 1.0e-8;
    for(std::size_t g = 0; g < 6; ++g)
    {
        if(g + 1 < 6) qBand[g][g + 1] = 1.0e5 * static_cast<double>(g + 1);
        if(g > 0)     qBand[g][g - 1] = 0.4e5 * static_cast<double>(g);
    }

    double const dts[] = {0.0, 1.0e-12, 1.0e-7, 1.0e-5, 1.0e-2, 1.0e2};
    for(double const dt : dts)
    {
        auto const dist = STORM::ddmc::SolveCoupledComptonAbsorptionDistribution<G>(
            0, 6, dt, units::clight, 1.0, sigmaAbs, qBand);
        require(dist.valid, "M-matrix distribution solve returned invalid");
        require(dist.survival >= 0.0 && dist.survival <= 1.0, "survival out of [0, 1]");
        double sumP = 0.0;
        for(std::size_t g = 0; g < 6; ++g)
        {
            require(std::isfinite(dist.prob[g]) && dist.prob[g] >= 0.0, "negative probability entry");
            require(std::isfinite(dist.timeAvgProb[g]) && dist.timeAvgProb[g] >= 0.0, "negative timeAvgProb");
            sumP += dist.prob[g];
        }
        require(std::abs(sumP - dist.survival) <= 1.0e-13, "survival does not match sum of probabilities");
        require(dist.substeps <= 64, "substeps exceeded cap 2^6 = 64");
    }

    // Single-group fast path (M == 1): exact analytic exponential survival.
    {
        double const dt = 1.0e-6;
        auto const dist = STORM::ddmc::SolveCoupledComptonAbsorptionDistribution<G>(
            0, 1, dt, units::clight, 1.0, sigmaAbs, qBand);
        double const expected = std::exp(-units::clight * sigmaAbs[0] * dt);
        require(dist.valid && std::abs(dist.survival - expected) <= 1.0e-14,
                "single-group fast path does not match analytic exponential");
    }

    // Invalid inputs cleanly return valid == false.
    {
        auto const bad = STORM::ddmc::SolveCoupledComptonAbsorptionDistribution<G>(
            6, 6, 1.0, units::clight, 1.0, sigmaAbs, qBand);
        require(!bad.valid, "out-of-band sourceGroup should fail validation");
    }
    std::printf("M-matrix positivity, survival bounds & substeps       PASS\n");
}

void testExactDetailedBalanceStationarity()
{
    constexpr std::size_t G = 8;
    constexpr std::size_t M = 6;
    // Geometric group centers over 6 decades.
    std::array<double, G + 1> edges{};
    std::array<double, G> centers{};
    edges[0] = 0.1 * units::ev;
    double const factor = std::pow(1.0e6, 1.0 / static_cast<double>(G));
    for(std::size_t g = 0; g < G; ++g)
    {
        edges[g + 1] = edges[g] * factor;
        centers[g] = std::sqrt(edges[g] * edges[g + 1]);
    }

    // Build discrete equilibrium photon numbers N_g^{eq} (Bose-Einstein / Planck shape)
    // and symmetric detailed-balance fluxes F_{g,g'} = N_g^{eq} Q_{g->g'} = N_{g'}^{eq} Q_{g'->g}.
    double const kT = 50.0 * units::ev;
    std::array<double, G> nEq{};
    std::array<double, G> eEq{};
    for(std::size_t g = 0; g < M; ++g)
    {
        double const x = centers[g] / kT;
        double const occ = 1.0 / std::expm1(x);
        double const dE = edges[g + 1] - edges[g];
        nEq[g] = centers[g] * centers[g] * dE * occ;
        eEq[g] = nEq[g] * centers[g];
    }

    std::array<double, G> zeroAbs{};
    std::array<std::array<double, G>, G> qBand{};
    for(std::size_t g = 0; g < M; ++g)
    {
        for(std::size_t gp = g + 1; gp < M; ++gp)
        {
            // Arbitrary positive symmetric detailed-balance flux coupling adjacent and non-adjacent groups.
            double const dist = static_cast<double>(gp - g);
            double const symFlux = std::sqrt(nEq[g] * nEq[gp]) * 1.0e6 * std::exp(-0.7 * dist);
            qBand[g][gp] = symFlux / nEq[g];
            qBand[gp][g] = symFlux / nEq[gp];
        }
    }

    // Evolve for multiple step sizes (including stiff dt * maxRate >> 100) and verify
    // BOTH photon number N_g and energy E_g = sum_{g0} E_{g0}^{eq} * p_{g0->g} * (C_g / C_{g0})
    // remain invariant to machine precision!
    for(double const dt : {1.0e-8, 1.0e-4, 1.0e-1})
    {
        std::array<double, M> nAfter{};
        std::array<double, M> eAfter{};
        for(std::size_t g0 = 0; g0 < M; ++g0)
        {
            auto const dist = STORM::ddmc::SolveCoupledComptonAbsorptionDistribution<G>(
                g0, M, dt, units::clight, 0.0, zeroAbs, qBand);
            require(dist.valid, "detailed-balance solve failed");
            require(std::abs(dist.survival - 1.0) <= 1.0e-13,
                    "pure-Compton survival deviated from 1");
            for(std::size_t g = 0; g < M; ++g)
            {
                nAfter[g] += nEq[g0] * dist.prob[g];
                eAfter[g] += eEq[g0] * dist.prob[g] * (centers[g] / centers[g0]);
            }
        }
        for(std::size_t g = 0; g < M; ++g)
        {
            double const relN = std::abs(nAfter[g] - nEq[g]) / std::max(nEq[g], 1.0e-300);
            double const relE = std::abs(eAfter[g] - eEq[g]) / std::max(eEq[g], 1.0e-300);
            require(relN < 1.0e-12, "Planck/Bose-Einstein photon number not stationary under M-matrix");
            require(relE < 1.0e-12, "Planck/Bose-Einstein group energy not stationary under M-matrix");
        }
    }
    std::printf("Exact detailed-balance Planck/BE stationarity (<1e-12) PASS\n");
}

void testCoupledAbsorptionAndOdeAccuracy()
{
    // 2-group analytical / fine-ODE comparison:
    // Group 0 has strong absorption a0 = c * f * sigma_{a,0} = 4.0 / s and upscatter q01 = 3.0 / s.
    // Group 1 has zero absorption (a1 = 0) and weak downscatter q10 = 0.5 / s.
    constexpr std::size_t G = 4;
    double const c = 1.0; // normalized units
    double const dt = 0.5;
    std::array<double, G> sigmaAbs{4.0, 0.0, 0.0, 0.0};
    std::array<std::array<double, G>, G> qBand{};
    qBand[0][1] = 3.0;
    qBand[1][0] = 0.5;

    // Fine explicit RK4 reference integration of dp/dt = (Q^T - diag(a)) p, p(0) = (1, 0).
    double p0Ref = 1.0, p1Ref = 0.0;
    int const nFine = 10000;
    double const hFine = dt / static_cast<double>(nFine);
    auto rhs = [&](double p0, double p1) -> std::pair<double, double>
    {
        return {-(4.0 + 3.0) * p0 + 0.5 * p1, 3.0 * p0 - 0.5 * p1};
    };
    for(int s = 0; s < nFine; ++s)
    {
        auto const [k10, k11] = rhs(p0Ref, p1Ref);
        auto const [k20, k21] = rhs(p0Ref + 0.5 * hFine * k10, p1Ref + 0.5 * hFine * k11);
        auto const [k30, k31] = rhs(p0Ref + 0.5 * hFine * k20, p1Ref + 0.5 * hFine * k21);
        auto const [k40, k41] = rhs(p0Ref + hFine * k30, p1Ref + hFine * k31);
        p0Ref += (hFine / 6.0) * (k10 + 2.0 * k20 + 2.0 * k30 + k40);
        p1Ref += (hFine / 6.0) * (k11 + 2.0 * k21 + 2.0 * k31 + k41);
    }
    double const sRef = p0Ref + p1Ref;

    auto const dist = STORM::ddmc::SolveCoupledComptonAbsorptionDistribution<G>(
        0, 2, dt, c, 1.0, sigmaAbs, qBand);
    require(dist.valid, "coupled absorption solve failed");
    double const pureAbsSurvival = std::exp(-4.0 * dt);
    require(dist.survival > pureAbsSurvival + 0.15,
            "upscattering to transparent group did not rescue survival above pure absorption");
    require(dist.survival < 1.0 - 0.1, "survival should remain strictly below 1 under absorption");
    // Adaptive substeps (stiffness = 0.5 * 7 = 3.5 -> m = 4) should track RK4 reference closely.
    require(std::abs(dist.survival - sRef) < 0.05,
            "coupled M-matrix survival deviates too far from exact ODE");

    // Exact discrete absorption conservation identity:
    //   1 - S == dt * sum_g (c * f * sigmaAbs[g] * timeAvgProb[g])
    // verified across moderate stiffness, extreme stiffness (stiffness = 1e6 where
    // trapezoidal flooring at 0.5/m = 7.8e-3 would fail by >100x), M == 1, and f == 0.
    auto checkDiscreteConservation = [](
        std::size_t g0, std::size_t M, double stepDt, double speedC, double fVal,
        std::array<double, G> const &sAbs,
        std::array<std::array<double, G>, G> const &qMat,
        double maxExpectedAvgG0)
    {
        auto const d = STORM::ddmc::SolveCoupledComptonAbsorptionDistribution<G>(
            g0, M, stepDt, speedC, fVal, sAbs, qMat);
        require(d.valid, "conservation check solve failed");
        double absorbedFromAvg = 0.0;
        double sumAvg = 0.0;
        for(std::size_t g = 0; g < M; ++g)
        {
            require(d.timeAvgProb[g] >= 0.0 && std::isfinite(d.timeAvgProb[g]),
                    "timeAvgProb must be finite and non-negative");
            absorbedFromAvg += stepDt * speedC * fVal * sAbs[g] * d.timeAvgProb[g];
            sumAvg += d.timeAvgProb[g];
        }
        double const lhs = 1.0 - d.survival;
        require(std::abs(lhs - absorbedFromAvg) < 1.0e-13,
                "discrete absorption conservation 1 - S == dt * sum(c f sigma_a timeAvgProb) failed");
        if(fVal == 0.0)
        {
            require(std::abs(sumAvg - 1.0) < 1.0e-13,
                    "pure-Compton sum(timeAvgProb) deviated from 1");
        }
        if(maxExpectedAvgG0 > 0.0)
        {
            require(d.timeAvgProb[g0] <= maxExpectedAvgG0,
                    "stiff absorption timeAvgProb[g0] was artificially floored (trapezoidal bias)");
        }
    };
    checkDiscreteConservation(0, 2, dt, c, 1.0, sigmaAbs, qBand, -1.0);
    checkDiscreteConservation(0, 2, dt, c, 0.0, sigmaAbs, qBand, -1.0);
    checkDiscreteConservation(0, 1, dt, c, 1.0, sigmaAbs, qBand, -1.0);
    {
        // Extreme stiff absorption: stiffness = 1e6, exact (1 - exp(-1e6))/1e6 = 1e-6 << 0.5/64 = 7.8e-3.
        std::array<double, G> stiffAbs{1.0e6, 1.0e3, 0.0, 0.0};
        std::array<std::array<double, G>, G> stiffQ{};
        stiffQ[0][1] = 10.0;
        stiffQ[1][0] = 5.0;
        checkDiscreteConservation(0, 2, 1.0, 1.0, 1.0, stiffAbs, stiffQ, 5.0e-5);
    }

    // Sampling parity check for SolveCoupledComptonAbsorptionBand.
    std::mt19937_64 rng(777888);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    constexpr int N = 100000;
    std::array<int, 2> counts{0, 0};
    for(int i = 0; i < N; ++i)
    {
        auto const res = STORM::ddmc::SolveCoupledComptonAbsorptionBand<G>(
            0, 2, dt, c, 1.0, sigmaAbs, qBand, u01(rng));
        require(res.valid && res.targetGroup < 2, "band sampler returned invalid target");
        require(std::abs(res.survival - dist.survival) <= 1.0e-15, "band sampler survival mismatch");
        ++counts[res.targetGroup];
    }
    double const empP0 = static_cast<double>(counts[0]) / static_cast<double>(N);
    double const expectedP0 = dist.prob[0] / dist.survival;
    require(std::abs(empP0 - expectedP0) < 0.01,
            "stochastic target group sampling does not match M-matrix distribution");
    std::printf("Coupled absorption+Compton ODE & sampling parity      PASS\n");
}

} // namespace

int main()
{
    try
    {
        testStiffPositivityAndSubsteps();
        testExactDetailedBalanceStationarity();
        testCoupledAbsorptionAndOdeAccuracy();
        std::printf("ddmc_compton_step_test PASSED\n");
        return 0;
    }
    catch(std::exception const &e)
    {
        std::fprintf(stderr, "ddmc_compton_step_test FAILED: %s\n", e.what());
        return 1;
    }
}
