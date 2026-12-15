// Unit tests for STORM::polarization::scatterKleinNishina:
//  1. 90-degree Thomson limit (alpha << 1): unpolarized -> P = 100% (q'=1, u'=0),
//     exact preservation of fixed MACE cosTheta, unit/orthogonal basis invariants.
//  2. Polarized azimuthal rejection parity: exact <cos(2 phi)> = -1 / (2 A_KN)
//     in both Thomson (alpha -> 0: -0.5) and relativistic (alpha = 1: -1/3) regimes,
//     and marginal phi acceptance = 1/2.
//  3. Relativistic KN depolarization: unpolarized 90-degree scattering recovers
//     q' = (1 + alpha) / (1 + alpha + alpha^2) to machine precision, and
//     q'^2 + u'^2 <= 1 holds across 50,000 randomized (alpha, mu, q, u, k, e) states.
//  4. Degenerate forward (mu = +1, 1 - 1e-14) and backward (mu = -1, -1 + 1e-14)
//     limits: zero 0/0 NaN, zero sign flip, continuous limit of KN Mueller matrix.
//  5. Non-finite Stokes recovery and scripted 10,000-rejection fallback.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include <units/units.hpp>
#include "radiation/Polarization.hpp"
#include "utils/CounterRNG.hpp"

#ifndef MONTECARLO_POLARIZATION
#error "klein_nishina_polarization_test requires MONTECARLO_POLARIZATION"
#endif

namespace {

struct TestPoint
{
    using coord_type = double;
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    TestPoint() = default;
    TestPoint(double xx, double yy, double zz) : x(xx), y(yy), z(zz) {}
};

TestPoint operator+(TestPoint const &a, TestPoint const &b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
TestPoint operator-(TestPoint const &a, TestPoint const &b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
TestPoint operator*(TestPoint const &a, double s) { return {a.x * s, a.y * s, a.z * s}; }
TestPoint operator/(TestPoint const &a, double s) { return {a.x / s, a.y / s, a.z / s}; }
TestPoint &operator/=(TestPoint &a, double s) { a.x /= s; a.y /= s; a.z /= s; return a; }

struct TestRadiationState
{
    double pendingMeanScatterings = 0.0;
};

struct TestParticle
{
    TestPoint velocity;
    TestPoint polarizationBasis;
    double stokesQ = 0.0;
    double stokesU = 0.0;
    bool polarizationInitialized = false;
    TestRadiationState radiationState;
};

namespace pol = STORM::polarization;
namespace fb = STORM::fallback;

constexpr double kSpeed = units::clight;

void require(bool cond, char const *msg)
{
    if(!cond)
    {
        throw std::runtime_error(msg);
    }
}

void checkInvariants(TestParticle const &p, TestPoint const &kIn, double expectedCosTheta, double tol = 1.0e-11)
{
    double const vNorm = fb::abs(p.velocity);
    double const eNorm = fb::abs(p.polarizationBasis);
    require(std::isfinite(vNorm) && std::abs(vNorm / kSpeed - 1.0) < tol, "velocity speed invariant violated");
    require(std::isfinite(eNorm) && std::abs(eNorm - 1.0) < tol, "polarization basis unit invariant violated");
    TestPoint const kOut = p.velocity / vNorm;
    require(std::abs(fb::ScalarProd(kOut, p.polarizationBasis)) < tol, "basis not orthogonal to kOut");
    require(std::abs(fb::ScalarProd(kIn, kOut) - expectedCosTheta) < tol, "fixed cosTheta was distorted");
    require(std::isfinite(p.stokesQ) && std::isfinite(p.stokesU), "non-finite Stokes parameters");
    require(p.stokesQ * p.stokesQ + p.stokesU * p.stokesU <= 1.0 + 1.0e-14, "polarization degree exceeded 1");
    require(p.polarizationInitialized, "polarizationInitialized not set");
}

TestPoint randomUnit(std::mt19937_64 &rng)
{
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    double const mu = u(rng);
    double const phi = pol::kPi * u(rng);
    double const s = std::sqrt(std::max(0.0, 1.0 - mu * mu));
    return {s * std::cos(phi), s * std::sin(phi), mu};
}

void testThomsonAndRelativistic90Deg()
{
    std::mt19937_64 rng(20261215);
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    auto u01 = [&]() { return dist(rng); };

    double const alphas[] = {1.0e-8, 1.0e-3, 0.1, 1.0, 5.0, 100.0};
    for(double const alpha : alphas)
    {
        double const expectedQ = (1.0 + alpha) / (1.0 + alpha + alpha * alpha);
        for(int trial = 0; trial < 200; ++trial)
        {
            TestPoint const kIn = randomUnit(rng);
            TestParticle p;
            p.velocity = kIn * kSpeed;
            p.polarizationBasis = pol::choosePerpendicularBasis(kIn);
            p.stokesQ = 0.0;
            p.stokesU = 0.0;
            p.polarizationInitialized = true;

            pol::scatterKleinNishina<TestPoint>(p, alpha * units::me_c2, 0.0, u01);
            checkInvariants(p, kIn, 0.0);
            require(std::abs(p.stokesQ - expectedQ) < 1.0e-12,
                    "90-deg KN depolarization does not match analytic (1+a)/(1+a+a^2)");
            require(std::abs(p.stokesU) < 1.0e-12,
                    "90-deg unpolarized KN scatter produced non-zero U");
            // Check basis is indeed parallel to kIn x kOut (the scattering-plane normal).
            TestPoint const kOut = p.velocity / fb::abs(p.velocity);
            TestPoint const nExpected = pol::safeNormalize(fb::CrossProduct(kIn, kOut), TestPoint(0, 0, 1));
            require(fb::abs(p.polarizationBasis - nExpected) < 1.0e-11,
                    "basis is not aligned with +normalize(k_in x k_out)");
        }
    }
    std::printf("90-deg Thomson + relativistic KN depolarization       PASS\n");
}

void testAzimuthalDistributionParity()
{
    // Incident photon along +z, 100% linearly polarized along +x (q = +1, u = 0, basis = +x).
    // For scattering at mu = 0 (90 deg), kOut = (cos phi, sin phi, 0),
    // n(phi) = k x kOut = (-sin phi, cos phi, 0).
    // q_n = -(q cos 2phi + u sin 2phi) = -cos 2phi.
    // Differential cross section p(phi) proportional to A_KN - cos(2 phi),
    // where A_KN = 1 + alpha^2 / (1 + alpha).
    // Therefore <cos(2 phi)> = -1 / (2 A_KN) and <sin(2 phi)> = 0.
    // Also check marginal acceptance is 1/2 (average tries per accepted draw == 2.0).
    std::mt19937_64 rng(991177);
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    std::uint64_t drawCount = 0;
    auto u01 = [&]() { ++drawCount; return dist(rng); };

    struct Case { double alpha; double expectedCos2Phi; };
    Case const cases[] = {
        {1.0e-6, -0.5},          // Thomson: A_KN = 1.0 -> -1/2
        {1.0,    -1.0 / 3.0},    // Relativistic alpha=1: A_KN = 1.5 -> -1/3
        {3.0,    -4.0 / 26.0}    // Relativistic alpha=3: A_KN = 1 + 9/4 = 13/4 -> -2/13
    };

    constexpr int N = 200000;
    for(Case const &c : cases)
    {
        drawCount = 0;
        double sumCos2 = 0.0;
        double sumSin2 = 0.0;
        for(int i = 0; i < N; ++i)
        {
            TestParticle p;
            p.velocity = TestPoint(0.0, 0.0, kSpeed);
            p.polarizationBasis = TestPoint(1.0, 0.0, 0.0);
            p.stokesQ = 1.0;
            p.stokesU = 0.0;
            p.polarizationInitialized = true;

            pol::scatterKleinNishina<TestPoint>(p, c.alpha * units::me_c2, 0.0, u01);
            TestPoint const kOut = p.velocity / fb::abs(p.velocity);
            double const cosPhi = kOut.x;
            double const sinPhi = kOut.y;
            sumCos2 += cosPhi * cosPhi - sinPhi * sinPhi;
            sumSin2 += 2.0 * sinPhi * cosPhi;
            // For q=+1 along +x and mu=0, q' = (1 + q_n) / (A_KN + q_n) >= 0 and u' = 0.
            require(p.stokesQ >= -1.0e-12 && std::abs(p.stokesU) < 1.0e-12,
                    "polarized 90-deg KN scatter produced unexpected Stokes sign");
        }
        double const meanCos2 = sumCos2 / static_cast<double>(N);
        double const meanSin2 = sumSin2 / static_cast<double>(N);
        // Each trial consumes 2 draws (phi, acceptance U); acceptance = 1/2 => 4 draws/event.
        double const meanDraws = static_cast<double>(drawCount) / static_cast<double>(N);
        require(std::abs(meanCos2 - c.expectedCos2Phi) < 8.0e-3,
                "azimuthal <cos(2phi)> does not match exact polarized KN distribution");
        require(std::abs(meanSin2) < 8.0e-3,
                "azimuthal <sin(2phi)> breaks symmetry");
        require(std::abs(meanDraws - 4.0) < 0.05,
                "marginal phi acceptance deviates from exact 1/2");
    }
    std::printf("Azimuthal KN rejection parity & 1/2 acceptance        PASS\n");
}

void testRandomizedStatesAndDegenerateLimits()
{
    std::mt19937_64 rng(424242);
    std::uniform_real_distribution<double> u01Dist(0.0, 1.0);
    auto u01 = [&]() { return u01Dist(rng); };

    // 50,000 randomized (alpha, mu, q, u, k, non-orthogonal basis) states.
    for(int i = 0; i < 50000; ++i)
    {
        TestPoint const kIn = randomUnit(rng);
        TestParticle p;
        p.velocity = kIn * kSpeed;
        TestPoint rawBasis = randomUnit(rng);
        p.polarizationBasis = rawBasis - kIn * (0.5 * fb::ScalarProd(rawBasis, kIn));
        double const deg = (i % 5 == 0) ? 1.0 : ((i % 5 == 1) ? 0.0 : u01());
        double const ang = 2.0 * pol::kPi * u01();
        p.stokesQ = deg * std::cos(ang);
        p.stokesU = deg * std::sin(ang);
        p.polarizationInitialized = (i % 13 != 0);
        if(!p.polarizationInitialized)
        {
            p.stokesQ = p.stokesU = 0.0;
        }
        double const logAlpha = -8.0 + 11.0 * u01(); // 1e-8 to 1e3
        double const eCo = std::pow(10.0, logAlpha) * units::me_c2;
        double const mu = 2.0 * u01() - 1.0;

        pol::scatterKleinNishina<TestPoint>(p, eCo, mu, u01);
        checkInvariants(p, kIn, mu, 1.0e-10);
    }

    // Degenerate forward (mu = +1, 1 - 1e-14) and backward (mu = -1, -1 + 1e-14) limits.
    // Rotate (p.stokesQ, p.stokesU) from p.polarizationBasis back into the reference
    // basis eRef = proj_{perp kOut}(1, 0, 0) to verify EXACT physical continuity across
    // the sinTheta = 1e-12 threshold (for mu = 1 - 1e-14, sinTheta ~ 1.4e-7 > 1e-12 so
    // the basis rotates to n(phi), while the physical Stokes state in eRef stays continuous!).
    for(double const mu : {1.0, 1.0 - 1.0e-14, 1.0 - 1.0e-26, -1.0, -1.0 + 1.0e-14, -1.0 + 1.0e-26})
    {
        TestPoint const kIn(0.0, 0.0, 1.0);
        TestParticle p;
        p.velocity = kIn * kSpeed;
        TestPoint const eInit(1.0, 0.0, 0.0);
        p.polarizationBasis = eInit;
        p.stokesQ = 0.6;
        p.stokesU = -0.5;
        p.polarizationInitialized = true;

        double const alpha = 1.5;
        pol::scatterKleinNishina<TestPoint>(p, alpha * units::me_c2, mu, u01);
        checkInvariants(p, kIn, mu, 1.0e-10);

        TestPoint const kOut = p.velocity / fb::abs(p.velocity);
        TestPoint eRef = eInit - kOut * fb::ScalarProd(eInit, kOut);
        eRef = eRef / fb::abs(eRef);
        TestPoint const fOut = fb::CrossProduct(kOut, p.polarizationBasis);
        double const c = std::clamp(fb::ScalarProd(p.polarizationBasis, eRef), -1.0, 1.0);
        double const s = fb::ScalarProd(fOut, eRef);
        double const c2 = c * c - s * s;
        double const s2 = 2.0 * c * s;
        double const qInRef = p.stokesQ * c2 + p.stokesU * s2;
        double const uInRef = -p.stokesQ * s2 + p.stokesU * c2;

        if(mu > 0.0)
        {
            require(std::abs(qInRef - 0.6) < 1.0e-11 && std::abs(uInRef - (-0.5)) < 1.0e-11,
                    "forward degenerate KN scatter altered physical Stokes parameters");
        }
        else
        {
            // At mu = -1, x = 2*alpha = 3.0, deltaKN = 9/4 = 2.25, A_KN = 4.25, depol = 2/4.25.
            double const x = 2.0 * alpha;
            double const aKN = 2.0 + x * x / (1.0 + x);
            double const depol = 2.0 / aKN;
            require(std::abs(qInRef - 0.6 * depol) < 1.0e-10 &&
                    std::abs(uInRef - (0.5 * depol)) < 1.0e-10,
                    "backward degenerate KN scatter failed continuous limit / sign convention");
        }
    }

    // Non-finite Stokes recovery + scripted 10,000-rejection fallback.
    {
        TestParticle p;
        p.velocity = TestPoint(0.0, 0.0, kSpeed);
        p.polarizationBasis = TestPoint(1.0, 0.0, 0.0);
        p.stokesQ = std::numeric_limits<double>::quiet_NaN();
        p.stokesU = 0.4;
        p.polarizationInitialized = true;
        int draws = 0;
        auto scripted = [&]() { ++draws; return 0.999999; }; // always rejects if qn=0 (2*0.999999 > 1)
        pol::scatterKleinNishina<TestPoint>(p, 0.1 * units::me_c2, 0.0, scripted);
        checkInvariants(p, TestPoint(0.0, 0.0, 1.0), 0.0);
        require(draws == 20001, "expected 10,000 rejections + 1 fallback azimuth draw");
    }

    std::printf("50,000 randomized + degenerate + fallback KN states   PASS\n");
}

} // namespace

int main()
{
    try
    {
        testThomsonAndRelativistic90Deg();
        testAzimuthalDistributionParity();
        testRandomizedStatesAndDegenerateLimits();
        std::printf("klein_nishina_polarization_test PASSED\n");
        return 0;
    }
    catch(std::exception const &e)
    {
        std::fprintf(stderr, "klein_nishina_polarization_test FAILED: %s\n", e.what());
        return 1;
    }
}
