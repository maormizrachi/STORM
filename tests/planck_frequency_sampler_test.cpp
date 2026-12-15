// Verifies STORM::planck_sampling against direct 56-step bisection of
// planck_integral::planck_integral across Rayleigh-Jeans, Planck peak (x = 2
// stitch), and extreme Wien regimes, and verifies computeGroupPlanckPdf matches
// direct planck_integral evaluations.

#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "radiation/observer/PlanckFrequencySampler.hpp"

namespace {

void require(bool condition, char const *message)
{
    if(!condition)
        throw std::runtime_error(message);
}

double referenceBisection(double const a, double const b, double const u)
{
    double const total = planck_integral::planck_integral(a, b);
    double const target = u * total;
    double lo = a;
    double hi = b;
    for(int iter = 0; iter < 56; ++iter)
    {
        double const mid = 0.5 * (lo + hi);
        if(!(mid > a) || !(mid < b))
            break;
        if(planck_integral::planck_integral(a, mid) < target)
            lo = mid;
        else
            hi = mid;
    }
    return 0.5 * (lo + hi);
}

void testRangeInversion()
{
    struct Range { double a; double b; };
    std::vector<Range> const ranges = {
        {0.0, 1.5},
        {1.0e-8, 1.0e-4},
        {0.1, 1.999},
        {0.5, 2.0},
        {2.0, 10.0},
        {1.99, 2.01},
        {1.0e-7, 88.0},   // T = 1.32e8 K over [1e-3 eV, 1e6 eV]
        {0.0, 100.0},
        {2.001, 5.0},
        {5.0, 100.0},
        {50.0, 500.0},
        {100.0, 1000.0},
    };
    std::vector<double> const quantiles = {
        1.0e-9, 1.0e-6, 1.0e-3, 0.05, 0.181145, 0.181146, 0.25, 0.5, 0.75, 0.99, 1.0 - 1.0e-6, 1.0 - 1.0e-9
    };

    for(Range const &r : ranges)
    {
        double prev = r.a;
        for(double const u : quantiles)
        {
            bool valid = false;
            double const x = STORM::planck_sampling::sampleDimensionlessPlanckInRange(r.a, r.b, u, valid);
            require(valid, "valid range must set valid = true");
            require(std::isfinite(x) && x >= r.a && x <= r.b, "sampled x must lie in [a, b]");
            require(x >= prev - 1.0e-15 * std::max(1.0, x), "sampled x must be monotone in u");
            prev = x;

            double const total = planck_integral::planck_integral(r.a, r.b);
            // Direct CDF residual check (using cancellation-free upper tail when
            // x > x_clark and u > 0.5, since 1 + Clark_series(x) cancels near 1).
            bool const nearStitch = std::abs(x - planck_integral::x_clark) <= 1.0e-11;
            if(!nearStitch)
            {
                if(u > 0.5 && x > planck_integral::x_clark && x < r.b)
                {
                    double const upperCdf = planck_integral::planck_integral(x, r.b) / total;
                    double const expected = 1.0 - u;
                    double const absErr = std::abs(upperCdf - expected);
                    // On narrow straddling intervals, 1 + coeff*(fb - fa) has
                    // rounding floor ~ eps / total.
                    double const tol = 1.0e-10 * expected + 1.0e-14 / std::min(total, 1.0);
                    if(!(absErr <= tol))
                    {
                        std::cerr << "Upper CDF err on [" << r.a << ", " << r.b << "] u=" << u
                                  << " x=" << x << " upperCdf=" << upperCdf << " expected=" << expected
                                  << " absErr=" << absErr << " tol=" << tol << "\n";
                        throw std::runtime_error("upper-tail CDF residual exceeded tolerance");
                    }
                }
                else if(x > r.a)
                {
                    double const cdf = planck_integral::planck_integral(r.a, x) / total;
                    double const absErr = std::abs(cdf - u);
                    double const tol = 1.0e-10 * u + 1.0e-14 / std::min(total, 1.0);
                    if(!(absErr <= tol))
                    {
                        std::cerr << "Lower CDF err on [" << r.a << ", " << r.b << "] u=" << u
                                  << " x=" << x << " cdf=" << cdf << " absErr=" << absErr << " tol=" << tol << "\n";
                        throw std::runtime_error("lower-tail CDF residual exceeded tolerance");
                    }
                }
            }
            // Agreement with legacy 56-step bisection where bisection is not
            // limited by 1 + Clark_series(x) cancellation near u = 1.
            if(u <= 0.999)
            {
                double const ref = referenceBisection(r.a, r.b, u);
                double const scale = std::max({std::abs(ref), std::abs(x), 1.0e-30});
                double const relErr = std::abs(x - ref) / scale;
                double const tol = std::max(1.0e-10, 4.0 * (r.b - r.a) * std::ldexp(1.0, -55) / scale);
                if(!(relErr <= tol))
                {
                    std::cerr << "Mismatch on [" << r.a << ", " << r.b << "] u=" << u
                              << " got=" << x << " ref=" << ref << " relErr=" << relErr << " tol=" << tol << "\n";
                    throw std::runtime_error("Newton Planck sampler disagreed with reference bisection");
                }
            }
        }
    }

    // Extreme upper bound (b > 1e102 where b^3 overflows): must not produce NaN.
    {
        bool valid = false;
        double const x = STORM::planck_sampling::sampleDimensionlessPlanckInRange(10.0, 1.0e120, 0.5, valid);
        double const ref = referenceBisection(10.0, 700.0, 0.5);
        require(valid && std::isfinite(x), "huge upper bound must remain finite and valid");
        require(std::abs(x - ref) <= 1.0e-10 * ref, "huge upper bound matches finite-cutoff tail");
    }

    // Deep underflow (a >= 750): must report valid = false and return midpoint.
    {
        bool valid = true;
        double const x = STORM::planck_sampling::sampleDimensionlessPlanckInRange(800.0, 1000.0, 0.5, valid);
        require(!valid && x == 900.0, "deep underflow returns midpoint with valid = false");
    }
}

void testGroupPdf()
{
    constexpr double kEv = 1.602176634e-12;
    constexpr std::size_t kG = 10;
    std::array<double, kG + 1> const bounds = {
        1.0e-3 * kEv, 1.0e-1 * kEv, 1.0 * kEv, 3.0 * kEv, 10.0 * kEv,
        30.0 * kEv, 1.0e2 * kEv, 1.0e3 * kEv, 1.0e4 * kEv, 1.0e5 * kEv, 1.0e6 * kEv
    };
    std::vector<double> const temperatures = {
        1.0e2, 1.0e4, 1.0e6, 1.32e8, 1.0e11,
        // Temperature chosen so boundary[4] / kT == 2.0 exactly (stitch test).
        bounds[4] / (2.0 * units::k_boltz)
    };
    for(double const T : temperatures)
    {
        double const kT = units::k_boltz * T;
        auto const pdf = STORM::planck_sampling::computeGroupPlanckPdf<kG>(bounds, kT);
        std::array<double, kG> ref{};
        double total = 0.0;
        for(std::size_t g = 0; g < kG; ++g)
        {
            double const m = planck_integral::planck_integral(bounds[g] / kT, bounds[g + 1] / kT);
            ref[g] = (m > 0.0 && std::isfinite(m)) ? m : 0.0;
            total += ref[g];
        }
        require(total > 0.0, "test temperature should have positive Planck mass");
        double sum = 0.0;
        for(std::size_t g = 0; g < kG; ++g)
        {
            ref[g] /= total;
            sum += pdf[g];
            require(std::abs(pdf[g] - ref[g]) <= 1.0e-15, "computeGroupPlanckPdf must match direct planck_integral");
        }
        require(std::abs(sum - 1.0) <= 1.0e-14, "group PDF must sum to 1");
    }

    // Extreme cold fallback where every group underflows -> peak group gets 1.0.
    {
        double const kT = units::k_boltz * 1.0e-6;
        auto const pdf = STORM::planck_sampling::computeGroupPlanckPdf<kG>(bounds, kT);
        require(pdf[0] == 1.0, "extreme cold fallback selects lowest group");
    }
}

} // namespace

int main()
{
    try
    {
        testRangeInversion();
        testGroupPdf();
    }
    catch(std::exception const &error)
    {
        std::cerr << "planck_frequency_sampler_test FAILED: " << error.what() << "\n";
        return 1;
    }
    std::cout << "planck_frequency_sampler_test passed\n";
    return 0;
}
