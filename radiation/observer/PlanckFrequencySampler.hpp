#ifndef STORM_RADIATION_PLANCK_FREQUENCY_SAMPLER_HPP
#define STORM_RADIATION_PLANCK_FREQUENCY_SAMPLER_HPP

// Fast exact-CDF sampling of dimensionless Planck frequencies x = h*nu / (k*T)
// matching planck_integral::planck_integral(a, b) (Clark 1987). Uses the exact
// analytical derivatives of Clark_Taylor and Clark_series in safeguarded
// Newton-Raphson (converging in ~3-6 evaluations instead of 56 bisections) and
// avoids cancellation near both endpoints.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

#include <planck_integral/planck_integral.hpp>

namespace STORM::planck_sampling {

namespace detail {

inline constexpr double kPlanckCoeff = 15.0 / boost::math::pow<4>(M_PI);

// Evaluates planck_integral::Clark_Taylor(x) and its exact derivative d/dx.
inline std::pair<double, double> clarkTaylorValueAndDeriv(double const x)
{
    double const x2 = x * x;
    double const x3 = x2 * x;
    double const val = x3 * (1.0 / 3.0 + x * (-1.0 / 8.0 + x * (1.0 / 60.0
        + x2 * (-1.0 / 5040.0 + x2 * (1.0 / 272160.0
        + x2 * (-1.0 / 13305600.0 + x2 / 622702080.0))))));
    double const deriv = x2 * (1.0 + x * (-1.0 / 2.0 + x * (1.0 / 12.0
        + x2 * (-1.0 / 720.0 + x2 * (1.0 / 30240.0
        + x2 * (-1.0 / 1209600.0 + x2 / 47900160.0))))));
    return {val, deriv};
}

// Evaluates planck_integral::Clark_series(x) safely (avoiding x^3 overflow ->
// inf * 0 = NaN when x >= 746 where exp(-x) underflows to 0 in binary64).
inline double safeClarkSeries(double const x)
{
    if(x >= 746.0)
    {
        return 0.0;
    }
    return planck_integral::Clark_series(x);
}

// Evaluates planck_integral::Clark_series(x) and its exact derivative d/dx.
// Note that d/dx[-1/n * (x^3 + 3/n x^2 + 6/n^2 x + 6/n^3) * exp(-n*x)] = x^3 * exp(-n*x).
inline std::pair<double, double> clarkSeriesValueAndDeriv(double const x)
{
    if(x >= 746.0)
    {
        return {0.0, 0.0};
    }
    double const x2 = x * x;
    double const x3 = x2 * x;
    double sum = 0.0;
    double expSum = 0.0;
    double const ex = std::exp(-x);
    double expn = ex;
    for(int n = 1; n <= planck_integral::N_clark; ++n)
    {
        double const inv = 1.0 / static_cast<double>(n);
        sum += inv * (x3 + inv * (3.0 * x2 + 6.0 * inv * (x + inv))) * expn;
        expSum += expn;
        expn *= ex;
    }
    return {-sum, x3 * expSum};
}

template<typename EvalFn>
inline double solveMonotoneRoot(double lo, double hi, double const targetVal,
                                double const xGuess, EvalFn &&eval)
{
    double const initialSpan = hi - lo;
    double x = (xGuess > lo && xGuess < hi) ? xGuess : 0.5 * (lo + hi);
    for(int iter = 0; iter < 64; ++iter)
    {
        auto const [val, deriv] = eval(x);
        double const diff = val - targetVal;
        if(diff == 0.0)
        {
            return x;
        }
        if(diff < 0.0)
        {
            lo = x;
        }
        else
        {
            hi = x;
        }
        double const bracketTol = std::max(
            1.0e-13 * std::min(hi, initialSpan),
            4.0 * std::numeric_limits<double>::epsilon() * std::max(hi, std::numeric_limits<double>::min()));
        if(hi - lo <= bracketTol)
        {
            return 0.5 * (lo + hi);
        }
        double next = 0.5 * (lo + hi);
        if(deriv > 0.0 && std::isfinite(deriv))
        {
            double const step = diff / deriv;
            double const candidate = x - step;
            if(candidate > lo && candidate < hi)
            {
                double const stepTol = std::max(
                    1.0e-13 * std::min(x, initialSpan),
                    4.0 * std::numeric_limits<double>::epsilon() * std::max(x, std::numeric_limits<double>::min()));
                if(std::abs(step) <= stepTol)
                {
                    return candidate;
                }
                next = candidate;
            }
        }
        x = next;
    }
    return 0.5 * (lo + hi);
}

inline double initialGuessTaylor(double const a, double const b, double const u)
{
    if(!(b > 0.0))
    {
        return 0.5 * (a + b);
    }
    double const r = a / b;
    double const r3 = r * r * r;
    return b * std::cbrt(r3 + u * (1.0 - r3));
}

inline double initialGuessSeries(double const a, double const b, double const oneMinusU)
{
    if(b - a <= 1.0)
    {
        return b - oneMinusU * (b - a);
    }
    double const clamped = std::max(oneMinusU, std::numeric_limits<double>::min());
    double const guess = a - std::log(clamped);
    return (guess > a && guess < b) ? guess : 0.5 * (a + b);
}

} // namespace detail

// Computes the normalized multigroup Planck PDF over contiguous boundaries
// [boundaries[g], boundaries[g + 1]] at temperature kT [erg], matching
// planck_integral::planck_integral bit-for-bit while evaluating each boundary
// only once. Falls back to the group containing the Planck peak when the total
// integral underflows.
template<std::size_t NumGroups>
inline std::array<double, NumGroups> computeGroupPlanckPdf(
    std::array<double, NumGroups + 1> const &boundaries, double const kT)
{
    constexpr double kXClark = planck_integral::x_clark;
    std::array<double, NumGroups + 1> x{};
    std::array<double, NumGroups + 1> clarkVal{};
    for(std::size_t i = 0; i <= NumGroups; ++i)
    {
        x[i] = boundaries[i] / kT;
        clarkVal[i] = (x[i] > kXClark)
            ? detail::safeClarkSeries(x[i])
            : planck_integral::Clark_Taylor(x[i]);
    }
    std::array<double, NumGroups> pdf{};
    double total = 0.0;
    for(std::size_t group = 0; group < NumGroups; ++group)
    {
        double mass = 0.0;
        if(x[group] < x[group + 1])
        {
            if(x[group] == kXClark || x[group + 1] == kXClark)
            {
                mass = planck_integral::planck_integral(x[group], x[group + 1]);
            }
            else if(x[group] > kXClark || x[group + 1] < kXClark)
            {
                mass = detail::kPlanckCoeff * (clarkVal[group + 1] - clarkVal[group]);
            }
            else
            {
                mass = 1.0 + detail::kPlanckCoeff * (clarkVal[group + 1] - clarkVal[group]);
            }
        }
        pdf[group] = (mass > 0.0 && std::isfinite(mass)) ? mass : 0.0;
        total += pdf[group];
    }
    if(total > 0.0 && std::isfinite(total))
    {
        for(double &value : pdf)
        {
            value /= total;
        }
        return pdf;
    }
    double const peakEnergy = 2.8214393721220789 * kT;
    std::size_t fallbackGroup = 0;
    while(fallbackGroup + 1 < NumGroups && peakEnergy >= boundaries[fallbackGroup + 1])
    {
        ++fallbackGroup;
    }
    pdf[fallbackGroup] = 1.0;
    return pdf;
}

// Samples x in [a, b] from the dimensionless Planck CDF defined by
// planck_integral::planck_integral(a, x) / planck_integral::planck_integral(a, b)
// for quantile u in (0, 1). Sets `valid = false` and returns 0.5 * (a + b) if
// the range is invalid or planck_integral(a, b) is not positive and finite.
inline double sampleDimensionlessPlanckInRange(double const a, double const b,
                                               double const u, bool &valid)
{
    valid = false;
    if(!(a >= 0.0) || !(a < b) || !std::isfinite(a) || !std::isfinite(b))
    {
        return 0.5 * (a + b);
    }

    constexpr double kXClark = planck_integral::x_clark;
    if(b < kXClark)
    {
        double const fa = planck_integral::Clark_Taylor(a);
        double const fb = planck_integral::Clark_Taylor(b);
        double const span = fb - fa;
        double const total = detail::kPlanckCoeff * span;
        if(!(total > 0.0) || !std::isfinite(total) || !(span > 0.0))
        {
            return 0.5 * (a + b);
        }
        valid = true;
        if(u <= 0.0) return a;
        if(u >= 1.0) return b;
        double const targetVal = (u <= 0.5) ? (fa + u * span) : (fb - (1.0 - u) * span);
        double const xGuess = detail::initialGuessTaylor(a, b, u);
        return detail::solveMonotoneRoot(a, b, targetVal, xGuess, detail::clarkTaylorValueAndDeriv);
    }

    if(a > kXClark)
    {
        double const fa = detail::safeClarkSeries(a);
        double const fb = detail::safeClarkSeries(b);
        double const span = fb - fa;
        double const total = detail::kPlanckCoeff * span;
        if(!(total > 0.0) || !std::isfinite(total) || !(span > 0.0))
        {
            return 0.5 * (a + b);
        }
        valid = true;
        if(u <= 0.0) return a;
        if(u >= 1.0) return b;
        double const oneMinusU = 1.0 - u;
        double const targetVal = (u <= 0.5) ? (fa + u * span) : (fb - oneMinusU * span);
        // For x >= 746, Clark_series(x) == 0 in binary64, so any root with
        // targetVal < 0 lies strictly below min(b, 746).
        double const hiBound = (b > 746.0 && a < 746.0) ? 746.0 : b;
        double const xGuess = detail::initialGuessSeries(a, hiBound, oneMinusU);
        return detail::solveMonotoneRoot(a, hiBound, targetVal, xGuess, detail::clarkSeriesValueAndDeriv);
    }

    // Straddles (or touches) the stitch point x_clark = 2.0.
    double const fa = planck_integral::Clark_Taylor(a);
    double const fb = detail::safeClarkSeries(b);
    double const total = 1.0 + detail::kPlanckCoeff * (fb - fa);
    if(!(total > 0.0) || !std::isfinite(total))
    {
        return 0.5 * (a + b);
    }
    valid = true;
    if(u <= 0.0) return a;
    if(u >= 1.0) return b;

    static double const kTaylorAtStitch = planck_integral::Clark_Taylor(kXClark);
    static double const kSeriesAtStitch = planck_integral::Clark_series(kXClark);
    double const massLeft = detail::kPlanckCoeff * (kTaylorAtStitch - fa);
    double const massRight = detail::kPlanckCoeff * (fb - kSeriesAtStitch);
    double const target = u * total;
    if(a < kXClark && target <= massLeft && massLeft > 0.0)
    {
        double const targetVal = fa + target / detail::kPlanckCoeff;
        double const uSub = std::clamp(target / massLeft, 0.0, 1.0);
        double const xGuess = detail::initialGuessTaylor(a, kXClark, uSub);
        return detail::solveMonotoneRoot(a, kXClark, targetVal, xGuess, detail::clarkTaylorValueAndDeriv);
    }
    double const tailRemaining = (1.0 - u) * total;
    if(b > kXClark && tailRemaining <= massRight && massRight > 0.0)
    {
        // fb <= 0 and tailRemaining >= 0, so fb - tailRemaining / coeff has no cancellation.
        double const targetVal = fb - tailRemaining / detail::kPlanckCoeff;
        double const oneMinusUSub = std::clamp(tailRemaining / massRight, 0.0, 1.0);
        double const hiBound = (b > 746.0) ? 746.0 : b;
        double const xGuess = detail::initialGuessSeries(kXClark, hiBound, oneMinusUSub);
        return detail::solveMonotoneRoot(kXClark, hiBound, targetVal, xGuess, detail::clarkSeriesValueAndDeriv);
    }
    return kXClark;
}

} // namespace STORM::planck_sampling

#endif // STORM_RADIATION_PLANCK_FREQUENCY_SAMPLER_HPP
