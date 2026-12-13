#ifndef STORM_DDMC_SAMPLING_HPP
#define STORM_DDMC_SAMPLING_HPP

#include <cstddef>
#include <limits>

#include "VOLT/Math.hpp"
#include "../DirectionSampling.hpp"
#include "../PortableOpacity.hpp"

namespace STORM::ddmc {

using ::STORM::SampleAsymptoticMu;

// Matches source/Radiation/planck_integral/planck_integral.hpp (cgs Boltzmann).
static constexpr double boltzmannConstant = 1.380649e-16;

VOLT_INLINE_FUNCTION
double RosselandOpacityFromBandSums(const double totalBandWeight, const double weightedInverseOpacity)
{
    if(not (totalBandWeight > 0.0) or not (weightedInverseOpacity > 0.0))
    {
        return 0.0;
    }
    const double opacity = totalBandWeight / weightedInverseOpacity;
    return VOLT::IsFinite(opacity)? opacity : 0.0;
}

VOLT_INLINE_FUNCTION
double UpperBandOpacityCdfCoordinate(const double *cumulativeOpacity,
                                     const std::size_t groupCount,
                                     const std::size_t groupCutoff,
                                     const double unitRandom)
{
    if(cumulativeOpacity == nullptr or groupCount == 0 or groupCutoff >= groupCount or not (unitRandom >= 0.0 and unitRandom < 1.0))
    {
        return std::numeric_limits<double>::quiet_NaN();
    }

    const double lower = (groupCutoff > 0)? cumulativeOpacity[groupCutoff - 1] : 0.0;
    const double total = cumulativeOpacity[groupCount - 1];
    if(not VOLT::IsFinite(lower) or not VOLT::IsFinite(total) or not (total > lower) or lower < 0.0)
    {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return (lower + unitRandom * (total - lower)) / total;
}

template<typename CumulativeOpacity>
inline double UpperBandOpacityCdfCoordinate(const CumulativeOpacity &cumulativeOpacity, const std::size_t groupCutoff, const double unitRandom)
{
    return UpperBandOpacityCdfCoordinate(cumulativeOpacity.data(), cumulativeOpacity.size(), groupCutoff, unitRandom);
}

VOLT_INLINE_FUNCTION
double ClarkTaylor(const double x)
{
    const double x2 = x * x;
    const double x3 = x2 * x;
    return x3 * (1.0 / 3.0 +
                 x * (-1.0 / 8.0 +
                      x * (1.0 / 60.0 +
                           x2 * (-1.0 / 5040.0 +
                                 x2 * (1.0 / 272160.0 +
                                       x2 * (-1.0 / 13305600.0 +
                                             x2 / 622702080.0))))));
}

VOLT_INLINE_FUNCTION
double ClarkSeries(const double x)
{
    const double x2 = x * x;
    const double x3 = x2 * x;
    double sum = 0.0;
    for(int n = 1; n <= 5; ++n)
    {
        const double in = 1.0 / static_cast<double>(n);
        sum += in *
            (x3 + in * (3.0 * x2 + 6.0 * in * (x + in))) *
            VOLT::Exp(-(x * static_cast<double>(n)));
    }
    return -sum;
}

VOLT_INLINE_FUNCTION
double PlanckIntegral(const double a, const double b)
{
    if(!(a < b) || !VOLT::IsFinite(a) || !VOLT::IsFinite(b))
    {
        return 0.0;
    }
    constexpr double pi = 3.14159265358979323846;
    constexpr double coeff = 15.0 / (pi * pi * pi * pi);
    constexpr double xClark = 2.0;
    if(a > xClark)
    {
        return coeff * (ClarkSeries(b) - ClarkSeries(a));
    }
    if(b < xClark)
    {
        return coeff * (ClarkTaylor(b) - ClarkTaylor(a));
    }
    return 1.0 + coeff * (ClarkSeries(b) - ClarkTaylor(a));
}

template<typename Boundaries>
VOLT_INLINE_FUNCTION
double PlanckBandMass(const Boundaries &boundaries, const double kT, const std::size_t beginGroup, const std::size_t endGroup)
{
    if(not (kT > 0.0) or not VOLT::IsFinite(kT) or beginGroup >= endGroup)
    {
        return 0.0;
    }

    double mass = 0.0;
    for(std::size_t group = beginGroup; group < endGroup; ++group)
    {
        const double contribution = PlanckIntegral(boundaries[group] / kT, boundaries[group + 1] / kT);
        if(VOLT::IsFinite(contribution) && contribution > 0.0)
        {
            mass += contribution;
        }
    }
    return (VOLT::IsFinite(mass) && mass > 0.0) ? mass : 0.0;
}

template<typename Boundaries>
VOLT_INLINE_FUNCTION
double PlanckBandFraction(const Boundaries &boundaries, const double kT, const std::size_t beginGroup, const std::size_t endGroup, const std::size_t totalEndGroup)
{
    const double denominator = PlanckBandMass(boundaries, kT, beginGroup, totalEndGroup);
    if(!(denominator > 0.0))
    {
        return 0.0;
    }
    const double value = PlanckBandMass(boundaries, kT, beginGroup, endGroup) / denominator;
    if(value < 0.0)
    {
        return 0.0;
    }
    if(value > 1.0)
    {
        return 1.0;
    }
    return value;
}

VOLT_INLINE_FUNCTION
double SampleFrequencyInGroup(const double *boundaries,
                              const std::size_t groupCount,
                              const std::size_t group,
                              double random)
{
    if(boundaries == nullptr || group >= groupCount)
    {
        return 0.0;
    }
    if(random < 0.0)
    {
        random = 0.0;
    }
    else if(random > 1.0)
    {
        random = 1.0;
    }
    return boundaries[group] +
        random * (boundaries[group + 1] - boundaries[group]);
}

VOLT_INLINE_FUNCTION
double SampleBoseEinstein0FrequencyInGroup(const double *boundaries,
    std::size_t groupCount, std::size_t group, double kT, double random);

VOLT_INLINE_FUNCTION
double SampleFrequencyInGroupFromCellCdf(const double *boundaries,
                                         const double *cdf,
                                         const std::size_t groupCount,
                                         const std::size_t cellIndex,
                                         const std::size_t group,
                                         double random, ThermalFrequencyLaw law = ThermalFrequencyLaw::LinearInGroup, double kT = 0.0)
{
    if(boundaries == nullptr || cdf == nullptr || group >= groupCount)
    {
        return 0.0;
    }
    if(random < 0.0)
    {
        random = 0.0;
    }
    else if(random > 1.0)
    {
        random = 1.0;
    }
    const double *cellCdf = cdf + cellIndex * (groupCount + 1);
    const double lower = cellCdf[group];
    const double upper = cellCdf[group + 1];
    if(!(upper > lower) || !VOLT::IsFinite(upper - lower))
    {
        return 0.5 * (boundaries[group] + boundaries[group + 1]);
    }
    const double target = lower + random * (upper - lower);
    const double fraction = (target - lower) / (upper - lower);
    if(law == ThermalFrequencyLaw::BoseEinstein0)
    {
        return SampleBoseEinstein0FrequencyInGroup(boundaries, groupCount, group, kT, fraction);
    }
    return SampleFrequencyInGroup(boundaries, groupCount, group, fraction);
}

// ∫ dx/(e^x-1) = ln(1-e^{-x}). For σ(E)∝E^{-3}, σ(E)B(E)∝1/(e^{E/kT}-1).
VOLT_INLINE_FUNCTION
double BoseEinstein0Antiderivative(const double x)
{
    if(!(x > 0.0) || !VOLT::IsFinite(x))
    {
        return 0.0;
    }
    // Complementary forms avoid cancellation at both small and large x.
    if(x < 0.69314718055994530942)
    {
        return VOLT::Log(-VOLT::Expm1(-x));
    }
    return VOLT::Log1p(-VOLT::Exp(-x));
}

VOLT_INLINE_FUNCTION
double BoseEinstein0Integral(const double a, const double b)
{
    if(!(a < b) || !(a > 0.0) || !VOLT::IsFinite(a) || !VOLT::IsFinite(b))
    {
        return 0.0;
    }
    const double value = BoseEinstein0Antiderivative(b) - BoseEinstein0Antiderivative(a);
    return (VOLT::IsFinite(value) && value > 0.0)? value : 0.0;
}

VOLT_INLINE_FUNCTION
double SampleBoseEinstein0FrequencyInGroup(const double *boundaries,
                                           const std::size_t groupCount,
                                           const std::size_t group,
                                           const double kT,
                                           double random)
{
    if(boundaries == nullptr || group >= groupCount)
    {
        return 0.0;
    }
    const double left = boundaries[group];
    const double right = boundaries[group + 1];
    if(!(kT > 0.0) || !VOLT::IsFinite(kT) || !(left < right))
    {
        return 0.5 * (left + right);
    }
    if(random < 0.0)
    {
        random = 0.0;
    }
    else if(random > 1.0)
    {
        random = 1.0;
    }
    const double a = left / kT;
    const double b = right / kT;
    if(!(a > 0.0) || !(a < b) || !VOLT::IsFinite(a) ||
       !VOLT::IsFinite(b) || !VOLT::IsFinite(random))
    {
        return 0.5 * (left + right);
    }
    if(random == 0.0) return left;
    if(random == 1.0) return right;

    double x;
    if(a >= 36.0)
    {
        // In the Wien tail the Bose correction is below double precision
        // in the returned frequency. Shift by a to avoid exp(-a) underflow;
        // keep the positive terms separate when random is close to one.
        x = a - VOLT::Log((1.0 - random) + random * VOLT::Exp(-(b - a)));
    }
    else
    {
        // F(x) is affine in log(1-exp(-x)). Invert that expression directly
        // instead of evaluating two transcendental functions 56 times.
        const double logQ = (1.0 - random) * BoseEinstein0Antiderivative(a) +
                            random * BoseEinstein0Antiderivative(b);
        x = logQ < -0.69314718055994530942
                ? -VOLT::Log1p(-VOLT::Exp(logQ))
                : -VOLT::Log(-VOLT::Expm1(logQ));
    }
    const double frequency = kT * x;
    return frequency < left ? left : (frequency > right ? right : frequency);
}

VOLT_INLINE_FUNCTION
double SamplePlanckFrequencyInGroup(const double *boundaries,
                                    const std::size_t groupCount,
                                    const std::size_t group,
                                    const double kT,
                                    double random)
{
    if(boundaries == nullptr || group >= groupCount)
    {
        return 0.0;
    }
    const double left = boundaries[group];
    const double right = boundaries[group + 1];
    if(!(kT > 0.0) || !VOLT::IsFinite(kT) || !(left < right))
    {
        return 0.5 * (left + right);
    }
    if(random < 0.0)
    {
        random = 0.0;
    }
    else if(random > 1.0)
    {
        random = 1.0;
    }
    const double groupMass = PlanckIntegral(left / kT, right / kT);
    if(!(groupMass > 0.0) || !VOLT::IsFinite(groupMass))
    {
        return 0.5 * (left + right);
    }
    const double target = random * groupMass;
    double lo = left;
    double hi = right;
    for(int iteration = 0; iteration < 56; ++iteration)
    {
        const double mid = 0.5 * (lo + hi);
        const double mass = PlanckIntegral(left / kT, mid / kT);
        if(mass < target)
        {
            lo = mid;
        }
        else
        {
            hi = mid;
        }
    }
    return 0.5 * (lo + hi);
}

VOLT_INLINE_FUNCTION
double SampleFrequencyFromCellCdf(const double *boundaries, const double *cdf, const std::size_t groupCount, const std::size_t cellIndex, const double random, ThermalFrequencyLaw law = ThermalFrequencyLaw::LinearInGroup, double kT = 0.0)
{
    if(boundaries == nullptr || cdf == nullptr || groupCount == 0)
    {
        return 0.0;
    }
    const double *cellCdf = cdf + cellIndex * (groupCount + 1);
    const double total = cellCdf[groupCount];
    if(!(total > 0.0) || !VOLT::IsFinite(total))
    {
        return 0.5 * (boundaries[0] + boundaries[groupCount]);
    }
    const double target = random * total;
    std::size_t group = 0;
    while(group + 1 < groupCount && cellCdf[group + 1] < target)
    {
        ++group;
    }
    const double lower = cellCdf[group];
    const double upper = cellCdf[group + 1];
    const double width = upper - lower;
    const double fraction = width > 0.0 ? (target - lower) / width : 0.5;
    return SampleFrequencyInGroupFromCellCdf(
        boundaries, cdf, groupCount, cellIndex, group, fraction, law, kT);
}

} // namespace STORM::ddmc

#endif
