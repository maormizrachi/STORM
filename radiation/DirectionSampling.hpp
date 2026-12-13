#ifndef STORM_RADIATION_DIRECTION_SAMPLING_HPP
#define STORM_RADIATION_DIRECTION_SAMPLING_HPP

#include <cstdint>

#include "VOLT/Macros.hpp"
#include "VOLT/Math.hpp"
#include "../utils/CounterRNG.hpp"

namespace STORM
{

// Isotropic velocity of magnitude speed: mu = 1 - 2 random1, phi = 2 pi random2
template<typename PointT>
VOLT_INLINE_FUNCTION
PointT IsotropicDirection(const double random1, const double random2, const double speed)
{
    const double mu = 1.0 - 2.0 * random1;
    const double phi = 6.28318530717958647692 * random2;
    const double radial = 1.0 - mu * mu;
    const double sinTheta = VOLT::Sqrt(radial > 0.0 ? radial : 0.0);
    return PointT(sinTheta * VOLT::Cos(phi) * speed, sinTheta * VOLT::Sin(phi) * speed, mu * speed);
}

// IsotropicDirection with the next two draws of the stream (rngKey, rngCounter)
template<typename PointT>
VOLT_INLINE_FUNCTION
PointT SampleIsotropicDirection(const std::uint64_t rngKey, std::uint64_t &rngCounter, const double speed)
{
    const double random1 = CounterRNG::unitOpen(rngKey, rngCounter++);
    const double random2 = CounterRNG::unitOpen(rngKey, rngCounter++);
    return IsotropicDirection<PointT>(random1, random2, speed);
}

VOLT_INLINE_FUNCTION
double SampleAsymptoticMu(double random)
{
    random = (random < 0.0) ? 0.0 : ((random > 1.0) ? 1.0 : random);
    double lo = 0.0;
    double hi = 1.0;
    // p(mu) = mu*(0.91 + 1.635*mu), whose normalized CDF is
    // 0.455*mu^2 + 0.545*mu^3.  This is the angular weight of the asymptotic
    // admission law and is used only for the direction a packet carries into
    // a neighboring DDMC cell.  Leakage from DDMC into transport follows
    // Densmore et al. (2007) instead: the packet leaves with an isotropic
    // intensity on the face, mu = sqrt(xi).
    for(int iteration = 0; iteration < 56; ++iteration)
    {
        const double mu = 0.5 * (lo + hi);
        const double cdf = mu * mu * (0.455 + 0.545 * mu);
        if(cdf < random)
        {
            lo = mu;
        }
        else
        {
            hi = mu;
        }
    }
    return 0.5 * (lo + hi);
}

} // namespace STORM

#endif // STORM_RADIATION_DIRECTION_SAMPLING_HPP
