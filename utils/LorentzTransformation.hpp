#ifndef STORM_LORENTZ_TRANSFORMATION_HPP
#define STORM_LORENTZ_TRANSFORMATION_HPP

#include <algorithm>
#include <vector>

#include "VOLT/Macros.hpp"
#include "VOLT/Math.hpp"
#include "PortableVector.hpp"

namespace STORM {

// gamma = 1/sqrt(1 - u^2/c^2), from u2 = u.u and inverseC2 = 1/c^2
VOLT_INLINE_FUNCTION
double LorentzFactor(const double u2, const double inverseC2)
{
    return 1.0 / VOLT::Sqrt(1.0 - u2 * inverseC2);
}

// nu'/nu = gamma (1 - u.v/c^2) for a photon of velocity v seen from a frame moving at u; 1 when u ~ 0
template<typename PointT>
VOLT_INLINE_FUNCTION
double DopplerShift(const PointT &photonVelocity, const PointT &frameVelocity, const double speedOfLight)
{
    const double u2 = Dot(frameVelocity, frameVelocity);
    if(u2 < 1.0e-30)
        return 1.0;
    const double inverseC2 = 1.0 / (speedOfLight * speedOfLight);
    return LorentzFactor(u2, inverseC2) * (1.0 - Dot(frameVelocity, photonVelocity) * inverseC2);
}

// Boosts a photon into the frame moving at frameVelocity: frequency and weight scale by the Doppler factor and the
// speed stays speedOfLight. Returns false, leaving the photon unchanged, if that factor is not positive and finite.
template<typename PointT>
VOLT_INLINE_FUNCTION
bool LorentzBoost(PointT &velocity, double &frequency, double &weight, const PointT &frameVelocity,
                  const double speedOfLight)
{
    const double u2 = Dot(frameVelocity, frameVelocity);
    if(u2 < 1.0e-30)
        return true;
    const double doppler = DopplerShift(velocity, frameVelocity, speedOfLight);
    if(not (doppler > 0.0) or not VOLT::IsFinite(doppler))
        return false;
    frequency *= doppler;
    weight *= doppler;
    const double gamma = LorentzFactor(u2, 1.0 / (speedOfLight * speedOfLight));
    const double factor = (gamma - 1.0) * Dot(velocity, frameVelocity) / u2 - gamma;
    velocity.x += frameVelocity.x * factor;
    velocity.y += frameVelocity.y * factor;
    velocity.z += frameVelocity.z * factor;
    const double speed = VOLT::Sqrt(Dot(velocity, velocity));
    if(speed > 0.0)
    {
        const double scale = speedOfLight / speed;
        velocity.x *= scale;
        velocity.y *= scale;
        velocity.z *= scale;
    }
    return true;
}

template<typename ParticleT, typename PointT>
VOLT_INLINE_FUNCTION
bool LorentzBoost(ParticleT &particle, const PointT &frameVelocity, const double speedOfLight)
{
    return LorentzBoost(particle.velocity, particle.frequency, particle.weight, frameVelocity, speedOfLight);
}

// Host form: the boost, then the frequency clamped to the group range when energyBoundaries is given
template<typename ParticleT, typename PointT>
void LorentzTransformation(ParticleT &particle, const PointT &velocity, const double speedOfLight,
                           const std::vector<double> *energyBoundaries = nullptr)
{
    LorentzBoost(particle, velocity, speedOfLight);
    if(energyBoundaries != nullptr && energyBoundaries->size() >= 2)
        particle.frequency = std::clamp(particle.frequency, energyBoundaries->front(), energyBoundaries->back());
}

} // namespace STORM

#endif // STORM_LORENTZ_TRANSFORMATION_HPP
