#ifndef STORM_RADIATION_TRANSPORT_ADVANCE_IMC_HPP
#define STORM_RADIATION_TRANSPORT_ADVANCE_IMC_HPP

#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "Accumulate.hpp"
#include "VOLT/Math.hpp"
#include "../ddmc/AdvanceDDMC.hpp"
#include "../DirectionSampling.hpp"
#include "../../utils/LorentzTransformation.hpp"
#include "../../boundary/BoundaryCondition.hpp"
#include "../../wave/FlatGridView.hpp"
#include "../../particle/StepResult.hpp"
#include "../../utils/CounterRNG.hpp"
#include "../ddmc/DDMCSampling.hpp"

namespace STORM
{
namespace transport
{

enum class TransportError : std::uint8_t
{
    None,
    InvalidCell,
    NoIntersection,
    InvalidOpacity,
    InvalidDoppler,
    HostFallback
};

struct TransportResult
{
    StepResult step;
    TransportError error = TransportError::None;
    std::size_t directedFace = std::numeric_limits<std::size_t>::max();
    ddmc::HostFallbackReason hostFallbackReason = ddmc::HostFallbackReason::None;
    std::size_t pendingLeakFace = std::numeric_limits<std::size_t>::max();
    std::size_t ddmcExtraSplits = 0;
};

struct IMCOpacityState
{
    double absorption = 0.0;
    double scattering = 0.0;
    double fleck = 1.0;
    std::size_t group = 0;
};

struct GreyOpacityPolicy
{
    template<typename ParticleT, typename ViewsT>
    VOLT_INLINE_FUNCTION
    IMCOpacityState Evaluate(const ParticleT &, const ViewsT &views, const std::size_t cellIndex, const double) const
    {
        IMCOpacityState result;
        result.absorption = views.absorptionOpacities[cellIndex];
        result.scattering = views.scatteringOpacities[cellIndex];
        result.fleck = views.fleckFactors[cellIndex];
        return result;
    }

    template<typename ParticleT, typename ViewsT>
    VOLT_INLINE_FUNCTION
    void Scatter(ParticleT &particle, const ViewsT &views, const std::size_t, const IMCOpacityState &, const bool, const double) const
    {
        particle.velocity = SampleIsotropicDirection<decltype(particle.velocity)>(particle.rngKey, particle.rngCounter, views.speedOfLight);
    }

    template<typename ParticleT, typename ViewsT>
    VOLT_INLINE_FUNCTION void TallyGroupRadiation(const ParticleT &, const ViewsT &, const std::size_t, const IMCOpacityState &, const double) const
    {}
};

struct SpectralTableOpacityPolicy
{
    template<typename ViewsT>
    VOLT_INLINE_FUNCTION std::size_t FindGroup(const ViewsT &views, const double frequency) const
    {
        const std::size_t groupCount = views.groupCount;
        if(groupCount == 0 || views.energyBoundaries == nullptr)
        {
            return 0;
        }
        // Deliberately a linear scan rather than a binary search. The group
        // count is small (tens), and here the index is the loop counter, so it
        // is uniform across the wavefront and each boundary load becomes a
        // broadcast scalar load. A binary search indexes by a thread-divergent
        // midpoint, which turns the same lookup into a chain of dependent
        // per-lane gathers and measures slower despite the lower operation
        // count.
        for(std::size_t group = 0; group + 1 < groupCount; ++group)
        {
            if(frequency < views.energyBoundaries[group + 1])
            {
                return group;
            }
        }
        return groupCount - 1;
    }

    template<typename ParticleT, typename ViewsT>
    VOLT_INLINE_FUNCTION IMCOpacityState Evaluate(const ParticleT &, const ViewsT &views, const std::size_t cellIndex, const double transportFrequency) const
    {
        IMCOpacityState result;
        result.group = this->FindGroup(views, transportFrequency);
        double energy = transportFrequency;
        if(views.energyBoundaries != nullptr)
        {
            energy = ddmc::ClampFrequency(views.energyBoundaries, views.groupCount, transportFrequency);
        }
        const double energyCubed = energy * energy * energy;
        result.absorption = (views.spectralAbsorptionScale != nullptr and energyCubed > 0.0)? views.spectralAbsorptionScale[cellIndex] / energyCubed : views.absorptionOpacities[cellIndex];
        if(views.groupAbsorptionOpacities != nullptr)
            result.absorption = views.groupAbsorptionOpacities[cellIndex * views.groupCount + result.group];
        result.scattering = views.scatteringOpacities[cellIndex];
        result.fleck = views.fleckFactors[cellIndex];
        return result;
    }

    template<typename ParticleT, typename ViewsT>
    VOLT_INLINE_FUNCTION void Scatter(ParticleT &particle, const ViewsT &views, const std::size_t cellIndex, const IMCOpacityState &, const bool effectiveScatter, const double dopplerShift) const
    {
        particle.velocity = SampleIsotropicDirection<decltype(particle.velocity)>(particle.rngKey, particle.rngCounter, views.speedOfLight);

        particle.frequency *= dopplerShift;
        particle.frequency = ddmc::ClampFrequency(views.energyBoundaries, views.groupCount, particle.frequency);
        if(not effectiveScatter or views.thermalEmissionCdf == nullptr or views.energyBoundaries == nullptr or views.groupCount == 0)
        {
            return;
        }

        const double reemitRandom = CounterRNG::unitOpen(particle.rngKey, particle.rngCounter++);
        particle.frequency = ddmc::SampleFrequencyFromCellCdf(views.energyBoundaries, views.thermalEmissionCdf, views.groupCount, cellIndex, reemitRandom, views.thermalFrequencyLaw, views.thermalKT ? views.thermalKT[cellIndex] : 0.0);
    }

    template<typename ParticleT, typename ViewsT>
    VOLT_INLINE_FUNCTION
    void TallyGroupRadiation(const ParticleT &, const ViewsT &views, const std::size_t cellIndex, const IMCOpacityState &opacityState, const double integratedEnergy) const
    {
        const std::size_t group = opacityState.group;
        if(views.pendingGroupRadiationEnergy == nullptr or group >= views.groupCount)
        {
            return;
        }
        // Shared by all threads (only material and radiation are thread-private)
        VOLT::AtomicAdd(&views.pendingGroupRadiationEnergy[cellIndex * views.groupCount + group], integratedEnergy);
    }
};

template<typename ViewsT>
VOLT_INLINE_FUNCTION void AddMomentum(const ViewsT &views, const std::size_t cellIndex, const double x, const double y, const double z)
{
    if(not views.depositMomentum)
    {
        return;
    }
    ::STORM::transport::AccumulateShared(views.pendingMomentum[cellIndex], x, y, z);
}

// The IMC event kernel. Host code supplies ordinary pointers and device
// code supplies device pointers through the same small Views value. Opacity
// and frequency-changing scatter are isolated in a policy so spectral models
// can be added without duplicating tracking, event selection, or tallies.
template<typename ParticleT, typename ColdT, typename ViewsT, typename OpacityPolicyT>
VOLT_INLINE_FUNCTION TransportResult AdvanceIMC(ParticleT &particle, ColdT &cold, const ViewsT &views, const OpacityPolicyT &opacity)
{
    TransportResult result;
    const std::size_t cellIndex = static_cast<std::size_t>(particle.cellIndex);
    if(cellIndex >= views.grid.cellCount)
    {
        result.error = TransportError::InvalidCell;
        return result;
    }

    const double speed = VOLT::Sqrt(particle.velocity.x * particle.velocity.x + particle.velocity.y * particle.velocity.y + particle.velocity.z * particle.velocity.z);
    const wave::Intersection intersection = wave::FindIntersection(particle, views.grid, speed);
    if(not intersection.valid)
    {
        result.error = TransportError::NoIntersection;
        return result;
    }

    double dopplerShift = 1.0;
    const bool useComoving = views.comovingTransport &&
        !ddmc::CompressionClockExpired(particle, cold, views);
    if(useComoving)
    {
        if(views.cellVelocities == nullptr)
        {
            result.error = TransportError::InvalidDoppler;
            return result;
        }
        dopplerShift = DopplerShift(particle.velocity, views.cellVelocities[cellIndex], views.speedOfLight);
        if(not (dopplerShift > 0.0) or not VOLT::IsFinite(dopplerShift))
        {
            result.error = TransportError::InvalidDoppler;
            return result;
        }
    }

    const double transportFrequency = particle.frequency * dopplerShift;
    const IMCOpacityState opacityState = opacity.Evaluate(particle, views, cellIndex, transportFrequency);
    const double absorptionOpacity = opacityState.absorption;
    const double scatteringOpacity = opacityState.scattering;
    const double fleck = opacityState.fleck;
    if(not VOLT::IsFinite(absorptionOpacity) or not VOLT::IsFinite(scatteringOpacity) or absorptionOpacity < 0.0 or scatteringOpacity < 0.0 or fleck < 0.0 or fleck > 1.0)
    {
        result.error = TransportError::InvalidOpacity;
        return result;
    }

    const double effectiveAbsorptionOpacity = (1.0 - fleck) * absorptionOpacity;
    const double eventOpacity = scatteringOpacity + effectiveAbsorptionOpacity;
    const double distanceRandom = CounterRNG::unitOpen(particle.rngKey, particle.rngCounter++);
    const double randomDistance = -VOLT::Log(distanceRandom);
    const double scatteringDistance = (eventOpacity > 0.0)? randomDistance / (eventOpacity * dopplerShift) : DBL_MAX;
    const double scatteringTime = (speed > 0.0)? scatteringDistance / speed : DBL_MAX;

    enum Event : std::uint8_t
    {
        IntersectionEvent,
        ScatteringEvent,
        CensusEvent
    };

    Event event = IntersectionEvent;
    double dt = intersection.time;
    if(scatteringTime < dt)
    {
        event = ScatteringEvent;
        dt = scatteringTime;
    }
    if(particle.timeLeft < dt)
    {
        event = CensusEvent;
        dt = particle.timeLeft;
    }

    particle.timeLeft -= dt;
    if(views.postProcessEnabled != 0 && views.ddmc.compressionClockRate != nullptr && cellIndex < views.ddmc.cellCount)
    {
        ddmc::AdvanceCompressionClock(particle, cold, views, views.ddmc.compressionClockRate[cellIndex], dt);
    }
    // The laboratory weight decays at the comoving rate times the Doppler
    // factor D, and the path-length estimator integrates that same weight,
    // w (1 - exp(-lambda D dt)) / (lambda D).
    const double weightRate = absorptionOpacity * fleck * views.speedOfLight * dopplerShift;
    const double weightExpFactor = VOLT::Expm1(-dt * weightRate);
    double integratedEnergy = particle.weight * dt;
    if(VOLT::Abs(weightRate * dt) >= 1.0e-12)
    {
        integratedEnergy = particle.weight * weightExpFactor * (-1.0 / weightRate);
    }

    particle.location.x += particle.velocity.x * dt;
    particle.location.y += particle.velocity.y * dt;
    particle.location.z += particle.velocity.z * dt;
    if(views.grid.slabTransport)
    {
        wave::FoldSlabCoordinate(particle.location.y, particle.velocity.y,
                               views.grid.slabLowerY, views.grid.slabUpperY);
        wave::FoldSlabCoordinate(particle.location.z, particle.velocity.z,
                               views.grid.slabLowerZ, views.grid.slabUpperZ);
    }

    if(views.depositMaterialEnergy)
    {
        // Lab-frame energy the packet loses (same factor as the weight
        // update); the host derives the internal-energy share from it and
        // the momentum tally.
        ::STORM::transport::AccumulateEnergy(views, views.pendingMaterialEnergy[cellIndex], -weightExpFactor * particle.weight);
    }
    const double inverseC2 = 1.0 / (views.speedOfLight * views.speedOfLight);
    AddMomentum(views, cellIndex,
            -weightExpFactor * particle.weight * particle.velocity.x * inverseC2,
            -weightExpFactor * particle.weight * particle.velocity.y * inverseC2,
            -weightExpFactor * particle.weight * particle.velocity.z * inverseC2);
    ::STORM::transport::AccumulateEnergy(views, views.pendingRadiationEnergy[cellIndex], integratedEnergy);
    const double groupIntegratedEnergy = useComoving ? (integratedEnergy * dopplerShift) : integratedEnergy;
    opacity.TallyGroupRadiation(particle, views, cellIndex, opacityState, groupIntegratedEnergy);

    particle.weight *= 1.0 + weightExpFactor;
    if(VOLT::Abs(particle.weight) < particle.initialWeight * views.weightCutoffFraction)
    {
        if(views.depositMaterialEnergy)
        {
            ::STORM::transport::AccumulateEnergy(views, views.pendingMaterialEnergy[cellIndex], particle.weight);
            AddMomentum(views, cellIndex,
                    particle.weight * particle.velocity.x * inverseC2,
                    particle.weight * particle.velocity.y * inverseC2,
                    particle.weight * particle.velocity.z * inverseC2);
        }
        result.step.change = ParticleStatus::REMOVE;
        return result;
    }

    if(event == IntersectionEvent)
    {
        result.directedFace = intersection.directedFace;
        const bool deviceReflect = intersection.boundaryCrossing and views.grid.deviceBoundaryBehaviors != nullptr and
                                    views.grid.deviceBoundaryBehaviors[intersection.directedFace] == static_cast<std::uint8_t>(DeviceBoundaryFaceBehavior::ReflectingRigid);
        if(deviceReflect)
        {
            const auto &normal = views.grid.normals[intersection.directedFace];
            const double normalVelocity = particle.velocity.x * normal.x + particle.velocity.y * normal.y + particle.velocity.z * normal.z;
            particle.velocity.x -= 2.0 * normalVelocity * normal.x;
            particle.velocity.y -= 2.0 * normalVelocity * normal.y;
            particle.velocity.z -= 2.0 * normalVelocity * normal.z;

            // Preserve the established host CrookedPipe semantics: its
            // boundary applies one centre nudge and the manager applies a
            // second after REFLECT.
            constexpr double epsilon = 1.0e-8;
            const auto &center = views.grid.cellCenters[cellIndex];
            for(std::uint8_t nudge = 0; nudge < 2; ++nudge)
            {
                particle.location.x = (1.0 - epsilon) * particle.location.x + epsilon * center.x;
                particle.location.y = (1.0 - epsilon) * particle.location.y + epsilon * center.y;
                particle.location.z = (1.0 - epsilon) * particle.location.z + epsilon * center.z;
            }
            result.step.change = ParticleStatus::NO_CELL_MOVE;
            return result;
        }
        result.step.change = ParticleStatus::CELL_MOVE;
        result.step.nextCellIndex = intersection.nextCellIndex;
        result.step.boundaryCrossing = intersection.boundaryCrossing;
    }
    else if(event == ScatteringEvent)
    {
        const double oldVelocityX = particle.velocity.x;
        const double oldVelocityY = particle.velocity.y;
        const double oldVelocityZ = particle.velocity.z;
        const std::size_t provenanceGroupBefore =
            (views.postProcessProvenance != 0 && views.groupCount > 0)
                ? SpectralTableOpacityPolicy{}.FindGroup(views, particle.frequency)
                : 0;
        const double eventRandom = CounterRNG::unitOpen(particle.rngKey, particle.rngCounter++) * eventOpacity;
        const bool effectiveScatter = eventRandom >= scatteringOpacity;
        opacity.Scatter(particle, views, cellIndex, opacityState, effectiveScatter, dopplerShift);
        if(useComoving)
        {
            const double weightBeforeTransform = particle.weight;
            particle.weight *= dopplerShift;
            if(not LorentzBoost(particle, Scale(views.cellVelocities[cellIndex], -1.0), views.speedOfLight))
            {
                result.error = TransportError::InvalidDoppler;
                return result;
            }
            if(views.depositMaterialEnergy)
            {
                ::STORM::transport::AccumulateEnergy(views, views.pendingMaterialEnergy[cellIndex], weightBeforeTransform - particle.weight);
            }
            AddMomentum(views, cellIndex,
                    (weightBeforeTransform * oldVelocityX - particle.weight * particle.velocity.x) * inverseC2,
                        (weightBeforeTransform * oldVelocityY - particle.weight * particle.velocity.y) * inverseC2,
                        (weightBeforeTransform * oldVelocityZ - particle.weight * particle.velocity.z) * inverseC2);
        }
        else if(views.staticScatterers)
        {
            AddMomentum(views, cellIndex,
                particle.weight * (oldVelocityX - particle.velocity.x) * inverseC2,
                particle.weight * (oldVelocityY - particle.velocity.y) * inverseC2,
                particle.weight * (oldVelocityZ - particle.velocity.z) * inverseC2);
        }
        if(views.postProcessProvenance != 0)
        {
            ddmc::NotePostProcessStochastic(particle, cold, views);
            if(views.groupCount > 0 &&
               SpectralTableOpacityPolicy{}.FindGroup(views, particle.frequency) != provenanceGroupBefore)
            {
                std::uint8_t &p1 = ddmc::Provenance1(particle, cold);
                p1 = static_cast<std::uint8_t>(
                    p1 | (effectiveScatter ? provenance::kChannelThermal : provenance::kChannelElastic));
            }
        }
        result.step.change = ParticleStatus::NO_CELL_MOVE;
    }
    else
    {
        result.step.change = ParticleStatus::DONE;
    }

    return result;
}

template<typename ParticleT, typename ColdT, typename ViewsT>
VOLT_INLINE_FUNCTION
TransportResult AdvanceIMC(ParticleT &particle, ColdT &cold, const ViewsT &views)
{
    if(views.spectralEnabled)
    {
        return AdvanceIMC(particle, cold, views, SpectralTableOpacityPolicy{});
    }
    return AdvanceIMC(particle, cold, views, GreyOpacityPolicy{});
}

template<typename ParticleT, typename ViewsT, typename OpacityPolicyT>
VOLT_INLINE_FUNCTION
TransportResult AdvanceIMC(ParticleT &particle, const ViewsT &views, const OpacityPolicyT &opacity)
{
    ddmc::ColdState<typename ViewsT::point_type> cold;
    return AdvanceIMC(particle, cold, views, opacity);
}

template<typename ParticleT, typename ViewsT>
VOLT_INLINE_FUNCTION
TransportResult AdvanceIMC(ParticleT &particle, const ViewsT &views)
{
    ddmc::ColdState<typename ViewsT::point_type> cold;
    return AdvanceIMC(particle, cold, views);
}

} // namespace transport
} // namespace STORM

#endif // STORM_RADIATION_TRANSPORT_ADVANCE_IMC_HPP
