#ifndef STORM_WAVE_GREY_IMC_KERNEL_HPP
#define STORM_WAVE_GREY_IMC_KERNEL_HPP

#include <cstddef>
#include <cstdint>
#include <limits>

#include "FlatGridView.hpp"
#include "../particle/PacketProvenance.hpp"
#include "../radiation/ddmc/AdvanceDDMC.hpp"
#include "../radiation/random_walk/AdvanceRandomWalk.hpp"
#include "../radiation/transport/AdvanceIMC.hpp"

namespace STORM
{
namespace wave
{

struct PostProcessWindowView
{
    double scalarWindow = 0.0;
    const double *importance = nullptr;
    std::size_t importanceCount = 0;
    const double *groupMaxWeight = nullptr;
    double minMaxWeight = 0.0;
    double importanceFloor = 0.0;
    const double *shadowMaxWeight = nullptr;
    double shadowMinMaxWeight = 0.0;
    std::size_t maxCopies = 1;
    std::uint8_t groupActive = 0;
    std::uint8_t provenance = 0;
    std::uint8_t shadowValid = 0;
    std::size_t *skippedResident = nullptr;
    std::size_t *skippedNoImportance = nullptr;
    std::size_t *groupSkippedNoImportance = nullptr;
};

template<typename PointT>
struct GreyIMCViews
{
    using point_type = PointT;

    FlatGridView<PointT> grid;
    const double *absorptionOpacities = nullptr;
    const double *scatteringOpacities = nullptr;
    const double *fleckFactors = nullptr;
    const PointT *cellVelocities = nullptr;
    bool privateEnergyTallies = false;
    double *pendingMaterialEnergy = nullptr;
    double *pendingRadiationEnergy = nullptr;
    PointT *pendingMomentum = nullptr;
    ddmc::DeviceView<PointT> ddmc;
    transport::RandomWalkView randomWalk;
    const double *energyBoundaries = nullptr;
    const double *spectralAbsorptionScale = nullptr;
    const double *groupAbsorptionOpacities = nullptr;
    const double *thermalKT = nullptr;
    ThermalFrequencyLaw thermalFrequencyLaw = ThermalFrequencyLaw::LinearInGroup;
    const double *thermalEmissionCdf = nullptr;
    double *pendingGroupRadiationEnergy = nullptr;
    double *censusRadiationEnergy = nullptr;
    double *censusGroupRadiationEnergy = nullptr;
    std::size_t groupCount = 0;
    double speedOfLight = 0.0;
    // Kill a packet below this fraction of its creation weight (see
    // RadiationIMCParameters::weightCutoffFraction).
    double weightCutoffFraction = 1.0e-3;
    std::uint8_t depositMaterialEnergy = 1;
    std::uint8_t comovingTransport = 0;
    std::uint8_t depositMomentum = 0;
    std::uint8_t staticScatterers = 0;
    std::uint8_t spectralEnabled = 0;
    std::uint8_t ddmcOnlyTransport = 0;
    std::uint8_t postProcessEnabled = 0;
    std::uint8_t postProcessProvenance = 0;
    PostProcessWindowView postProcessWindow;
};

using TransportError = transport::TransportError;
using TransportResult = transport::TransportResult;

template<typename ParticleT, typename PointT>
VOLT_INLINE_FUNCTION
void AccumulateCensusEnergy(
    const ParticleT &particle,
    const GreyIMCViews<PointT> &views)
{
    const std::size_t cellIndex =
        static_cast<std::size_t>(particle.cellIndex);
    if(cellIndex >= views.grid.cellCount ||
       views.censusRadiationEnergy == nullptr)
    {
        return;
    }
    VOLT::AtomicAdd(&views.censusRadiationEnergy[cellIndex], particle.weight);
    if(views.spectralEnabled != 0 &&
       views.censusGroupRadiationEnergy != nullptr &&
       views.groupCount > 0)
    {
        const std::size_t group =
            transport::SpectralTableOpacityPolicy{}.FindGroup(
                views, particle.frequency);
        VOLT::AtomicAdd(&views.censusGroupRadiationEnergy[cellIndex * views.groupCount + group], particle.weight);
    }
}

template<typename ParticleT, typename PointT>
VOLT_INLINE_FUNCTION
void NudgeTowardCellCenter(ParticleT &particle,
                           const GreyIMCViews<PointT> &views,
                           const std::size_t cellIndex)
{
    const PointT &center = views.grid.cellCenters[cellIndex];
    constexpr double epsilon = 1.0e-8;
    particle.location.x = (1.0 - epsilon) * particle.location.x + epsilon * center.x;
    particle.location.y = (1.0 - epsilon) * particle.location.y + epsilon * center.y;
    particle.location.z = (1.0 - epsilon) * particle.location.z + epsilon * center.z;
}

template<typename ParticleT, typename PointT>
VOLT_INLINE_FUNCTION
void ApplyDeviceReflect(ParticleT &particle,
                        const GreyIMCViews<PointT> &views,
                        const std::size_t directedFace)
{
    const PointT &normal = views.grid.normals[directedFace];
    const double normalVelocity =
        particle.velocity.x * normal.x +
        particle.velocity.y * normal.y +
        particle.velocity.z * normal.z;
    particle.velocity.x -= 2.0 * normalVelocity * normal.x;
    particle.velocity.y -= 2.0 * normalVelocity * normal.y;
    particle.velocity.z -= 2.0 * normalVelocity * normal.z;
    const std::size_t cellIndex = static_cast<std::size_t>(particle.cellIndex);
    for(std::uint8_t nudge = 0; nudge < 2; ++nudge)
    {
        NudgeTowardCellCenter(particle, views, cellIndex);
    }
}

// Rank-local CELL_MOVE and reflecting walls stay on the GCD and keep
// transporting. DONE is a timestep terminal: it leaves the active wave but
// stays on device until host Comb. REMOVE, HostOnly boundaries, and MPI rank
// hops still leave the GCD during the loop.
template<typename ParticleT, typename ColdParticleT, typename PointT>
VOLT_INLINE_FUNCTION
bool TryKeepPacketOnDevice(ParticleT &particle,
                           ColdParticleT &cold,
                           TransportResult &result,
                           const GreyIMCViews<PointT> &views)
{
    if(result.error != TransportError::None)
    {
        return false;
    }
    if(result.step.change == ParticleStatus::NO_CELL_MOVE)
    {
        return true;
    }
    if(result.step.change != ParticleStatus::CELL_MOVE)
    {
        return false;
    }

    const cell_index_t nextCell = result.step.nextCellIndex;
    if(nextCell < views.grid.cellCount)
    {
        particle.cellIndex = nextCell;
        if(views.grid.cellIDs != nullptr)
        {
            cold.cellID =
                views.grid.cellIDs[
                    static_cast<std::size_t>(nextCell)];
        }
        NudgeTowardCellCenter(particle, views, static_cast<std::size_t>(nextCell));
        result.step.change = ParticleStatus::NO_CELL_MOVE;
        return true;
    }

    const std::size_t cellIndex = static_cast<std::size_t>(particle.cellIndex);
    if(cellIndex >= views.grid.cellCount ||
       views.grid.cellFaceOffsets == nullptr ||
       views.grid.nextCellIndices == nullptr)
    {
        return false;
    }
    const std::size_t begin = views.grid.cellFaceOffsets[cellIndex];
    const std::size_t end = views.grid.cellFaceOffsets[cellIndex + 1];
    for(std::size_t directedFace = begin; directedFace < end; ++directedFace)
    {
        if(views.grid.nextCellIndices[directedFace] != nextCell)
        {
            continue;
        }
        const bool reflecting =
            views.grid.deviceBoundaryBehaviors != nullptr &&
            views.grid.deviceBoundaryBehaviors[directedFace] ==
                static_cast<std::uint8_t>(
                    ::STORM::DeviceBoundaryFaceBehavior::ReflectingRigid);
        if(reflecting)
        {
            ApplyDeviceReflect(particle, views, directedFace);
            result.step.change = ParticleStatus::NO_CELL_MOVE;
            return true;
        }
        return false;
    }
    return false;
}

template<typename ParticleT>
VOLT_INLINE_FUNCTION
bool IsCensusTerminal(const ParticleT &,
                      const TransportResult &result)
{
    return result.error == TransportError::None &&
           result.step.change == ParticleStatus::DONE;
}

template<typename ParticleT, typename PointT>
VOLT_INLINE_FUNCTION
bool IsRankHopTerminal(const ParticleT &particle,
                       const TransportResult &result,
                       const GreyIMCViews<PointT> &views)
{
    if(result.error != TransportError::None ||
       result.step.change != ParticleStatus::CELL_MOVE)
    {
        return false;
    }
    const cell_index_t nextCell = result.step.nextCellIndex;
    if(nextCell < views.grid.cellCount)
    {
        return false;
    }
    const std::size_t cellIndex = static_cast<std::size_t>(particle.cellIndex);
    if(cellIndex >= views.grid.cellCount ||
       views.grid.cellFaceOffsets == nullptr ||
       views.grid.nextCellIndices == nullptr)
    {
        return true;
    }
    const std::size_t begin = views.grid.cellFaceOffsets[cellIndex];
    const std::size_t end = views.grid.cellFaceOffsets[cellIndex + 1];
    for(std::size_t directedFace = begin; directedFace < end; ++directedFace)
    {
        if(views.grid.nextCellIndices[directedFace] != nextCell)
        {
            continue;
        }
        return views.grid.boundaryCrossings == nullptr ||
               views.grid.boundaryCrossings[directedFace] == 0;
    }
    return true;
}

template<typename ParticleT, typename ColdT, typename PointT>
VOLT_INLINE_FUNCTION
ddmc::InterfaceResult ApplyDDMCInterface(ParticleT &particle,
                                           ColdT &cold,
                                           TransportResult &result,
                                           const GreyIMCViews<PointT> &views)
{
    ddmc::InterfaceResult interface;
    if(result.error != TransportError::None ||
       result.step.change != ParticleStatus::CELL_MOVE ||
       result.step.boundaryCrossing)
    {
        return interface;
    }
    const std::size_t sourceCell =
        static_cast<std::size_t>(particle.cellIndex);
    interface =
        ddmc::TryIMCToDDMCInterface(
            particle, cold, views, sourceCell,
            result.step.nextCellIndex, result.directedFace);
    if(interface.taken)
    {
        result.step = interface.step;
        result.ddmcExtraSplits = interface.extraSplitCount;
        return interface;
    }
    if(sourceCell < views.ddmc.cellCount &&
       views.ddmc.cellIDs != nullptr &&
       ddmc::BypassCellID(particle, cold) ==
           views.ddmc.cellIDs[sourceCell])
    {
        ddmc::SetBypassCellID(
            particle, cold,
            std::numeric_limits<cell_id_t>::max());
    }
    return interface;
}

template<typename ParticleT, typename ColdT, typename PointT>
VOLT_INLINE_FUNCTION
bool NeedsPostProcessWeightSplitFallback(ParticleT &particle,
                                         ColdT &cold,
                                         const GreyIMCViews<PointT> &views)
{
    const PostProcessWindowView &win = views.postProcessWindow;
    if(!(win.scalarWindow > 0.0))
    {
        return false;
    }
    const std::uint8_t flags = ddmc::RadiationFlags(particle);
    const bool isResident = (flags & RadiationTransportState<PointT>::DDMCMode) != 0;
    const bool hasPending = (flags & RadiationTransportState<PointT>::PendingFlux) != 0;
    if(win.provenance != 0)
    {
        std::uint8_t &p0 = ddmc::Provenance0(particle, cold);
        if(isResident)
        {
            p0 = static_cast<std::uint8_t>(p0 | provenance::kEverDDMC);
        }
        if(hasPending)
        {
            p0 = static_cast<std::uint8_t>(p0 | provenance::kEverPendingFlux);
        }
    }
    const double smallestWindow = win.groupActive != 0 ? win.minMaxWeight : win.scalarWindow;
    const bool shadow = win.provenance != 0 && win.shadowValid != 0 &&
        win.shadowMaxWeight != nullptr && views.groupCount > 0;
    const double rejectBelow = shadow
        ? (smallestWindow < win.shadowMinMaxWeight ? smallestWindow : win.shadowMinMaxWeight)
        : smallestWindow;
    const double weight = VOLT::Abs(particle.weight);
    if(!(weight > rejectBelow))
    {
        return false;
    }
    const bool overSmallestWindow = weight > smallestWindow;
    if(isResident || hasPending)
    {
        if(overSmallestWindow && win.skippedResident != nullptr)
        {
            VOLT::AtomicAdd(&(*win.skippedResident), std::size_t(1));
        }
        return false;
    }
    const std::size_t cell = static_cast<std::size_t>(particle.cellIndex);
    const bool validCell = win.importance != nullptr && cell < win.importanceCount;
    double importance = 0.0;
    if(validCell)
    {
        importance = win.importance[cell] < 1.0 ? win.importance[cell] : 1.0;
        if(win.groupActive != 0 && importance < win.importanceFloor)
        {
            importance = win.importanceFloor;
        }
    }
    const bool byGroup = (win.groupActive != 0 || win.provenance != 0) && views.groupCount > 0;
    const std::size_t group = byGroup
        ? transport::SpectralTableOpacityPolicy{}.FindGroup(views, particle.frequency)
        : 0;
    if(shadow)
    {
        for(unsigned c = 0; c < provenance::kCandidates; ++c)
        {
            const double candidate = win.shadowMaxWeight[c * views.groupCount + group];
            if(validCell && importance > 0.0)
            {
                if(weight > candidate / importance)
                {
                    std::uint8_t &p1 = ddmc::Provenance1(particle, cold);
                    p1 = static_cast<std::uint8_t>(p1 | provenance::opportunityBit(c));
                }
            }
            else if(validCell && weight > candidate)
            {
                std::uint8_t &p0 = ddmc::Provenance0(particle, cold);
                p0 = static_cast<std::uint8_t>(p0 | provenance::zeroImportanceOverweightBit(c));
            }
        }
    }
    const double maxWeight = (win.groupActive != 0 && win.groupMaxWeight != nullptr)
        ? win.groupMaxWeight[group]
        : win.scalarWindow;
    if(!validCell || !(importance > 0.0))
    {
        if(overSmallestWindow && win.skippedNoImportance != nullptr)
        {
            VOLT::AtomicAdd(&(*win.skippedNoImportance), std::size_t(1));
        }
        if(byGroup && weight > maxWeight && win.groupSkippedNoImportance != nullptr)
        {
            VOLT::AtomicAdd(&win.groupSkippedNoImportance[group], std::size_t(1));
        }
        return false;
    }
    const double window = maxWeight / importance;
    if(!(weight > window) || !VOLT::IsFinite(weight))
    {
        return false;
    }
    return true;
}

template<typename ParticleT, typename ColdT, typename PointT>
VOLT_INLINE_FUNCTION
TransportResult AdvanceOne(ParticleT &particle, ColdT &cold,
                           const GreyIMCViews<PointT> &views)
{
    const std::uint8_t radiationFlags = ddmc::RadiationFlags(particle);
    const bool packetInDDMC =
        (radiationFlags & RadiationTransportState<PointT>::DDMCMode) != 0;
    if(views.ddmcOnlyTransport && !packetInDDMC)
    {
        TransportResult result;
        result.error = TransportError::HostFallback;
        return result;
    }
    if(NeedsPostProcessWeightSplitFallback(particle, cold, views))
    {
        TransportResult result;
        result.error = TransportError::HostFallback;
        result.hostFallbackReason = ddmc::HostFallbackReason::PostProcessWeightSplit;
        return result;
    }
    if(!packetInDDMC && views.randomWalk.enabled)
    {
        const transport::RandomWalkResult randomWalk =
            transport::TryAdvanceRandomWalk(particle, cold, views);
        if(randomWalk.invalid)
        {
            TransportResult result;
            result.error = TransportError::InvalidOpacity;
            return result;
        }
        if(randomWalk.taken)
            return TransportResult{randomWalk.step, TransportError::None};
    }
    const ddmc::AdvanceResult<PointT> ddmcResult =
        ddmc::AdvanceDDMC(particle, cold, views);
    if(ddmcResult.error == ddmc::AdvanceError::HostFallback)
    {
        TransportResult result;
        result.error = TransportError::HostFallback;
        result.hostFallbackReason = ddmcResult.hostFallbackReason;
        result.pendingLeakFace = ddmcResult.pendingLeakFace;
        return result;
    }
    if(ddmcResult.error != ddmc::AdvanceError::None)
    {
        TransportResult result;
        result.error = TransportError::InvalidOpacity;
        return result;
    }
    if(ddmcResult.taken)
    {
        TransportResult result{ddmcResult.step, TransportError::None};
        result.ddmcExtraSplits = ddmcResult.extraSplitCount;
        return result;
    }
    if(views.ddmcOnlyTransport)
    {
        TransportResult result;
        result.error = TransportError::HostFallback;
        return result;
    }
    TransportResult result = transport::AdvanceIMC(particle, cold, views);
    ApplyDDMCInterface(particle, cold, result, views);
    return result;
}

} // namespace wave
} // namespace STORM

#endif // STORM_WAVE_GREY_IMC_KERNEL_HPP
