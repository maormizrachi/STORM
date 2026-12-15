#ifndef STORM_RADIATION_DDMC_ADVANCE_DDMC_HPP
#define STORM_RADIATION_DDMC_ADVANCE_DDMC_HPP

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#include "../transport/Accumulate.hpp"
#include "VOLT/Math.hpp"
#include "../../particle/PacketProvenance.hpp"
#include "../../particle/RadiationTransportState.hpp"
#include "../../particle/StepResult.hpp"
#include "../../types.hpp"
#include "../../utils/CounterRNG.hpp"
#include "DDMCSampling.hpp"
#include "DDMCTypes.hpp"
#include "DDMCWollaegerInterface.hpp"
#include "../DirectionSampling.hpp"
#include "../../utils/LorentzTransformation.hpp"

namespace STORM::ddmc
{

enum class AdvanceError : std::uint8_t
{
    None,
    InvalidCell,
    InvalidData,
    InvalidNormal,
    HostFallback
};

enum class HostFallbackReason : std::uint8_t
{
    None,
    ThermalizingLeak,
    InterfaceSplit,
    PostProcessWeightSplit
};

enum class AdvanceEvent : std::uint8_t
{
    None,
    Entry,
    AbsorptionCutoff,
    Census,
    DDMCLeak,
    IMCLeak,
    Upscatter,
    GroupCutoff,
    CoreSink
};

template<typename PointT>
struct DeviceView
{
    const std::uint8_t *cellEligible = nullptr;
    const double *sigmaEnergyAbs = nullptr;
    const double *totalLeakRate = nullptr;
    const double *gamma = nullptr;
    const double *velocityDivergence = nullptr;
    const double *compressionClockRate = nullptr;
    const double *cellTemperature = nullptr;
    const double *externalSourceTemperature = nullptr;
    const std::size_t *groupCutoff = nullptr;
    const cell_id_t *cellIDs = nullptr;
    const std::size_t *leakOffsets = nullptr;
    const double *leakRates = nullptr;
    const double *ddmcLeakRates = nullptr;
    // Upwind advection with the gas into a DDMC target (part of leakRates);
    // null means no advection.
    const double *advectiveLeakRates = nullptr;
    const cell_index_t *nextCellIndices = nullptr;
    const std::uint8_t *faceKinds = nullptr;
    const std::uint8_t *targetDDMCEligible = nullptr;
    const std::size_t *targetGroupCutoff = nullptr;
    const PointT *outwardNormals = nullptr;
    const PointT *faceCenters = nullptr;
    const std::size_t *cellTetOffsets = nullptr;
    const double *cellTetCumVolumes = nullptr;
    const std::uint32_t *cellTetTris = nullptr;
    const PointT *cellVertices = nullptr;
    const std::uint8_t *interfaceTargetEligible = nullptr;
    const double *interfaceTargetSigmaDiffusion = nullptr;
    const double *interfaceTargetSingleScatterAlbedo = nullptr;
    const double *interfaceTargetDistance = nullptr;
    const std::size_t *interfaceTargetGroupCutoff = nullptr;
    const cell_id_t *interfaceTargetCellID = nullptr;
    const PointT *interfaceNormals = nullptr;
    const PointT *interfaceFaceCenters = nullptr;
    const PointT *interfaceFaceVelocities = nullptr;
    const PointT *interfaceTargetVelocities = nullptr;
    PointT *fluxRhs = nullptr;
    std::size_t *stepCount = nullptr;
    std::size_t *leakCount = nullptr;
    std::size_t *residentLeakCount = nullptr;
    std::size_t *transportLeakCount = nullptr;
    std::size_t *remoteResidentLeakCount = nullptr;
    std::size_t *advectiveLeakCount = nullptr;
    std::size_t *censusCount = nullptr;
    std::size_t *upscatterCount = nullptr;
    std::size_t *compressionCutoffCount = nullptr;
    std::size_t *compressionLimitedStepCount = nullptr;
    std::size_t *compressionMovingStepCount = nullptr;
    std::size_t *interfaceIncidentCount = nullptr;
    std::size_t *interfaceAdmittedCount = nullptr;
    std::size_t *interfaceReflectedCount = nullptr;
    std::size_t *interfaceGuAppliedCount = nullptr;
    std::size_t *interfaceGuFallbackCount = nullptr;
    std::size_t *interfaceBypassCount = nullptr;
    std::size_t *interfaceSplitPacketCount = nullptr;
    std::size_t *hostFallbackCount = nullptr;
    std::size_t *externalSourceThermalizationCount = nullptr;
    std::size_t *externalSourceStayDDMCCount = nullptr;
    std::size_t *externalSourceToIMCCount = nullptr;
    double *externalSourceThermalizedEnergy = nullptr;
    double *externalSourceToIMCEnergy = nullptr;
    double *compressionCutoffEnergy = nullptr;
    double *compressionWorkGain = nullptr;
    double *compressionWorkLoss = nullptr;
    double *observerAbsorbedEnergy = nullptr;
    double *observerTimedOutEnergy = nullptr;
    double *observerCutoffEnergy = nullptr;
    double *observerCompressionWork = nullptr;
    double *observerCoreSinkEnergy = nullptr;
    std::size_t cellCount = 0;
    double compressionMaxDynamicalTimes = std::numeric_limits<double>::infinity();
    double maximumInterfaceVelocityOverC = 0.0;
    double interfaceTargetWeightRatio = 0.0;
    double maximumMovingInterfaceWeightCorrection = 0.0;
    std::size_t maximumInterfaceSplits = 1;
    WollaegerKernelView wollaeger;
    std::uint8_t enabled = 0;
    std::uint8_t pgrwEnabled = 0;
    std::uint8_t movingInterfaceCorrection = 0;
    std::uint8_t externalSourceAbsorbInward = 0;
};

template<typename PointT>
struct HostSnapshot
{
    std::vector<std::uint8_t> cellEligible;
    std::vector<double> sigmaEnergyAbs;
    std::vector<double> totalLeakRate;
    std::vector<double> gamma;
    std::vector<double> velocityDivergence;
    std::vector<double> compressionClockRate;
    std::vector<double> cellTemperature;
    std::vector<double> externalSourceTemperature;
    std::vector<std::size_t> groupCutoff;
    std::vector<cell_id_t> cellIDs;
    std::vector<std::size_t> leakOffsets;
    std::vector<double> leakRates;
    std::vector<double> ddmcLeakRates;
    std::vector<double> advectiveLeakRates;
    std::vector<cell_index_t> nextCellIndices;
    std::vector<std::uint8_t> faceKinds;
    std::vector<std::uint8_t> targetDDMCEligible;
    std::vector<std::size_t> targetGroupCutoff;
    std::vector<PointT> outwardNormals;
    std::vector<PointT> faceCenters;
    std::vector<std::uint8_t> interfaceTargetEligible;
    std::vector<double> interfaceTargetSigmaDiffusion;
    std::vector<double> interfaceTargetSingleScatterAlbedo;
    std::vector<double> interfaceTargetDistance;
    std::vector<std::size_t> interfaceTargetGroupCutoff;
    std::vector<cell_id_t> interfaceTargetCellID;
    std::vector<PointT> interfaceNormals;
    std::vector<PointT> interfaceFaceCenters;
    std::vector<PointT> interfaceFaceVelocities;
    std::vector<PointT> interfaceTargetVelocities;
    std::vector<PointT> fluxRhs;
    double compressionMaxDynamicalTimes = std::numeric_limits<double>::infinity();
    double maximumInterfaceVelocityOverC = 0.0;
    double interfaceTargetWeightRatio = 0.0;
    double maximumMovingInterfaceWeightCorrection = 0.0;
    std::size_t maximumInterfaceSplits = 1;
    bool enabled = false;
    bool pgrwEnabled = false;
    bool movingInterfaceCorrection = false;
    bool externalSourceAbsorbInward = false;

    template<typename GridT>
    void Build(const std::vector<CellData<PointT>> &cells,
               const GridT &grid,
               const std::vector<double> &temperatures,
               const std::vector<std::size_t> &stableCellIDs,
               const bool useMultigroupPGRW,
               const std::vector<double> &externalSourceTemperatures = {},
               const double compressionMaxDynamicalTimesValue = std::numeric_limits<double>::infinity())
    {
        this->cellEligible.resize(cells.size());
        this->sigmaEnergyAbs.resize(cells.size());
        this->totalLeakRate.resize(cells.size());
        this->gamma.resize(cells.size());
        this->velocityDivergence.resize(cells.size());
        this->compressionClockRate.resize(cells.size());
        this->cellTemperature.resize(cells.size());
        this->externalSourceTemperature.resize(cells.size());
        this->groupCutoff.resize(cells.size());
        this->cellIDs.resize(cells.size());
        this->leakOffsets.resize(cells.size() + 1);
        this->leakRates.clear();
        this->ddmcLeakRates.clear();
        this->advectiveLeakRates.clear();
        this->nextCellIndices.clear();
        this->faceKinds.clear();
        this->targetDDMCEligible.clear();
        this->targetGroupCutoff.clear();
        this->outwardNormals.clear();
        this->faceCenters.clear();

        std::size_t leak = 0;
        for(std::size_t cellIndex = 0; cellIndex < cells.size(); ++cellIndex)
        {
            const CellData<PointT> &cell = cells[cellIndex];
            this->cellEligible[cellIndex] = cell.eligible ? 1u : 0u;
            this->sigmaEnergyAbs[cellIndex] = cell.sigmaEnergyAbs;
            this->totalLeakRate[cellIndex] = cell.totalLeakRate;
            this->gamma[cellIndex] = cell.gamma;
            this->velocityDivergence[cellIndex] = cell.velocityDivergence;
            this->compressionClockRate[cellIndex] = cell.compressionClockRate;
            this->cellTemperature[cellIndex] =
                cellIndex < temperatures.size() ? temperatures[cellIndex] : 0.0;
            this->externalSourceTemperature[cellIndex] =
                cellIndex < externalSourceTemperatures.size()
                    ? externalSourceTemperatures[cellIndex]
                    : this->cellTemperature[cellIndex];
            this->groupCutoff[cellIndex] = cell.groupCutoff;
            if(cellIndex < stableCellIDs.size() &&
               stableCellIDs[cellIndex] !=
                   std::numeric_limits<std::size_t>::max())
            {
                this->cellIDs[cellIndex] =
                    static_cast<cell_id_t>(stableCellIDs[cellIndex]);
            }
            else
            {
                this->cellIDs[cellIndex] = static_cast<cell_id_t>(cellIndex);
            }
            this->leakOffsets[cellIndex] = leak;
            for(const FaceLeak<PointT> &face : cell.faceLeaks)
            {
                this->leakRates.push_back(face.rate);
                this->ddmcLeakRates.push_back(face.ddmcRate);
                this->advectiveLeakRates.push_back(face.advectiveRate);
                this->nextCellIndices.push_back(
                    static_cast<cell_index_t>(face.nextCellIndex));
                this->faceKinds.push_back(
                    static_cast<std::uint8_t>(face.kind));
                this->targetDDMCEligible.push_back(
                    face.targetDDMCEligible ? 1u : 0u);
                this->targetGroupCutoff.push_back(face.targetGroupCutoff);
                this->outwardNormals.push_back(face.outwardNormal);
                this->faceCenters.push_back(
                    face.kind == FaceKind::ThermalizingBoundary
                        ? face.thermalizingLocation
                        : grid.FaceCM(face.faceIndex));
                ++leak;
            }
        }
        this->leakOffsets[cells.size()] = leak;
        this->fluxRhs.assign(cells.size(), PointT{});
        this->compressionMaxDynamicalTimes = compressionMaxDynamicalTimesValue;
        this->pgrwEnabled = useMultigroupPGRW;
        this->enabled = true;
    }

    template<typename GridT>
    void BuildInterface(
        const GridT &grid,
        const std::vector<std::size_t> &cellFaceOffsets,
        const std::vector<PointT> &inwardNormals,
        const std::vector<PointT> &faceCenters,
        const std::vector<cell_index_t> &nextCellIndices,
        const std::vector<PointT> &sourceVelocities,
        const std::vector<int> &pointEligible,
        const std::vector<double> &pointSigmaDiffusion,
        const std::vector<double> &pointSingleScatterAlbedo,
        const std::vector<std::size_t> &pointGroupCutoff,
        const std::vector<PointT> &pointVelocities,
        const std::vector<std::size_t> &pointCellIDs,
        const bool useMovingCorrection,
        const double maximumVelocityOverC,
        const double targetWeightRatio,
        const std::size_t maximumSplits,
        const double maximumWeightCorrection)
    {
        const std::size_t directedFaceCount = nextCellIndices.size();
        this->interfaceTargetEligible.assign(directedFaceCount, 0);
        this->interfaceTargetSigmaDiffusion.assign(directedFaceCount, 0.0);
        this->interfaceTargetSingleScatterAlbedo.assign(
            directedFaceCount, std::numeric_limits<double>::quiet_NaN());
        this->interfaceTargetDistance.assign(directedFaceCount, 0.0);
        this->interfaceTargetGroupCutoff.assign(directedFaceCount, 0);
        this->interfaceTargetCellID.assign(
            directedFaceCount, std::numeric_limits<cell_id_t>::max());
        this->interfaceNormals.assign(directedFaceCount, PointT{});
        this->interfaceFaceCenters.assign(directedFaceCount, PointT{});
        this->interfaceFaceVelocities.assign(directedFaceCount, PointT{});
        this->interfaceTargetVelocities.assign(directedFaceCount, PointT{});

        for(std::size_t sourceCell = 0;
            sourceCell + 1 < cellFaceOffsets.size(); ++sourceCell)
        {
            const PointT sourceCenter = grid.GetMeshPoint(sourceCell);
            const PointT sourceVelocity =
                sourceCell < sourceVelocities.size()
                    ? sourceVelocities[sourceCell]
                    : PointT{};
            for(std::size_t directedFace = cellFaceOffsets[sourceCell];
                directedFace < cellFaceOffsets[sourceCell + 1];
                ++directedFace)
            {
                const std::size_t targetCell =
                    static_cast<std::size_t>(nextCellIndices[directedFace]);
                PointT normal{};
                normal.x = -inwardNormals[directedFace].x;
                normal.y = -inwardNormals[directedFace].y;
                normal.z = -inwardNormals[directedFace].z;
                this->interfaceNormals[directedFace] = normal;
                this->interfaceFaceCenters[directedFace] =
                    faceCenters[directedFace];
                if(targetCell >= pointEligible.size() ||
                   targetCell >= pointSigmaDiffusion.size() ||
                   targetCell >= pointSingleScatterAlbedo.size() ||
                   targetCell >= pointGroupCutoff.size() ||
                   targetCell >= pointVelocities.size() ||
                   targetCell >= pointCellIDs.size())
                {
                    continue;
                }

                const PointT targetCenter = grid.GetMeshPoint(targetCell);
                const PointT targetVelocity = pointVelocities[targetCell];
                const PointT &faceCenter = faceCenters[directedFace];
                const double sourceDistance = VOLT::Abs(
                    (faceCenter.x - sourceCenter.x) * normal.x +
                    (faceCenter.y - sourceCenter.y) * normal.y +
                    (faceCenter.z - sourceCenter.z) * normal.z);
                const double targetDistance = VOLT::Abs(
                    (targetCenter.x - faceCenter.x) * normal.x +
                    (targetCenter.y - faceCenter.y) * normal.y +
                    (targetCenter.z - faceCenter.z) * normal.z);
                const double distanceSum = sourceDistance + targetDistance;
                PointT faceVelocity{};
                if(distanceSum > 0.0)
                {
                    faceVelocity.x =
                        (targetDistance * sourceVelocity.x +
                         sourceDistance * targetVelocity.x) / distanceSum;
                    faceVelocity.y =
                        (targetDistance * sourceVelocity.y +
                         sourceDistance * targetVelocity.y) / distanceSum;
                    faceVelocity.z =
                        (targetDistance * sourceVelocity.z +
                         sourceDistance * targetVelocity.z) / distanceSum;
                }
                else
                {
                    faceVelocity.x =
                        0.5 * (sourceVelocity.x + targetVelocity.x);
                    faceVelocity.y =
                        0.5 * (sourceVelocity.y + targetVelocity.y);
                    faceVelocity.z =
                        0.5 * (sourceVelocity.z + targetVelocity.z);
                }

                this->interfaceTargetEligible[directedFace] =
                    pointEligible[targetCell] != 0 ? 1u : 0u;
                this->interfaceTargetSigmaDiffusion[directedFace] =
                    pointSigmaDiffusion[targetCell];
                this->interfaceTargetSingleScatterAlbedo[directedFace] =
                    pointSingleScatterAlbedo[targetCell];
                this->interfaceTargetDistance[directedFace] = targetDistance;
                this->interfaceTargetGroupCutoff[directedFace] =
                    pointGroupCutoff[targetCell];
                this->interfaceTargetCellID[directedFace] =
                    static_cast<cell_id_t>(pointCellIDs[targetCell]);
                this->interfaceFaceVelocities[directedFace] = faceVelocity;
                this->interfaceTargetVelocities[directedFace] =
                    targetVelocity;
            }
        }

        this->movingInterfaceCorrection = useMovingCorrection;
        this->maximumInterfaceVelocityOverC = maximumVelocityOverC;
        this->interfaceTargetWeightRatio = targetWeightRatio;
        this->maximumInterfaceSplits = maximumSplits;
        this->maximumMovingInterfaceWeightCorrection =
            maximumWeightCorrection;
    }

    DeviceView<PointT> View()
    {
        DeviceView<PointT> result;
        result.cellEligible = this->cellEligible.data();
        result.sigmaEnergyAbs = this->sigmaEnergyAbs.data();
        result.totalLeakRate = this->totalLeakRate.data();
        result.gamma = this->gamma.data();
        result.velocityDivergence = this->velocityDivergence.data();
        result.compressionClockRate = this->compressionClockRate.data();
        result.cellTemperature = this->cellTemperature.data();
        result.externalSourceTemperature = this->externalSourceTemperature.data();
        result.groupCutoff = this->groupCutoff.data();
        result.cellIDs = this->cellIDs.data();
        result.leakOffsets = this->leakOffsets.data();
        result.leakRates = this->leakRates.data();
        result.ddmcLeakRates = this->ddmcLeakRates.data();
        result.advectiveLeakRates = this->advectiveLeakRates.data();
        result.nextCellIndices = this->nextCellIndices.data();
        result.faceKinds = this->faceKinds.data();
        result.targetDDMCEligible = this->targetDDMCEligible.data();
        result.targetGroupCutoff = this->targetGroupCutoff.data();
        result.outwardNormals = this->outwardNormals.data();
        result.faceCenters = this->faceCenters.data();
        result.interfaceTargetEligible =
            this->interfaceTargetEligible.data();
        result.interfaceTargetSigmaDiffusion =
            this->interfaceTargetSigmaDiffusion.data();
        result.interfaceTargetSingleScatterAlbedo =
            this->interfaceTargetSingleScatterAlbedo.data();
        result.interfaceTargetDistance =
            this->interfaceTargetDistance.data();
        result.interfaceTargetGroupCutoff =
            this->interfaceTargetGroupCutoff.data();
        result.interfaceTargetCellID =
            this->interfaceTargetCellID.data();
        result.interfaceNormals = this->interfaceNormals.data();
        result.interfaceFaceCenters =
            this->interfaceFaceCenters.data();
        result.interfaceFaceVelocities =
            this->interfaceFaceVelocities.data();
        result.interfaceTargetVelocities =
            this->interfaceTargetVelocities.data();
        result.fluxRhs = this->fluxRhs.data();
        result.cellCount = this->cellEligible.size();
        result.compressionMaxDynamicalTimes = this->compressionMaxDynamicalTimes;
        result.maximumInterfaceVelocityOverC =
            this->maximumInterfaceVelocityOverC;
        result.interfaceTargetWeightRatio =
            this->interfaceTargetWeightRatio;
        result.maximumInterfaceSplits = this->maximumInterfaceSplits;
        result.maximumMovingInterfaceWeightCorrection =
            this->maximumMovingInterfaceWeightCorrection;
        if(this->movingInterfaceCorrection)
        {
            result.wollaeger = GetKernelTable().View();
        }
        result.enabled = this->enabled ? 1u : 0u;
        result.pgrwEnabled = this->pgrwEnabled ? 1u : 0u;
        result.movingInterfaceCorrection =
            this->movingInterfaceCorrection ? 1u : 0u;
        result.externalSourceAbsorbInward =
            this->externalSourceAbsorbInward ? 1u : 0u;
        return result;
    }
};

template<typename PointT>
struct ColdState
{
    PointT pendingFlux{};
};

template<typename PointT>
struct AdvanceResult
{
    StepResult step;
    PointT pendingFlux{};
    AdvanceError error = AdvanceError::None;
    AdvanceEvent event = AdvanceEvent::None;
    HostFallbackReason hostFallbackReason = HostFallbackReason::None;
    std::size_t pendingLeakFace = std::numeric_limits<std::size_t>::max();
    std::size_t extraSplitCount = 0;
    // Energy this step absorbed (comoving weight), for the post-process
    // observer's budget.
    double absorbedEnergy = 0.0;
    // Signed comoving compression work this step applied, for the observer.
    double compressionWork = 0.0;
    // Energy absorbed inward at a Marshak CER boundary, for the observer.
    double coreSinkEnergy = 0.0;
    std::uint8_t taken = 0;
    std::uint8_t entered = 0;
    std::uint8_t remotePendingFlux = 0;
};

template<typename ParticleT, typename = void>
struct HasFlatRadiationFlags : std::false_type
{};

template<typename ParticleT>
struct HasFlatRadiationFlags<ParticleT, std::void_t<decltype(std::declval<ParticleT &>().radiationFlags)>>
    : std::true_type
{};

template<typename ParticleT>
VOLT_INLINE_FUNCTION
std::uint8_t &RadiationFlags(ParticleT &particle)
{
    if constexpr(HasFlatRadiationFlags<ParticleT>::value)
        return particle.radiationFlags;
    else
        return particle.radiationState.flags;
}

// Matches the default RadiationOpacityModel::getRandomVelocity path.  Custom
// opacity models that override direction sampling must provide a host-built
// snapshot before enabling GPU DDMC.
template<typename ParticleT>
VOLT_INLINE_FUNCTION
void SampleRandomVelocity(ParticleT &particle, const double speed)
{
    particle.velocity = SampleIsotropicDirection<decltype(particle.velocity)>(particle.rngKey, particle.rngCounter, speed);
}

template<typename ParticleT, typename PointT>
VOLT_INLINE_FUNCTION
PointT SampleCosineDirection(ParticleT &particle, const PointT &normal)
{
    PointT helper;
    if(VOLT::Abs(normal.z) < 0.9)
    {
        helper.z = 1.0;
    }
    else
    {
        helper.y = 1.0;
    }
    const PointT tangent1 = Normalize(
        Add(helper, Scale(normal, -Dot(helper, normal))));
    const PointT tangent2 = Normalize(Cross(normal, tangent1));
    const double mu = VOLT::Sqrt(
        CounterRNG::unitOpen(particle.rngKey, particle.rngCounter++));
    const double sinTheta = VOLT::Sqrt(
        (1.0 - mu * mu) > 0.0 ? 1.0 - mu * mu : 0.0);
    const double phi = 6.28318530717958647692 *
        CounterRNG::unitOpen(particle.rngKey, particle.rngCounter++);
    return Add(
        Scale(normal, mu),
        Add(Scale(tangent1, sinTheta * VOLT::Cos(phi)),
            Scale(tangent2, sinTheta * VOLT::Sin(phi))));
}

VOLT_INLINE_FUNCTION
void AccumulateCounter(std::size_t *counter, const std::size_t amount = 1)
{
    if(counter == nullptr)
    {
        return;
    }
    VOLT::AtomicAdd(&(*counter), amount);
}

template<typename ViewsT, typename PointT>
VOLT_INLINE_FUNCTION
void AddFlux(const ViewsT &views, const std::size_t cellIndex, const PointT &contribution)
{
    if(views.ddmc.fluxRhs == nullptr or cellIndex >= views.ddmc.cellCount)
    {
        return;
    }
    ::STORM::transport::AccumulateShared(views.ddmc.fluxRhs[cellIndex], contribution.x, contribution.y, contribution.z);
}

VOLT_INLINE_FUNCTION
double NextToward(const double from, const double to)
{
    return VOLT::NextAfter(from, to);
}

VOLT_INLINE_FUNCTION
double NextUp(const double value)
{
    return NextToward(value, DBL_MAX);
}

VOLT_INLINE_FUNCTION
double ClampFrequency(const double *boundaries,
                      const std::size_t groupCount,
                      double frequency)
{
    if(boundaries == nullptr || groupCount == 0)
    {
        return frequency;
    }
    if(frequency < boundaries[0])
    {
        return boundaries[0];
    }
    if(frequency > boundaries[groupCount])
    {
        return boundaries[groupCount];
    }
    return frequency;
}

template<typename ParticleT, typename ViewsT>
VOLT_INLINE_FUNCTION
void LorentzToComoving(ParticleT &particle,
                       const ViewsT &views,
                       const std::size_t cellIndex)
{
    if(!views.comovingTransport || views.cellVelocities == nullptr)
    {
        return;
    }
    LorentzBoost(
        particle, views.cellVelocities[cellIndex], views.speedOfLight);
}

template<typename ParticleT, typename ViewsT>
VOLT_INLINE_FUNCTION
void LorentzToLab(ParticleT &particle,
                  const ViewsT &views,
                  const std::size_t cellIndex)
{
    using PointT = typename ViewsT::point_type;
    if(!views.comovingTransport || views.cellVelocities == nullptr)
    {
        return;
    }
    PointT negV = Scale(views.cellVelocities[cellIndex], -1.0);
    LorentzBoost(particle, negV, views.speedOfLight);
}

template<typename ParticleT, typename ColdT>
VOLT_INLINE_FUNCTION
cell_id_t BypassCellID(const ParticleT &particle, const ColdT &cold)
{
    if constexpr(HasFlatRadiationFlags<ParticleT>::value)
    {
        return cold.bypassCellID;
    }
    else
    {
        (void) cold;
        return particle.radiationState.bypassCellID;
    }
}

template<typename ParticleT, typename ColdT>
VOLT_INLINE_FUNCTION
void SetBypassCellID(ParticleT &particle,
                     ColdT &cold,
                     const cell_id_t cellID)
{
    if constexpr(HasFlatRadiationFlags<ParticleT>::value)
    {
        cold.bypassCellID = cellID;
    }
    else
    {
        particle.radiationState.bypassCellID = cellID;
    }
}

template<typename ParticleT, typename ColdT>
VOLT_INLINE_FUNCTION
double &CompressionClock(ParticleT &particle, ColdT &cold)
{
    if constexpr(HasFlatRadiationFlags<ParticleT>::value)
    {
        return cold.compressionClock;
    }
    else
    {
        (void) cold;
        return particle.compressionClock;
    }
}

template<typename ParticleT, typename ColdT>
VOLT_INLINE_FUNCTION
double ReadCompressionClock(const ParticleT &particle, const ColdT &cold)
{
    if constexpr(HasFlatRadiationFlags<ParticleT>::value)
    {
        return cold.compressionClock;
    }
    else
    {
        (void) cold;
        return particle.compressionClock;
    }
}

template<typename ParticleT, typename ColdT>
VOLT_INLINE_FUNCTION
std::uint8_t &Provenance0(ParticleT &particle, ColdT &cold)
{
    if constexpr(HasFlatRadiationFlags<ParticleT>::value)
    {
        return cold.provenance0;
    }
    else
    {
        (void) cold;
        return particle.provenance0;
    }
}

template<typename ParticleT, typename ColdT>
VOLT_INLINE_FUNCTION
std::uint8_t &Provenance1(ParticleT &particle, ColdT &cold)
{
    if constexpr(HasFlatRadiationFlags<ParticleT>::value)
    {
        return cold.provenance1;
    }
    else
    {
        (void) cold;
        return particle.provenance1;
    }
}

template<typename ParticleT, typename ColdT, typename ViewsT>
VOLT_INLINE_FUNCTION
void NotePostProcessStochastic(ParticleT &particle, ColdT &cold, const ViewsT &views)
{
    if(views.postProcessProvenance != 0)
    {
        provenance::markStochastic(Provenance1(particle, cold));
    }
}

template<typename ParticleT, typename ColdT, typename ViewsT>
VOLT_INLINE_FUNCTION
void NotePostProcessDDMCRedistribution(ParticleT &particle, ColdT &cold, const ViewsT &views)
{
    if(views.postProcessProvenance != 0)
    {
        std::uint8_t &p1 = Provenance1(particle, cold);
        p1 = static_cast<std::uint8_t>(p1 | provenance::kChannelDDMC);
    }
}

template<typename ParticleT, typename ColdT, typename ViewsT>
VOLT_INLINE_FUNCTION
void NotePostProcessRepresentation(ParticleT &particle, ColdT &cold, const ViewsT &views)
{
    if(views.postProcessProvenance != 0)
    {
        using PointT = typename ViewsT::point_type;
        const std::uint8_t flags = RadiationFlags(particle);
        std::uint8_t &p0 = Provenance0(particle, cold);
        if((flags & RadiationTransportState<PointT>::DDMCMode) != 0)
        {
            p0 = static_cast<std::uint8_t>(p0 | provenance::kEverDDMC);
        }
        if((flags & RadiationTransportState<PointT>::PendingFlux) != 0)
        {
            p0 = static_cast<std::uint8_t>(p0 | provenance::kEverPendingFlux);
        }
    }
}

template<typename ParticleT, typename ColdT, typename ViewsT>
VOLT_INLINE_FUNCTION
double CompressionAllowance(const ParticleT &particle, const ColdT &cold, const ViewsT &views, const double rate)
{
    const double maxClock = views.ddmc.compressionMaxDynamicalTimes;
    if(views.postProcessEnabled == 0 || !VOLT::IsFinite(maxClock))
    {
        return DBL_MAX;
    }
    const double remaining = maxClock - ReadCompressionClock(particle, cold);
    if(!(remaining > 0.0))
    {
        return 0.0;
    }
    return (rate > 0.0) ? remaining / rate : DBL_MAX;
}

template<typename ParticleT, typename ColdT, typename ViewsT>
VOLT_INLINE_FUNCTION
bool CompressionClockExpired(const ParticleT &particle, const ColdT &cold, const ViewsT &views)
{
    const double maxClock = views.ddmc.compressionMaxDynamicalTimes;
    return views.postProcessEnabled != 0 && VOLT::IsFinite(maxClock) &&
           !(ReadCompressionClock(particle, cold) < maxClock);
}

template<typename ParticleT, typename ColdT, typename ViewsT>
VOLT_INLINE_FUNCTION
void AdvanceCompressionClock(ParticleT &particle, ColdT &cold, const ViewsT &views, const double rate, const double dt)
{
    if(views.postProcessEnabled == 0 || !(rate > 0.0) || !(dt > 0.0))
    {
        return;
    }
    double &clock = CompressionClock(particle, cold);
    const double next = clock + rate * dt;
    clock = next < 1.0e300 ? next : 1.0e300;
}

enum class InterfaceEvent : std::uint8_t
{
    None,
    Bypass,
    Reflected,
    Admitted
};

struct InterfaceResult
{
    StepResult step;
    InterfaceEvent event = InterfaceEvent::None;
    std::size_t requestedSplitCount = 1;
    std::size_t extraSplitCount = 0;
    std::uint8_t taken = 0;
};

template<typename ParticleT, typename ColdT, typename ViewsT>
VOLT_INLINE_FUNCTION
InterfaceResult TryIMCToDDMCInterface(
    ParticleT &particle,
    ColdT &cold,
    const ViewsT &views,
    const std::size_t sourceCellIndex,
    const cell_index_t targetCellIndex,
    const std::size_t directedFace)
{
    using PointT = typename ViewsT::point_type;
    InterfaceResult result;
    const DeviceView<PointT> &ddmc = views.ddmc;
    const std::size_t targetCell =
        static_cast<std::size_t>(targetCellIndex);
    if(!ddmc.enabled || directedFace ==
           std::numeric_limits<std::size_t>::max() ||
       ddmc.interfaceTargetEligible == nullptr ||
       !ddmc.interfaceTargetEligible[directedFace] ||
       ddmc.interfaceTargetSigmaDiffusion == nullptr ||
       ddmc.interfaceTargetSingleScatterAlbedo == nullptr ||
       ddmc.interfaceTargetDistance == nullptr ||
       ddmc.interfaceTargetCellID == nullptr ||
       ddmc.interfaceNormals == nullptr ||
       ddmc.interfaceFaceCenters == nullptr ||
       ddmc.interfaceFaceVelocities == nullptr ||
       ddmc.interfaceTargetVelocities == nullptr)
    {
        return result;
    }

    const cell_id_t targetID =
        ddmc.interfaceTargetCellID[directedFace];
    if(BypassCellID(particle, cold) == targetID)
    {
        return result;
    }

    PointT normal = Normalize(ddmc.interfaceNormals[directedFace]);
    if(!(Dot(normal, normal) > 0.0))
    {
        return result;
    }
    ParticleT faceComoving = particle;
    ParticleT targetComoving = particle;
    const bool useVelocityFrames =
        views.comovingTransport && views.cellVelocities != nullptr;
    if(useVelocityFrames)
    {
        LorentzBoost(
            faceComoving, ddmc.interfaceFaceVelocities[directedFace],
            views.speedOfLight);
        targetComoving = faceComoving;
        PointT inverseFaceVelocity =
            Scale(ddmc.interfaceFaceVelocities[directedFace], -1.0);
        LorentzBoost(
            targetComoving, inverseFaceVelocity, views.speedOfLight);
        LorentzBoost(
            targetComoving,
            ddmc.interfaceTargetVelocities[directedFace],
            views.speedOfLight);
    }

    if(ddmc.pgrwEnabled && views.energyBoundaries != nullptr &&
       ddmc.interfaceTargetGroupCutoff != nullptr)
    {
        const std::size_t cutoff =
            ddmc.interfaceTargetGroupCutoff[directedFace];
        const double frequency = ClampFrequency(
            views.energyBoundaries, views.groupCount,
            targetComoving.frequency);
        if(cutoff == 0 || cutoff > views.groupCount ||
           frequency >= views.energyBoundaries[cutoff])
        {
            return result;
        }
    }

    const double speed =
        VOLT::Sqrt(Dot(faceComoving.velocity, faceComoving.velocity));
    if(!(speed > 0.0) || !VOLT::IsFinite(speed))
    {
        return result;
    }
    const double mu = Dot(Scale(faceComoving.velocity, 1.0 / speed), normal);
    if(!(mu > 0.0) || !VOLT::IsFinite(mu))
    {
        return result;
    }
    AccumulateCounter(ddmc.interfaceIncidentCount);

    double movingFactor = 1.0;
    if(useVelocityFrames && ddmc.movingInterfaceCorrection)
    {
        const double betaNormal =
            -Dot(ddmc.interfaceFaceVelocities[directedFace], normal) /
            views.speedOfLight;
        if(!VOLT::IsFinite(betaNormal) ||
           VOLT::Abs(betaNormal) >
               ddmc.maximumInterfaceVelocityOverC)
        {
            SetBypassCellID(particle, cold, targetID);
            result.taken = 1;
            result.event = InterfaceEvent::Bypass;
            AccumulateCounter(ddmc.interfaceGuFallbackCount);
            AccumulateCounter(ddmc.interfaceBypassCount);
            result.step.change = ParticleStatus::CELL_MOVE;
            result.step.nextCellIndex = targetCellIndex;
            return result;
        }
        movingFactor = MovingFactor(ddmc.wollaeger, mu, betaNormal);
        if(!(movingFactor > 0.0) ||
           !VOLT::IsFinite(movingFactor) ||
           movingFactor >
               ddmc.maximumMovingInterfaceWeightCorrection)
        {
            SetBypassCellID(particle, cold, targetID);
            result.taken = 1;
            result.event = InterfaceEvent::Bypass;
            AccumulateCounter(ddmc.interfaceGuFallbackCount);
            AccumulateCounter(ddmc.interfaceBypassCount);
            result.step.change = ParticleStatus::CELL_MOVE;
            result.step.nextCellIndex = targetCellIndex;
            return result;
        }
    }

    const double denominator = ddmc.interfaceTargetWeightRatio *
        (VOLT::Abs(particle.weight) >
                 std::numeric_limits<double>::min()
             ? VOLT::Abs(particle.weight)
             : std::numeric_limits<double>::min());
    if(denominator > 0.0)
    {
        const double requested =
            VOLT::Abs(faceComoving.weight * movingFactor) /
            denominator;
        result.requestedSplitCount =
            static_cast<std::size_t>(requested);
        if(static_cast<double>(result.requestedSplitCount) < requested)
        {
            ++result.requestedSplitCount;
        }
        if(result.requestedSplitCount < 1)
        {
            result.requestedSplitCount = 1;
        }
    }
    if(result.requestedSplitCount >
       (ddmc.maximumInterfaceSplits > 0
            ? ddmc.maximumInterfaceSplits
            : std::size_t(1)))
    {
        SetBypassCellID(particle, cold, targetID);
        result.taken = 1;
        result.event = InterfaceEvent::Bypass;
        AccumulateCounter(ddmc.interfaceBypassCount);
        result.step.change = ParticleStatus::CELL_MOVE;
        result.step.nextCellIndex = targetCellIndex;
        return result;
    }

    double admission = StaticAdmissionProbability(
        mu, ddmc.interfaceTargetSigmaDiffusion[directedFace],
        ddmc.interfaceTargetDistance[directedFace]);
    const double coefficient = Densmore2006CellCoefficient(
        ddmc.interfaceTargetSigmaDiffusion[directedFace],
        ddmc.interfaceTargetSingleScatterAlbedo[directedFace],
        ddmc.interfaceTargetDistance[directedFace]);
    if(IsProbabilisticDensmore2006Coefficient(coefficient))
    {
        admission =
            Densmore2006AdmissionProbability(mu, coefficient);
    }
    // Outside Eq. (59)'s probabilistic range, retain the paired legacy
    // admission probability initialized above.
    if(CounterRNG::unitOpen(
           particle.rngKey, particle.rngCounter++) > admission)
    {
        const double reflectedMu = VOLT::Sqrt(
            CounterRNG::unitOpen(
                particle.rngKey, particle.rngCounter++));
        const double phi = 6.28318530717958647692 *
            CounterRNG::unitOpen(
                particle.rngKey, particle.rngCounter++);
        const double sinTheta = VOLT::Sqrt(
            (1.0 - reflectedMu * reflectedMu) > 0.0
                ? 1.0 - reflectedMu * reflectedMu
                : 0.0);
        PointT helper{};
        if(VOLT::Abs(normal.x) < 0.9)
        {
            helper.x = 1.0;
        }
        else
        {
            helper.y = 1.0;
        }
        const PointT e1 = Normalize(
            Add(helper, Scale(normal, -Dot(helper, normal))));
        const PointT e2 = Normalize(Cross(normal, e1));
        const PointT reflectedDirection = Add(
            Scale(normal, -reflectedMu),
            Add(Scale(e1, sinTheta * VOLT::Cos(phi)),
                Scale(e2, sinTheta * VOLT::Sin(phi))));
        if(CompressionClockExpired(particle, cold, views))
        {
            particle.velocity = Scale(reflectedDirection, views.speedOfLight);
        }
        else
        {
            faceComoving.velocity =
                Scale(reflectedDirection, views.speedOfLight);
            if(useVelocityFrames)
            {
                PointT inverseFaceVelocity =
                    Scale(ddmc.interfaceFaceVelocities[directedFace], -1.0);
                LorentzBoost(
                    faceComoving, inverseFaceVelocity, views.speedOfLight);
            }
            particle.velocity = faceComoving.velocity;
            particle.frequency = faceComoving.frequency;
            particle.weight = faceComoving.weight;
        }
        const PointT &faceCenter =
            ddmc.interfaceFaceCenters[directedFace];
        const PointT &sourceCenter =
            views.grid.cellCenters[sourceCellIndex];
        particle.location.x =
            (1.0 - 1.0e-10) * faceCenter.x +
            1.0e-10 * sourceCenter.x;
        particle.location.y =
            (1.0 - 1.0e-10) * faceCenter.y +
            1.0e-10 * sourceCenter.y;
        particle.location.z =
            (1.0 - 1.0e-10) * faceCenter.z +
            1.0e-10 * sourceCenter.z;
        result.taken = 1;
        result.event = InterfaceEvent::Reflected;
        NotePostProcessStochastic(particle, cold, views);
        AccumulateCounter(ddmc.interfaceReflectedCount);
        result.step.change = ParticleStatus::NO_CELL_MOVE;
        return result;
    }

    faceComoving.weight *= movingFactor;
    if(movingFactor != 1.0)
    {
        AccumulateCounter(ddmc.interfaceGuAppliedCount);
    }
    targetComoving = faceComoving;
    if(useVelocityFrames)
    {
        PointT inverseFaceVelocity =
            Scale(ddmc.interfaceFaceVelocities[directedFace], -1.0);
        LorentzBoost(
            targetComoving, inverseFaceVelocity, views.speedOfLight);
        LorentzBoost(
            targetComoving,
            ddmc.interfaceTargetVelocities[directedFace],
            views.speedOfLight);
    }
    std::size_t splitCount = result.requestedSplitCount;
    if(targetCell >= ddmc.cellCount)
    {
        splitCount = 1;
    }
    const double admittedTargetWeight = targetComoving.weight;
    if(splitCount > 1)
    {
        targetComoving.weight /= static_cast<double>(splitCount);
        result.extraSplitCount = splitCount - 1;
        AccumulateCounter(
            ddmc.interfaceSplitPacketCount, result.extraSplitCount);
    }
    // Splitting controls variance but does not change the expected transported
    // weight.  Extra unbiased copies are emitted by the resident executor.
    particle.weight = targetComoving.weight;
    particle.frequency = targetComoving.frequency;
    // initialWeight is the packet's emission weight and stays fixed through the
    // time step; a split only divides it among the copies by their number.
    // The moving-interface correction (movingFactor) and frame changes alter
    // the weight but not this reference, so w/w0 changes by those factors.
    particle.initialWeight /= static_cast<double>(splitCount);
    std::uint8_t &radiationFlags = RadiationFlags(particle);
    constexpr std::uint8_t ddmcFlags =
        RadiationTransportState<PointT>::DDMCMode |
        RadiationTransportState<PointT>::DDMCCellResident |
        RadiationTransportState<PointT>::DDMCComovingFrame;
    radiationFlags = static_cast<std::uint8_t>(
        (radiationFlags | ddmcFlags) &
        ~RadiationTransportState<PointT>::PendingFlux);
    cold.pendingFlux = PointT{};

    {
        // Energy entering the target counts as -E n_out in the face-flux
        // moment; `normal` points into the target, so n_out = -normal.
        const PointT contribution = Scale(normal, admittedTargetWeight);
        if(targetCell < ddmc.cellCount)
        {
            AddFlux(views, targetCell, contribution);
        }
        else
        {
            cold.pendingFlux = contribution;
            radiationFlags = static_cast<std::uint8_t>(
                radiationFlags |
                RadiationTransportState<PointT>::PendingFlux);
        }
    }
    NotePostProcessRepresentation(particle, cold, views);
    particle.location =
        ddmc.interfaceFaceCenters[directedFace];
    SampleRandomVelocity(particle, views.speedOfLight);
    NotePostProcessStochastic(particle, cold, views);
    result.taken = 1;
    result.event = InterfaceEvent::Admitted;
    AccumulateCounter(ddmc.interfaceAdmittedCount);
    result.step.change = ParticleStatus::CELL_MOVE;
    result.step.nextCellIndex = targetCellIndex;
    return result;
}

template<typename ParticleT>
VOLT_INLINE_FUNCTION
void SamplePlanckBandFrequency(ParticleT &particle,
                               const double *boundaries,
                               const double *thermalEmissionCdf,
                               const std::size_t groupCount,
                               const std::size_t cellIndex,
                               const double kT,
                               const std::size_t beginGroup,
                               const std::size_t endGroup,
                               ThermalFrequencyLaw thermalLaw = ThermalFrequencyLaw::LinearInGroup)
{
    if(boundaries == nullptr || beginGroup >= endGroup || endGroup > groupCount)
    {
        return;
    }
    const double bandMass = PlanckBandMass(boundaries, kT, beginGroup, endGroup);
    if(not (bandMass > 0.0))
    {
        return;
    }
    double remaining = CounterRNG::unitOpen(particle.rngKey, particle.rngCounter++) * bandMass;
    for(std::size_t group = beginGroup; group < endGroup; ++group)
    {
        const double groupMass = PlanckBandMass(boundaries, kT, group, group + 1);
        if(remaining <= groupMass || group + 1 == endGroup)
        {
            double localRandom = 0.0;
            if(groupMass > 0.0)
            {
                localRandom = remaining / groupMass;
                if(localRandom < 0.0)
                {
                    localRandom = 0.0;
                }
                else if(localRandom > 1.0)
                {
                    localRandom = 1.0;
                }
            }
            else
            {
                localRandom = CounterRNG::unitOpen(
                    particle.rngKey, particle.rngCounter++);
            }
            particle.frequency = SampleFrequencyInGroupFromCellCdf(
                boundaries, thermalEmissionCdf, groupCount,
                cellIndex, group, localRandom, thermalLaw, kT);
            return;
        }
        remaining -= groupMass;
    }
}

template<typename ParticleT>
VOLT_INLINE_FUNCTION
void SamplePlanckFrequency(ParticleT &particle,
                           const double *boundaries,
                           const std::size_t groupCount,
                           const double kT)
{
    if(boundaries == nullptr || groupCount == 0)
    {
        return;
    }
    const double totalMass = PlanckBandMass(
        boundaries, kT, 0, groupCount);
    std::size_t group = groupCount - 1;
    if(totalMass > 0.0)
    {
        double remaining =
            CounterRNG::unitOpen(particle.rngKey, particle.rngCounter++) *
            totalMass;
        for(std::size_t candidate = 0; candidate < groupCount; ++candidate)
        {
            const double groupMass = PlanckBandMass(
                boundaries, kT, candidate, candidate + 1);
            if(remaining <= groupMass || candidate + 1 == groupCount)
            {
                group = candidate;
                break;
            }
            remaining -= groupMass;
        }
    }
    else
    {
        const double peakEnergy = 2.8214393721220789 * kT;
        group = 0;
        while(group + 1 < groupCount &&
              peakEnergy >= boundaries[group + 1])
        {
            ++group;
        }
    }
    particle.frequency = SamplePlanckFrequencyInGroup(
        boundaries, groupCount, group, kT,
        CounterRNG::unitOpen(particle.rngKey, particle.rngCounter++));
}

template<typename ParticleT, typename ViewsT>
VOLT_INLINE_FUNCTION
typename ViewsT::point_type SampleCellPosition(
    ParticleT &particle, const ViewsT &views, const std::size_t cellIndex)
{
    using PointT = typename ViewsT::point_type;
    const DeviceView<PointT> &ddmc = views.ddmc;
    const PointT &center = views.grid.cellCenters[cellIndex];
    if(ddmc.cellTetOffsets == nullptr ||
       ddmc.cellTetCumVolumes == nullptr ||
       ddmc.cellTetTris == nullptr ||
       ddmc.cellVertices == nullptr)
    {
        return center;
    }
    const std::size_t begin = ddmc.cellTetOffsets[cellIndex];
    const std::size_t end = ddmc.cellTetOffsets[cellIndex + 1];
    if(begin >= end)
    {
        return center;
    }
    const double totalVolume = ddmc.cellTetCumVolumes[end - 1];
    if(!(totalVolume > 0.0) || !VOLT::IsFinite(totalVolume))
    {
        return center;
    }
    const double target =
        CounterRNG::unitOpen(particle.rngKey, particle.rngCounter++) *
        totalVolume;
    std::size_t tet = begin;
    while(tet + 1 < end && ddmc.cellTetCumVolumes[tet] < target)
    {
        ++tet;
    }
    const std::size_t tri = 3 * tet;
    const PointT &a = ddmc.cellVertices[ddmc.cellTetTris[tri]];
    const PointT &b = ddmc.cellVertices[ddmc.cellTetTris[tri + 1]];
    const PointT &c = ddmc.cellVertices[ddmc.cellTetTris[tri + 2]];
    double s = CounterRNG::unitOpen(
        particle.rngKey, particle.rngCounter++);
    double t = CounterRNG::unitOpen(
        particle.rngKey, particle.rngCounter++);
    double u = CounterRNG::unitOpen(
        particle.rngKey, particle.rngCounter++);
    if(s > t)
    {
        const double tmp = s;
        s = t;
        t = tmp;
    }
    if(t > u)
    {
        const double tmp = t;
        t = u;
        u = tmp;
    }
    if(s > t)
    {
        const double tmp = s;
        s = t;
        t = tmp;
    }
    PointT result;
    result.x = s * a.x + (t - s) * b.x + (u - t) * c.x +
        (1.0 - u) * center.x;
    result.y = s * a.y + (t - s) * b.y + (u - t) * c.y +
        (1.0 - u) * center.y;
    result.z = s * a.z + (t - s) * b.z + (u - t) * c.z +
        (1.0 - u) * center.z;
    return result;
}

template<typename ParticleT, typename ColdT, typename ViewsT>
VOLT_INLINE_FUNCTION
void ExitDDMCToTransport(ParticleT &particle,
                         ColdT &cold,
                         std::uint8_t &radiationFlags,
                         const ViewsT &views,
                         const std::size_t cellIndex,
                         const bool sampleDirection,
                         const bool convertedIncomingToComoving,
                         const std::uint8_t ddmcFlags,
                         const std::uint8_t pending)
{
    using PointT = typename ViewsT::point_type;
    const bool packetInDDMC = (radiationFlags & ddmcFlags) != 0;
    if(not packetInDDMC and not convertedIncomingToComoving)
    {
        return;
    }
    if(packetInDDMC)
    {
        particle.location = views.grid.cellCenters[cellIndex];
        if(sampleDirection)
        {
            SampleRandomVelocity(particle, views.speedOfLight);
            NotePostProcessStochastic(particle, cold, views);
        }
    }
    if((radiationFlags & RadiationTransportState<PointT>::DDMCComovingFrame) != 0 or convertedIncomingToComoving)
    {
        LorentzToLab(particle, views, cellIndex);
        particle.frequency = ClampFrequency(views.energyBoundaries, views.groupCount, particle.frequency);
    }
    radiationFlags = static_cast<std::uint8_t>(radiationFlags & ~(ddmcFlags | pending));
}

template<typename ParticleT, typename ColdT, typename ViewsT>
VOLT_INLINE_FUNCTION
AdvanceResult<typename ViewsT::point_type> AdvanceDDMC(ParticleT &particle, ColdT &cold, const ViewsT &views)
{
    using PointT = typename ViewsT::point_type;
    AdvanceResult<PointT> result;
    const DeviceView<PointT> &ddmc = views.ddmc;
    if(not ddmc.enabled)
    {
        return result;
    }

    const std::size_t cellIndex = static_cast<std::size_t>(particle.cellIndex);
    if(cellIndex >= ddmc.cellCount)
    {
        result.error = AdvanceError::InvalidCell;
        return result;
    }

    constexpr std::uint8_t mode = RadiationTransportState<PointT>::DDMCMode;
    constexpr std::uint8_t resident = RadiationTransportState<PointT>::DDMCCellResident;
    constexpr std::uint8_t comoving = RadiationTransportState<PointT>::DDMCComovingFrame;
    constexpr std::uint8_t pending = RadiationTransportState<PointT>::PendingFlux;
    constexpr std::uint8_t ddmcFlags = mode | resident | comoving;
    std::uint8_t &radiationFlags = RadiationFlags(particle);
    const bool packetInDDMC = (radiationFlags & mode) != 0;
    bool convertedIncomingToComoving = false;

    if((radiationFlags & pending) != 0)
    {
        AddFlux(views, cellIndex, cold.pendingFlux);
        cold.pendingFlux = PointT{};
        radiationFlags = static_cast<std::uint8_t>(radiationFlags & ~pending);
    }

    if(ddmc.cellEligible == nullptr || !ddmc.cellEligible[cellIndex])
    {
        ExitDDMCToTransport(particle, cold, radiationFlags, views, cellIndex, true, convertedIncomingToComoving, ddmcFlags, pending);
        return result;
    }
    if(ddmc.totalLeakRate == nullptr || ddmc.sigmaEnergyAbs == nullptr ||
       ddmc.leakOffsets == nullptr ||
       ddmc.leakRates == nullptr || ddmc.ddmcLeakRates == nullptr ||
       ddmc.nextCellIndices == nullptr || ddmc.targetDDMCEligible == nullptr ||
       ddmc.outwardNormals == nullptr || ddmc.faceCenters == nullptr)
    {
        result.error = AdvanceError::InvalidData;
        return result;
    }

    if(not packetInDDMC)
    {
        const cell_id_t bypass = BypassCellID(particle, cold);
        if(bypass != std::numeric_limits<cell_id_t>::max() and ddmc.cellIDs != nullptr and ddmc.cellIDs[cellIndex] == bypass)
        {
            return result;
        }
    }

    const double totalLeakRate = ddmc.totalLeakRate[cellIndex];
    const std::size_t leakBegin = ddmc.leakOffsets[cellIndex];
    const std::size_t leakEnd = ddmc.leakOffsets[cellIndex + 1];
    const double fleck = views.fleckFactors != nullptr
        ? views.fleckFactors[cellIndex]
        : 1.0;
    const double gamma = ddmc.gamma != nullptr ? ddmc.gamma[cellIndex] : 1.0;
    const double velocityDivergence =
        ddmc.velocityDivergence != nullptr
            ? ddmc.velocityDivergence[cellIndex]
            : 0.0;
    const std::size_t groupCutoff =
        ddmc.groupCutoff != nullptr ? ddmc.groupCutoff[cellIndex] : 0;
    const bool pgrw = ddmc.pgrwEnabled && views.energyBoundaries != nullptr &&
        views.groupCount > 0;
    if(pgrw && views.thermalEmissionCdf == nullptr)
    {
        result.error = AdvanceError::InvalidData;
        return result;
    }

    if(pgrw)
    {
        if(groupCutoff == 0 || groupCutoff > views.groupCount)
        {
            ExitDDMCToTransport(
                particle, cold, radiationFlags, views, cellIndex, true,
                convertedIncomingToComoving, ddmcFlags, pending);
            return result;
        }
        double probeFrequency = particle.frequency;
        if(!packetInDDMC && views.comovingTransport &&
           views.cellVelocities != nullptr)
        {
            ParticleT probe = particle;
            LorentzToComoving(probe, views, cellIndex);
            probeFrequency = probe.frequency;
        }
        probeFrequency = ClampFrequency(
            views.energyBoundaries, views.groupCount, probeFrequency);
        if(probeFrequency >= views.energyBoundaries[groupCutoff])
        {
            ExitDDMCToTransport(
                particle, cold, radiationFlags, views, cellIndex, true,
                convertedIncomingToComoving, ddmcFlags, pending);
            return result;
        }
    }

    if(!packetInDDMC && views.comovingTransport)
    {
        LorentzToComoving(particle, views, cellIndex);
        particle.frequency = ClampFrequency(
            views.energyBoundaries, views.groupCount, particle.frequency);
        convertedIncomingToComoving = true;
    }

    double upscatterRate = 0.0;
    if(pgrw && gamma < 1.0 && ddmc.sigmaEnergyAbs[cellIndex] > 0.0 &&
       (fleck > 0.0 || !views.depositMaterialEnergy))
    {
        upscatterRate = views.speedOfLight * (1.0 - fleck) *
            ddmc.sigmaEnergyAbs[cellIndex] * (1.0 - gamma);
    }
    const double eventRate = totalLeakRate + upscatterRate;
    if(!(eventRate > 0.0) || leakBegin > leakEnd ||
       (totalLeakRate > 0.0 && leakBegin >= leakEnd))
    {
        ExitDDMCToTransport(
            particle, cold, radiationFlags, views, cellIndex, true,
            convertedIncomingToComoving, ddmcFlags, pending);
        return result;
    }

    result.taken = 1;
    const double tEvent =
        -VOLT::Log(CounterRNG::unitOpen(particle.rngKey, particle.rngCounter++)) /
        eventRate;
    const double tCensus = particle.timeLeft;
    double tCutoff = DBL_MAX;
    const double clockRate = ddmc.compressionClockRate != nullptr
        ? ddmc.compressionClockRate[cellIndex]
        : 0.0;
    const double compressionAllowance =
        CompressionAllowance(particle, cold, views, clockRate);
    // Compression only shifts frequencies in the comoving frame.
    if(views.comovingTransport && pgrw && groupCutoff > 0 && groupCutoff <= views.groupCount &&
       velocityDivergence < 0.0)
    {
        double frequency = ClampFrequency(
            views.energyBoundaries, views.groupCount, particle.frequency);
        const double cutoffFrequency = views.energyBoundaries[groupCutoff];
        const double growthRate = -velocityDivergence / 3.0;
        if(frequency > 0.0 && frequency < cutoffFrequency && growthRate > 0.0)
        {
            tCutoff = VOLT::Log(cutoffFrequency / frequency) / growthRate;
            if(tCutoff > compressionAllowance)
            {
                tCutoff = DBL_MAX;
            }
        }
    }
    const bool censusEvent = tCensus <= tEvent && tCensus <= tCutoff;
    const bool cutoffEvent = tCutoff < tEvent && tCutoff < tCensus;
    const double dt = censusEvent ? tCensus : (cutoffEvent ? tCutoff : tEvent);
    const double compressionDt = dt < compressionAllowance ? dt : compressionAllowance;
    if(views.comovingTransport && velocityDivergence != 0.0)
    {
        AccumulateCounter(ddmc.compressionMovingStepCount);
        if(compressionAllowance > 0.0 && compressionAllowance < dt)
        {
            AccumulateCounter(ddmc.compressionLimitedStepCount);
        }
    }
    AdvanceCompressionClock(particle, cold, views, clockRate, dt);

    if(views.comovingTransport && velocityDivergence != 0.0)
    {
        double logShift = -velocityDivergence * compressionDt / 3.0;
        if(VOLT::IsFinite(logShift) && logShift != 0.0)
        {
            if(logShift < -50.0)
            {
                logShift = -50.0;
            }
            else if(logShift > 50.0)
            {
                logShift = 50.0;
            }
            const double shift = VOLT::Exp(logShift);
            const double weightBeforeShift = particle.weight;
            particle.frequency *= shift;
            particle.weight *= shift;
            particle.frequency = ClampFrequency(
                views.energyBoundaries, views.groupCount, particle.frequency);
            NotePostProcessDDMCRedistribution(particle, cold, views);
            const double work = particle.weight - weightBeforeShift;
            result.compressionWork = work;
            if(work > 0.0)
            {
                if(ddmc.compressionWorkGain != nullptr)
                {
                    VOLT::AtomicAdd(&(*ddmc.compressionWorkGain), work);
                }
            }
            else
            {
                if(ddmc.compressionWorkLoss != nullptr)
                {
                    VOLT::AtomicAdd(&(*ddmc.compressionWorkLoss), -work);
                }
            }
            if(ddmc.observerCompressionWork != nullptr)
            {
                VOLT::AtomicAdd(&(*ddmc.observerCompressionWork), work);
            }
        }
    }

    const double absorptionRate =
        ddmc.sigmaEnergyAbs[cellIndex] * fleck * views.speedOfLight;
    const double oldWeight = particle.weight;
    const double expFactor = VOLT::Expm1(-dt * absorptionRate);
    const double integratedEnergy =
        absorptionRate > 0.0
            ? oldWeight * expFactor * (-1.0 / absorptionRate)
            : oldWeight * dt;

    if(views.depositMaterialEnergy)
    {
        ::STORM::transport::AccumulateEnergy(views, views.pendingMaterialEnergy[cellIndex], -expFactor * oldWeight);
        if(views.depositMomentum && views.comovingTransport &&
           views.pendingMomentum != nullptr &&
           views.cellVelocities != nullptr)
        {
            const double absorbed = -expFactor * oldWeight;
            const double inverseC2 =
                1.0 / (views.speedOfLight * views.speedOfLight);
            const PointT &velocity = views.cellVelocities[cellIndex];
            transport::AccumulateShared(views.pendingMomentum[cellIndex], absorbed * velocity.x * inverseC2,
                                        absorbed * velocity.y * inverseC2, absorbed * velocity.z * inverseC2);
        }
    }
    ::STORM::transport::AccumulateEnergy(views, views.pendingRadiationEnergy[cellIndex], integratedEnergy);
    if(views.pendingGroupRadiationEnergy != nullptr && views.groupCount > 0 &&
       views.energyBoundaries != nullptr)
    {
        std::size_t g0 = 0;
        while(g0 + 1 < views.groupCount &&
              particle.frequency >= views.energyBoundaries[g0 + 1])
        {
            ++g0;
        }
        if(pgrw && groupCutoff > 0 && groupCutoff <= views.groupCount)
        {
            if(g0 >= groupCutoff)
            {
                g0 = groupCutoff - 1;
            }
            double sigmaAG0 = 0.0;
            const double *cellCdf = views.thermalEmissionCdf != nullptr
                ? (views.thermalEmissionCdf + cellIndex * (views.groupCount + 1))
                : nullptr;
            const double kT = ddmc.cellTemperature != nullptr
                ? boltzmannConstant * ddmc.cellTemperature[cellIndex]
                : 0.0;
            if(views.groupAbsorptionOpacities != nullptr)
            {
                sigmaAG0 = views.groupAbsorptionOpacities[cellIndex * views.groupCount + g0];
            }
            else if(views.thermalFrequencyLaw == ThermalFrequencyLaw::BoseEinstein0 &&
                    views.spectralAbsorptionScale != nullptr &&
                    particle.frequency > 0.0)
            {
                const double invE = 1.0 / particle.frequency;
                sigmaAG0 = views.spectralAbsorptionScale[cellIndex] * invE * invE * invE;
            }
            else if(cellCdf != nullptr && kT > 0.0)
            {
                const double fluorG0 = cellCdf[g0 + 1] - cellCdf[g0];
                const double bG0 = PlanckBandMass(views.energyBoundaries, kT, g0, g0 + 1);
                if(bG0 > 1.0e-300 && fluorG0 >= 0.0 && VOLT::IsFinite(fluorG0 / bG0))
                {
                    sigmaAG0 = fluorG0 / bG0;
                }
                else if(views.spectralAbsorptionScale != nullptr && particle.frequency > 0.0)
                {
                    const double invE = 1.0 / particle.frequency;
                    sigmaAG0 = views.spectralAbsorptionScale[cellIndex] * invE * invE * invE;
                }
                else
                {
                    sigmaAG0 = ddmc.sigmaEnergyAbs[cellIndex];
                }
            }
            else if(views.spectralAbsorptionScale != nullptr && particle.frequency > 0.0)
            {
                const double invE = 1.0 / particle.frequency;
                sigmaAG0 = views.spectralAbsorptionScale[cellIndex] * invE * invE * invE;
            }
            else
            {
                sigmaAG0 = ddmc.sigmaEnergyAbs[cellIndex];
            }
            if(!(sigmaAG0 > 0.0) || !VOLT::IsFinite(sigmaAG0))
            {
                sigmaAG0 = 0.0;
            }

            const double eta = views.speedOfLight * (1.0 - fleck) * sigmaAG0 * dt;
            double wTh = 0.0;
            if(eta > 1.0e-8)
            {
                wTh = 1.0 + VOLT::Expm1(-eta) / eta;
            }
            else if(eta > 0.0)
            {
                wTh = 0.5 * eta;
            }
            if(wTh < 0.0)
            {
                wTh = 0.0;
            }
            else if(wTh > 1.0)
            {
                wTh = 1.0;
            }

            double bandFluorSum = 0.0;
            if(cellCdf != nullptr && wTh > 0.0)
            {
                for(std::size_t group = 0; group < groupCutoff; ++group)
                {
                    const double dg = cellCdf[group + 1] - cellCdf[group];
                    if(dg > 0.0 && VOLT::IsFinite(dg))
                    {
                        bandFluorSum += dg;
                    }
                }
            }

            if(wTh > 0.0 && bandFluorSum > 0.0)
            {
                const double directEnergy = (1.0 - wTh) * integratedEnergy;
                const double fluorEnergy = wTh * integratedEnergy;
                if(directEnergy != 0.0)
                {
                    VOLT::AtomicAdd(&views.pendingGroupRadiationEnergy[cellIndex * views.groupCount + g0],
                                    directEnergy);
                }
                for(std::size_t group = 0; group < groupCutoff; ++group)
                {
                    const double dg = cellCdf[group + 1] - cellCdf[group];
                    if(dg > 0.0 && VOLT::IsFinite(dg))
                    {
                        VOLT::AtomicAdd(&views.pendingGroupRadiationEnergy[cellIndex * views.groupCount + group],
                                        fluorEnergy * (dg / bandFluorSum));
                    }
                }
            }
            else
            {
                VOLT::AtomicAdd(&views.pendingGroupRadiationEnergy[cellIndex * views.groupCount + g0],
                                integratedEnergy);
            }
        }
        else
        {
            VOLT::AtomicAdd(&views.pendingGroupRadiationEnergy[cellIndex * views.groupCount + g0],
                            integratedEnergy);
        }
    }
    particle.weight *= 1.0 + expFactor;
    result.absorbedEnergy = oldWeight - particle.weight;
    if(ddmc.observerAbsorbedEnergy != nullptr)
    {
        VOLT::AtomicAdd(&(*ddmc.observerAbsorbedEnergy), result.absorbedEnergy);
    }
    particle.timeLeft -= dt;
    if(ddmc.stepCount != nullptr)
    {
        VOLT::AtomicAdd(&(*ddmc.stepCount), std::size_t(1));
    }

    if(VOLT::Abs(particle.weight) < particle.initialWeight * views.weightCutoffFraction)
    {
        if(ddmc.observerCutoffEnergy != nullptr)
        {
            VOLT::AtomicAdd(&(*ddmc.observerCutoffEnergy), particle.weight);
        }
        if(views.depositMaterialEnergy)
        {
            ::STORM::transport::AccumulateEnergy(views, views.pendingMaterialEnergy[cellIndex], particle.weight);
            if(views.depositMomentum && views.comovingTransport &&
               views.pendingMomentum != nullptr &&
               views.cellVelocities != nullptr)
            {
                const double inverseC2 =
                    1.0 / (views.speedOfLight * views.speedOfLight);
                const PointT &velocity = views.cellVelocities[cellIndex];
                transport::AccumulateShared(views.pendingMomentum[cellIndex], particle.weight * velocity.x * inverseC2,
                                            particle.weight * velocity.y * inverseC2,
                                            particle.weight * velocity.z * inverseC2);
            }
        }
        radiationFlags = static_cast<std::uint8_t>(radiationFlags & ~ddmcFlags);
        result.step.change = ParticleStatus::REMOVE;
        result.event = AdvanceEvent::AbsorptionCutoff;
        return result;
    }

    if(cutoffEvent)
    {
        AccumulateCounter(ddmc.compressionCutoffCount);
        if(ddmc.compressionCutoffEnergy != nullptr)
        {
            VOLT::AtomicAdd(&(*ddmc.compressionCutoffEnergy), particle.weight);
        }
        radiationFlags = static_cast<std::uint8_t>(
            radiationFlags | RadiationTransportState<PointT>::CompressionConverted);
        particle.frequency = NextUp(views.energyBoundaries[groupCutoff]);
        particle.frequency = ClampFrequency(
            views.energyBoundaries, views.groupCount, particle.frequency);
        NotePostProcessDDMCRedistribution(particle, cold, views);
        SampleRandomVelocity(particle, views.speedOfLight);
        NotePostProcessStochastic(particle, cold, views);
        LorentzToLab(particle, views, cellIndex);
        particle.frequency = ClampFrequency(
            views.energyBoundaries, views.groupCount, particle.frequency);
        radiationFlags = static_cast<std::uint8_t>(
            radiationFlags & ~(ddmcFlags | pending));
        result.step.change = ParticleStatus::NO_CELL_MOVE;
        result.event = AdvanceEvent::GroupCutoff;
        return result;
    }

    if(!packetInDDMC)
    {
        // Conversion inside the cell crosses no face, so it adds nothing to
        // the face-flux moment R = sum_f E_f n_f.
        radiationFlags = static_cast<std::uint8_t>(radiationFlags | ddmcFlags);
        NotePostProcessRepresentation(particle, cold, views);
        particle.location = views.grid.cellCenters[cellIndex];
        SampleRandomVelocity(particle, views.speedOfLight);
        NotePostProcessStochastic(particle, cold, views);
        result.entered = 1;
        result.event = AdvanceEvent::Entry;
    }

    if(censusEvent)
    {
        particle.location =
            SampleCellPosition(particle, views, cellIndex);
        if(pgrw && groupCutoff > 0 && groupCutoff <= views.groupCount &&
           ddmc.cellTemperature != nullptr)
        {
            const double kT = boltzmannConstant * ddmc.cellTemperature[cellIndex];
            SamplePlanckBandFrequency(
                particle, views.energyBoundaries, views.thermalEmissionCdf,
                views.groupCount, cellIndex, kT, 0, groupCutoff, views.thermalFrequencyLaw);
            const double upperBand = views.energyBoundaries[groupCutoff];
            if(particle.frequency > NextUp(upperBand) ||
               particle.frequency >= upperBand)
            {
                particle.frequency = NextToward(
                    upperBand, views.energyBoundaries[0]);
            }
            particle.frequency = ClampFrequency(
                views.energyBoundaries, views.groupCount, particle.frequency);
            NotePostProcessDDMCRedistribution(particle, cold, views);
        }
        else if(views.spectralEnabled && views.thermalEmissionCdf != nullptr)
        {
            particle.frequency = SampleFrequencyFromCellCdf(
                views.energyBoundaries,
                views.thermalEmissionCdf,
                views.groupCount,
                cellIndex,
                CounterRNG::unitOpen(particle.rngKey, particle.rngCounter++),
                views.thermalFrequencyLaw, views.thermalKT ? views.thermalKT[cellIndex] : 0.0);
            particle.frequency = ClampFrequency(
                views.energyBoundaries, views.groupCount, particle.frequency);
            NotePostProcessDDMCRedistribution(particle, cold, views);
        }
        SampleRandomVelocity(particle, views.speedOfLight);
        NotePostProcessStochastic(particle, cold, views);
        LorentzToLab(particle, views, cellIndex);
        particle.frequency = ClampFrequency(
            views.energyBoundaries, views.groupCount, particle.frequency);
        radiationFlags = static_cast<std::uint8_t>(radiationFlags & ~(ddmcFlags | pending));
        cold.pendingFlux = PointT{};
        if(ddmc.observerTimedOutEnergy != nullptr)
        {
            VOLT::AtomicAdd(&(*ddmc.observerTimedOutEnergy), particle.weight);
        }
        result.step.change = ParticleStatus::DONE;
        result.event = AdvanceEvent::Census;
        if(ddmc.censusCount != nullptr)
            VOLT::AtomicAdd(&(*ddmc.censusCount), std::size_t(1));
        return result;
    }

    const double eventPick =
        CounterRNG::unitOpen(particle.rngKey, particle.rngCounter++) * eventRate;
    if(eventPick > totalLeakRate)
    {
        if(not pgrw)
        {
            SampleRandomVelocity(particle, views.speedOfLight);
            NotePostProcessStochastic(particle, cold, views);
            radiationFlags = static_cast<std::uint8_t>(radiationFlags & ~(ddmcFlags | pending));
            if(ddmc.observerTimedOutEnergy != nullptr)
            {
                VOLT::AtomicAdd(&(*ddmc.observerTimedOutEnergy), particle.weight);
            }
            result.step.change = ParticleStatus::DONE;
            result.event = AdvanceEvent::Census;
            if(ddmc.censusCount != nullptr)
            {
                VOLT::AtomicAdd(&(*ddmc.censusCount), std::size_t(1));
            }
            return result;
        }
        const double *cumulativeOpacity =
            views.thermalEmissionCdf +
            cellIndex * (views.groupCount + 1) + 1;
        const double opacityCdfCoordinate =
            UpperBandOpacityCdfCoordinate(
                cumulativeOpacity, views.groupCount, groupCutoff,
                CounterRNG::unitOpen(
                    particle.rngKey, particle.rngCounter++));
        if(!VOLT::IsFinite(opacityCdfCoordinate))
        {
            result.error = AdvanceError::InvalidData;
            return result;
        }
        particle.frequency = SampleFrequencyFromCellCdf(
            views.energyBoundaries, views.thermalEmissionCdf,
            views.groupCount, cellIndex, opacityCdfCoordinate, views.thermalFrequencyLaw, views.thermalKT ? views.thermalKT[cellIndex] : 0.0);
        particle.frequency = ClampFrequency(views.energyBoundaries, views.groupCount, particle.frequency);
        NotePostProcessDDMCRedistribution(particle, cold, views);
        // A resident packet may still sit on the face it entered through;
        // restart transport from the generating point, as the host does.
        particle.location = views.grid.cellCenters[cellIndex];
        SampleRandomVelocity(particle, views.speedOfLight);
        NotePostProcessStochastic(particle, cold, views);
        LorentzToLab(particle, views, cellIndex);
        particle.frequency = ClampFrequency(views.energyBoundaries, views.groupCount, particle.frequency);
        radiationFlags = static_cast<std::uint8_t>(radiationFlags & ~(ddmcFlags | pending));
        AccumulateCounter(ddmc.upscatterCount);
        result.step.change = ParticleStatus::NO_CELL_MOVE;
        result.event = AdvanceEvent::Upscatter;
        return result;
    }

    double facePick = CounterRNG::unitOpen(particle.rngKey, particle.rngCounter++) * totalLeakRate;
    std::size_t chosen = leakEnd - 1;
    for(std::size_t leak = leakBegin; leak < leakEnd; ++leak)
    {
        facePick -= ddmc.leakRates[leak];
        if(facePick <= 0.0)
        {
            chosen = leak;
            break;
        }
    }

    if(ddmc.faceKinds != nullptr and ddmc.faceKinds[chosen] == static_cast<std::uint8_t>(FaceKind::ThermalizingBoundary))
    {
        const PointT normal = Normalize(ddmc.outwardNormals[chosen]);
        if(!(Dot(normal, normal) > 0.0))
        {
            result.error = AdvanceError::InvalidNormal;
            return result;
        }
        if(ddmc.externalSourceAbsorbInward != 0)
        {
            if(ddmc.observerCoreSinkEnergy != nullptr)
            {
                VOLT::AtomicAdd(&(*ddmc.observerCoreSinkEnergy), particle.weight);
            }
            result.coreSinkEnergy = particle.weight;
            radiationFlags = static_cast<std::uint8_t>(radiationFlags & ~(ddmcFlags | pending));
            cold.pendingFlux = PointT{};
            result.step.change = ParticleStatus::REMOVE;
            result.event = AdvanceEvent::CoreSink;
            AccumulateCounter(ddmc.leakCount);
            return result;
        }
        const double eventEnergy = VOLT::Abs(particle.weight);
        AccumulateCounter(ddmc.externalSourceThermalizationCount);
        if(ddmc.externalSourceThermalizedEnergy != nullptr)
        {
            VOLT::AtomicAdd(&(*ddmc.externalSourceThermalizedEnergy), eventEnergy);
        }
        if(views.spectralEnabled && views.groupCount > 0)
        {
            const double sourceTemp = ddmc.externalSourceTemperature != nullptr
                ? ddmc.externalSourceTemperature[cellIndex]
                : (ddmc.cellTemperature != nullptr ? ddmc.cellTemperature[cellIndex] : 0.0);
            const double kT = boltzmannConstant * sourceTemp;
            SamplePlanckFrequency(
                particle, views.energyBoundaries, views.groupCount, kT);
            particle.frequency = ClampFrequency(
                views.energyBoundaries, views.groupCount,
                particle.frequency);
            NotePostProcessDDMCRedistribution(particle, cold, views);
        }
        const bool leaveDDMCBand =
            pgrw && groupCutoff < views.groupCount &&
            particle.frequency >= views.energyBoundaries[groupCutoff];
        if(leaveDDMCBand)
        {
            const PointT direction =
                SampleCosineDirection<ParticleT, PointT>(particle, normal);
            particle.velocity = Scale(direction, views.speedOfLight);
            NotePostProcessStochastic(particle, cold, views);
            const PointT &sourceLocation = ddmc.faceCenters[chosen];
            const PointT &cellCenter = views.grid.cellCenters[cellIndex];
            constexpr double nudge = 1.0e-8;
            particle.location = Add(
                Scale(sourceLocation, 1.0 - nudge),
                Scale(cellCenter, nudge));
            LorentzToLab(particle, views, cellIndex);
            particle.frequency = ClampFrequency(
                views.energyBoundaries, views.groupCount,
                particle.frequency);
            radiationFlags = static_cast<std::uint8_t>(
                radiationFlags & ~(ddmcFlags | pending));
            cold.pendingFlux = PointT{};
            result.event = AdvanceEvent::IMCLeak;
            AccumulateCounter(ddmc.externalSourceToIMCCount);
            if(ddmc.externalSourceToIMCEnergy != nullptr)
            {
                VOLT::AtomicAdd(&(*ddmc.externalSourceToIMCEnergy), eventEnergy);
            }
            AccumulateCounter(ddmc.transportLeakCount);
        }
        else
        {
            particle.location = views.grid.cellCenters[cellIndex];
            SampleRandomVelocity(particle, views.speedOfLight);
            NotePostProcessStochastic(particle, cold, views);
            radiationFlags = static_cast<std::uint8_t>(
                radiationFlags | ddmcFlags);
            NotePostProcessRepresentation(particle, cold, views);
            result.event = AdvanceEvent::DDMCLeak;
            AccumulateCounter(ddmc.externalSourceStayDDMCCount);
            AccumulateCounter(ddmc.residentLeakCount);
        }
        AccumulateCounter(ddmc.leakCount);
        result.step.change = ParticleStatus::NO_CELL_MOVE;
        return result;
    }

    PointT normal = Normalize(ddmc.outwardNormals[chosen]);
    if(!(Dot(normal, normal) > 0.0))
    {
        result.error = AdvanceError::InvalidNormal;
        return result;
    }
    const double rate = ddmc.leakRates[chosen];
    // Channels of the face: advection, DDMC diffusion, transport. A face
    // without advection draws exactly as before.
    const double advectiveRate = ddmc.advectiveLeakRates != nullptr
        ? ddmc.advectiveLeakRates[chosen] : 0.0;
    bool advectiveHop = false;
    bool useDDMCChannel = false;
    if(advectiveRate > 0.0)
    {
        const double channelPick = CounterRNG::unitOpen(particle.rngKey, particle.rngCounter++) * rate;
        advectiveHop = channelPick < advectiveRate;
        useDDMCChannel = !advectiveHop && ddmc.ddmcLeakRates[chosen] > 0.0 &&
            channelPick < advectiveRate + ddmc.ddmcLeakRates[chosen];
    }
    else
    {
        useDDMCChannel = (ddmc.ddmcLeakRates[chosen] > 0.0) and CounterRNG::unitOpen(particle.rngKey, particle.rngCounter++) < (ddmc.ddmcLeakRates[chosen] / rate);
    }
    if(advectiveHop)
    {
        // Carried by the gas into the downstream DDMC cell with its comoving
        // weight and frequency, and nothing added to the face-flux moment
        // (it estimates the diffusive flux F0).
        particle.location = ddmc.faceCenters[chosen];
        SampleRandomVelocity(particle, views.speedOfLight);
        NotePostProcessStochastic(particle, cold, views);
        radiationFlags = static_cast<std::uint8_t>(radiationFlags | ddmcFlags);
        NotePostProcessRepresentation(particle, cold, views);
        result.event = AdvanceEvent::DDMCLeak;
        AccumulateCounter(ddmc.leakCount);
        AccumulateCounter(ddmc.residentLeakCount);
        AccumulateCounter(ddmc.advectiveLeakCount);
        if(static_cast<std::size_t>(ddmc.nextCellIndices[chosen]) >= ddmc.cellCount)
        {
            AccumulateCounter(ddmc.remoteResidentLeakCount);
        }
        result.step.change = ParticleStatus::CELL_MOVE;
        result.step.nextCellIndex = ddmc.nextCellIndices[chosen];
        if(views.grid.cellFaceOffsets != nullptr &&
           views.grid.nextCellIndices != nullptr &&
           views.grid.boundaryCrossings != nullptr)
        {
            const std::size_t begin = views.grid.cellFaceOffsets[cellIndex];
            const std::size_t end = views.grid.cellFaceOffsets[cellIndex + 1];
            for(std::size_t directedFace = begin;
                directedFace < end; ++directedFace)
            {
                if(views.grid.nextCellIndices[directedFace] ==
                   result.step.nextCellIndex)
                {
                    result.step.boundaryCrossing =
                        views.grid.boundaryCrossings[directedFace];
                    break;
                }
            }
        }
        return result;
    }
    const double mu = useDDMCChannel? SampleAsymptoticMu(CounterRNG::unitOpen(particle.rngKey, particle.rngCounter++)) : VOLT::Sqrt(CounterRNG::unitOpen(particle.rngKey, particle.rngCounter++));
    const double phi = 6.28318530717958647692 * CounterRNG::unitOpen(particle.rngKey, particle.rngCounter++);
    const double sinTheta = VOLT::Sqrt((1.0 - mu * mu) > 0.0 ? 1.0 - mu * mu : 0.0);

    PointT helper;
    if(VOLT::Abs(normal.x) < 0.9)
    {
        helper.x = 1.0;
    }
    else
    {
        helper.y = 1.0;
    }
    PointT e1 = Normalize(Add(helper, Scale(normal, -Dot(helper, normal))));
    const PointT e2 = Normalize(Cross(normal, e1));
    PointT direction = Add(Scale(normal, mu), Add(Scale(e1, sinTheta * VOLT::Cos(phi)), Scale(e2, sinTheta * VOLT::Sin(phi))));
    direction = Normalize(direction);

    particle.location = ddmc.faceCenters[chosen];
    particle.velocity = Scale(direction, views.speedOfLight);

    const bool targetDDMC = useDDMCChannel && ddmc.targetDDMCEligible[chosen];
    const double fluxWeight = particle.weight;
    if(!targetDDMC && pgrw)
    {
        std::size_t beginGroup = 0;
        const std::size_t targetCutoff =
            ddmc.targetGroupCutoff != nullptr
                ? ddmc.targetGroupCutoff[chosen]
                : groupCutoff;
        if(ddmc.targetDDMCEligible[chosen] && targetCutoff > 0 &&
           targetCutoff < groupCutoff)
        {
            beginGroup = targetCutoff;
        }
        const double kT = ddmc.cellTemperature != nullptr
            ? boltzmannConstant * ddmc.cellTemperature[cellIndex]
            : 0.0;
        SamplePlanckBandFrequency(
            particle, views.energyBoundaries, views.thermalEmissionCdf,
            views.groupCount, cellIndex, kT, beginGroup, groupCutoff, views.thermalFrequencyLaw);
        particle.frequency = ClampFrequency(
            views.energyBoundaries, views.groupCount, particle.frequency);
        NotePostProcessDDMCRedistribution(particle, cold, views);
    }

    NotePostProcessStochastic(particle, cold, views);

    if(not targetDDMC and views.comovingTransport)
    {
        LorentzToLab(particle, views, cellIndex);
        particle.frequency = ClampFrequency(views.energyBoundaries, views.groupCount, particle.frequency);
    }

    // Face-flux moment R = sum_f E_f n_f: the energy crossing the face is
    // projected on its outward normal, not on the sampled exit direction,
    // which would bias R by <mu>.  The target cell receives the same vector.
    const PointT fluxContribution = Scale(normal, fluxWeight);
    AddFlux(views, cellIndex, fluxContribution);

    const std::size_t nextCell = static_cast<std::size_t>(ddmc.nextCellIndices[chosen]);
    if(targetDDMC)
    {
        radiationFlags = static_cast<std::uint8_t>(radiationFlags | ddmcFlags);
        if(nextCell < ddmc.cellCount)
        {
            AddFlux(views, nextCell, fluxContribution);
        }
        else
        {
            cold.pendingFlux = fluxContribution;
            radiationFlags = static_cast<std::uint8_t>(radiationFlags | pending);
            result.pendingFlux = fluxContribution;
            result.remotePendingFlux = 1;
        }
        NotePostProcessRepresentation(particle, cold, views);
        result.event = AdvanceEvent::DDMCLeak;
        if(ddmc.leakCount != nullptr)
        {
            VOLT::AtomicAdd(&(*ddmc.leakCount), std::size_t(1));
        }
        if(ddmc.residentLeakCount != nullptr)
        {
            VOLT::AtomicAdd(&(*ddmc.residentLeakCount), std::size_t(1));
        }
        if(result.remotePendingFlux and ddmc.remoteResidentLeakCount != nullptr)
        {
            VOLT::AtomicAdd(&(*ddmc.remoteResidentLeakCount), std::size_t(1));
        }
    }
    else
    {
        radiationFlags = static_cast<std::uint8_t>(radiationFlags & ~(ddmcFlags | pending));
        cold.pendingFlux = PointT{};
        result.event = AdvanceEvent::IMCLeak;
        if(ddmc.leakCount != nullptr)
        {
            VOLT::AtomicAdd(&(*ddmc.leakCount), std::size_t(1));
        }
        if(ddmc.transportLeakCount != nullptr)
        {
            VOLT::AtomicAdd(&(*ddmc.transportLeakCount), std::size_t(1));
        }
    }

    result.step.change = ParticleStatus::CELL_MOVE;
    result.step.nextCellIndex = ddmc.nextCellIndices[chosen];
    if(views.grid.cellFaceOffsets != nullptr &&
       views.grid.nextCellIndices != nullptr &&
       views.grid.boundaryCrossings != nullptr)
    {
        const std::size_t begin = views.grid.cellFaceOffsets[cellIndex];
        const std::size_t end = views.grid.cellFaceOffsets[cellIndex + 1];
        for(std::size_t directedFace = begin;
            directedFace < end; ++directedFace)
        {
            if(views.grid.nextCellIndices[directedFace] ==
               result.step.nextCellIndex)
            {
                result.step.boundaryCrossing =
                    views.grid.boundaryCrossings[directedFace];
                break;
            }
        }
    }
    return result;
}

} // namespace STORM::ddmc

#endif
