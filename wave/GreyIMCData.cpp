#include "GreyIMCData.hpp"

#include "VOLT/VOLT.hpp"

#include STORM_POINT_HEADER

namespace STORM
{
namespace wave
{

template<typename PointT>
void GreyIMCData<PointT>::ResetTally(const Tally tally, const std::size_t size)
{
    VOLT::Stage stage("storm.transport");
    const auto zero = [&stage, size](auto &values) {
        values.resize(size, VOLT::uninitialized);
        stage.Fill(values, typename std::decay_t<decltype(values)>::value_type{});
    };
    switch(tally)
    {
        case Tally::Material: zero(this->pendingMaterialEnergy_); break;
        case Tally::Radiation: zero(this->pendingRadiationEnergy_); break;
        case Tally::Momentum: zero(this->pendingMomentum_); break;
        case Tally::GroupRadiation: zero(this->pendingGroupRadiationEnergy_); break;
        case Tally::Census: zero(this->censusRadiationEnergy_); break;
        case Tally::GroupCensus: zero(this->censusGroupRadiationEnergy_); break;
        case Tally::DDMCFlux: zero(this->ddmcFluxRhs_); break;
        case Tally::Escape: zero(this->escapeEnergy_); break;
    }
}

template<typename PointT>
GreyIMCViews<PointT> GreyIMCData<PointT>::Views(const double speedOfLight, const bool depositMaterialEnergy,
                                                const bool comovingTransport, const bool depositMomentum,
                                                const bool staticScatterers,
                                                const bool postProcessEnabled, const bool recordObserverEnergies)
{
    VOLT::Stage stage("storm.transport");
    const auto in = [&stage](const auto &values) { return stage.Read(values).data(); };
    const auto out = [&stage](auto &values) { return stage.Write(values).data(); };
    const std::size_t cells = this->cellCount_;
    GreyIMCViews<PointT> result;
    result.grid.cellFaceOffsets = in(this->cellFaceOffsets_);
    result.grid.cellCenters = in(this->cellCenters_);
    result.grid.cellIDs = in(this->cellIDs_);
    result.grid.normals = in(this->normals_);
    result.grid.facePlaneOffsets = in(this->facePlaneOffsets_);
    result.grid.nextCellIndices = in(this->nextCellIndices_);
    result.grid.boundaryCrossings = in(this->boundaryCrossings_);
    result.grid.deviceBoundaryBehaviors = in(this->deviceBoundaryBehaviors_);
    result.grid.deviceEscapeBins = in(this->deviceEscapeBins_);
    result.grid.cellCount = cells;
    const double *tables = in(this->cellTables_);
    result.absorptionOpacities = tables;
    result.scatteringOpacities = cells > 0 ? tables + cells : nullptr;
    result.fleckFactors = cells > 0 ? tables + 2 * cells : nullptr;
    result.cellVelocities = in(this->cellVelocities_);
    result.pendingMaterialEnergy = out(this->pendingMaterialEnergy_);
    result.pendingRadiationEnergy = out(this->pendingRadiationEnergy_);
    result.escapeEnergy = this->escapeEnergy_.empty() ? nullptr : out(this->escapeEnergy_);
    result.pendingMomentum = out(this->pendingMomentum_);

    ddmc::DeviceView<PointT> &ddmc = result.ddmc;
    ddmc.cellEligible = in(this->ddmcCellEligible_);
    ddmc.sigmaEnergyAbs = in(this->ddmcSigmaEnergyAbs_);
    ddmc.totalLeakRate = in(this->ddmcTotalLeakRate_);
    ddmc.gamma = in(this->ddmcGamma_);
    ddmc.velocityDivergence = in(this->ddmcVelocityDivergence_);
    ddmc.compressionClockRate = this->ddmcCompressionClockRate_.empty() ? nullptr : in(this->ddmcCompressionClockRate_);
    ddmc.cellTemperature = in(this->ddmcCellTemperature_);
    ddmc.externalSourceTemperature = this->ddmcExternalSourceTemperature_.empty() ? nullptr : in(this->ddmcExternalSourceTemperature_);
    ddmc.groupCutoff = in(this->ddmcGroupCutoff_);
    ddmc.cellIDs = in(this->ddmcCellIDs_);
    ddmc.leakOffsets = in(this->ddmcLeakOffsets_);
    ddmc.leakRates = in(this->ddmcLeakRates_);
    ddmc.ddmcLeakRates = in(this->ddmcLeakDDMCRates_);
    ddmc.advectiveLeakRates = this->ddmcLeakAdvectiveRates_.empty() ? nullptr : in(this->ddmcLeakAdvectiveRates_);
    ddmc.nextCellIndices = in(this->ddmcNextCellIndices_);
    ddmc.faceKinds = in(this->ddmcFaceKinds_);
    ddmc.targetDDMCEligible = in(this->ddmcTargetEligible_);
    ddmc.targetGroupCutoff = in(this->ddmcTargetGroupCutoff_);
    ddmc.outwardNormals = in(this->ddmcOutwardNormals_);
    ddmc.faceCenters = in(this->ddmcFaceCenters_);
    ddmc.cellTetOffsets = in(this->sourceTetOffsets_);
    ddmc.cellTetCumVolumes = in(this->sourceTetCumVolumes_);
    ddmc.cellTetTris = in(this->sourceTetTris_);
    ddmc.cellVertices = in(this->sourceVertices_);
    ddmc.interfaceTargetEligible = in(this->ddmcInterfaceTargetEligible_);
    ddmc.interfaceTargetSigmaDiffusion = in(this->ddmcInterfaceTargetSigmaDiffusion_);
    ddmc.interfaceTargetSingleScatterAlbedo = in(this->ddmcInterfaceTargetSingleScatterAlbedo_);
    ddmc.interfaceTargetDistance = in(this->ddmcInterfaceTargetDistance_);
    ddmc.interfaceTargetGroupCutoff = in(this->ddmcInterfaceTargetGroupCutoff_);
    ddmc.interfaceTargetCellID = in(this->ddmcInterfaceTargetCellID_);
    ddmc.interfaceNormals = in(this->ddmcInterfaceNormals_);
    ddmc.interfaceFaceCenters = in(this->ddmcInterfaceFaceCenters_);
    ddmc.interfaceFaceVelocities = in(this->ddmcInterfaceFaceVelocities_);
    ddmc.interfaceTargetVelocities = in(this->ddmcInterfaceTargetVelocities_);
    ddmc.fluxRhs = out(this->ddmcFluxRhs_);
    std::size_t *counts = out(this->ddmcCounts_);
    ddmc.stepCount = counts + Steps;
    ddmc.leakCount = counts + Leaks;
    ddmc.residentLeakCount = counts + ResidentLeaks;
    ddmc.transportLeakCount = counts + TransportLeaks;
    ddmc.remoteResidentLeakCount = counts + RemoteResidentLeaks;
    ddmc.advectiveLeakCount = counts + AdvectiveLeaks;
    ddmc.censusCount = counts + Census;
    ddmc.upscatterCount = counts + Upscatter;
    ddmc.compressionCutoffCount = counts + CompressionCutoffs;
    ddmc.compressionLimitedStepCount = counts + CompressionLimitedSteps;
    ddmc.compressionMovingStepCount = counts + CompressionMovingSteps;
    ddmc.interfaceIncidentCount = counts + InterfaceIncident;
    ddmc.interfaceAdmittedCount = counts + InterfaceAdmitted;
    ddmc.interfaceReflectedCount = counts + InterfaceReflected;
    ddmc.interfaceGuAppliedCount = counts + InterfaceGuApplied;
    ddmc.interfaceGuFallbackCount = counts + InterfaceGuFallback;
    ddmc.interfaceBypassCount = counts + InterfaceBypass;
    ddmc.interfaceSplitPacketCount = counts + InterfaceSplitPackets;
    ddmc.hostFallbackCount = counts + HostFallbacks;
    ddmc.externalSourceThermalizationCount = counts + ExternalSourceThermalization;
    ddmc.externalSourceStayDDMCCount = counts + ExternalSourceStayDDMC;
    ddmc.externalSourceToIMCCount = counts + ExternalSourceToIMC;
    double *energies = out(this->ddmcEnergies_);
    ddmc.externalSourceThermalizedEnergy = energies + ExternalSourceThermalizedEnergy;
    ddmc.externalSourceToIMCEnergy = energies + ExternalSourceToIMCEnergy;
    ddmc.compressionCutoffEnergy = energies + CompressionCutoffEnergy;
    ddmc.compressionWorkGain = energies + CompressionWorkGain;
    ddmc.compressionWorkLoss = energies + CompressionWorkLoss;
    if(recordObserverEnergies)
    {
        ddmc.observerAbsorbedEnergy = energies + ObserverAbsorbedEnergy;
        ddmc.observerTimedOutEnergy = energies + ObserverTimedOutEnergy;
        ddmc.observerCutoffEnergy = energies + ObserverCutoffEnergy;
        ddmc.observerCompressionWork = energies + ObserverCompressionWork;
    }
    ddmc.cellCount = cells;
    ddmc.compressionMaxDynamicalTimes = this->ddmcCompressionMaxDynamicalTimes_;
    ddmc.maximumInterfaceVelocityOverC = this->ddmcMaximumInterfaceVelocityOverC_;
    ddmc.interfaceTargetWeightRatio = this->ddmcInterfaceTargetWeightRatio_;
    ddmc.maximumInterfaceSplits = this->ddmcMaximumInterfaceSplits_;
    ddmc.maximumMovingInterfaceWeightCorrection = this->ddmcMaximumMovingInterfaceWeightCorrection_;
    ddmc.wollaeger.mu = in(this->ddmcWollaegerMu_);
    ddmc.wollaeger.scaledKernel = in(this->ddmcWollaegerScaledKernel_);
    ddmc.wollaeger.size = this->ddmcWollaegerMu_.size();
    ddmc.enabled = this->ddmcEnabled_;
    ddmc.pgrwEnabled = this->ddmcPgrwEnabled_;
    ddmc.movingInterfaceCorrection = this->ddmcMovingInterfaceCorrection_;

    result.energyBoundaries = in(this->energyBoundaries_);
    result.spectralAbsorptionScale = in(this->spectralAbsorptionScale_);
    result.thermalEmissionCdf = in(this->thermalEmissionCdf_);
    result.groupAbsorptionOpacities = this->groupAbsorptionOpacities_.empty() ? nullptr
                                                                              : in(this->groupAbsorptionOpacities_);
    result.thermalKT = this->thermalKT_.empty() ? nullptr : in(this->thermalKT_);
    result.thermalFrequencyLaw = this->thermalFrequencyLaw_;
    result.pendingGroupRadiationEnergy = out(this->pendingGroupRadiationEnergy_);
    result.censusRadiationEnergy = out(this->censusRadiationEnergy_);
    result.censusGroupRadiationEnergy = out(this->censusGroupRadiationEnergy_);
    result.groupCount = this->groupCount_;

    transport::RandomWalkView &randomWalk = result.randomWalk;
    randomWalk.cellEligible = in(this->randomWalkEligible_);
    randomWalk.cellTotalOpacity = in(this->randomWalkTotalOpacity_);
    randomWalk.pgrwCells = in(this->randomWalkPGRWCells_);
    randomWalk.tables.tau = in(this->randomWalkTau_);
    randomWalk.tables.survival = in(this->randomWalkSurvival_);
    randomWalk.tables.radius = in(this->randomWalkRadius_);
    randomWalk.tables.tableSize = this->randomWalkTau_.size();
    randomWalk.tables.radiusTableSize = this->randomWalkRadiusTableSize_;
    randomWalk.tables.tauMin = this->randomWalkMinimumTau_;
    randomWalk.tables.tauMax = this->randomWalkMaximumTau_;
    randomWalk.stepCounter = out(this->randomWalkSteps_);
    randomWalk.minimumParticleOpticalDepth = this->randomWalkMinimumParticleOpticalDepth_;
    randomWalk.enabled = this->randomWalkEnabled_;
    randomWalk.spectralEnabled = this->spectralEnabled_ && this->randomWalkPGRWCells_.size() == cells;

    result.speedOfLight = speedOfLight;
    result.depositMaterialEnergy = depositMaterialEnergy;
    result.comovingTransport = comovingTransport;
    result.depositMomentum = depositMomentum;
    result.staticScatterers = staticScatterers;
    result.spectralEnabled = this->spectralEnabled_;
    result.postProcessEnabled = postProcessEnabled ? 1u : 0u;
    result.postProcessProvenance = this->postProcessProvenance_ ? 1u : 0u;
    if(this->postProcessScalarWindow_ > 0.0)
    {
        PostProcessWindowView &win = result.postProcessWindow;
        win.scalarWindow = this->postProcessScalarWindow_;
        win.importance = this->postProcessImportance_.empty() ? nullptr : in(this->postProcessImportance_);
        win.importanceCount = this->postProcessImportance_.size();
        win.groupMaxWeight = this->postProcessGroupMaxWeight_.empty() ? nullptr : in(this->postProcessGroupMaxWeight_);
        win.minMaxWeight = this->postProcessMinMaxWeight_;
        win.importanceFloor = this->postProcessImportanceFloor_;
        win.shadowMaxWeight = this->postProcessShadowMaxWeight_.empty() ? nullptr : in(this->postProcessShadowMaxWeight_);
        win.shadowMinMaxWeight = this->postProcessShadowMinMaxWeight_;
        win.maxCopies = this->postProcessMaxCopies_;
        win.groupActive = this->postProcessGroupActive_ ? 1u : 0u;
        win.provenance = this->postProcessProvenance_ ? 1u : 0u;
        win.shadowValid = this->postProcessShadowValid_ ? 1u : 0u;
        std::size_t *skipped = out(this->postProcessSkippedCounts_);
        win.skippedResident = skipped;
        win.skippedNoImportance = skipped + 1;
        win.groupSkippedNoImportance = this->postProcessGroupSkippedCounts_.empty()
            ? nullptr
            : out(this->postProcessGroupSkippedCounts_);
    }
    return result;
}

// The build's point type (see storm_add_wave_library)
template class GreyIMCData<STORM_POINT_TYPE>;

} // namespace wave
} // namespace STORM
