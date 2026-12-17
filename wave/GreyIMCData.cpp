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
    const std::size_t cells = this->cellCount_;
    GreyIMCViews<PointT> result;
    result.grid.cellFaceOffsets = stage.Read(this->cellFaceOffsets_);
    result.grid.cellCenters = stage.Read(this->cellCenters_);
    result.grid.cellIDs = stage.Read(this->cellIDs_);
    result.grid.normals = stage.Read(this->normals_);
    result.grid.facePlaneOffsets = stage.Read(this->facePlaneOffsets_);
    result.grid.nextCellIndices = stage.Read(this->nextCellIndices_);
    result.grid.boundaryCrossings = stage.Read(this->boundaryCrossings_);
    result.grid.deviceBoundaryBehaviors = stage.Read(this->deviceBoundaryBehaviors_);
    result.grid.deviceEscapeBins = stage.Read(this->deviceEscapeBins_);
    result.grid.cellCount = cells;
    const double *tables = stage.Read(this->cellTables_);
    result.absorptionOpacities = tables;
    result.scatteringOpacities = cells > 0 ? tables + cells : nullptr;
    result.fleckFactors = cells > 0 ? tables + 2 * cells : nullptr;
    result.cellVelocities = stage.Read(this->cellVelocities_);
    result.pendingMaterialEnergy = stage.Write(this->pendingMaterialEnergy_);
    result.pendingRadiationEnergy = stage.Write(this->pendingRadiationEnergy_);
    result.escapeEnergy = stage.Write(this->escapeEnergy_);
    result.pendingMomentum = stage.Write(this->pendingMomentum_);

    ddmc::DeviceView<PointT> &ddmc = result.ddmc;
    ddmc.cellEligible = stage.Read(this->ddmcCellEligible_);
    ddmc.sigmaEnergyAbs = stage.Read(this->ddmcSigmaEnergyAbs_);
    ddmc.totalLeakRate = stage.Read(this->ddmcTotalLeakRate_);
    ddmc.gamma = stage.Read(this->ddmcGamma_);
    ddmc.velocityDivergence = stage.Read(this->ddmcVelocityDivergence_);
    ddmc.compressionClockRate = stage.Read(this->ddmcCompressionClockRate_);
    ddmc.cellTemperature = stage.Read(this->ddmcCellTemperature_);
    ddmc.externalSourceTemperature = stage.Read(this->ddmcExternalSourceTemperature_);
    ddmc.groupCutoff = stage.Read(this->ddmcGroupCutoff_);
    ddmc.cellIDs = stage.Read(this->ddmcCellIDs_);
    ddmc.leakOffsets = stage.Read(this->ddmcLeakOffsets_);
    ddmc.leakRates = stage.Read(this->ddmcLeakRates_);
    ddmc.ddmcLeakRates = stage.Read(this->ddmcLeakDDMCRates_);
    ddmc.advectiveLeakRates = stage.Read(this->ddmcLeakAdvectiveRates_);
    ddmc.nextCellIndices = stage.Read(this->ddmcNextCellIndices_);
    ddmc.faceKinds = stage.Read(this->ddmcFaceKinds_);
    ddmc.targetDDMCEligible = stage.Read(this->ddmcTargetEligible_);
    ddmc.targetGroupCutoff = stage.Read(this->ddmcTargetGroupCutoff_);
    ddmc.outwardNormals = stage.Read(this->ddmcOutwardNormals_);
    ddmc.faceCenters = stage.Read(this->ddmcFaceCenters_);
    ddmc.cellTetOffsets = stage.Read(this->sourceTetOffsets_);
    ddmc.cellTetCumVolumes = stage.Read(this->sourceTetCumVolumes_);
    ddmc.cellTetTris = stage.Read(this->sourceTetTris_);
    ddmc.cellVertices = stage.Read(this->sourceVertices_);
    ddmc.interfaceTargetEligible = stage.Read(this->ddmcInterfaceTargetEligible_);
    ddmc.interfaceTargetSigmaDiffusion = stage.Read(this->ddmcInterfaceTargetSigmaDiffusion_);
    ddmc.interfaceTargetSingleScatterAlbedo = stage.Read(this->ddmcInterfaceTargetSingleScatterAlbedo_);
    ddmc.interfaceTargetDistance = stage.Read(this->ddmcInterfaceTargetDistance_);
    ddmc.interfaceTargetGroupCutoff = stage.Read(this->ddmcInterfaceTargetGroupCutoff_);
    ddmc.interfaceTargetCellID = stage.Read(this->ddmcInterfaceTargetCellID_);
    ddmc.interfaceNormals = stage.Read(this->ddmcInterfaceNormals_);
    ddmc.interfaceFaceCenters = stage.Read(this->ddmcInterfaceFaceCenters_);
    ddmc.interfaceFaceVelocities = stage.Read(this->ddmcInterfaceFaceVelocities_);
    ddmc.interfaceTargetVelocities = stage.Read(this->ddmcInterfaceTargetVelocities_);
    ddmc.fluxRhs = stage.Write(this->ddmcFluxRhs_);
    std::size_t *counts = stage.Write(this->ddmcCounts_);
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
    double *energies = stage.Write(this->ddmcEnergies_);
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
    ddmc.wollaeger.mu = stage.Read(this->ddmcWollaegerMu_);
    ddmc.wollaeger.scaledKernel = stage.Read(this->ddmcWollaegerScaledKernel_);
    ddmc.wollaeger.size = this->ddmcWollaegerMu_.size();
    ddmc.enabled = this->ddmcEnabled_;
    ddmc.pgrwEnabled = this->ddmcPgrwEnabled_;
    ddmc.movingInterfaceCorrection = this->ddmcMovingInterfaceCorrection_;

    result.energyBoundaries = stage.Read(this->energyBoundaries_);
    result.spectralAbsorptionScale = stage.Read(this->spectralAbsorptionScale_);
    result.thermalEmissionCdf = stage.Read(this->thermalEmissionCdf_);
    result.groupAbsorptionOpacities = stage.Read(this->groupAbsorptionOpacities_);
    result.thermalKT = stage.Read(this->thermalKT_);
    result.thermalFrequencyLaw = this->thermalFrequencyLaw_;
    result.pendingGroupRadiationEnergy = stage.Write(this->pendingGroupRadiationEnergy_);
    result.censusRadiationEnergy = stage.Write(this->censusRadiationEnergy_);
    result.censusGroupRadiationEnergy = stage.Write(this->censusGroupRadiationEnergy_);
    result.groupCount = this->groupCount_;

    transport::RandomWalkView &randomWalk = result.randomWalk;
    randomWalk.cellEligible = stage.Read(this->randomWalkEligible_);
    randomWalk.cellTotalOpacity = stage.Read(this->randomWalkTotalOpacity_);
    randomWalk.pgrwCells = stage.Read(this->randomWalkPGRWCells_);
    randomWalk.tables.tau = stage.Read(this->randomWalkTau_);
    randomWalk.tables.survival = stage.Read(this->randomWalkSurvival_);
    randomWalk.tables.radius = stage.Read(this->randomWalkRadius_);
    randomWalk.tables.tableSize = this->randomWalkTau_.size();
    randomWalk.tables.radiusTableSize = this->randomWalkRadiusTableSize_;
    randomWalk.tables.tauMin = this->randomWalkMinimumTau_;
    randomWalk.tables.tauMax = this->randomWalkMaximumTau_;
    randomWalk.stepCounter = stage.Write(this->randomWalkSteps_);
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
        win.importance = stage.Read(this->postProcessImportance_);
        win.importanceCount = this->postProcessImportance_.size();
        win.groupMaxWeight = stage.Read(this->postProcessGroupMaxWeight_);
        win.minMaxWeight = this->postProcessMinMaxWeight_;
        win.importanceFloor = this->postProcessImportanceFloor_;
        win.shadowMaxWeight = stage.Read(this->postProcessShadowMaxWeight_);
        win.shadowMinMaxWeight = this->postProcessShadowMinMaxWeight_;
        win.maxCopies = this->postProcessMaxCopies_;
        win.groupActive = this->postProcessGroupActive_ ? 1u : 0u;
        win.provenance = this->postProcessProvenance_ ? 1u : 0u;
        win.shadowValid = this->postProcessShadowValid_ ? 1u : 0u;
        std::size_t *skipped = stage.Write(this->postProcessSkippedCounts_);
        win.skippedResident = skipped;
        win.skippedNoImportance = skipped + 1;
        win.groupSkippedNoImportance = this->postProcessGroupSkippedCounts_.empty()
            ? nullptr
            : stage.Write(this->postProcessGroupSkippedCounts_);
    }
    return result;
}

// The build's point type (see storm_add_wave_library)
template class GreyIMCData<STORM_POINT_TYPE>;

} // namespace wave
} // namespace STORM
