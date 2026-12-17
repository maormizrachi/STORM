// RadiationIMC's member functions for the bridge to the wave transport: eligibility, uploads and views (declared in RadiationIMC.hpp)
#ifndef STORM_RADIATION_IMC_WAVE_HPP
#define STORM_RADIATION_IMC_WAVE_HPP

#include "../RadiationIMC.hpp"

namespace STORM {

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::InvalidateHostTransportViews()
{
    hostTransportViewsValid_ = false;
}

// Build/synchronize the device-side transport data for a completed
// pre-step. Host views are rebuilt lazily after all pre-step allocations;
// device synchronization additionally runs when GPU support is enabled.
STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::prepareStep()
{
    this->InvalidateHostTransportViews();
    this->PrepareSlabTransport();
    ddmcThermalSamplingEligible_ = this->ThermalSamplingSnapshotEligible();
    const bool ddmcEventKernelEligible = this->WaveDDMCEventEligible();
    if(ddmcEventKernelEligible)
    {
        std::vector<double> temperatures(this->cells_.size(), 0.0);
        std::vector<double> externalSourceTemperatures;
        const bool hasCustomSourceTemp =
            this->postProcessExternalSourceMode_ &&
            !this->postProcessExternalSourceSpectrumTemperature_.empty();
        if(hasCustomSourceTemp)
        {
            externalSourceTemperatures.resize(this->cells_.size(), 0.0);
        }
        for(std::size_t i = 0; i < this->cells_.size(); ++i)
        {
            temperatures[i] = this->cells_[i].temperature;
            if(hasCustomSourceTemp)
            {
                const auto it = this->postProcessExternalSourceSpectrumTemperature_.find(
                    radiation_imc_detail::cellID(this->cells_[i]));
                externalSourceTemperatures[i] =
                    it != this->postProcessExternalSourceSpectrumTemperature_.end()
                        ? it->second
                        : this->cells_[i].temperature;
            }
        }
        ddmcSnapshot_.Build(
            this->ddmcCellData_, this->grid,
            temperatures,
            this->ddmcPointCellID_,
            this->parameters_.withMultigroupDDMC &&
                this->parameters_.withMultigroupOpacity,
            externalSourceTemperatures,
            this->parameters_.postProcess.compressionMaxDynamicalTimes);
        const auto &gridData = this->gridData;
        ddmcSnapshot_.BuildInterface(
            this->grid,
            gridData.cellFaceOffsets,
            gridData.normals,
            gridData.pointsOnFaces,
            gridData.nextCellIndices,
            this->transportCellVelocities_,
            this->ddmcPointEligible_,
            this->ddmcPointSigmaDiffusion_,
            this->ddmcPointSingleScatterAlbedo_,
            this->ddmcPointGroupCutoff_,
            this->ddmcPointVelocity_,
            this->ddmcPointCellID_,
            ((this->parameters_.withHydro &&
                !this->parameters_.MMC &&
                !this->parameters_.staticScatterers) ||
             (this->parameters_.postProcess.enabled &&
                this->parameters_.postProcess.useCellVelocities)) &&
                this->parameters_.ddmcUseMovingInterfaceCorrection,
            this->parameters_.ddmcMaxInterfaceVelocityOverC,
            this->parameters_.ddmcInterfaceTargetWeightRatio,
            this->parameters_.ddmcMaxInterfaceSplits,
            this->parameters_.ddmcMaxMovingInterfaceWeightCorrection);
    }
    else
    {
        ddmcSnapshot_.enabled = false;
        ddmcSnapshot_.fluxRhs.clear();
    }
    const bool ddmcDeviceEligible =
        ddmcEventKernelEligible &&
        this->parameters_.ddmcWaveEnable;
    waveTransportEnabled_ = this->GreyKernelEligible() or
                           (this->WaveIMCEligible() && this->PortableSpectralEligible()) or
                           ddmcDeviceEligible;
#ifdef STORM_IMC_DIFF
    // The differential harness compares the two transports event by event, on the host
    waveTransportEnabled_ = false;
#endif
    if(!waveTransportEnabled_)
    {
        return;
    }
    if(!waveData_)
    {
        waveData_ = std::make_unique<wave::GreyIMCData<PointT>>();
    }
    const VOLT::Region uploadRegion("storm/upload");

    const std::size_t buildGeneration = this->grid.GetBuildGeneration();
    if(waveGridBuildGeneration_ != buildGeneration)
    {
        const VOLT::Region profileRegion("storm/upload/grid");
        const auto &gridData = this->gridData;
        // RICH can retain ghost material cells beyond the owned geometry.
        // Device transport indexes only the owned cells in this snapshot.
        std::vector<cell_id_t> cellIDs(gridData.cellCenters.size());
        for(std::size_t i = 0; i < cellIDs.size(); ++i)
        {
            cellIDs[i] = static_cast<cell_id_t>(
                radiation_imc_detail::ddmcStableCellID(
                    this->grid, i,
                    this->cells_[i]));
        }
        waveData_->UploadGrid(
            gridData.cellFaceOffsets,
            gridData.cellCenters,
            cellIDs,
            gridData.normals,
            gridData.facePlaneOffsets,
            gridData.nextCellIndices,
            gridData.boundaryCrossings,
            gridData.deviceBoundaryBehaviors,
            gridData.deviceEscapeBins);
        waveData_->UploadSourceTets(
            gridData.tetOffsets,
            gridData.tetCumVolumes,
            gridData.tetTris,
            gridData.vertices);
        waveGridBuildGeneration_ = buildGeneration;
    }
    {
        const VOLT::Region profileRegion("storm/upload/tables");
        waveData_->UploadTables(this->planckOpacities_, this->scatteringOpacities_, this->factorFleck_);
    }
    if(ddmcDeviceEligible)
    {
        const VOLT::Region profileRegion("storm/upload/ddmc");
        waveData_->UploadDDMC(ddmcSnapshot_);
    }
    else
    {
        waveData_->DisableDDMC();
    }
    // Gas velocities are needed whenever transport runs in the comoving
    // frame: hydro, or post-process with cell velocities.
    if(this->parameters_.withHydro ||
       (this->parameters_.postProcess.enabled &&
        this->parameters_.postProcess.useCellVelocities))
    {
        const VOLT::Region profileRegion("storm/upload/hydro");
        waveData_->UploadHydro(this->transportCellVelocities_);
    }
    else
    {
        waveData_->DisableHydro();
    }

    if(this->parameters_.withMultigroupOpacity &&
       (this->WaveIMCEligible() || ddmcDeviceEligible))
    {
        const VOLT::Region profileRegion("storm/upload/spectral");
        std::vector<double> energyBoundaries(
            this->energyBoundaries_.begin(),
            this->energyBoundaries_.end());
        waveData_->UploadSpectral(
            energyBoundaries,
            this->spectralAbsorptionScale_,
            this->thermalEmissionCdf_,
            this->groupAbsorptionOpacities_, this->thermalKT_,
            this->opacity_->GetPortableThermalFrequencyLaw());
    }
    else
        waveData_->DisableSpectral();
    waveData_->ResetCensusTallies();

    if(this->parameters_.withRandomWalk && this->randomWalk_ &&
       (this->GreyKernelEligible() ||
        this->WaveIMCEligible() ||
        ddmcDeviceEligible))
    {
        const VOLT::Region profileRegion("storm/upload/random_walk");
        waveData_->UploadRandomWalk(
            this->rwCellEligible_,
            this->rwCellTotalOpacity_,
            this->rwCellData_,
            *this->randomWalk_,
            this->parameters_.rwMinParticleOpticalDepth);
    }
    else
        waveData_->DisableRandomWalk();

    if(this->postProcessSplitMaxWeight_ > 0.0)
    {
        const auto &gw = this->postProcessGroupWindow_;
        std::vector<double> groupMaxWeight;
        if(gw.active)
        {
            groupMaxWeight.assign(gw.maxWeight.begin(), gw.maxWeight.end());
        }
        std::vector<double> shadowMaxWeight;
        if(gw.provenance && gw.shadowValid)
        {
            shadowMaxWeight.reserve(provenance::kCandidates * NumGroups);
            for(unsigned c = 0; c < provenance::kCandidates; ++c)
            {
                shadowMaxWeight.insert(
                    shadowMaxWeight.end(),
                    gw.shadowMaxWeight[c].begin(),
                    gw.shadowMaxWeight[c].end());
            }
        }
        waveData_->UploadPostProcessWindow(
            this->postProcessSplitMaxWeight_,
            this->postProcessSplitImportance_,
            this->postProcessSplitMaxCopies_,
            gw.active,
            groupMaxWeight,
            gw.minMaxWeight,
            gw.importanceFloor,
            gw.provenance,
            gw.shadowValid,
            shadowMaxWeight,
            gw.shadowMinMaxWeight,
            NumGroups);
    }
    else
    {
        waveData_->DisablePostProcessWindow();
    }
}

STORM_RADIATION_IMC_TEMPLATE
bool STORM_RADIATION_IMC::SupportsWaveCensusPostStep() const
{
    return waveTransportEnabled_ && waveData_ &&
           !this->parameters_.withCompton &&
           !this->parameters_.postProcess.enabled;
}

STORM_RADIATION_IMC_TEMPLATE
bool STORM_RADIATION_IMC::copyCensusTallies(std::vector<double> &radiationEnergy,
    std::vector<double> &groupRadiationEnergy)
{
    if(!this->SupportsWaveCensusPostStep())
    {
        return false;
    }
    waveData_->CopyCensusTallies(radiationEnergy, groupRadiationEnergy);
    return true;
}

//! \brief Adds what the step's wave transport tallied (energy, momentum, counters) to the radiation's own
STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::addTallies()
{
    if(!waveTransportEnabled_)
    {
        return;
    }
    waveData_->AddTallies(this->pendingMaterialEnergy_, this->pendingRadiationEnergy_,
                          this->pendingGroupRadiationEnergy_, this->pendingMomentum_, this->ddmcFluxRhsIntegrated_,
                          this->rwStepCount_);
    waveData_->AddDDMCCounters(this->ddmcDiagnostics_);
    if(this->parameters_.postProcess.enabled && this->observer_)
    {
        double absorbed = 0.0;
        double timedOut = 0.0;
        double cutoff = 0.0;
        double compressionWork = 0.0;
        waveData_->AddObserverDDMCEnergies(
            absorbed, timedOut, cutoff, compressionWork);
        if(absorbed != 0.0)
            this->observer_->addAbsorbedEnergy(absorbed);
        if(timedOut != 0.0)
            this->observer_->addTimedOutEnergy(timedOut);
        if(cutoff != 0.0)
            this->observer_->addCutoffEnergy(cutoff);
        if(compressionWork != 0.0)
            this->observer_->addCompressionWork(compressionWork);
    }
    if(this->postProcessSplitMaxWeight_ > 0.0)
    {
        waveData_->AddPostProcessSplitSkipped(
            this->postProcessSplitCounters_.skippedResident,
            this->postProcessSplitCounters_.skippedNoImportance,
            this->postProcessGroupSplitCounters_.skippedNoImportance.data(),
            NumGroups);
    }
    // What left through Absorbing faces: the box escape energy, and the boundary's own bookkeeping
    const std::vector<double> escapes = waveData_->EscapeTallies();
    double escaped = 0.0;
    for(const double weight : escapes)
        escaped += weight;
    if(escaped != 0.0)
    {
        if(this->observer_)
            this->observer_->addBoxEscapeEnergy(escaped);
        if(this->boundary)
            this->boundary->addDeviceEscapes(escapes);
    }
}

STORM_RADIATION_IMC_TEMPLATE
bool STORM_RADIATION_IMC::UsesWaveTransport() const
{
    return waveTransportEnabled_;
}

STORM_RADIATION_IMC_TEMPLATE
wave::GreyIMCData<PointT> * STORM_RADIATION_IMC::WaveData()
{
    return waveData_.get();
}

STORM_RADIATION_IMC_TEMPLATE
bool STORM_RADIATION_IMC::SupportsWaveSourceGeneration() const
{
    return waveTransportEnabled_ &&
           !this->parameters_.withCompton &&
           !this->parameters_.postProcess.enabled &&
           !this->adaptiveSourceCellGroupScoresEnabled_ &&
           !this->postProcessExternalSourceMode_ &&
           (this->GreyKernelEligible() ||
            (this->WaveIMCEligible() && this->PortableSpectralEligible()) ||
            this->WaveDDMCEligible());
}

STORM_RADIATION_IMC_TEMPLATE
wave::GreyIMCViews<PointT> STORM_RADIATION_IMC::GetWaveTransportViews() const
{
    bool comovingTransport = false;
    bool depositMomentum = false;
    if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
    {
        // Same frame as the host transport and DDMC engine: hydro, or
        // post-process with cell velocities.
        comovingTransport = (this->parameters_.withHydro and
            not this->parameters_.MMC and
            not this->parameters_.staticScatterers) or
            (this->parameters_.postProcess.enabled and
             this->parameters_.postProcess.useCellVelocities);
    }
    if constexpr(radiation_imc_detail::has_member_momentum<ExtensivesT>::value)
    {
        depositMomentum = this->parameters_.withHydro and not this->parameters_.diffusionPressureGradient and not this->parameters_.noHydroFeedback;
    }
    const bool depositMaterialEnergy =
        !this->parameters_.noHydroFeedback && !this->parameters_.postProcess.enabled;
    const bool recordObserverEnergies =
        this->parameters_.postProcess.enabled && this->observer_ != nullptr;
    wave::GreyIMCViews<PointT> result = waveData_->Views(
        this->lightSpeed(), depositMaterialEnergy, comovingTransport,
        depositMomentum, this->parameters_.staticScatterers,
        this->parameters_.postProcess.enabled, recordObserverEnergies);
    result.weightCutoffFraction = this->parameters_.weightCutoffFraction;
    // Only a DDMC-restricted launch may reject IMC packets. The full DDMC
    // kernel transports IMC packets too (AdvanceIMC and the DDMC interface,
    // as the host does then), so only the DDMC event kernel alone rejects them.
    result.ddmcOnlyTransport =
        (this->GreyKernelEligible() or
         (this->WaveIMCEligible() and this->PortableSpectralEligible()) or
         this->WaveDDMCEligible()) ? 0u : 1u;
    this->SetSlabView(result.grid);
    return result;
}

STORM_RADIATION_IMC_TEMPLATE
bool STORM_RADIATION_IMC::GreyKernelEligible() const
{
#if defined(STORM_DEBUG) || defined(STORM_WITH_TRACING_HISTORY)
    return false;
#else
    return !this->parameters_.withMultigroupOpacity &&
           !this->parameters_.withDDMC &&
           !this->parameters_.withCompton &&
           !(this->parameters_.withHydro &&
             this->parameters_.withRandomWalk) &&
           !(this->parameters_.postProcess.enabled &&
             this->parameters_.postProcess.useCellVelocities &&
             this->parameters_.withRandomWalk) &&
           !this->postProcessExternalSourceMode_ &&
           !this->observer_ &&
           !this->polarizationEnabled();
#endif
}

STORM_RADIATION_IMC_TEMPLATE
bool STORM_RADIATION_IMC::WaveRandomWalkEligible() const
{
    return this->parameters_.withRandomWalk &&
           this->ThermalSamplingSnapshotEligible() &&
           !this->parameters_.withCompton &&
           !this->parameters_.withHydro &&
           !(this->parameters_.postProcess.enabled &&
             this->parameters_.postProcess.useCellVelocities) &&
           !this->polarizationEnabled();
}

// Non-owning view, valid for transport after preStep and until the next
// preStep. Do not retain it across changes to geometry or material data.
STORM_RADIATION_IMC_TEMPLATE
const wave::GreyIMCViews<PointT> & STORM_RADIATION_IMC::GetHostTransportViews()
{
    // Geometry, material tables, DDMC snapshots and tally storage are
    // fixed during transport. prepareStep invalidates these pointers on
    // every step, including after mesh changes or vector reallocations.
    if(not this->hostTransportViewsValid_)
    {
        this->hostTransportViews_ = this->BuildHostTransportViews();
        this->hostTransportViewsValid_ = true;
    }
    return this->hostTransportViews_;
}

STORM_RADIATION_IMC_TEMPLATE
wave::GreyIMCViews<PointT> STORM_RADIATION_IMC::BuildHostTransportViews()
{
    wave::GreyIMCViews<PointT> result;
    const auto &gridData = this->gridData;
    result.grid.cellFaceOffsets = gridData.cellFaceOffsets.data();
    result.grid.cellCenters = gridData.cellCenters.data();
    result.grid.normals = gridData.normals.data();
    result.grid.facePlaneOffsets = gridData.facePlaneOffsets.data();
    result.grid.nextCellIndices = gridData.nextCellIndices.data();
    result.grid.boundaryCrossings = gridData.boundaryCrossings.data();
    result.grid.deviceBoundaryBehaviors = gridData.deviceBoundaryBehaviors.data();
    result.grid.cellCount = this->grid.GetPointNo();
    this->SetSlabView(result.grid);
    result.absorptionOpacities = this->planckOpacities_.data();
    result.scatteringOpacities = this->scatteringOpacities_.data();
    result.fleckFactors = this->factorFleck_.data();
    result.cellVelocities = this->transportCellVelocities_.data();
    result.pendingMaterialEnergy = this->pendingMaterialEnergy_.data();
    result.pendingRadiationEnergy = this->pendingRadiationEnergy_.data();
    result.pendingMomentum = this->pendingMomentum_.data();
    result.ddmc = ddmcSnapshot_.View();
    result.ddmc.cellTetOffsets = gridData.tetOffsets.data();
    result.ddmc.cellTetCumVolumes = gridData.tetCumVolumes.data();
    result.ddmc.cellTetTris = gridData.tetTris.data();
    result.ddmc.cellVertices = gridData.vertices.data();
    result.ddmc.fluxRhs = this->ddmcFluxRhsIntegrated_.empty() ? nullptr : this->ddmcFluxRhsIntegrated_.data();
    result.ddmc.interfaceIncidentCount = &this->ddmcDiagnostics_.interfaceIncidentCount;
    result.ddmc.interfaceAdmittedCount = &this->ddmcDiagnostics_.interfaceAdmittedCount;
    result.ddmc.interfaceReflectedCount = &this->ddmcDiagnostics_.interfaceReflectedCount;
    result.ddmc.interfaceGuAppliedCount = &this->ddmcDiagnostics_.interfaceGuAppliedCount;
    result.ddmc.interfaceGuFallbackCount = &this->ddmcDiagnostics_.interfaceGuFallbackCount;
    result.ddmc.interfaceBypassCount = &this->ddmcDiagnostics_.interfaceBypassCount;
    result.ddmc.interfaceSplitPacketCount = &this->ddmcDiagnostics_.interfaceSplitPacketCount;
    result.ddmc.hostFallbackCount = &this->ddmcDiagnostics_.fallbackCount;
    result.ddmc.externalSourceThermalizationCount = &this->ddmcDiagnostics_.externalSourceThermalizationCount;
    result.ddmc.externalSourceStayDDMCCount = &this->ddmcDiagnostics_.externalSourceStayDDMCCount;
    result.ddmc.externalSourceToIMCCount = &this->ddmcDiagnostics_.externalSourceToIMCCount;
    result.ddmc.externalSourceThermalizedEnergy = &this->ddmcDiagnostics_.externalSourceThermalizedEnergy;
    result.ddmc.externalSourceToIMCEnergy = &this->ddmcDiagnostics_.externalSourceToIMCEnergy;
    result.ddmc.advectiveLeakCount = &this->ddmcDiagnostics_.advectiveLeakCount;
    result.ddmc.compressionCutoffCount = &this->ddmcDiagnostics_.compressionCutoffCount;
    result.ddmc.compressionLimitedStepCount = &this->ddmcDiagnostics_.compressionLimitedStepCount;
    result.ddmc.compressionMovingStepCount = &this->ddmcDiagnostics_.compressionMovingStepCount;
    result.ddmc.compressionCutoffEnergy = &this->ddmcDiagnostics_.compressionCutoffEnergy;
    result.ddmc.compressionWorkGain = &this->ddmcDiagnostics_.compressionWorkGain;
    result.ddmc.compressionWorkLoss = &this->ddmcDiagnostics_.compressionWorkLoss;
    result.energyBoundaries = this->energyBoundaries_.data();
    result.spectralAbsorptionScale = this->spectralAbsorptionScale_.data();
    result.thermalEmissionCdf = this->thermalEmissionCdf_.data();
    result.groupAbsorptionOpacities = this->groupAbsorptionOpacities_.empty() ? nullptr : this->groupAbsorptionOpacities_.data();
    result.thermalKT = this->thermalKT_.data();
    result.thermalFrequencyLaw = this->opacity_->GetPortableThermalFrequencyLaw();
    result.pendingGroupRadiationEnergy = (this->parameters_.withEgTimeAvg and not this->pendingGroupRadiationEnergy_.empty())?
                                            this->pendingGroupRadiationEnergy_.data() : nullptr;
    result.groupCount = NumGroups;
    if(this->parameters_.withRandomWalk and this->randomWalk_)
    {
        result.randomWalk.cellEligible = this->rwCellEligible_.data();
        result.randomWalk.cellTotalOpacity = this->rwCellTotalOpacity_.data();
        result.randomWalk.pgrwCells = this->rwCellData_.data();
        result.randomWalk.tables = this->randomWalk_->Tables();
        result.randomWalk.minimumParticleOpticalDepth = this->parameters_.rwMinParticleOpticalDepth;
        result.randomWalk.enabled = 1;
        result.randomWalk.spectralEnabled = this->parameters_.withMultigroupOpacity and this->rwCellData_.size() == result.grid.cellCount;
    }
    result.speedOfLight = this->lightSpeed();
    result.weightCutoffFraction = this->parameters_.weightCutoffFraction;
    result.depositMaterialEnergy = not this->parameters_.noHydroFeedback and not this->parameters_.postProcess.enabled;
    result.staticScatterers = this->parameters_.staticScatterers;
    if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
    {
        result.comovingTransport = (this->parameters_.withHydro and
            not this->parameters_.MMC and
            not this->parameters_.staticScatterers) or
            (this->parameters_.postProcess.enabled and
             this->parameters_.postProcess.useCellVelocities);
    }
    if constexpr(radiation_imc_detail::has_member_momentum<ExtensivesT>::value)
    {
        result.depositMomentum = this->parameters_.withHydro and not this->parameters_.diffusionPressureGradient and not this->parameters_.noHydroFeedback;
    }
    result.spectralEnabled = (this->WaveIMCEligible() or(this->WaveDDMCEventEligible() and this->parameters_.withMultigroupOpacity))? 1 : 0;
    result.postProcessEnabled = this->parameters_.postProcess.enabled ? 1u : 0u;
    result.postProcessProvenance = this->postProcessProvenanceEnabled() ? 1u : 0u;
    return result;
}

STORM_RADIATION_IMC_TEMPLATE
bool STORM_RADIATION_IMC::WaveIMCEligible() const
{
#if STORM_DEBUG
    return false;
#endif
#ifdef STORM_WITH_TRACING_HISTORY
    return false;
#endif
    return this->parameters_.withMultigroupOpacity &&
           !this->parameters_.withDDMC &&
           !this->parameters_.withCompton &&
           !(this->parameters_.withHydro &&
             this->parameters_.withRandomWalk) &&
           !(this->parameters_.postProcess.enabled &&
             this->parameters_.postProcess.useCellVelocities &&
             this->parameters_.withRandomWalk) &&
           !this->postProcessExternalSourceMode_ &&
           !this->observer_ &&
           !this->polarizationEnabled();
}

STORM_RADIATION_IMC_TEMPLATE
bool STORM_RADIATION_IMC::WaveDDMCEligible() const
{
#if defined(STORM_DEBUG) || defined(STORM_WITH_TRACING_HISTORY)
    return false;
#else
    return this->parameters_.withDDMC &&
           !this->parameters_.withCompton &&
           !this->postProcessExternalSourceMode_ &&
           !this->observer_ &&
           !this->polarizationEnabled() &&
           ddmcThermalSamplingEligible_ && this->PortableSpectralEligible();
#endif
}

STORM_RADIATION_IMC_TEMPLATE
bool STORM_RADIATION_IMC::WaveDDMCEventEligible() const
{
#if defined(STORM_DEBUG) || defined(STORM_WITH_TRACING_HISTORY)
    return false;
#else
    return this->parameters_.withDDMC &&
           !this->parameters_.withCompton &&
           !this->polarizationEnabled() &&
           ddmcThermalSamplingEligible_;
#endif
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::PrepareSlabTransport()
{
    slabTransport_ = this->parameters_.withSlabTransport;
    if(!slabTransport_) return;
    if(this->parameters_.withHydro || this->parameters_.withDDMC ||
       this->parameters_.withCompton || this->parameters_.postProcess.enabled ||
       this->observer_ || this->polarizationEnabled() ||
       !(this->GreyKernelEligible() || this->WaveIMCEligible()))
    {
        throw StormError("Slab transport requires static wave IMC without DDMC, observers, or polarization");
    }
    const auto &data = this->gridData;
    // Validate the opt-in against the actual mesh, including every local
    // transverse face. Interior y/z interfaces or non-box walls cannot
    // be skipped. A zero-cell rank never launches transport.
    for(std::size_t cell = 0; cell < this->grid.GetPointNo(); ++cell)
    {
        unsigned seen = 0;
        for(std::size_t face = data.cellFaceOffsets[cell];
            face < data.cellFaceOffsets[cell + 1]; ++face)
        {
            const auto &normal = data.normals[face];
            const double components[] = {normal.x, normal.y, normal.z};
            int axis = -1;
            for(int d = 0; d < 3; ++d)
            {
                if(components[d] != 0.0)
                {
                    if(axis != -1 || std::abs(components[d]) != 1.0)
                        throw StormError("Slab transport requires axis-aligned box cells");
                    axis = d;
                }
            }
            if(axis < 0) throw StormError("Slab transport encountered an invalid face normal");
            const bool upper = components[axis] < 0.0;
            const unsigned bit = 1u << (2 * axis + unsigned(upper));
            if(seen & bit) throw StormError("Slab transport requires six distinct box faces");
            seen |= bit;
            if(axis == 0) continue;
            if(!data.boundaryCrossings[face] ||
               data.deviceBoundaryBehaviors[face] !=
                   static_cast<std::uint8_t>(DeviceBoundaryFaceBehavior::ReflectingRigid))
                throw StormError("Slab transport requires reflecting external y/z faces");
            const std::size_t index = 2 * (axis - 1) + unsigned(upper);
            const double bound = data.facePlaneOffsets[face] / components[axis];
            if(cell == 0) slabBounds_[index] = bound;
            else if(std::abs(bound - slabBounds_[index]) >
                    1e-12 * std::max(1.0, std::abs(bound)))
                throw StormError("Slab transport requires common transverse bounds");
        }
        if(seen != 63u || !(slabBounds_[1] > slabBounds_[0]) ||
           !(slabBounds_[3] > slabBounds_[2]))
            throw StormError("Slab transport requires nondegenerate box cells");
    }
}

STORM_RADIATION_IMC_TEMPLATE
template<typename P>
void STORM_RADIATION_IMC::SetSlabView(wave::FlatGridView<P> &grid) const
{
    grid.slabTransport = slabTransport_;
    grid.slabLowerY = slabBounds_[0];
    grid.slabUpperY = slabBounds_[1];
    grid.slabLowerZ = slabBounds_[2];
    grid.slabUpperZ = slabBounds_[3];
}

STORM_RADIATION_IMC_TEMPLATE
bool STORM_RADIATION_IMC::PortableSpectralEligible() const
{
    return !this->parameters_.withMultigroupOpacity ||
        (this->opacity_->GetPortableAbsorptionLaw() != PortableAbsorptionLaw::Unsupported &&
         this->opacity_->GetPortableThermalFrequencyLaw() != ThermalFrequencyLaw::Unsupported);
}

STORM_RADIATION_IMC_TEMPLATE
bool STORM_RADIATION_IMC::ThermalSamplingSnapshotEligible() const
{
    return not this->parameters_.withMultigroupOpacity or (this->opacity_->GetPortableThermalFrequencyLaw() != ThermalFrequencyLaw::Unsupported);
}

} // namespace STORM

#endif // STORM_RADIATION_IMC_WAVE_HPP
