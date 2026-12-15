#ifndef STORM_RADIATION_IMC_WAVE_TRANSPORT_HPP
#define STORM_RADIATION_IMC_WAVE_TRANSPORT_HPP

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "../imc/IMCComponentBase.hpp"

namespace STORM::radiation_imc_detail {

// Owns the transport bridge between the portable IMC event kernel and the
// Kokkos/GreyIMC data.  The public RadiationIMC methods below are compatibility
// forwarding functions; all eligibility and view construction lives here.
template<typename Owner>
class IMCWaveTransport final : public IMCComponentBase<Owner>
{
    using Base = IMCComponentBase<Owner>;
    using Base::owner_;
    using typename Base::PointT;
    using typename Base::CellT;
    using typename Base::ExtensivesT;
    using Base::NumGroups;

public:
    explicit IMCWaveTransport(Owner &owner) : Base(owner)
    {}

    void InvalidateHostTransportViews()
    {
        hostTransportViewsValid_ = false;
    }

    // Build/synchronize the device-side transport data for a completed
    // pre-step. Host views are rebuilt lazily after all pre-step allocations;
    // device synchronization additionally runs when GPU support is enabled.
    void prepareStep()
    {
        this->InvalidateHostTransportViews();
        this->PrepareSlabTransport();
        ddmcThermalSamplingEligible_ = this->ThermalSamplingSnapshotEligible();
        const bool ddmcEventKernelEligible = this->WaveDDMCEventEligible();
        if(ddmcEventKernelEligible)
        {
            std::vector<double> temperatures(owner_.cells_.size(), 0.0);
            std::vector<double> externalSourceTemperatures;
            bool hasFaceSpectrumTemp = false;
            if(owner_.postProcessExternalSourceMode_)
            {
                for(auto const &source : owner_.postProcessExternalSources_)
                {
                    if(source.spectrumTemperature > 0.0 && std::isfinite(source.spectrumTemperature))
                    {
                        hasFaceSpectrumTemp = true;
                        break;
                    }
                }
            }
            const bool hasCustomSourceTemp =
                owner_.postProcessExternalSourceMode_ &&
                (hasFaceSpectrumTemp || !owner_.postProcessExternalSourceSpectrumTemperature_.empty());
            if(hasCustomSourceTemp)
            {
                externalSourceTemperatures.resize(owner_.cells_.size(), 0.0);
            }
            for(std::size_t i = 0; i < owner_.cells_.size(); ++i)
            {
                temperatures[i] = owner_.cells_[i].temperature;
                if(hasCustomSourceTemp)
                {
                    const auto it = owner_.postProcessExternalSourceSpectrumTemperature_.find(
                        radiation_imc_detail::cellID(owner_.cells_[i]));
                    externalSourceTemperatures[i] =
                        it != owner_.postProcessExternalSourceSpectrumTemperature_.end()
                            ? it->second
                            : owner_.cells_[i].temperature;
                }
            }
            if(hasFaceSpectrumTemp &&
               owner_.postProcessExternalSourceLocalCellIndices_.size() ==
                   owner_.postProcessExternalSources_.size())
            {
                std::vector<double> faceTempNum(owner_.cells_.size(), 0.0);
                std::vector<double> faceTempDen(owner_.cells_.size(), 0.0);
                for(std::size_t s = 0; s < owner_.postProcessExternalSources_.size(); ++s)
                {
                    auto const &source = owner_.postProcessExternalSources_[s];
                    std::size_t const ci = owner_.postProcessExternalSourceLocalCellIndices_[s];
                    if(ci < owner_.cells_.size() &&
                       source.spectrumTemperature > 0.0 &&
                       std::isfinite(source.spectrumTemperature))
                    {
                        double const w = source.luminosity > 0.0 ? source.luminosity : 1.0;
                        faceTempNum[ci] += w * source.spectrumTemperature;
                        faceTempDen[ci] += w;
                    }
                }
                for(std::size_t i = 0; i < owner_.cells_.size(); ++i)
                {
                    if(faceTempDen[i] > 0.0)
                    {
                        externalSourceTemperatures[i] = faceTempNum[i] / faceTempDen[i];
                    }
                }
            }
            ddmcSnapshot_.Build(
                owner_.ddmcCellData_, owner_.componentGrid(),
                temperatures,
                owner_.ddmcPointCellID_,
                owner_.parameters_.withMultigroupDDMC &&
                    owner_.parameters_.withMultigroupOpacity,
                externalSourceTemperatures,
                owner_.parameters_.postProcess.compressionMaxDynamicalTimes);
            ddmcSnapshot_.externalSourceAbsorbInward =
                owner_.postProcessExternalSourceAbsorbInward_;
            const auto &gridData = owner_.componentGridData();
            ddmcSnapshot_.BuildInterface(
                owner_.componentGrid(),
                gridData.cellFaceOffsets,
                gridData.normals,
                gridData.pointsOnFaces,
                gridData.nextCellIndices,
                owner_.transportCellVelocities_,
                owner_.ddmcPointEligible_,
                owner_.ddmcPointSigmaDiffusion_,
                owner_.ddmcPointSingleScatterAlbedo_,
                owner_.ddmcPointGroupCutoff_,
                owner_.ddmcPointVelocity_,
                owner_.ddmcPointCellID_,
                ((owner_.parameters_.withHydro &&
                    !owner_.parameters_.MMC &&
                    !owner_.parameters_.staticScatterers) ||
                 (owner_.parameters_.postProcess.enabled &&
                    owner_.parameters_.postProcess.useCellVelocities)) &&
                    owner_.parameters_.ddmcUseMovingInterfaceCorrection,
                owner_.parameters_.ddmcMaxInterfaceVelocityOverC,
                owner_.parameters_.ddmcInterfaceTargetWeightRatio,
                owner_.parameters_.ddmcMaxInterfaceSplits,
                owner_.parameters_.ddmcMaxMovingInterfaceWeightCorrection);
        }
        else
        {
            ddmcSnapshot_.enabled = false;
            ddmcSnapshot_.fluxRhs.clear();
        }
        const bool ddmcDeviceEligible =
            ddmcEventKernelEligible &&
            owner_.parameters_.ddmcWaveEnable;
        waveTransportEnabled_ = this->GreyKernelEligible() or
                               (this->WaveIMCEligible() && this->PortableSpectralEligible()) or
                               ddmcDeviceEligible;
        if(!waveTransportEnabled_)
        {
            return;
        }
        if(!waveData_)
        {
            waveData_ = std::make_unique<wave::GreyIMCData>();
        }
        const VOLT::Region uploadRegion("storm/upload");

        const std::size_t buildGeneration = owner_.componentGrid().GetBuildGeneration();
        if(waveGridBuildGeneration_ != buildGeneration)
        {
            const VOLT::Region profileRegion("storm/upload/grid");
            const auto &gridData = owner_.componentGridData();
            // RICH can retain ghost material cells beyond the owned geometry.
            // Device transport indexes only the owned cells in this snapshot.
            std::vector<cell_id_t> cellIDs(gridData.cellCenters.size());
            for(std::size_t i = 0; i < cellIDs.size(); ++i)
            {
                cellIDs[i] = static_cast<cell_id_t>(
                    radiation_imc_detail::ddmcStableCellID(
                        owner_.componentGrid(), i,
                        owner_.cells_[i]));
            }
            waveData_->UploadGrid(
                gridData.cellFaceOffsets,
                gridData.cellCenters,
                cellIDs,
                gridData.normals,
                gridData.facePlaneOffsets,
                gridData.nextCellIndices,
                gridData.boundaryCrossings,
                gridData.deviceBoundaryBehaviors);
            waveData_->UploadSourceTets(
                gridData.tetOffsets,
                gridData.tetCumVolumes,
                gridData.tetTris,
                gridData.vertices);
            waveGridBuildGeneration_ = buildGeneration;
        }
        {
            const VOLT::Region profileRegion("storm/upload/tables");
            waveData_->UploadTables(owner_.planckOpacities_, owner_.scatteringOpacities_, owner_.factorFleck_);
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
        if(owner_.parameters_.withHydro ||
           (owner_.parameters_.postProcess.enabled &&
            owner_.parameters_.postProcess.useCellVelocities))
        {
            const VOLT::Region profileRegion("storm/upload/hydro");
            waveData_->UploadHydro(owner_.transportCellVelocities_);
        }
        else
        {
            waveData_->DisableHydro();
        }

        if(owner_.parameters_.withMultigroupOpacity &&
           (this->WaveIMCEligible() || ddmcDeviceEligible))
        {
            const VOLT::Region profileRegion("storm/upload/spectral");
            std::vector<double> energyBoundaries(
                owner_.energyBoundaries_.begin(),
                owner_.energyBoundaries_.end());
            waveData_->UploadSpectral(
                energyBoundaries,
                owner_.spectralAbsorptionScale_,
                owner_.thermalEmissionCdf_,
                owner_.groupAbsorptionOpacities_, owner_.thermalKT_,
                owner_.opacity_->GetPortableThermalFrequencyLaw());
        }
        else
            waveData_->DisableSpectral();
        waveData_->ResetCensusTallies();

        if(owner_.parameters_.withRandomWalk && owner_.randomWalk_ &&
           (this->GreyKernelEligible() ||
            this->WaveIMCEligible() ||
            ddmcDeviceEligible))
        {
            const VOLT::Region profileRegion("storm/upload/random_walk");
            waveData_->UploadRandomWalk(
                owner_.rwCellEligible_,
                owner_.rwCellTotalOpacity_,
                owner_.rwCellData_,
                *owner_.randomWalk_,
                owner_.parameters_.rwMinParticleOpticalDepth);
        }
        else
            waveData_->DisableRandomWalk();

        if(owner_.postProcessSplitMaxWeight_ > 0.0)
        {
            const auto &gw = owner_.postProcessGroupWindow_;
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
                owner_.postProcessSplitMaxWeight_,
                owner_.postProcessSplitImportance_,
                owner_.postProcessSplitMaxCopies_,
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

    bool SupportsWaveCensusTallies() const
    {
        return waveTransportEnabled_ && waveData_ &&
               !owner_.parameters_.withCompton &&
               !owner_.parameters_.postProcess.enabled;
    }

    bool copyCensusTallies(std::vector<double> &radiationEnergy, std::vector<double> &groupRadiationEnergy)
    {
        if(!this->SupportsWaveCensusTallies())
        {
            return false;
        }
        waveData_->CopyCensusTallies(radiationEnergy, groupRadiationEnergy);
        return true;
    }

    void addDDMCDiagnostics()
    {
        if(waveTransportEnabled_ && waveData_)
        {
            waveData_->AddDDMCDiagnostics(
                owner_.ddmcInterfaceIncidentCount_,
                owner_.ddmcInterfaceAdmittedCount_,
                owner_.ddmcInterfaceReflectedCount_,
                owner_.ddmcInterfaceGuAppliedCount_,
                owner_.ddmcInterfaceGuFallbackCount_,
                owner_.ddmcInterfaceBypassCount_,
                owner_.ddmcInterfaceSplitPacketCount_,
                owner_.ddmcFallbackCount_,
                owner_.ddmcExternalSourceThermalizationCount_,
                owner_.ddmcExternalSourceStayDDMCCount_,
                owner_.ddmcExternalSourceToIMCCount_,
                owner_.ddmcExternalSourceThermalizedEnergy_,
                owner_.ddmcExternalSourceToIMCEnergy_);
            waveData_->AddDDMCExtraDiagnostics(
                owner_.ddmcAdvectiveLeakCount_,
                owner_.ddmcUpscatterCount_,
                owner_.ddmcCompressionCutoffCount_,
                owner_.ddmcCompressionLimitedStepCount_,
                owner_.ddmcCompressionMovingStepCount_,
                owner_.ddmcCompressionCutoffEnergy_,
                owner_.ddmcCompressionWorkGain_,
                owner_.ddmcCompressionWorkLoss_);
            if(owner_.parameters_.postProcess.enabled && owner_.observer_)
            {
                double absorbed = 0.0;
                double timedOut = 0.0;
                double cutoff = 0.0;
                double compressionWork = 0.0;
                double coreSink = 0.0;
                waveData_->AddObserverDDMCEnergies(
                    absorbed, timedOut, cutoff, compressionWork, &coreSink);
                if(absorbed != 0.0)
                    owner_.observer_->addAbsorbedEnergy(absorbed);
                if(timedOut != 0.0)
                    owner_.observer_->addTimedOutEnergy(timedOut);
                if(cutoff != 0.0)
                    owner_.observer_->addCutoffEnergy(cutoff);
                if(compressionWork != 0.0)
                    owner_.observer_->addCompressionWork(compressionWork);
                if(coreSink != 0.0)
                    owner_.observer_->addCoreSinkEnergy(coreSink);
            }
            if(owner_.postProcessSplitMaxWeight_ > 0.0)
            {
                waveData_->AddPostProcessSplitSkipped(
                    owner_.postProcessSplitCounters_.skippedResident,
                    owner_.postProcessSplitCounters_.skippedNoImportance,
                    owner_.postProcessGroupSplitCounters_.skippedNoImportance.data(),
                    NumGroups);
            }
        }
        owner_.observerProcess_->flushPendingCoreSinkEnergy();
    }

    void addTallies(std::vector<double> &material,
                    std::vector<double> &radiation,
                    std::vector<double> &groupRadiation,
                    std::vector<PointT> &momentum,
                    std::vector<PointT> &ddmcFluxRhs,
                    std::size_t &randomWalkSteps,
                    std::size_t &ddmcSteps,
                    std::size_t &ddmcLeaks,
                    std::size_t &ddmcResidentLeaks,
                    std::size_t &ddmcTransportLeaks,
                    std::size_t &ddmcRemoteResidentLeaks,
                    std::size_t &ddmcCensus)
    {
        if(waveTransportEnabled_)
        {
            waveData_->AddTallies(
                material, radiation, groupRadiation, momentum,
                ddmcFluxRhs,
                randomWalkSteps, ddmcSteps, ddmcLeaks,
                ddmcResidentLeaks, ddmcTransportLeaks,
                ddmcRemoteResidentLeaks, ddmcCensus);
        }
    }

    bool UsesWaveTransport() const
    {
        return waveTransportEnabled_;
    }

    wave::GreyIMCData *WaveData()
    {
        return waveData_.get();
    }

    bool SupportsWaveSourceGeneration() const
    {
        return !owner_.parameters_.withCompton &&
               !owner_.parameters_.postProcess.enabled &&
               !owner_.adaptiveSourceCellGroupScoresEnabled_ &&
               !owner_.postProcessExternalSourceMode_ &&
               (this->GreyKernelEligible() ||
                (this->WaveIMCEligible() && this->PortableSpectralEligible()) ||
                this->WaveDDMCEligible());
    }

    wave::GreyIMCViews<wave::WaveVec3> GetWaveTransportViews() const
    {
        bool comovingTransport = false;
        bool depositMomentum = false;
        if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
        {
            // Same frame as the host transport and DDMC engine: hydro, or
            // post-process with cell velocities.
            comovingTransport = (owner_.parameters_.withHydro and
                not owner_.parameters_.MMC and
                not owner_.parameters_.staticScatterers) or
                (owner_.parameters_.postProcess.enabled and
                 owner_.parameters_.postProcess.useCellVelocities);
        }
        if constexpr(radiation_imc_detail::has_member_momentum<ExtensivesT>::value)
        {
            depositMomentum = owner_.parameters_.withHydro and not owner_.parameters_.diffusionPressureGradient and not owner_.parameters_.noHydroFeedback;
        }
        const bool depositMaterialEnergy =
            !owner_.parameters_.noHydroFeedback && !owner_.parameters_.postProcess.enabled;
        const bool recordObserverEnergies =
            owner_.parameters_.postProcess.enabled && owner_.observer_ != nullptr;
        wave::GreyIMCViews<wave::WaveVec3> result = waveData_->Views(
            owner_.lightSpeed(), depositMaterialEnergy, comovingTransport,
            depositMomentum, owner_.parameters_.staticScatterers,
            owner_.parameters_.postProcess.enabled, recordObserverEnergies);
        result.weightCutoffFraction = owner_.parameters_.weightCutoffFraction;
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

    bool GreyKernelEligible() const
    {
#if defined(STORM_DEBUG) || defined(STORM_WITH_TRACING_HISTORY)
        return false;
#else
        return !owner_.parameters_.withMultigroupOpacity &&
               !owner_.parameters_.withDDMC &&
               !owner_.parameters_.withCompton &&
               !(owner_.parameters_.withHydro &&
                 owner_.parameters_.withRandomWalk) &&
               !(owner_.parameters_.postProcess.enabled &&
                 owner_.parameters_.postProcess.useCellVelocities &&
                 owner_.parameters_.withRandomWalk) &&
               !owner_.postProcessExternalSourceMode_ &&
               !owner_.postProcessForceFleckZero_ &&
               owner_.postProcessFleckZeroMask_.empty() &&
               !owner_.observer_ &&
               !owner_.polarizationEnabled();
#endif
    }

    bool WaveRandomWalkEligible() const
    {
        return owner_.parameters_.withRandomWalk &&
               this->ThermalSamplingSnapshotEligible() &&
               !owner_.parameters_.withCompton &&
               !owner_.parameters_.withHydro &&
               !(owner_.parameters_.postProcess.enabled &&
                 owner_.parameters_.postProcess.useCellVelocities) &&
               !owner_.polarizationEnabled();
    }

    // Non-owning view, valid for transport after preStep and until the next
    // preStep. Do not retain it across changes to geometry or material data.
    const wave::GreyIMCViews<PointT> &GetHostTransportViews()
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

private:
    wave::GreyIMCViews<PointT> BuildHostTransportViews()
    {
        wave::GreyIMCViews<PointT> result;
        const auto &gridData = owner_.componentGridData();
        result.grid.cellFaceOffsets = gridData.cellFaceOffsets.data();
        result.grid.cellCenters = gridData.cellCenters.data();
        result.grid.normals = gridData.normals.data();
        result.grid.facePlaneOffsets = gridData.facePlaneOffsets.data();
        result.grid.nextCellIndices = gridData.nextCellIndices.data();
        result.grid.boundaryCrossings = gridData.boundaryCrossings.data();
        result.grid.deviceBoundaryBehaviors = gridData.deviceBoundaryBehaviors.data();
        result.grid.cellCount = owner_.componentGrid().GetPointNo();
        this->SetSlabView(result.grid);
        result.absorptionOpacities = owner_.planckOpacities_.data();
        result.scatteringOpacities = owner_.scatteringOpacities_.data();
        result.fleckFactors = owner_.factorFleck_.data();
        result.cellVelocities = owner_.transportCellVelocities_.data();
        result.pendingMaterialEnergy = owner_.pendingMaterialEnergy_.data();
        result.pendingRadiationEnergy = owner_.pendingRadiationEnergy_.data();
        result.pendingMomentum = owner_.pendingMomentum_.data();
        result.ddmc = ddmcSnapshot_.View();
        if(result.ddmc.compressionClockRate == nullptr && !owner_.postProcessCompressionClockRate_.empty())
        {
            result.ddmc.compressionClockRate = owner_.postProcessCompressionClockRate_.data();
            result.ddmc.cellCount = owner_.postProcessCompressionClockRate_.size();
        }
        result.ddmc.compressionMaxDynamicalTimes = owner_.parameters_.postProcess.compressionMaxDynamicalTimes;
        result.ddmc.cellTetOffsets = gridData.tetOffsets.data();
        result.ddmc.cellTetCumVolumes = gridData.tetCumVolumes.data();
        result.ddmc.cellTetTris = gridData.tetTris.data();
        result.ddmc.cellVertices = gridData.vertices.data();
        result.ddmc.fluxRhs = owner_.ddmcFluxRhsIntegrated_.empty() ? nullptr : owner_.ddmcFluxRhsIntegrated_.data();
        result.ddmc.interfaceIncidentCount = &owner_.ddmcInterfaceIncidentCount_;
        result.ddmc.interfaceAdmittedCount = &owner_.ddmcInterfaceAdmittedCount_;
        result.ddmc.interfaceReflectedCount = &owner_.ddmcInterfaceReflectedCount_;
        result.ddmc.interfaceGuAppliedCount = &owner_.ddmcInterfaceGuAppliedCount_;
        result.ddmc.interfaceGuFallbackCount = &owner_.ddmcInterfaceGuFallbackCount_;
        result.ddmc.interfaceBypassCount = &owner_.ddmcInterfaceBypassCount_;
        result.ddmc.interfaceSplitPacketCount = &owner_.ddmcInterfaceSplitPacketCount_;
        result.ddmc.hostFallbackCount = &owner_.ddmcFallbackCount_;
        result.ddmc.externalSourceThermalizationCount = &owner_.ddmcExternalSourceThermalizationCount_;
        result.ddmc.externalSourceStayDDMCCount = &owner_.ddmcExternalSourceStayDDMCCount_;
        result.ddmc.externalSourceToIMCCount = &owner_.ddmcExternalSourceToIMCCount_;
        result.ddmc.externalSourceThermalizedEnergy = &owner_.ddmcExternalSourceThermalizedEnergy_;
        result.ddmc.externalSourceToIMCEnergy = &owner_.ddmcExternalSourceToIMCEnergy_;
        result.ddmc.advectiveLeakCount = &owner_.ddmcAdvectiveLeakCount_;
        result.ddmc.compressionCutoffCount = &owner_.ddmcCompressionCutoffCount_;
        result.ddmc.compressionLimitedStepCount = &owner_.ddmcCompressionLimitedStepCount_;
        result.ddmc.compressionMovingStepCount = &owner_.ddmcCompressionMovingStepCount_;
        result.ddmc.compressionCutoffEnergy = &owner_.ddmcCompressionCutoffEnergy_;
        result.ddmc.compressionWorkGain = &owner_.ddmcCompressionWorkGain_;
        result.ddmc.compressionWorkLoss = &owner_.ddmcCompressionWorkLoss_;
        result.energyBoundaries = owner_.energyBoundaries_.data();
        result.spectralAbsorptionScale = owner_.spectralAbsorptionScale_.data();
        result.thermalEmissionCdf = owner_.thermalEmissionCdf_.data();
        result.groupAbsorptionOpacities = owner_.groupAbsorptionOpacities_.empty() ? nullptr : owner_.groupAbsorptionOpacities_.data();
        result.thermalKT = owner_.thermalKT_.data();
        result.thermalFrequencyLaw = owner_.opacity_->GetPortableThermalFrequencyLaw();
        result.pendingGroupRadiationEnergy = (owner_.parameters_.withEgTimeAvg and not owner_.pendingGroupRadiationEnergy_.empty())?
                                                owner_.pendingGroupRadiationEnergy_.data() : nullptr;
        result.groupCount = NumGroups;
        if(owner_.parameters_.withRandomWalk and owner_.randomWalk_)
        {
            result.randomWalk.cellEligible = owner_.rwCellEligible_.data();
            result.randomWalk.cellTotalOpacity = owner_.rwCellTotalOpacity_.data();
            result.randomWalk.pgrwCells = owner_.rwCellData_.data();
            result.randomWalk.tables = owner_.randomWalk_->Tables();
            result.randomWalk.minimumParticleOpticalDepth = owner_.parameters_.rwMinParticleOpticalDepth;
            result.randomWalk.enabled = 1;
            result.randomWalk.spectralEnabled = owner_.parameters_.withMultigroupOpacity and owner_.rwCellData_.size() == result.grid.cellCount;
        }
        result.speedOfLight = owner_.lightSpeed();
        result.weightCutoffFraction = owner_.parameters_.weightCutoffFraction;
        result.depositMaterialEnergy = not owner_.parameters_.noHydroFeedback and not owner_.parameters_.postProcess.enabled;
        result.staticScatterers = owner_.parameters_.staticScatterers;
        if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
        {
            result.comovingTransport = (owner_.parameters_.withHydro and
                not owner_.parameters_.MMC and
                not owner_.parameters_.staticScatterers) or
                (owner_.parameters_.postProcess.enabled and
                 owner_.parameters_.postProcess.useCellVelocities);
        }
        if constexpr(radiation_imc_detail::has_member_momentum<ExtensivesT>::value)
        {
            result.depositMomentum = owner_.parameters_.withHydro and not owner_.parameters_.diffusionPressureGradient and not owner_.parameters_.noHydroFeedback;
        }
        result.spectralEnabled = (this->WaveIMCEligible() or(this->WaveDDMCEventEligible() and owner_.parameters_.withMultigroupOpacity))? 1 : 0;
        result.postProcessEnabled = owner_.parameters_.postProcess.enabled ? 1u : 0u;
        result.postProcessProvenance = owner_.postProcessProvenanceEnabled() ? 1u : 0u;
        return result;
    }

public:
    bool WaveIMCEligible() const
    {
#if STORM_DEBUG
        return false;
#endif
#ifdef STORM_WITH_TRACING_HISTORY
        return false;
#endif
        return owner_.parameters_.withMultigroupOpacity &&
               !owner_.parameters_.withDDMC &&
               !owner_.parameters_.withCompton &&
               !(owner_.parameters_.withHydro &&
                 owner_.parameters_.withRandomWalk) &&
               !(owner_.parameters_.postProcess.enabled &&
                 owner_.parameters_.postProcess.useCellVelocities &&
                 owner_.parameters_.withRandomWalk) &&
               !owner_.postProcessExternalSourceMode_ &&
               !owner_.postProcessForceFleckZero_ &&
               owner_.postProcessFleckZeroMask_.empty() &&
               !owner_.observer_ &&
               !owner_.polarizationEnabled();
    }

    bool WaveDDMCEligible() const
    {
#if defined(STORM_DEBUG) || defined(STORM_WITH_TRACING_HISTORY)
        return false;
#else
        return owner_.parameters_.withDDMC &&
               !owner_.parameters_.withCompton &&
               !owner_.postProcessExternalSourceMode_ &&
               !owner_.postProcessForceFleckZero_ &&
               owner_.postProcessFleckZeroMask_.empty() &&
               !owner_.observer_ &&
               !owner_.polarizationEnabled() &&
               ddmcThermalSamplingEligible_ && this->PortableSpectralEligible();
#endif
    }

    bool WaveDDMCEventEligible() const
    {
#if defined(STORM_DEBUG) || defined(STORM_WITH_TRACING_HISTORY)
        return false;
#else
        return owner_.parameters_.withDDMC &&
               !owner_.parameters_.withCompton &&
               !owner_.postProcessForceFleckZero_ &&
               owner_.postProcessFleckZeroMask_.empty() &&
               !owner_.polarizationEnabled() &&
               !(owner_.parameters_.postProcess.enabled &&
                 owner_.parameters_.postProcess.useCellVelocities &&
                 owner_.observer_) &&
               !(owner_.postProcessExternalSourceMode_ &&
                 owner_.postProcessExternalSourceGroupSpectra_ &&
                 !owner_.postProcessExternalSourceAbsorbInward_) &&
               ddmcThermalSamplingEligible_;
#endif
    }

private:
    void PrepareSlabTransport()
    {
        slabTransport_ = owner_.parameters_.withSlabTransport;
        if(!slabTransport_) return;
        if(owner_.parameters_.withHydro || owner_.parameters_.withDDMC ||
           owner_.parameters_.withCompton || owner_.parameters_.postProcess.enabled ||
           owner_.observer_ || owner_.polarizationEnabled() ||
           !(this->GreyKernelEligible() || this->WaveIMCEligible()))
        {
            throw StormError("Slab transport requires static wave IMC without DDMC, observers, or polarization");
        }
        const auto &data = owner_.componentGridData();
        // Validate the opt-in against the actual mesh, including every local
        // transverse face. Interior y/z interfaces or non-box walls cannot
        // be skipped. A zero-cell rank never launches transport.
        for(std::size_t cell = 0; cell < owner_.componentGrid().GetPointNo(); ++cell)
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

    template<typename P>
    void SetSlabView(wave::FlatGridView<P> &grid) const
    {
        grid.slabTransport = slabTransport_;
        grid.slabLowerY = slabBounds_[0];
        grid.slabUpperY = slabBounds_[1];
        grid.slabLowerZ = slabBounds_[2];
        grid.slabUpperZ = slabBounds_[3];
    }

    bool PortableSpectralEligible() const
    {
        return !owner_.parameters_.withMultigroupOpacity ||
            (owner_.opacity_->GetPortableAbsorptionLaw() != PortableAbsorptionLaw::Unsupported &&
             owner_.opacity_->GetPortableThermalFrequencyLaw() != ThermalFrequencyLaw::Unsupported);
    }

    bool ThermalSamplingSnapshotEligible() const
    {
        return not owner_.parameters_.withMultigroupOpacity or (owner_.opacity_->GetPortableThermalFrequencyLaw() != ThermalFrequencyLaw::Unsupported);
    }

    ddmc::HostSnapshot<PointT> ddmcSnapshot_;
    wave::GreyIMCViews<PointT> hostTransportViews_;
    bool hostTransportViewsValid_ = false;
    bool ddmcThermalSamplingEligible_ = true;
    bool slabTransport_ = false;
    double slabBounds_[4] = {};
    std::unique_ptr<wave::GreyIMCData> waveData_;
    bool waveTransportEnabled_ = false;
    std::size_t waveGridBuildGeneration_ = std::numeric_limits<std::size_t>::max();
};

} // namespace STORM::radiation_imc_detail

#endif // STORM_RADIATION_IMC_WAVE_TRANSPORT_HPP
