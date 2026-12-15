#ifndef STORM_WAVE_GREY_IMC_DATA_HPP
#define STORM_WAVE_GREY_IMC_DATA_HPP

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "VOLT/Host.hpp"

#include "WaveParticle.hpp"
#include "GreyIMCKernel.hpp"
#include "../types.hpp"
#include "../radiation/RandomWalk.hpp"
#include "../radiation/ddmc/DDMCTypes.hpp"

namespace STORM
{
namespace wave
{

/*! \brief The step's transport data in VOLT vectors: the grid, the material tables, the DDMC and random walk tables,
    and the tallies the wave transport adds to. Uploads replace host data (the next loop takes it where it runs);
    Views() gives the loops of storm.transport their pointers, valid until the host next touches this data. The
    pointers are used by many stages, so every stage that uses them is of storm.transport itself, never of one of its
    children (a child could run elsewhere). */
class GreyIMCData
{
public:
    template<typename PointT>
    void UploadGrid(const std::vector<std::size_t> &cellFaceOffsets,
                    const std::vector<PointT> &cellCenters,
                    const std::vector<cell_id_t> &cellIDs,
                    const std::vector<PointT> &normals,
                    const std::vector<double> &facePlaneOffsets,
                    const std::vector<cell_index_t> &nextCellIndices,
                    const std::vector<std::uint8_t> &boundaryCrossings,
                    const std::vector<std::uint8_t> &deviceBoundaryBehaviors)
    {
        const std::size_t directedFaceCount = normals.size();
        if(cellIDs.size() != cellCenters.size() or
           facePlaneOffsets.size() != directedFaceCount or nextCellIndices.size() != directedFaceCount or
           boundaryCrossings.size() != directedFaceCount or deviceBoundaryBehaviors.size() != directedFaceCount)
        {
            throw std::runtime_error("GreyIMCData::UploadGrid: directed-face table size mismatch");
        }
        Assign(this->cellFaceOffsets_, cellFaceOffsets);
        AssignPoints(this->cellCenters_, cellCenters);
        Assign(this->cellIDs_, cellIDs);
        AssignPoints(this->normals_, normals);
        Assign(this->facePlaneOffsets_, facePlaneOffsets);
        Assign(this->nextCellIndices_, nextCellIndices);
        Assign(this->boundaryCrossings_, boundaryCrossings);
        Assign(this->deviceBoundaryBehaviors_, deviceBoundaryBehaviors);
        this->cellCount_ = cellFaceOffsets.empty() ? 0 : cellFaceOffsets.size() - 1;
    }

    template<typename PointT>
    void UploadSourceTets(const std::vector<std::size_t> &tetOffsets,
                          const std::vector<double> &tetCumVolumes,
                          const std::vector<std::uint32_t> &tetTris,
                          const std::vector<PointT> &vertices)
    {
        if(tetOffsets.size() != this->cellCount_ + 1)
        {
            throw std::runtime_error("GreyIMCData::UploadSourceTets: tet offset size mismatch");
        }
        if(tetTris.size() != tetCumVolumes.size() * 3)
        {
            throw std::runtime_error("GreyIMCData::UploadSourceTets: tet triangle size mismatch");
        }
        Assign(this->sourceTetOffsets_, tetOffsets);
        Assign(this->sourceTetCumVolumes_, tetCumVolumes);
        Assign(this->sourceTetTris_, tetTris);
        AssignPoints(this->sourceVertices_, vertices);
    }

    template<typename PointT>
    void UploadHydro(const std::vector<PointT> &cellVelocities)
    {
        if(cellVelocities.size() != this->cellCount_)
        {
            throw std::runtime_error("GreyIMCData::UploadHydro: cell count mismatch");
        }
        AssignPoints(this->cellVelocities_, cellVelocities);
        this->ResetTally(Tally::Momentum, cellVelocities.size());
    }

    void DisableHydro()
    {
        this->cellVelocities_.clear();
        this->pendingMomentum_.clear();
    }

    void UploadSpectral(const std::vector<double> &energyBoundaries,
                        const std::vector<double> &absorptionScale,
                        const std::vector<double> &thermalEmissionCdf,
                        const std::vector<double> &groupAbsorption = {},
                        const std::vector<double> &thermalKT = {},
                        ThermalFrequencyLaw thermalLaw = ThermalFrequencyLaw::LinearInGroup)
    {
        if(absorptionScale.size() != this->cellCount_)
        {
            throw std::runtime_error("GreyIMCData::UploadSpectral: cell count mismatch");
        }
        const std::size_t groupCount = energyBoundaries.empty() ? 0 : energyBoundaries.size() - 1;
        if(thermalEmissionCdf.size() != this->cellCount_ * (groupCount + 1))
        {
            throw std::runtime_error("GreyIMCData::UploadSpectral: CDF size mismatch");
        }
        if((!groupAbsorption.empty() && groupAbsorption.size() != this->cellCount_ * groupCount) ||
           (!thermalKT.empty() && thermalKT.size() != this->cellCount_))
            throw std::runtime_error("GreyIMCData::UploadSpectral: spectral snapshot size mismatch");
        Assign(this->groupAbsorptionOpacities_, groupAbsorption);
        Assign(this->thermalKT_, thermalKT);
        this->thermalFrequencyLaw_ = thermalLaw;
        Assign(this->energyBoundaries_, energyBoundaries);
        Assign(this->spectralAbsorptionScale_, absorptionScale);
        Assign(this->thermalEmissionCdf_, thermalEmissionCdf);
        this->groupCount_ = groupCount;
        this->spectralEnabled_ = true;
        this->ResetTally(Tally::GroupRadiation, this->cellCount_ * this->groupCount_);
    }

    void DisableSpectral()
    {
        this->spectralEnabled_ = false;
        this->groupCount_ = 0;
        this->energyBoundaries_.clear();
        this->spectralAbsorptionScale_.clear();
        this->thermalEmissionCdf_.clear();
        this->groupAbsorptionOpacities_.clear();
        this->thermalKT_.clear();
        this->pendingGroupRadiationEnergy_.clear();
    }

    //! \brief Zeroes the census energy tallies (per cell, and per cell and group with spectral transport)
    void ResetCensusTallies()
    {
        this->ResetTally(Tally::Census, this->cellCount_);
        this->ResetTally(Tally::GroupCensus, this->spectralEnabled_ ? this->cellCount_ * this->groupCount_ : 0);
    }

    void CopyCensusTallies(std::vector<double> &radiationEnergy, std::vector<double> &groupRadiationEnergy) const
    {
        radiationEnergy = this->censusRadiationEnergy_.to_std();
        groupRadiationEnergy = this->censusGroupRadiationEnergy_.to_std();
    }

    template<typename PointT>
    void UploadDDMC(const ddmc::HostSnapshot<PointT> &snapshot)
    {
        if(snapshot.cellEligible.size() != this->cellCount_)
        {
            throw std::runtime_error("GreyIMCData::UploadDDMC: cell count mismatch");
        }
        Assign(this->ddmcCellEligible_, snapshot.cellEligible);
        Assign(this->ddmcSigmaEnergyAbs_, snapshot.sigmaEnergyAbs);
        Assign(this->ddmcTotalLeakRate_, snapshot.totalLeakRate);
        Assign(this->ddmcGamma_, snapshot.gamma);
        Assign(this->ddmcVelocityDivergence_, snapshot.velocityDivergence);
        Assign(this->ddmcCompressionClockRate_, snapshot.compressionClockRate);
        Assign(this->ddmcCellTemperature_, snapshot.cellTemperature);
        Assign(this->ddmcExternalSourceTemperature_, snapshot.externalSourceTemperature);
        Assign(this->ddmcGroupCutoff_, snapshot.groupCutoff);
        Assign(this->ddmcCellIDs_, snapshot.cellIDs);
        Assign(this->ddmcLeakOffsets_, snapshot.leakOffsets);
        Assign(this->ddmcLeakRates_, snapshot.leakRates);
        Assign(this->ddmcLeakDDMCRates_, snapshot.ddmcLeakRates);
        Assign(this->ddmcLeakAdvectiveRates_, snapshot.advectiveLeakRates);
        Assign(this->ddmcNextCellIndices_, snapshot.nextCellIndices);
        Assign(this->ddmcFaceKinds_, snapshot.faceKinds);
        Assign(this->ddmcTargetEligible_, snapshot.targetDDMCEligible);
        Assign(this->ddmcTargetGroupCutoff_, snapshot.targetGroupCutoff);
        AssignPoints(this->ddmcOutwardNormals_, snapshot.outwardNormals);
        AssignPoints(this->ddmcFaceCenters_, snapshot.faceCenters);
        Assign(this->ddmcInterfaceTargetEligible_, snapshot.interfaceTargetEligible);
        Assign(this->ddmcInterfaceTargetSigmaDiffusion_, snapshot.interfaceTargetSigmaDiffusion);
        Assign(this->ddmcInterfaceTargetSingleScatterAlbedo_, snapshot.interfaceTargetSingleScatterAlbedo);
        Assign(this->ddmcInterfaceTargetDistance_, snapshot.interfaceTargetDistance);
        Assign(this->ddmcInterfaceTargetGroupCutoff_, snapshot.interfaceTargetGroupCutoff);
        Assign(this->ddmcInterfaceTargetCellID_, snapshot.interfaceTargetCellID);
        AssignPoints(this->ddmcInterfaceNormals_, snapshot.interfaceNormals);
        AssignPoints(this->ddmcInterfaceFaceCenters_, snapshot.interfaceFaceCenters);
        AssignPoints(this->ddmcInterfaceFaceVelocities_, snapshot.interfaceFaceVelocities);
        AssignPoints(this->ddmcInterfaceTargetVelocities_, snapshot.interfaceTargetVelocities);
        const ddmc::WollaegerKernelView wollaeger =
            snapshot.movingInterfaceCorrection ? ddmc::GetKernelTable().View() : ddmc::WollaegerKernelView{};
        this->ddmcWollaegerMu_.assign(wollaeger.mu, wollaeger.mu + wollaeger.size);
        this->ddmcWollaegerScaledKernel_.assign(wollaeger.scaledKernel, wollaeger.scaledKernel + wollaeger.size);
        this->ResetTally(Tally::DDMCFlux, snapshot.fluxRhs.size());
        this->ddmcCounts_.assign(DDMCCountNumber, 0);
        this->ddmcEnergies_.assign(DDMCEnergyNumber, 0.0);
        this->ddmcPgrwEnabled_ = snapshot.pgrwEnabled;
        this->ddmcMovingInterfaceCorrection_ = snapshot.movingInterfaceCorrection;
        this->ddmcExternalSourceAbsorbInward_ = snapshot.externalSourceAbsorbInward;
        this->ddmcCompressionMaxDynamicalTimes_ = snapshot.compressionMaxDynamicalTimes;
        this->ddmcMaximumInterfaceVelocityOverC_ = snapshot.maximumInterfaceVelocityOverC;
        this->ddmcInterfaceTargetWeightRatio_ = snapshot.interfaceTargetWeightRatio;
        this->ddmcMaximumInterfaceSplits_ = snapshot.maximumInterfaceSplits;
        this->ddmcMaximumMovingInterfaceWeightCorrection_ = snapshot.maximumMovingInterfaceWeightCorrection;
        this->ddmcEnabled_ = true;
    }

    void DisableDDMC()
    {
        this->ddmcEnabled_ = false;
        this->ddmcPgrwEnabled_ = false;
        this->ddmcMovingInterfaceCorrection_ = false;
        this->ddmcExternalSourceAbsorbInward_ = false;
        this->ddmcCompressionMaxDynamicalTimes_ = std::numeric_limits<double>::infinity();
        this->ddmcCompressionClockRate_.clear();
        this->ddmcExternalSourceTemperature_.clear();
        this->ddmcLeakAdvectiveRates_.clear();
        this->ddmcFluxRhs_.clear();
        this->ddmcCounts_.assign(DDMCCountNumber, 0);
        this->ddmcEnergies_.assign(DDMCEnergyNumber, 0.0);
    }

    void UploadPostProcessWindow(const double scalarWindow,
                                 const std::vector<double> &importance,
                                 const std::size_t maxCopies,
                                 const bool groupActive,
                                 const std::vector<double> &groupMaxWeight,
                                 const double minMaxWeight,
                                 const double importanceFloor,
                                 const bool provenance,
                                 const bool shadowValid,
                                 const std::vector<double> &shadowMaxWeight,
                                 const double shadowMinMaxWeight,
                                 const std::size_t groupCount)
    {
        this->postProcessScalarWindow_ = scalarWindow;
        Assign(this->postProcessImportance_, importance);
        this->postProcessMaxCopies_ = maxCopies;
        this->postProcessGroupActive_ = groupActive;
        Assign(this->postProcessGroupMaxWeight_, groupMaxWeight);
        this->postProcessMinMaxWeight_ = minMaxWeight;
        this->postProcessImportanceFloor_ = importanceFloor;
        this->postProcessProvenance_ = provenance;
        this->postProcessShadowValid_ = shadowValid;
        Assign(this->postProcessShadowMaxWeight_, shadowMaxWeight);
        this->postProcessShadowMinMaxWeight_ = shadowMinMaxWeight;
        this->postProcessSkippedCounts_.assign(2, 0);
        this->postProcessGroupSkippedCounts_.assign((groupActive || provenance) ? groupCount : 0, 0);
    }

    void DisablePostProcessWindow()
    {
        this->postProcessScalarWindow_ = 0.0;
        this->postProcessImportance_.clear();
        this->postProcessMaxCopies_ = 1;
        this->postProcessGroupActive_ = false;
        this->postProcessGroupMaxWeight_.clear();
        this->postProcessMinMaxWeight_ = 0.0;
        this->postProcessImportanceFloor_ = 0.0;
        this->postProcessProvenance_ = false;
        this->postProcessShadowValid_ = false;
        this->postProcessShadowMaxWeight_.clear();
        this->postProcessShadowMinMaxWeight_ = 0.0;
        this->postProcessSkippedCounts_.assign(2, 0);
        this->postProcessGroupSkippedCounts_.clear();
    }

    //! \brief The material tables, packed [absorption | scattering | fleck], and zeroed energy tallies
    void UploadTables(const std::vector<double> &absorptionOpacities,
                      const std::vector<double> &scatteringOpacities,
                      const std::vector<double> &fleckFactors)
    {
        const std::size_t n = absorptionOpacities.size();
        if(scatteringOpacities.size() != n || fleckFactors.size() != n)
        {
            throw std::runtime_error("GreyIMCData::UploadTables: table size mismatch");
        }
        if(this->cellCount_ != 0 && this->cellCount_ != n)
        {
            throw std::runtime_error("GreyIMCData::UploadTables: cell count mismatch");
        }
        this->cellCount_ = n;
        this->cellTables_.clear();
        this->cellTables_.reserve(3 * n);
        this->cellTables_.append(absorptionOpacities.begin(), absorptionOpacities.end());
        this->cellTables_.append(scatteringOpacities.begin(), scatteringOpacities.end());
        this->cellTables_.append(fleckFactors.begin(), fleckFactors.end());
        this->ResetTally(Tally::Material, n);
        this->ResetTally(Tally::Radiation, n);
    }

    void UploadRandomWalk(const std::vector<std::uint8_t> &cellEligible,
                          const std::vector<double> &cellTotalOpacity,
                          const std::vector<PGRWCellData> &pgrwCellData,
                          const RandomWalk &randomWalk,
                          const double minimumParticleOpticalDepth)
    {
        if(cellEligible.size() != this->cellCount_ || cellTotalOpacity.size() != this->cellCount_ ||
           (!pgrwCellData.empty() && pgrwCellData.size() != this->cellCount_))
        {
            throw std::runtime_error("GreyIMCData::UploadRandomWalk: cell table size mismatch");
        }
        Assign(this->randomWalkEligible_, cellEligible);
        Assign(this->randomWalkTotalOpacity_, cellTotalOpacity);
        Assign(this->randomWalkPGRWCells_, pgrwCellData);
        Assign(this->randomWalkTau_, randomWalk.GetTauTable());
        Assign(this->randomWalkSurvival_, randomWalk.GetSurvivalTable());
        Assign(this->randomWalkRadius_, randomWalk.GetRadiusTable());
        this->randomWalkMinimumTau_ = RandomWalk::GetMinimumTau();
        this->randomWalkMaximumTau_ = RandomWalk::GetMaximumTau();
        this->randomWalkRadiusTableSize_ = RandomWalk::GetRadiusTableSize();
        this->randomWalkMinimumParticleOpticalDepth_ = minimumParticleOpticalDepth;
        this->randomWalkEnabled_ = true;
        this->randomWalkSteps_.assign(1, 0);
    }

    void DisableRandomWalk()
    {
        this->randomWalkEnabled_ = false;
        this->randomWalkPGRWCells_.clear();
        this->randomWalkSteps_.assign(1, 0);
    }

    /*! \brief The transport views, where the loops of storm.transport run. Valid until the host next touches this
        data (an upload, a reset, or reading the tallies). */
    GreyIMCViews<WaveVec3> Views(double speedOfLight, bool depositMaterialEnergy, bool comovingTransport,
                                 bool depositMomentum, bool staticScatterers,
                                 bool postProcessEnabled = false, bool recordObserverEnergies = false);

    //! \brief Adds the step's tallies and counters to the host's
    template<typename PointT>
    void AddTallies(std::vector<double> &materialEnergy,
                    std::vector<double> &radiationEnergy,
                    std::vector<double> &groupRadiationEnergy,
                    std::vector<PointT> &momentum,
                    std::vector<PointT> &ddmcFluxRhs,
                    std::size_t &randomWalkSteps,
                    std::size_t &ddmcSteps,
                    std::size_t &ddmcLeaks,
                    std::size_t &ddmcResidentLeaks,
                    std::size_t &ddmcTransportLeaks,
                    std::size_t &ddmcRemoteResidentLeaks,
                    std::size_t &ddmcCensus) const
    {
        const VOLT::vector<double> &material = this->pendingMaterialEnergy_;
        const VOLT::vector<double> &radiation = this->pendingRadiationEnergy_;
        const VOLT::vector<double> &group = this->pendingGroupRadiationEnergy_;
        const VOLT::vector<WaveVec3> &pendingMomentum = this->pendingMomentum_;
        const VOLT::vector<WaveVec3> &flux = this->ddmcFluxRhs_;
        for(std::size_t i = 0; i < this->cellCount_; i++)
        {
            materialEnergy[i] += material[i];
            radiationEnergy[i] += radiation[i];
            if((i + 1) * this->groupCount_ <= groupRadiationEnergy.size() and (i + 1) * this->groupCount_ <= group.size())
            {
                for(std::size_t g = 0; g < this->groupCount_; g++)
                {
                    groupRadiationEnergy[i * this->groupCount_ + g] += group[i * this->groupCount_ + g];
                }
            }
            if(i < momentum.size() and i < pendingMomentum.size())
            {
                momentum[i].x += pendingMomentum[i].x;
                momentum[i].y += pendingMomentum[i].y;
                momentum[i].z += pendingMomentum[i].z;
            }
            if(i < ddmcFluxRhs.size() and i < flux.size())
            {
                ddmcFluxRhs[i].x += flux[i].x;
                ddmcFluxRhs[i].y += flux[i].y;
                ddmcFluxRhs[i].z += flux[i].z;
            }
        }
        randomWalkSteps += this->Count(this->randomWalkSteps_, 0);
        ddmcSteps += this->Count(this->ddmcCounts_, Steps);
        ddmcLeaks += this->Count(this->ddmcCounts_, Leaks);
        ddmcResidentLeaks += this->Count(this->ddmcCounts_, ResidentLeaks);
        ddmcTransportLeaks += this->Count(this->ddmcCounts_, TransportLeaks);
        ddmcRemoteResidentLeaks += this->Count(this->ddmcCounts_, RemoteResidentLeaks);
        ddmcCensus += this->Count(this->ddmcCounts_, Census);
    }

    void AddDDMCDiagnostics(std::size_t &interfaceIncident,
                            std::size_t &interfaceAdmitted,
                            std::size_t &interfaceReflected,
                            std::size_t &interfaceGuApplied,
                            std::size_t &interfaceGuFallback,
                            std::size_t &interfaceBypass,
                            std::size_t &interfaceSplitPackets,
                            std::size_t &fallbackCount,
                            std::size_t &externalSourceThermalization,
                            std::size_t &externalSourceStayDDMC,
                            std::size_t &externalSourceToIMC,
                            double &externalSourceThermalizedEnergy,
                            double &externalSourceToIMCEnergy) const
    {
        interfaceIncident += this->Count(this->ddmcCounts_, InterfaceIncident);
        interfaceAdmitted += this->Count(this->ddmcCounts_, InterfaceAdmitted);
        interfaceReflected += this->Count(this->ddmcCounts_, InterfaceReflected);
        interfaceGuApplied += this->Count(this->ddmcCounts_, InterfaceGuApplied);
        interfaceGuFallback += this->Count(this->ddmcCounts_, InterfaceGuFallback);
        interfaceBypass += this->Count(this->ddmcCounts_, InterfaceBypass);
        interfaceSplitPackets += this->Count(this->ddmcCounts_, InterfaceSplitPackets);
        fallbackCount += this->Count(this->ddmcCounts_, HostFallbacks);
        externalSourceThermalization += this->Count(this->ddmcCounts_, ExternalSourceThermalization);
        externalSourceStayDDMC += this->Count(this->ddmcCounts_, ExternalSourceStayDDMC);
        externalSourceToIMC += this->Count(this->ddmcCounts_, ExternalSourceToIMC);
        externalSourceThermalizedEnergy += this->Count(this->ddmcEnergies_, ExternalSourceThermalizedEnergy);
        externalSourceToIMCEnergy += this->Count(this->ddmcEnergies_, ExternalSourceToIMCEnergy);
    }

    void AddDDMCExtraDiagnostics(std::size_t &advectiveLeaks,
                                 std::size_t &upscatter,
                                 std::size_t &compressionCutoffs,
                                 std::size_t &compressionLimitedSteps,
                                 std::size_t &compressionMovingSteps,
                                 double &compressionCutoffEnergy,
                                 double &compressionWorkGain,
                                 double &compressionWorkLoss) const
    {
        advectiveLeaks += this->Count(this->ddmcCounts_, AdvectiveLeaks);
        upscatter += this->Count(this->ddmcCounts_, Upscatter);
        compressionCutoffs += this->Count(this->ddmcCounts_, CompressionCutoffs);
        compressionLimitedSteps += this->Count(this->ddmcCounts_, CompressionLimitedSteps);
        compressionMovingSteps += this->Count(this->ddmcCounts_, CompressionMovingSteps);
        compressionCutoffEnergy += this->Count(this->ddmcEnergies_, CompressionCutoffEnergy);
        compressionWorkGain += this->Count(this->ddmcEnergies_, CompressionWorkGain);
        compressionWorkLoss += this->Count(this->ddmcEnergies_, CompressionWorkLoss);
    }

    void AddObserverDDMCEnergies(double &absorbedEnergy,
                                 double &timedOutEnergy,
                                 double &cutoffEnergy,
                                 double &compressionWork,
                                 double *coreSinkEnergy = nullptr) const
    {
        absorbedEnergy += this->Count(this->ddmcEnergies_, ObserverAbsorbedEnergy);
        timedOutEnergy += this->Count(this->ddmcEnergies_, ObserverTimedOutEnergy);
        cutoffEnergy += this->Count(this->ddmcEnergies_, ObserverCutoffEnergy);
        compressionWork += this->Count(this->ddmcEnergies_, ObserverCompressionWork);
        if(coreSinkEnergy != nullptr)
        {
            *coreSinkEnergy += this->Count(this->ddmcEnergies_, ObserverCoreSinkEnergy);
        }
    }

    void AddPostProcessSplitSkipped(std::size_t &skippedResident,
                                    std::size_t &skippedNoImportance,
                                    std::size_t *groupSkippedNoImportance,
                                    const std::size_t groupCount) const
    {
        skippedResident += this->Count(this->postProcessSkippedCounts_, 0);
        skippedNoImportance += this->Count(this->postProcessSkippedCounts_, 1);
        if(groupSkippedNoImportance != nullptr)
        {
            const VOLT::vector<std::size_t> &groupCounts = this->postProcessGroupSkippedCounts_;
            const std::size_t n = groupCount < groupCounts.size() ? groupCount : groupCounts.size();
            for(std::size_t g = 0; g < n; ++g)
            {
                groupSkippedNoImportance[g] += groupCounts[g];
            }
        }
    }

private:
    // The DDMC counters, one element each of ddmcCounts_
    enum DDMCCount : std::size_t
    {
        Steps, Leaks, ResidentLeaks, TransportLeaks, RemoteResidentLeaks, AdvectiveLeaks,
        Census, Upscatter, CompressionCutoffs, CompressionLimitedSteps, CompressionMovingSteps,
        InterfaceIncident, InterfaceAdmitted, InterfaceReflected, InterfaceGuApplied,
        InterfaceGuFallback, InterfaceBypass, InterfaceSplitPackets, HostFallbacks,
        ExternalSourceThermalization, ExternalSourceStayDDMC, ExternalSourceToIMC,
        DDMCCountNumber
    };
    enum DDMCEnergy : std::size_t
    {
        ExternalSourceThermalizedEnergy, ExternalSourceToIMCEnergy,
        CompressionCutoffEnergy, CompressionWorkGain, CompressionWorkLoss,
        ObserverAbsorbedEnergy, ObserverTimedOutEnergy, ObserverCutoffEnergy,
        ObserverCompressionWork, ObserverCoreSinkEnergy, DDMCEnergyNumber
    };
    // The tallies the transport adds to, zeroed where the loops run (Tally::Census zeroes the per-cell census)
    enum class Tally
    {
        Material, Radiation, Momentum, GroupRadiation, Census, GroupCensus, DDMCFlux
    };

    //! \brief Resizes the tally to `size` zeroes
    void ResetTally(Tally tally, std::size_t size);

    template<typename T>
    static T Count(const VOLT::vector<T> &counts, std::size_t index)
    {
        return index < counts.size() ? counts[index] : T();
    }

    template<typename T>
    static void Assign(VOLT::vector<T> &destination, const std::vector<T> &source)
    {
        destination.assign(source.begin(), source.end());
    }

    template<typename PointT>
    static void AssignPoints(VOLT::vector<WaveVec3> &destination, const std::vector<PointT> &source)
    {
        destination.resize(source.size(), VOLT::uninitialized);
        VOLT::vector<WaveVec3> &points = destination;
        for(std::size_t i = 0; i < source.size(); ++i)
            points[i] = WaveVec3(source[i].x, source[i].y, source[i].z);
    }

    VOLT::vector<std::size_t> cellFaceOffsets_;
    VOLT::vector<WaveVec3> cellCenters_;
    VOLT::vector<cell_id_t> cellIDs_;
    VOLT::vector<WaveVec3> normals_;
    VOLT::vector<double> facePlaneOffsets_;
    VOLT::vector<cell_index_t> nextCellIndices_;
    VOLT::vector<std::uint8_t> boundaryCrossings_;
    VOLT::vector<std::uint8_t> deviceBoundaryBehaviors_;
    VOLT::vector<std::size_t> sourceTetOffsets_;
    VOLT::vector<double> sourceTetCumVolumes_;
    VOLT::vector<std::uint32_t> sourceTetTris_;
    VOLT::vector<WaveVec3> sourceVertices_;
    VOLT::vector<double> cellTables_; // [absorption | scattering | fleck], each of length cellCount_
    VOLT::vector<WaveVec3> cellVelocities_;
    VOLT::vector<double> pendingMaterialEnergy_;
    VOLT::vector<double> pendingRadiationEnergy_;
    VOLT::vector<WaveVec3> pendingMomentum_;
    VOLT::vector<double> pendingGroupRadiationEnergy_;
    VOLT::vector<double> censusRadiationEnergy_;
    VOLT::vector<double> censusGroupRadiationEnergy_;
    VOLT::vector<double> energyBoundaries_;
    VOLT::vector<double> spectralAbsorptionScale_;
    VOLT::vector<double> thermalEmissionCdf_;
    VOLT::vector<double> groupAbsorptionOpacities_;
    VOLT::vector<double> thermalKT_;
    ThermalFrequencyLaw thermalFrequencyLaw_ = ThermalFrequencyLaw::LinearInGroup;
    VOLT::vector<std::uint8_t> ddmcCellEligible_;
    VOLT::vector<double> ddmcSigmaEnergyAbs_;
    VOLT::vector<double> ddmcTotalLeakRate_;
    VOLT::vector<double> ddmcGamma_;
    VOLT::vector<double> ddmcVelocityDivergence_;
    VOLT::vector<double> ddmcCompressionClockRate_;
    VOLT::vector<double> ddmcCellTemperature_;
    VOLT::vector<double> ddmcExternalSourceTemperature_;
    VOLT::vector<std::size_t> ddmcGroupCutoff_;
    VOLT::vector<cell_id_t> ddmcCellIDs_;
    VOLT::vector<std::size_t> ddmcLeakOffsets_;
    VOLT::vector<double> ddmcLeakRates_;
    VOLT::vector<double> ddmcLeakDDMCRates_;
    VOLT::vector<double> ddmcLeakAdvectiveRates_;
    VOLT::vector<cell_index_t> ddmcNextCellIndices_;
    VOLT::vector<std::uint8_t> ddmcFaceKinds_;
    VOLT::vector<std::uint8_t> ddmcTargetEligible_;
    VOLT::vector<std::size_t> ddmcTargetGroupCutoff_;
    VOLT::vector<WaveVec3> ddmcOutwardNormals_;
    VOLT::vector<WaveVec3> ddmcFaceCenters_;
    VOLT::vector<std::uint8_t> ddmcInterfaceTargetEligible_;
    VOLT::vector<double> ddmcInterfaceTargetSigmaDiffusion_;
    VOLT::vector<double> ddmcInterfaceTargetSingleScatterAlbedo_;
    VOLT::vector<double> ddmcInterfaceTargetDistance_;
    VOLT::vector<std::size_t> ddmcInterfaceTargetGroupCutoff_;
    VOLT::vector<cell_id_t> ddmcInterfaceTargetCellID_;
    VOLT::vector<WaveVec3> ddmcInterfaceNormals_;
    VOLT::vector<WaveVec3> ddmcInterfaceFaceCenters_;
    VOLT::vector<WaveVec3> ddmcInterfaceFaceVelocities_;
    VOLT::vector<WaveVec3> ddmcInterfaceTargetVelocities_;
    VOLT::vector<double> ddmcWollaegerMu_;
    VOLT::vector<double> ddmcWollaegerScaledKernel_;
    VOLT::vector<WaveVec3> ddmcFluxRhs_;
    VOLT::vector<std::size_t> ddmcCounts_ = VOLT::vector<std::size_t>(DDMCCountNumber, 0);
    VOLT::vector<double> ddmcEnergies_ = VOLT::vector<double>(DDMCEnergyNumber, 0.0);
    VOLT::vector<std::uint8_t> randomWalkEligible_;
    VOLT::vector<double> randomWalkTotalOpacity_;
    VOLT::vector<PGRWCellData> randomWalkPGRWCells_;
    VOLT::vector<double> randomWalkTau_;
    VOLT::vector<double> randomWalkSurvival_;
    VOLT::vector<double> randomWalkRadius_;
    VOLT::vector<std::size_t> randomWalkSteps_ = VOLT::vector<std::size_t>(1, 0);
    double randomWalkMinimumTau_ = 0.0;
    double randomWalkMaximumTau_ = 0.0;
    double randomWalkMinimumParticleOpticalDepth_ = 0.0;
    std::size_t randomWalkRadiusTableSize_ = 0;
    bool randomWalkEnabled_ = false;
    bool spectralEnabled_ = false;
    bool ddmcEnabled_ = false;
    bool ddmcPgrwEnabled_ = false;
    bool ddmcMovingInterfaceCorrection_ = false;
    bool ddmcExternalSourceAbsorbInward_ = false;
    VOLT::vector<double> postProcessImportance_;
    VOLT::vector<double> postProcessGroupMaxWeight_;
    VOLT::vector<double> postProcessShadowMaxWeight_;
    VOLT::vector<std::size_t> postProcessSkippedCounts_ = VOLT::vector<std::size_t>(2, 0);
    VOLT::vector<std::size_t> postProcessGroupSkippedCounts_;
    double postProcessScalarWindow_ = 0.0;
    double postProcessMinMaxWeight_ = 0.0;
    double postProcessImportanceFloor_ = 0.0;
    double postProcessShadowMinMaxWeight_ = 0.0;
    std::size_t postProcessMaxCopies_ = 1;
    bool postProcessGroupActive_ = false;
    bool postProcessProvenance_ = false;
    bool postProcessShadowValid_ = false;
    double ddmcCompressionMaxDynamicalTimes_ = std::numeric_limits<double>::infinity();
    double ddmcMaximumInterfaceVelocityOverC_ = 0.0;
    double ddmcInterfaceTargetWeightRatio_ = 0.0;
    double ddmcMaximumMovingInterfaceWeightCorrection_ = 0.0;
    std::size_t ddmcMaximumInterfaceSplits_ = 1;
    std::size_t groupCount_ = 0;
    std::size_t cellCount_ = 0;
};

} // namespace wave
} // namespace STORM

#endif // STORM_WAVE_GREY_IMC_DATA_HPP
