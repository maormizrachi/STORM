#ifndef STORM_RADIATION_DDMCENGINE_HPP
#define STORM_RADIATION_DDMCENGINE_HPP

#include "../DirectionSampling.hpp"
#include "../imc/IMCComponentBase.hpp"
#include "DDMCComptonStep.hpp"

namespace STORM::radiation_imc_detail {

template<typename ObsProcT, typename CellT, typename SourceT, typename ParticleT, typename = void>
struct has_external_source_reflection_frequency : std::false_type {};

template<typename ObsProcT, typename CellT, typename SourceT, typename ParticleT>
struct has_external_source_reflection_frequency<
    ObsProcT, CellT, SourceT, ParticleT,
    std::void_t<decltype(std::declval<ObsProcT &>().samplePostProcessExternalSourceReflectionFrequency(
        std::declval<const CellT &>(), std::declval<const SourceT &>(), std::declval<ParticleT &>()))>>
    : std::true_type {};

template<typename Owner>
class DDMCEngine final : public IMCComponentBase<Owner>
{
    using Base = IMCComponentBase<Owner>;
    using Base::owner_;
    using typename Base::PointT;
    using typename Base::GridT;
    using typename Base::CellT;
    using typename Base::ExtensivesT;
    using typename Base::EOST;
    using typename Base::OpacityT;
    using typename Base::TraitsT;
    using typename Base::PositionSamplerT;
    using typename Base::Parameters;
    using typename Base::MCParticle;
    using typename Base::Functionality;
    using typename Base::BoundaryCond;
    using typename Base::PositionDecomposition;
    using typename Base::GroupArray;
    using typename Base::GroupBoundaries;
    using typename Base::GroupCdf;
    using typename Base::GroupMatrix;
    using typename Base::GroupCdfMatrix;
    using typename Base::ComptonCellData;
    using typename Base::Observer;
    using typename Base::DDMCCellData;
    using typename Base::DDMCFaceLeak;
    using typename Base::SourceAllocationSummary;
    using typename Base::GroupSamplingDiagnostics;
    using typename Base::PostProcessExternalSource;
    using typename Base::ComptonProjectionResult;
    using typename Base::ComptonCorrectionResult;
    using typename Base::ComptonCorrectionFailure;
    using Base::NumGroups;

public:
    explicit DDMCEngine(Owner &owner) : Base(owner)
    {}

    // DDMC residents are carried in the comoving frame of their cell.
    bool comovingFrameActive() const
    {
        if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
        {
            return (owner_.parameters_.withHydro && !owner_.parameters_.MMC &&
                    !owner_.parameters_.staticScatterers) ||
                   (owner_.parameters_.postProcess.enabled &&
                    owner_.parameters_.postProcess.useCellVelocities);
        }
        return false;
    }

    // div(v E0): packets keep lab positions on a mesh frozen during transport,
    // so the gas carries DDMC radiation only through these upwind leaks.
    bool advectionActive() const
    {
        return owner_.parameters_.ddmcAdvection && comovingFrameActive();
    }

    // Gas velocity across a face along `normal`, the mean of the two cells'.
    // The velocity divergence and the advection leaks share it, so that the
    // leak rates out of a cell minus those into it sum to its divergence.
    double faceNormalVelocity(std::size_t cellIndex, std::size_t nextCellIndex, const PointT &normal) const
    {
        if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
        {
            return 0.5 * ScalarProd(
                owner_.cells_[cellIndex].velocity + owner_.ddmcPointVelocity_[nextCellIndex], normal);
        }
        else
        {
            (void) cellIndex;
            (void) nextCellIndex;
            (void) normal;
            return 0.0;
        }
    }

    double effectiveElectronTemperature(std::size_t cellIndex, const CellT &cell) const
    {
        if(cellIndex < owner_.postProcessEffectiveElectronTemperatures_.size())
        {
            double const tEff = owner_.postProcessEffectiveElectronTemperatures_[cellIndex];
            if(tEff > 0.0 && std::isfinite(tEff))
            {
                return tEff;
            }
        }
        return cell.temperature;
    }

    double computeDDMCFaceDiffusionCoefficient(
        const CellT &cell,
        double faceTemperature,
        std::size_t groupCutoff,
        std::size_t cellIndex = std::numeric_limits<std::size_t>::max()) const
    {
        if(!(faceTemperature > 0.0) || !std::isfinite(faceTemperature))
        {
            return 0.0;
        }

        if constexpr(NumGroups == 1)
        {
            const double sigmaTotal = owner_.opacity_->CalcPlanckOpacityAtTemperature(cell, faceTemperature) +
                                        owner_.opacity_->CalcScatteringOpacityAtTemperature(cell, faceTemperature);
            return (sigmaTotal > 0.0 and std::isfinite(sigmaTotal))? owner_.lightSpeed() / (3.0 * sigmaTotal) : 0.0;
        }
        else
        {
            const GroupArray energyCenters = owner_.opacity_->getEnergyCenters(owner_.energyBoundaries_);
            const std::size_t cutoff = std::min(groupCutoff, NumGroups);
            const double kT = units::k_boltz * faceTemperature;
            bool const useComptonScat = owner_.parameters_.withCompton &&
                cellIndex < owner_.comptonData_.size() &&
                owner_.comptonData_[cellIndex].active;
            if(owner_.parameters_.withCompton && !useComptonScat)
            {
                return 0.0;
            }
            double totalBandMass = 0.0;
            double weightedInverseOpacity = 0.0;
            for(std::size_t group = 0; group < cutoff; ++group)
            {
                const double absorption = owner_.opacity_->CalcAbsorptionOpacityAtTemperature(cell, energyCenters[group], faceTemperature);
                const double scattering = useComptonScat
                    ? std::max(0.0, owner_.comptonData_[cellIndex].comptonOutRate[group] +
                                    owner_.comptonData_[cellIndex].comptonInGroupRate[group])
                    : owner_.opacity_->CalcScatteringOpacityAtTemperature(cell, energyCenters[group], faceTemperature);
                const double sigmaTotal = absorption + scattering;
                const double bandMass = ddmc::PlanckBandMass(owner_.energyBoundaries_, kT, group, group + 1);
                if(!(sigmaTotal > 0.0) or not std::isfinite(sigmaTotal) or not (bandMass >= 0.0) or not std::isfinite(bandMass))
                {
                    return 0.0;
                }
                totalBandMass += bandMass;
                weightedInverseOpacity += bandMass / sigmaTotal;
            }
            return (totalBandMass > 0.0 and weightedInverseOpacity > 0.0)? (owner_.lightSpeed() / 3.0) * weightedInverseOpacity / totalBandMass : 0.0;
        }
    }

    // Populates owner_.postProcessCompressionClockRate_ for all local cells so
    // the frozen-flow dynamical-time clock runs identically with or without
    // DDMC. When DDMC is enabled, reuses the exact rates already computed by
    // precomputeDDMCData().
    void precomputePostProcessCompressionClockRates()
    {
        std::size_t const Ncells = owner_.componentGrid().GetPointNo();
        if(!owner_.parameters_.postProcess.enabled || !owner_.parameters_.postProcess.useCellVelocities)
        {
            owner_.postProcessCompressionClockRate_.clear();
            return;
        }
        owner_.postProcessCompressionClockRate_.assign(Ncells, 0.0);
        if(owner_.parameters_.withDDMC && owner_.ddmcCellData_.size() == Ncells)
        {
            for(std::size_t i = 0; i < Ncells; ++i)
            {
                owner_.postProcessCompressionClockRate_[i] = owner_.ddmcCellData_[i].compressionClockRate;
            }
            return;
        }
        if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
        {
            std::size_t const pointCount = std::max(
                owner_.componentGrid().GetTotalPointNumber(),
                owner_.componentGrid().getMeshPoints().size());
            std::vector<PointT> pointVelocity(pointCount, PointT{});
            for(std::size_t i = 0; i < Ncells; ++i)
            {
                pointVelocity[i] = owner_.cells_[i].velocity;
            }
        #ifdef STORM_WITH_MPI
            STORM::MPI_exchange_data(owner_.componentGrid(), pointVelocity, true);
        #endif
            auto const &clockCenter = owner_.parameters_.postProcess.compressionCenter;
            PointT const compressionCenter(clockCenter[0], clockCenter[1], clockCenter[2]);
            for(std::size_t i = 0; i < Ncells; ++i)
            {
                double const volume = owner_.componentGrid().GetVolume(i);
                if(!(volume > 0.0))
                {
                    continue;
                }
                PointT const center = owner_.componentGrid().GetMeshPoint(i);
                double divergence = 0.0;
                for(std::size_t faceIndex : owner_.componentGrid().GetCellFaces(i))
                {
                    std::pair<std::size_t, std::size_t> const &neighbors =
                        owner_.componentGrid().GetFaceNeighbors(faceIndex);
                    std::size_t const next = neighbors.first == i
                        ? neighbors.second : neighbors.first;
                    if(owner_.componentGrid().IsPointOutsideBox(next))
                    {
                        continue;
                    }
                    PointT normal = owner_.componentGrid().Normal(faceIndex);
                    double const normalMagnitude = fastabs(normal);
                    if(!(normalMagnitude > 0.0))
                    {
                        continue;
                    }
                    normal = normal / normalMagnitude;
                    PointT const targetCenter = owner_.componentGrid().GetMeshPoint(next);
                    if(ScalarProd(normal, targetCenter - center) < 0.0)
                    {
                        normal = -normal;
                    }
                    bool const sourceFace = owner_.postProcessExternalSourceMode_ &&
                        owner_.postProcessExternalSourceFaceIndex_.count(faceIndex) > 0;
                    double const normalVelocity = sourceFace
                        ? ScalarProd(owner_.cells_[i].velocity, normal)
                        : 0.5 * ScalarProd(owner_.cells_[i].velocity + pointVelocity[next], normal);
                    divergence += normalVelocity * owner_.componentGrid().GetArea(faceIndex);
                }
                double const velocityDivergence = divergence / volume;
                double const clockRadius = std::max(
                    static_cast<double>(fastabs(center - compressionCenter)), std::cbrt(volume));
                double const flowRate =
                    static_cast<double>(fastabs(owner_.cells_[i].velocity)) / clockRadius;
                owner_.postProcessCompressionClockRate_[i] =
                    std::max(std::abs(velocityDivergence), flowRate);
            }
        }
    }

    void precomputeDDMCData()
    {
        const std::size_t Ncells = owner_.componentGrid().GetPointNo();
        owner_.ddmcCellData_.assign(Ncells, DDMCCellData{});
        owner_.ddmcLeakReciprocityResidualMax_ = 0.0;
        owner_.ddmcLeakReciprocityCheckCount_ = 0;
        owner_.ddmcResidentLeakCount_ = 0;
        owner_.ddmcTransportLeakCount_ = 0;
        owner_.ddmcRemoteResidentLeakCount_ = 0;
        owner_.ddmcMPIFaceFluxReductionCount_ = 0;
        owner_.ddmcLeakInvalidGeometryCount_ = 0;
        owner_.ddmcUnsupportedBoundaryFaceCount_ = 0;
        owner_.ddmcInterfaceIncidentCount_ = 0;
        owner_.ddmcInterfaceAdmittedCount_ = 0;
        owner_.ddmcInterfaceReflectedCount_ = 0;
        owner_.ddmcInterfaceGuAppliedCount_ = 0;
        owner_.ddmcInterfaceGuFallbackCount_ = 0;
        owner_.ddmcInterfaceBypassCount_ = 0;
        owner_.ddmcInterfaceSplitPacketCount_ = 0;
        owner_.ddmcInterfaceFluxTallyCount_ = 0;
        owner_.ddmcInterfaceMinimumMu_ = std::numeric_limits<double>::infinity();
        owner_.ddmcDiagnosticEvents_.clear();
        owner_.ddmcExternalSourceCandidateFaceCount_ = 0;
        owner_.ddmcExternalSourceAcceleratedFaceCount_ = 0;
        owner_.ddmcExternalSourceExplicitFallbackFaceCount_ = 0;
        owner_.ddmcExternalSourceInteriorExcludedCellCount_ = 0;
        owner_.ddmcExternalSourceThermalizationCount_ = 0;
        owner_.ddmcExternalSourceStayDDMCCount_ = 0;
        owner_.ddmcExternalSourceToIMCCount_ = 0;
        owner_.ddmcExternalSourceThermalizedEnergy_ = 0.0;
        owner_.ddmcExternalSourceToIMCEnergy_ = 0.0;
        owner_.ddmcExternalSourceMinimumFaceOpticalDepth_ = std::numeric_limits<double>::infinity();
        owner_.ddmcAdvectionDominatedCellCount_ = 0;
        owner_.ddmcMaxCellAdvectionPeclet_ = 0.0;
        owner_.ddmcAdvectionPecletHistogram_.fill(0);

        // Eligibility is exchanged separately from the local cell data.  This
        // is important for Voronoi/MPI grids: a ghost index is not a local cell
        // index and must never index ddmcCellData_.
        const std::size_t pointCount = std::max(owner_.componentGrid().GetTotalPointNumber(), owner_.componentGrid().getMeshPoints().size());
        owner_.ddmcPointEligible_.assign(pointCount, 0);
        owner_.ddmcPointDiffusionCoefficient_.assign(pointCount, 0.0);
        owner_.ddmcPointSigmaDiffusion_.assign(pointCount, 0.0);
        owner_.ddmcPointSingleScatterAlbedo_.assign(
            pointCount, std::numeric_limits<double>::quiet_NaN());
        owner_.ddmcPointSigmaParticleGate_.assign(pointCount, 0.0);
        owner_.ddmcPointGroupCutoff_.assign(pointCount, 0);
        owner_.ddmcPointVelocity_.assign(pointCount, PointT{});
        owner_.ddmcPointCellID_.assign(pointCount, std::numeric_limits<std::size_t>::max());

        for(std::size_t i = 0; i < Ncells; ++i)
        {
            DDMCCellData &data = owner_.ddmcCellData_[i];
            const CellT &cell = owner_.cells_[i];
            data.eligibilityReason = ddmc::EligibilityReason::InvalidGeometry;
            double scatOp = owner_.scatteringOpacities_[i];
            if(not std::isfinite(scatOp) or scatOp < 0.0)
            {
                StormError eo("RadiationIMC DDMC precompute received an invalid scattering opacity");
                eo.addEntry("Cell index", i);
                eo.addEntry("Scattering opacity", scatOp);
                throw eo;
            }
            double volume = owner_.componentGrid().GetVolume(i);
            double surfaceArea = owner_.randomWalkProcess_->computeCellSurfaceArea(i);
            if(volume <= 0.0 or surfaceArea <= 0.0)
            {
                continue;
            }
            double meanChordLength = 4.0 * volume / surfaceArea;

            if(owner_.parameters_.withMultigroupDDMC and owner_.parameters_.withMultigroupOpacity)
            {
                GroupArray energyCenters = owner_.opacity_->getEnergyCenters(owner_.energyBoundaries_);
                double const cellTemp = this->effectiveElectronTemperature(i, cell);
                double kT = units::k_boltz * cellTemp;
                if(kT <= 0.0)
                {
                    data.eligibilityReason = ddmc::EligibilityReason::InvalidThermalState;
                    continue;
                }
                bool const useComptonDDMC = owner_.parameters_.withCompton &&
                    i < owner_.comptonData_.size() &&
                    owner_.comptonData_[i].active;
                double const fCell = owner_.factorFleck_[i];
                double totalBgDiff = 0.0;
                double totalSigABg = 0.0;
                double sumBgSigADiff = 0.0;
                double sumBgSigTDiff = 0.0;
                double sumBgOverSigTDiff = 0.0;
                double unifSigADiff = 0.0;
                double unifSigTDiff = 0.0;
                double unifOverSigTDiff = 0.0;
                std::size_t cutoff = 0;
                bool foundNonDiffusive = false;
                for(std::size_t g = 0; g < NumGroups; ++g)
                {
                    double sigA_g = useComptonDDMC
                        ? owner_.comptonData_[i].absorptionOpacity[g]
                        : owner_.opacity_->CalcAbsorptionOpacity(cell, energyCenters[g]);
                    double scatOp_g = useComptonDDMC
                        ? std::max(0.0, owner_.comptonData_[i].comptonOutRate[g] +
                                        owner_.comptonData_[i].comptonInGroupRate[g])
                        : owner_.opacity_->CalcScatteringOpacity(cell, energyCenters[g]);
                    if(not std::isfinite(sigA_g) or sigA_g < 0.0 or not std::isfinite(scatOp_g) or scatOp_g < 0.0)
                    {
                        StormError eo("RadiationIMC DDMC precompute received an invalid multigroup opacity");
                        eo.addEntry("Cell index", i);
                        eo.addEntry("Group", g);
                        eo.addEntry("Absorption opacity", sigA_g);
                        eo.addEntry("Scattering opacity", scatOp_g);
                        throw eo;
                    }
                    double sigT_g = sigA_g + scatOp_g;
                    double Bg = ddmc::PlanckBandMass(owner_.energyBoundaries_, kT, g, g + 1);
                    totalSigABg += sigA_g * Bg;
                    double const omegaEff_g = (fCell * sigA_g > 0.0)
                        ? (scatOp_g / (fCell * sigA_g + scatOp_g))
                        : 1.0;
                    bool const albedoOk = !useComptonDDMC || (omegaEff_g >= 0.9);
                    if(not foundNonDiffusive &&
                        albedoOk &&
                        g < owner_.parameters_.ddmcMaxGroupCutoff &&
                        sigT_g * meanChordLength >= owner_.parameters_.ddmcMinCellOpticalDepth)
                    {
                        cutoff = g + 1;
                        totalBgDiff += Bg;
                        sumBgSigADiff += Bg * sigA_g;
                        sumBgSigTDiff += Bg * sigT_g;
                        unifSigADiff += sigA_g;
                        unifSigTDiff += sigT_g;
                        if(sigT_g > 0.0)
                        {
                            sumBgOverSigTDiff += Bg / sigT_g;
                            unifOverSigTDiff += 1.0 / sigT_g;
                        }
                    }
                    else
                    {
                        foundNonDiffusive = true;
                    }
                }
                if(cutoff > 0 && (totalBgDiff > 0.0 || useComptonDDMC))
                {
                    data.groupCutoff = cutoff;
                    if(totalBgDiff > 0.0)
                    {
                        data.sigmaA = sumBgSigADiff / totalBgDiff;
                        data.sigmaT = sumBgSigTDiff / totalBgDiff;
                        data.sigmaDiffusion = ddmc::RosselandOpacityFromBandSums(
                            totalBgDiff, sumBgOverSigTDiff);
                        data.gamma = (totalSigABg > 0.0) ? sumBgSigADiff / totalSigABg : 1.0;
                    }
                    else
                    {
                        double const invCut = 1.0 / static_cast<double>(cutoff);
                        data.sigmaA = unifSigADiff * invCut;
                        data.sigmaT = unifSigTDiff * invCut;
                        data.sigmaDiffusion = ddmc::RosselandOpacityFromBandSums(
                            static_cast<double>(cutoff), unifOverSigTDiff);
                        data.gamma = 1.0;
                    }
                    data.sigmaEnergyAbs = data.sigmaA;
                    // With F_g = -(c/3 kappa_g) grad E_g and E_g proportional
                    // to b_g, the band force sum_g kappa_g F_g / c equals
                    // kappa_R F / c for the band flux F, so the force uses the
                    // same flux (Rosseland-type) mean as the diffusion
                    // coefficient, not the Planck mean of the total opacity.
                    data.sigmaMomentum = data.sigmaDiffusion;
                    data.sigmaParticleGate = data.sigmaT;
                    data.sigmaGroupExit = data.sigmaT;
                    data.diffusionCoefficient = data.sigmaDiffusion > 0.0
                        ? owner_.lightSpeed() / (3.0 * data.sigmaDiffusion) : 0.0;
                    data.eligible = data.sigmaParticleGate > 0.0 and
                                    data.sigmaParticleGate * meanChordLength >= owner_.parameters_.ddmcMinCellOpticalDepth and
                                    data.diffusionCoefficient > 0.0;
                }
            }
            else
            {
                data.sigmaA = owner_.planckOpacities_[i];
                data.sigmaT = data.sigmaA + scatOp;
                data.sigmaEnergyAbs = data.sigmaA;
                data.sigmaMomentum = data.sigmaT;
                data.sigmaDiffusion = data.sigmaT;
                data.sigmaParticleGate = data.sigmaT;
                data.sigmaGroupExit = data.sigmaT;
                data.diffusionCoefficient = (data.sigmaDiffusion > 0.0)? owner_.lightSpeed() / (3.0 * data.sigmaDiffusion) : 0.0;
                data.gamma = 1.0;
                data.eligible = (data.sigmaParticleGate * meanChordLength >= owner_.parameters_.ddmcMinCellOpticalDepth and data.diffusionCoefficient > 0.0);
            }

            if(data.sigmaDiffusion > 0.0)
            {
                const double effectiveAbsorptionOpacity =
                    owner_.factorFleck_[i] * data.sigmaEnergyAbs;
                data.singleScatterAlbedo =
                    ddmc::Densmore2006SingleScatterAlbedo(
                        data.sigmaDiffusion,
                        effectiveAbsorptionOpacity);
            }

            if(!data.eligible)
            {
                data.eligibilityReason = (data.diffusionCoefficient > 0.0)? ddmc::EligibilityReason::OpticallyThin : ddmc::EligibilityReason::NoDiffusionCoefficient;
            }

            // Densmore 2006 only derives an IMC-DDMC conversion for
            // effectively scattering cells.  If its coefficient is not a
            // probability, this cell must remain in transport.
            if(data.eligible &&
                !std::isfinite(ddmc::Densmore2006CellCoefficient(
                    data.sigmaDiffusion, data.singleScatterAlbedo,
                    0.5 * meanChordLength)))
            {
                data.eligible = false;
                data.eligibilityReason =
                    ddmc::EligibilityReason::ConversionNotProbabilistic;
            }

            // External-face exclusions are local properties and must be applied
            // before eligibility is sent to a neighboring rank.  Otherwise a
            // ghost can incorrectly advertise DDMC eligibility even though the
            // owner later rejects the cell because of an unsupported boundary.
            if(data.eligible)
            {
                for(std::size_t faceIdx : owner_.componentGrid().GetCellFaces(i))
                {
                    const std::pair<std::size_t, std::size_t> &neighbors = owner_.componentGrid().GetFaceNeighbors(faceIdx);
                    std::size_t const next = (neighbors.first == i)? neighbors.second : neighbors.first;
                    if(owner_.componentGrid().IsPointOutsideBox(next))
                    {
                        DDMCBoundaryFaceBehavior const behavior = owner_.componentBoundary()->getDDMCBoundaryFaceBehavior(faceIdx, i, next);
                        if(behavior == DDMCBoundaryFaceBehavior::ReflectingRigid)
                        {
                            ++data.rigidBoundaryFaceCount;
                        }
                        else if(behavior != DDMCBoundaryFaceBehavior::ThermalSource)
                        {
                            ++data.unsupportedBoundaryFaceCount;
                            ++owner_.ddmcUnsupportedBoundaryFaceCount_;
                            if(data.firstUnsupportedBoundaryFace == std::numeric_limits<std::size_t>::max())
                            {
                                data.firstUnsupportedBoundaryFace = faceIdx;
                            }
                            data.boundaryExcluded = true;
                            data.eligible = false;
                            data.eligibilityReason = ddmc::EligibilityReason::BoundaryExcluded;
                        }
                    }
                }
            }

            // Advection against diffusion within the cell, |v| (L/2) / D. Like
            // the boundary exclusions it is applied before eligibility is
            // advertised to neighbouring ranks.
            if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
            {
                if(data.eligible && advectionActive() && data.diffusionCoefficient > 0.0)
                {
                    double const peclet = fastabs(cell.velocity) * 0.5 * meanChordLength /
                        data.diffusionCoefficient;
                    if(std::isfinite(peclet))
                    {
                        owner_.ddmcMaxCellAdvectionPeclet_ = std::max(owner_.ddmcMaxCellAdvectionPeclet_, peclet);
                        std::size_t bin = 0;
                        for(double edge = 0.01; bin + 1 < owner_.ddmcAdvectionPecletHistogram_.size() && peclet >= edge; edge *= 10.0)
                        {
                            ++bin;
                        }
                        ++owner_.ddmcAdvectionPecletHistogram_[bin];
                    }
                    if(!(peclet <= owner_.parameters_.ddmcMaxCellAdvectionPeclet))
                    {
                        data.eligible = false;
                        data.eligibilityReason = ddmc::EligibilityReason::AdvectionDominated;
                        ++owner_.ddmcAdvectionDominatedCellCount_;
                    }
                }
            }

            owner_.ddmcPointEligible_[i] = data.eligible ? 1 : 0;
            owner_.ddmcPointDiffusionCoefficient_[i] = data.diffusionCoefficient;
            owner_.ddmcPointSigmaDiffusion_[i] = data.sigmaDiffusion;
            owner_.ddmcPointSingleScatterAlbedo_[i] =
                data.singleScatterAlbedo;
            owner_.ddmcPointSigmaParticleGate_[i] = data.sigmaParticleGate;
            owner_.ddmcPointGroupCutoff_[i] = data.groupCutoff;
            owner_.ddmcPointCellID_[i] = radiation_imc_detail::ddmcStableCellID(owner_.componentGrid(), i, cell);
            if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
            {
                owner_.ddmcPointVelocity_[i] = cell.velocity;
            }
        }

        if(owner_.postProcessExternalSourceMode_)
        {
            if(owner_.postProcessExternalSourceLocalCellIndices_.size() != owner_.postProcessExternalSources_.size())
            {
                throw StormError("DDMC external source-to-cell map has inconsistent size");
            }
            for(std::size_t i = 0; i < Ncells; ++i)
            {
                DDMCCellData &data = owner_.ddmcCellData_[i];
                std::size_t const cellID = radiation_imc_detail::ddmcStableCellID(owner_.componentGrid(), i, owner_.cells_[i]);
                if(owner_.postProcessExternalSourceInteriorCellIDs_.count(cellID))
                {
                    data.externalSourceInteriorExcluded = true;
                    data.eligible = false;
                    owner_.ddmcPointEligible_[i] = 0;
                    ++owner_.ddmcExternalSourceInteriorExcludedCellCount_;
                }
            }
            for(std::size_t sourceIndex = 0; sourceIndex < owner_.postProcessExternalSources_.size(); sourceIndex++)
            {
                PostProcessExternalSource const &source = owner_.postProcessExternalSources_[sourceIndex];
                std::size_t const i = owner_.postProcessExternalSourceLocalCellIndices_[sourceIndex];
                if(i >= Ncells)
                {
                    throw StormError("DDMC external source-to-cell map is stale");
                }
                DDMCCellData &data = owner_.ddmcCellData_[i];
                ++data.externalSourceBoundaryFaceCount;
                ++owner_.ddmcExternalSourceCandidateFaceCount_;
                PointT const normal = source.outwardNormal / std::max(fastabs(source.outwardNormal), std::numeric_limits<double>::min());
                double const faceDistance = std::abs(ScalarProd(owner_.componentGrid().FaceCM(source.faceIndex) - owner_.componentGrid().GetMeshPoint(i), normal));
                double const faceTau = data.sigmaDiffusion * faceDistance;
                double const diagnosticFaceTau = (faceTau >= 0.0 && std::isfinite(faceTau)) ? faceTau : 0.0;
                data.minExternalSourceFaceOpticalDepth = std::min(data.minExternalSourceFaceOpticalDepth, diagnosticFaceTau);
                owner_.ddmcExternalSourceMinimumFaceOpticalDepth_ = std::min(owner_.ddmcExternalSourceMinimumFaceOpticalDepth_, diagnosticFaceTau);
                if(not (faceTau >= owner_.parameters_.ddmcExternalSourceMinFaceOpticalDepth) or not std::isfinite(faceTau))
                {
                    data.externalSourceFaceOpticalDepthExcluded = true;
                    data.eligible = false;
                    owner_.ddmcPointEligible_[i] = 0;
                }
            }
            for(DDMCCellData const &data : owner_.ddmcCellData_)
            {
                if(data.externalSourceBoundaryFaceCount > 0 and not data.eligible)
                {
                    owner_.ddmcExternalSourceExplicitFallbackFaceCount_ += data.externalSourceBoundaryFaceCount;
                }
            }
        }

    #ifdef STORM_WITH_MPI
        STORM::MPI_exchange_data(owner_.componentGrid(), owner_.ddmcPointEligible_, true);
        STORM::MPI_exchange_data(owner_.componentGrid(), owner_.ddmcPointDiffusionCoefficient_, true);
        STORM::MPI_exchange_data(owner_.componentGrid(), owner_.ddmcPointSigmaDiffusion_, true);
        STORM::MPI_exchange_data(owner_.componentGrid(), owner_.ddmcPointSingleScatterAlbedo_, true);
        STORM::MPI_exchange_data(owner_.componentGrid(), owner_.ddmcPointSigmaParticleGate_, true);
        STORM::MPI_exchange_data(owner_.componentGrid(), owner_.ddmcPointGroupCutoff_, true);
        STORM::MPI_exchange_data(owner_.componentGrid(), owner_.ddmcPointVelocity_, true);
        STORM::MPI_exchange_data(owner_.componentGrid(), owner_.ddmcPointCellID_, true);
    #endif

        if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
        {
            // Compute the velocity-divergence operator after ghost velocities are
            // available.  Static cells simply compile this block away.
            for(std::size_t i = 0; i < Ncells; ++i)
            {
                DDMCCellData &data = owner_.ddmcCellData_[i];
                double const volume = owner_.componentGrid().GetVolume(i);
                if(!(volume > 0.0))
                {
                    continue;
                }
                PointT const center = owner_.componentGrid().GetMeshPoint(i);
                double divergence = 0.0;
                double maxJump = 0.0;
                for(std::size_t faceIndex : owner_.componentGrid().GetCellFaces(i))
                {
                    std::pair<std::size_t, std::size_t> const &neighbors =
                        owner_.componentGrid().GetFaceNeighbors(faceIndex);
                    std::size_t const next = neighbors.first == i
                        ? neighbors.second : neighbors.first;
                    if(owner_.componentGrid().IsPointOutsideBox(next))
                    {
                        continue;
                    }
                    PointT normal = owner_.componentGrid().Normal(faceIndex);
                    double const normalMagnitude = fastabs(normal);
                    if(!(normalMagnitude > 0.0))
                    {
                        continue;
                    }
                    normal = normal / normalMagnitude;
                    PointT const targetCenter = owner_.componentGrid().GetMeshPoint(next);
                    if(ScalarProd(normal, targetCenter - center) < 0.0)
                    {
                        normal = -normal;
                    }
                    PointT targetVelocity = owner_.ddmcPointVelocity_[next];
                    // A CER source face re-emits in the outer cell's comoving
                    // frame, as the IMC transport does, so the radiation there
                    // works against that cell's gas alone.
                    bool const sourceFace = owner_.postProcessExternalSourceMode_ &&
                        owner_.postProcessExternalSourceFaceIndex_.count(faceIndex) > 0;
                    double const normalVelocity = sourceFace
                        ? ScalarProd(owner_.cells_[i].velocity, normal)
                        : faceNormalVelocity(i, next, normal);
                    divergence += normalVelocity *
                        owner_.componentGrid().GetArea(faceIndex);
                    maxJump = std::max(maxJump,
                        fastabs(targetVelocity - owner_.cells_[i].velocity) *
                        owner_.inverseLightSpeed());
                }
                data.velocityDivergence = divergence / volume;
                data.maxFaceVelocityJumpOverC = maxJump;
                // Clock rate of the frozen-flow compression limit: the faster
                // of the cell's compression rate |div v| and its flow rate
                // |v| / r about the post-process center, with r at least the
                // cell size so cells at the center do not divide by zero.
                auto const &clockCenter = owner_.parameters_.postProcess.compressionCenter;
                PointT const compressionCenter(clockCenter[0], clockCenter[1], clockCenter[2]);
                double const clockRadius = std::max(
                    static_cast<double>(fastabs(center - compressionCenter)), std::cbrt(volume));
                double const flowRate =
                    static_cast<double>(fastabs(owner_.cells_[i].velocity)) / clockRadius;
                data.compressionClockRate = std::max(std::abs(data.velocityDivergence), flowRate);
            }
        }

        for(std::size_t i = 0; i < Ncells; ++i)
        {
            DDMCCellData &data = owner_.ddmcCellData_[i];
            if(!data.eligible)
            {
                continue;
            }
            double volume = owner_.componentGrid().GetVolume(i);
            PointT const cellCenter = owner_.componentGrid().GetMeshPoint(i);
            double const sourceBandMass =
                (owner_.parameters_.withMultigroupDDMC &&
                    owner_.parameters_.withMultigroupOpacity)
                ? ddmc::PlanckBandMass(
                    owner_.energyBoundaries_, units::k_boltz * owner_.cells_[i].temperature,
                    0, data.groupCutoff) : 1.0;
            for(std::size_t faceIdx : owner_.componentGrid().GetCellFaces(i))
            {
                auto const sourceFace =
                    owner_.postProcessExternalSourceFaceIndex_.find(faceIdx);
                if(owner_.postProcessExternalSourceMode_ &&
                    sourceFace != owner_.postProcessExternalSourceFaceIndex_.end())
                {
                    if(sourceFace->second >=
                        owner_.postProcessExternalSources_.size())
                    {
                        throw StormError(
                            "DDMC external-source face map contains an invalid source index");
                    }
                    PostProcessExternalSource const &source =
                        owner_.postProcessExternalSources_[sourceFace->second];
                    if(radiation_imc_detail::ddmcStableCellID(
                            owner_.componentGrid(), i, owner_.cells_[i]) != source.cellID)
                    {
                        throw StormError(
                            "DDMC attempted to build an external-source leak from the interior side");
                    }
                    PointT sourceNormal = source.outwardNormal /
                        std::max(fastabs(source.outwardNormal),
                                    std::numeric_limits<double>::min());
                    double const sourceDistanceToFace = std::abs(ScalarProd(
                        owner_.componentGrid().FaceCM(faceIdx) - cellCenter, sourceNormal));
                    double const area = owner_.componentGrid().GetArea(faceIdx);
                    double const boundaryRate = owner_.postProcessExternalSourceAbsorbInward_
                        ? ddmc::InterfaceBoundaryLeakRate(
                              area, volume, data.sigmaDiffusion,
                              data.singleScatterAlbedo, sourceDistanceToFace,
                              owner_.lightSpeed())
                        : ddmc::BoundaryLeakRate(
                              area, volume, data.sigmaDiffusion,
                              sourceDistanceToFace, owner_.lightSpeed());
                    if(!(boundaryRate > 0.0) || !std::isfinite(boundaryRate))
                    {
                        throw StormError(
                            "DDMC external-source boundary has an invalid leak rate");
                    }
                    DDMCFaceLeak faceLeak;
                    faceLeak.faceIndex = faceIdx;
                    faceLeak.nextCellIndex = i;
                    faceLeak.kind = ddmc::FaceKind::ThermalizingBoundary;
                    faceLeak.rate = boundaryRate;
                    faceLeak.boundaryRate = boundaryRate;
                    faceLeak.transportRate = boundaryRate;
                    faceLeak.sourceBandMass = sourceBandMass;
                    faceLeak.commonBandMass = sourceBandMass;
                    faceLeak.ddmcFraction = 1.0;
                    faceLeak.area = area;
                    faceLeak.sourceDistanceToFace = sourceDistanceToFace;
                    faceLeak.targetDDMCEligible = true;
                    faceLeak.targetGroupCutoff = data.groupCutoff;
                    faceLeak.outwardNormal = sourceNormal;
                    faceLeak.thermalizingLocation = source.location;
                    data.faceLeaks.push_back(faceLeak);
                    data.totalLeakRate += boundaryRate;
                    data.faceAreaSum += area;
                    double const nx = sourceNormal[0];
                    double const ny = sourceNormal[1];
                    double const nz = sourceNormal[2];
                    data.fluxMatrix[0] += area * nx * nx;
                    data.fluxMatrix[1] += area * nx * ny;
                    data.fluxMatrix[2] += area * nx * nz;
                    data.fluxMatrix[3] += area * ny * ny;
                    data.fluxMatrix[4] += area * ny * nz;
                    data.fluxMatrix[5] += area * nz * nz;
                    ++owner_.ddmcExternalSourceAcceleratedFaceCount_;
                    continue;
                }
                const std::pair<std::size_t, std::size_t> &neighbors =
                    owner_.componentGrid().GetFaceNeighbors(faceIdx);
                std::size_t nextCellIndex = (neighbors.first == i) ? neighbors.second : neighbors.first;
                if(owner_.componentGrid().IsPointOutsideBox(nextCellIndex))
                {
                    DDMCBoundaryFaceBehavior const behavior =
                        owner_.componentBoundary()->getDDMCBoundaryFaceBehavior(
                            faceIdx, i, nextCellIndex);
                    if(behavior == DDMCBoundaryFaceBehavior::ReflectingRigid)
                    {
                        // No leak channel, but the wall's zero-flux condition
                        // enters the flux-moment fit with E_f = 0.
                        PointT wallNormal = owner_.componentGrid().Normal(faceIdx);
                        double const wallNormalMag = fastabs(wallNormal);
                        double const wallArea = owner_.componentGrid().GetArea(faceIdx);
                        if(wallNormalMag > 0.0 && std::isfinite(wallNormalMag) &&
                            wallArea > 0.0 && std::isfinite(wallArea))
                        {
                            wallNormal = wallNormal / wallNormalMag;
                            double const nx = wallNormal[0];
                            double const ny = wallNormal[1];
                            double const nz = wallNormal[2];
                            std::array<double, 6> const wallMoment{
                                wallArea * nx * nx, wallArea * nx * ny,
                                wallArea * nx * nz, wallArea * ny * ny,
                                wallArea * ny * nz, wallArea * nz * nz};
                            for(std::size_t k = 0; k < wallMoment.size(); ++k)
                            {
                                data.wallFluxMatrix[k] += wallMoment[k];
                                data.fluxMatrix[k] += wallMoment[k];
                            }
                        }
                        continue;
                    }
                    if(behavior != DDMCBoundaryFaceBehavior::ThermalSource)
                    {
                        data.boundaryExcluded = true;
                        continue;
                    }

                    PointT normal = owner_.componentGrid().Normal(faceIdx);
                    double const normalMagnitude = fastabs(normal);
                    double const area = owner_.componentGrid().GetArea(faceIdx);
                    if(!(normalMagnitude > 0.0) || !std::isfinite(normalMagnitude) ||
                        !(area > 0.0) || !std::isfinite(area))
                    {
                        ++owner_.ddmcLeakInvalidGeometryCount_;
                        data.boundaryExcluded = true;
                        continue;
                    }
                    normal = normal / normalMagnitude;
                    if(ScalarProd(
                            normal,
                            owner_.componentGrid().GetMeshPoint(nextCellIndex) -
                                cellCenter) < 0.0)
                    {
                        normal = -normal;
                    }

                    double const sourceDistanceToFace = std::abs(ScalarProd(
                        owner_.componentGrid().FaceCM(faceIdx) - cellCenter,
                        normal));
                    double const boundaryRate =
                        ddmc::InterfaceBoundaryLeakRate(
                            area, volume, data.sigmaDiffusion,
                            data.singleScatterAlbedo, sourceDistanceToFace,
                            owner_.lightSpeed());
                    if(!(boundaryRate > 0.0) ||
                        !std::isfinite(boundaryRate))
                    {
                        ++owner_.ddmcLeakInvalidGeometryCount_;
                        continue;
                    }

                    DDMCFaceLeak faceLeak;
                    faceLeak.faceIndex = faceIdx;
                    faceLeak.nextCellIndex = nextCellIndex;
                    faceLeak.kind = ddmc::FaceKind::InterfaceToIMC;
                    faceLeak.rate = boundaryRate;
                    faceLeak.boundaryRate = boundaryRate;
                    // A transport leak, like every other DDMC -> IMC face: the
                    // packet leaves with mu = sqrt(xi) (Densmore et al. 2007).
                    faceLeak.ddmcRate = 0.0;
                    faceLeak.transportRate = boundaryRate;
                    faceLeak.ddmcFraction = 0.0;
                    faceLeak.targetDDMCEligible = false;
                    faceLeak.sourceBandMass = sourceBandMass;
                    faceLeak.commonBandMass = sourceBandMass;
                    faceLeak.area = area;
                    faceLeak.sourceDistanceToFace = sourceDistanceToFace;
                    faceLeak.outwardNormal = normal;
                    data.faceLeaks.push_back(faceLeak);
                    data.totalLeakRate += boundaryRate;
                    data.faceAreaSum += area;
                    double const nx = normal[0];
                    double const ny = normal[1];
                    double const nz = normal[2];
                    data.fluxMatrix[0] += area * nx * nx;
                    data.fluxMatrix[1] += area * nx * ny;
                    data.fluxMatrix[2] += area * nx * nz;
                    data.fluxMatrix[3] += area * ny * ny;
                    data.fluxMatrix[4] += area * ny * nz;
                    data.fluxMatrix[5] += area * nz * nz;
                    continue;
                }
                PointT normal = owner_.componentGrid().Normal(faceIdx);
                double const normalMag = fastabs(normal);
                double const area = owner_.componentGrid().GetArea(faceIdx);
                if(!(normalMag > 0.0) || !std::isfinite(normalMag) ||
                    !(area > 0.0) || !std::isfinite(area))
                {
                    ++owner_.ddmcLeakInvalidGeometryCount_;
                    continue;
                }
                normal = normal / normalMag;
                PointT faceCenter = owner_.componentGrid().FaceCM(faceIdx);
                PointT outwardReference = owner_.componentGrid().IsPointOutsideBox(nextCellIndex)
                    ? faceCenter - cellCenter
                    : owner_.componentGrid().GetMeshPoint(nextCellIndex) - cellCenter;
                if(ScalarProd(normal, outwardReference) < 0.0)
                {
                    normal = -normal;
                }
                double sourceDistance = std::abs(ScalarProd(
                    faceCenter - cellCenter, normal));
                if(sourceDistance <= 0.0)
                {
                    sourceDistance = 0.5 * std::abs(ScalarProd(
                        owner_.componentGrid().GetMeshPoint(nextCellIndex) - cellCenter,
                        normal));
                }
                if(!(sourceDistance > 0.0) || !std::isfinite(sourceDistance))
                {
                    ++owner_.ddmcLeakInvalidGeometryCount_;
                    continue;
                }

                double targetDistance = 0.0;
                if(nextCellIndex < owner_.componentGrid().getMeshPoints().size())
                {
                    targetDistance = std::abs(ScalarProd(
                        owner_.componentGrid().GetMeshPoint(nextCellIndex) - faceCenter,
                        normal));
                }

                bool const targetEligible =
                    nextCellIndex < owner_.ddmcPointEligible_.size() &&
                    owner_.ddmcPointEligible_[nextCellIndex] != 0;
                double internalRate = 0.0;
                double conductance = 0.0;
                if(targetEligible && targetDistance > 0.0)
                {
                    double sourceDiffusion = data.diffusionCoefficient;
                    double targetDiffusion =
                        owner_.ddmcPointDiffusionCoefficient_[nextCellIndex];
                    if(nextCellIndex < owner_.cells_.size() &&
                        nextCellIndex <
                            owner_.ddmcPointGroupCutoff_.size())
                    {
                        const double faceTemperature =
                            ddmc::RadiationTemperatureAverage(
                                this->effectiveElectronTemperature(i, owner_.cells_[i]),
                                this->effectiveElectronTemperature(nextCellIndex, owner_.cells_[nextCellIndex]));
                        const double sourceFaceDiffusion =
                            this->computeDDMCFaceDiffusionCoefficient(
                                owner_.cells_[i], faceTemperature,
                                data.groupCutoff, i);
                        const double targetFaceDiffusion =
                            this->computeDDMCFaceDiffusionCoefficient(
                                owner_.cells_[nextCellIndex],
                                faceTemperature,
                                owner_.ddmcPointGroupCutoff_[
                                    nextCellIndex],
                                nextCellIndex);
                        if(sourceFaceDiffusion > 0.0 &&
                            targetFaceDiffusion > 0.0)
                        {
                            sourceDiffusion = sourceFaceDiffusion;
                            targetDiffusion = targetFaceDiffusion;
                        }
                    }
                    conductance = ddmc::TwoSidedConductance(
                        area, sourceDistance,
                        sourceDiffusion, targetDistance,
                        targetDiffusion);
                    internalRate = conductance / volume;
                }

                // Computed for every face, not only when the provisional
                // target leaves part of the band, because a face whose target
                // is rejected later is demoted to this transport rate.
                double boundaryRate = ddmc::InterfaceBoundaryLeakRate(
                    area, volume, data.sigmaDiffusion,
                    data.singleScatterAlbedo, sourceDistance,
                    owner_.lightSpeed());
                // Gas moving through an interface to IMC carries radiation
                // across it: the DDMC side must emit cE0/4 + u_n E0/2 for the
                // net flux to be u_n E0 (the IMC side brings cE0/4 - u_n E0/2).
                if(advectionActive())
                {
                    double const normalVelocity = faceNormalVelocity(i, nextCellIndex, normal);
                    double const limit = owner_.parameters_.ddmcMaxInterfaceVelocityOverC;
                    double const betaNormal = std::clamp(normalVelocity * owner_.inverseLightSpeed(), -limit, limit);
                    if(std::isfinite(betaNormal))
                    {
                        boundaryRate *= 1.0 + 2.0 * betaNormal;
                    }
                }
                std::size_t const targetCutoff =
                    nextCellIndex < owner_.ddmcPointGroupCutoff_.size()
                    ? owner_.ddmcPointGroupCutoff_[nextCellIndex] : 0;
                double ddmcFraction = 0.0;
                if(targetEligible && internalRate > 0.0)
                {
                    if(!(owner_.parameters_.withMultigroupDDMC &&
                            owner_.parameters_.withMultigroupOpacity) ||
                        targetCutoff >= data.groupCutoff)
                    {
                        ddmcFraction = 1.0;
                    }
                    else if(targetCutoff > 0 && sourceBandMass > 0.0)
                    {
                        ddmcFraction = std::clamp(
                            ddmc::PlanckBandMass(
                                owner_.energyBoundaries_,
                                units::k_boltz * owner_.cells_[i].temperature,
                                0, targetCutoff) / sourceBandMass,
                            0.0, 1.0);
                    }
                }

                double const ddmcRate = ddmcFraction * internalRate;
                double const transportRate =
                    (1.0 - ddmcFraction) * boundaryRate;
                // First-order upwind advection into a DDMC target, for the part
                // of the band that stays in DDMC there. Interfaces to IMC carry
                // none: their O(v/c) balance is the moving-interface correction.
                double advectiveRate = 0.0;
                if(ddmcRate > 0.0 && advectionActive())
                {
                    double const normalVelocity = faceNormalVelocity(i, nextCellIndex, normal);
                    if(normalVelocity > 0.0 && std::isfinite(normalVelocity))
                    {
                        advectiveRate = ddmcFraction * area * normalVelocity / volume;
                    }
                }
                double const rate = ddmcRate + transportRate + advectiveRate;
                if(rate > 0.0 && std::isfinite(rate))
                {
                    DDMCFaceLeak faceLeak;
                    faceLeak.faceIndex = faceIdx;
                    faceLeak.nextCellIndex = nextCellIndex;
                    faceLeak.kind = ddmcRate > 0.0
                        ? ddmc::FaceKind::Internal
                        : ddmc::FaceKind::InterfaceToIMC;
                    faceLeak.rate = rate;
                    faceLeak.internalRate = internalRate;
                    faceLeak.boundaryRate = boundaryRate;
                    faceLeak.ddmcRate = ddmcRate;
                    faceLeak.advectiveRate = advectiveRate;
                    faceLeak.transportRate = transportRate;
                    faceLeak.ddmcFraction = ddmcFraction;
                    faceLeak.area = area;
                    faceLeak.sourceDistanceToFace = sourceDistance;
                    faceLeak.targetDistanceToFace = targetDistance;
                    faceLeak.conductance = conductance;
                    faceLeak.sourceBandMass = sourceBandMass;
                    faceLeak.commonBandMass = ddmcFraction * sourceBandMass;
                    faceLeak.targetGroupCutoff = targetCutoff;
                    faceLeak.targetDDMCEligible = ddmcRate > 0.0;
                    faceLeak.outwardNormal = normal;
                    data.faceLeaks.push_back(faceLeak);
                    double const nx = normal[0];
                    double const ny = normal[1];
                    double const nz = normal[2];
                    data.fluxMatrix[0] += faceLeak.area * nx * nx;
                    data.fluxMatrix[1] += faceLeak.area * nx * ny;
                    data.fluxMatrix[2] += faceLeak.area * nx * nz;
                    data.fluxMatrix[3] += faceLeak.area * ny * ny;
                    data.fluxMatrix[4] += faceLeak.area * ny * nz;
                    data.fluxMatrix[5] += faceLeak.area * nz * nz;
                    data.totalLeakRate += rate;
                    data.faceAreaSum += faceLeak.area;
                }
            }
            if(data.boundaryExcluded || data.totalLeakRate <= 0.0)
            {
                data.eligible = false;
                data.faceLeaks.clear();
                data.totalLeakRate = 0.0;
                data.faceAreaSum = 0.0;
                data.eligibilityReason = data.boundaryExcluded
                    ? ddmc::EligibilityReason::BoundaryExcluded
                    : ddmc::EligibilityReason::NoLeakage;
            }
            else
            {
                data.eligibilityReason = ddmc::EligibilityReason::Eligible;
            }
        }

        // A first face pass uses the provisional local/ghost eligibility.  A
        // cell with no usable outgoing leak can only be rejected after that
        // pass, so refresh the advertised eligibility and downgrade any face
        // whose target was rejected.  The second exchange is important for
        // local/remote parity: a remote target must not remain an internal DDMC
        // channel merely because its owner had no usable face set.
        auto refreshMixedFaceChannels = [this](DDMCCellData &data)
        {
            data.totalLeakRate = 0.0;
            data.faceAreaSum = 0.0;
            data.fluxMatrix = data.wallFluxMatrix;
            for(DDMCFaceLeak &face : data.faceLeaks)
            {
                bool const targetEligible = face.nextCellIndex <
                    owner_.ddmcPointEligible_.size() &&
                    owner_.ddmcPointEligible_[face.nextCellIndex] != 0;
                if(face.kind == ddmc::FaceKind::Internal &&
                    face.ddmcRate > 0.0 && !targetEligible)
                {
                    face.kind = ddmc::FaceKind::InterfaceToIMC;
                    face.ddmcRate = 0.0;
                    face.advectiveRate = 0.0;
                    face.ddmcFraction = 0.0;
                    face.transportRate = face.boundaryRate;
                    face.rate = face.transportRate;
                    face.targetDDMCEligible = false;
                }
                if(!(face.rate > 0.0) || !std::isfinite(face.rate))
                {
                    continue;
                }
                data.totalLeakRate += face.rate;
                data.faceAreaSum += face.area;
                double const nx = face.outwardNormal[0];
                double const ny = face.outwardNormal[1];
                double const nz = face.outwardNormal[2];
                data.fluxMatrix[0] += face.area * nx * nx;
                data.fluxMatrix[1] += face.area * nx * ny;
                data.fluxMatrix[2] += face.area * nx * nz;
                data.fluxMatrix[3] += face.area * ny * ny;
                data.fluxMatrix[4] += face.area * ny * nz;
                data.fluxMatrix[5] += face.area * nz * nz;
            }
            if(data.totalLeakRate <= 0.0)
            {
                data.eligible = false;
                data.faceLeaks.clear();
                data.faceAreaSum = 0.0;
                data.eligibilityReason = ddmc::EligibilityReason::NoLeakage;
            }
        };

        for(std::size_t i = 0; i < Ncells; ++i)
        {
            owner_.ddmcPointEligible_[i] =
                owner_.ddmcCellData_[i].eligible ? 1 : 0;
        }
#ifdef STORM_WITH_MPI
        STORM::MPI_exchange_data(owner_.componentGrid(), owner_.ddmcPointEligible_, true);
#endif
        for(std::size_t i = 0; i < Ncells; ++i)
        {
            refreshMixedFaceChannels(owner_.ddmcCellData_[i]);
        }
        for(std::size_t i = 0; i < Ncells; ++i)
        {
            owner_.ddmcPointEligible_[i] =
                owner_.ddmcCellData_[i].eligible ? 1 : 0;
        }
#ifdef STORM_WITH_MPI
        STORM::MPI_exchange_data(owner_.componentGrid(), owner_.ddmcPointEligible_, true);
#endif
        for(std::size_t i = 0; i < Ncells; ++i)
        {
            refreshMixedFaceChannels(owner_.ddmcCellData_[i]);
        }

        // Deterministic local reciprocity check.  The same identity is used by
        // the distributed validation, where target coefficients come from the
        // exchanged ghost arrays above.
        for(std::size_t i = 0; i < Ncells; ++i)
        {
            for(const DDMCFaceLeak &forward : owner_.ddmcCellData_[i].faceLeaks)
            {
                std::size_t const j = forward.nextCellIndex;
                if(forward.kind != ddmc::FaceKind::Internal || j >= Ncells || j <= i)
                {
                    continue;
                }
                for(const DDMCFaceLeak &reverse : owner_.ddmcCellData_[j].faceLeaks)
                {
                    if(reverse.faceIndex != forward.faceIndex ||
                        reverse.nextCellIndex != i ||
                        reverse.kind != ddmc::FaceKind::Internal)
                    {
                        continue;
                    }
                    double const residual = ddmc::ReciprocityResidual(
                        owner_.componentGrid().GetVolume(i), forward.internalRate,
                        owner_.componentGrid().GetVolume(j), reverse.internalRate);
                    owner_.ddmcLeakReciprocityResidualMax_ = std::max(
                        owner_.ddmcLeakReciprocityResidualMax_, residual);
                    ++owner_.ddmcLeakReciprocityCheckCount_;
                    break;
                }
            }
        }

        // One line per step: how strongly the gas advects the DDMC cells, to
        // choose ddmcMaxCellAdvectionPeclet from data. Collective, like the
        // exchanges above.
        if(advectionActive())
        {
            std::array<unsigned long long, 7> counts{};
            for(std::size_t bin = 0; bin < owner_.ddmcAdvectionPecletHistogram_.size(); ++bin)
            {
                counts[bin] = owner_.ddmcAdvectionPecletHistogram_[bin];
            }
            counts[6] = owner_.ddmcAdvectionDominatedCellCount_;
            double maxPeclet = owner_.ddmcMaxCellAdvectionPeclet_;
            int rank = 0;
    #ifdef STORM_WITH_MPI
            MPI_Allreduce(MPI_IN_PLACE, counts.data(), static_cast<int>(counts.size()),
                          MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
            MPI_Allreduce(MPI_IN_PLACE, &maxPeclet, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    #endif
            unsigned long long cells = 0;
            for(std::size_t bin = 0; bin < 6; ++bin)
            {
                cells += counts[bin];
            }
            if(rank == 0 && cells > 0)
            {
                std::cerr << "DDMC_ADVECTION cells=" << cells
                          << " peclet_max=" << maxPeclet
                          << " peclet_hist_lt0.01/lt0.1/lt1/lt10/lt100/ge100="
                          << counts[0] << "/" << counts[1] << "/" << counts[2] << "/"
                          << counts[3] << "/" << counts[4] << "/" << counts[5]
                          << " advection_dominated=" << counts[6] << std::endl;
            }
        }
    }

    void addDDMCFluxContribution(std::size_t cellIndex, const PointT &contribution)
    {

        if(cellIndex < owner_.ddmcFluxRhsIntegrated_.size())
        {
            owner_.ddmcFluxRhsIntegrated_[cellIndex] += contribution;
        }
    }

    void applyDDMCMomentumFeedback(double fullDt)
    {
        (void)fullDt;
        if constexpr(not radiation_imc_detail::has_member_momentum<ExtensivesT>::value)
        {
            return;
        }
        else
        {
            if(owner_.parameters_.noHydroFeedback or not owner_.parameters_.withHydro or owner_.parameters_.diffusionPressureGradient)
            {
                return;
            }

    #ifdef STORM_WITH_MPI
            STORM::MPI_reduce_ghost_data(owner_.componentGrid(), owner_.ddmcFluxRhsIntegrated_);
            ++owner_.ddmcMPIFaceFluxReductionCount_;
    #endif

            for(std::size_t i = 0; i < owner_.componentGrid().GetPointNo(); ++i)
            {
                if(i >= owner_.ddmcCellData_.size() or i >= owner_.ddmcFluxRhsIntegrated_.size())
                {
                    continue;
                }
                DDMCCellData const &data = owner_.ddmcCellData_[i];
                PointT const rhs = owner_.ddmcFluxRhsIntegrated_[i];
                if(!data.eligible or not (data.sigmaMomentum > 0.0) or not (data.faceAreaSum > 0.0) or not (fastabs(rhs) > 0.0))
                {
                    continue;
                }

                // The full RICH path solves this face-normal moment system.  The
                // same system is retained here, with an explicit diagonal solve
                // and a stable area-weighted fallback for degenerate geometry.
                double const xx = data.fluxMatrix[0];
                double const xy = data.fluxMatrix[1];
                double const xz = data.fluxMatrix[2];
                double const yy = data.fluxMatrix[3];
                double const yz = data.fluxMatrix[4];
                double const zz = data.fluxMatrix[5];
                double const determinant = xx * (yy * zz - yz * yz) - xy * (xy * zz - yz * xz) + xz * (xy * yz - yy * xz);

                PointT fluxDt{};
                double const rhsX = rhs[0];
                double const rhsY = rhs[1];
                double const rhsZ = rhs[2];
                // Relative test: M scales as (cell size)^2, so an absolute floor
                // on the scale would send every cell below ~0.01 length units
                // to the fallback.
                double const scale = std::max({std::abs(xx), std::abs(yy),
                                                std::abs(zz),
                                                std::numeric_limits<double>::min()});
                if(std::isfinite(determinant) and std::abs(determinant) > (1.0e-12 * scale * scale * scale))
                {
                    fluxDt = PointT(
                        ((yy * zz - yz * yz) * rhsX +
                            (xz * yz - xy * zz) * rhsY +
                            (xy * yz - xz * yy) * rhsZ) / determinant,
                        ((xz * yz - xy * zz) * rhsX +
                            (xx * zz - xz * xz) * rhsY +
                            (xy * xz - xx * yz) * rhsZ) / determinant,
                        ((xy * yz - xz * yy) * rhsX +
                            (xy * xz - xx * yz) * rhsY +
                            (xx * yy - xy * xy) * rhsZ) / determinant);
                }
                else
                {
                    fluxDt = rhs / data.faceAreaSum;
                    ++owner_.ddmcMomentumMatrixFallbackCount_;
                }

                PointT const deltaP = owner_.parameters_.momentumForCoupling(data.sigmaMomentum * owner_.componentGrid().GetVolume(i) * owner_.inverseLightSpeed() * fluxDt);
                if(not (std::isfinite(deltaP[0]) and std::isfinite(deltaP[1]) and std::isfinite(deltaP[2])))
                {
                    continue;
                }
                // The kick raises the kinetic energy and leaves the internal
                // energy alone; the radiation already paid this work through
                // the adiabatic drift.  Keep E = E_int + p^2/2m here rather
                // than relying on the later synchronizeMaterialCell().
                auto &ext = owner_.extensives_[i];
                double const kineticChange =
                    (ScalarProd(ext.momentum, deltaP) + 0.5 * ScalarProd(deltaP, deltaP)) / ext.mass;
                ext.momentum += deltaP;
                radiation_imc_detail::addTotalEnergyIfPresent(ext, kineticChange);
                ++owner_.ddmcMomentumFeedbackCount_;
            }
        }
    }

    bool tryDDMCStep(MCParticle &particle, Functionality &functionality)
    {
        std::size_t cellIndex = particle.cellIndex;
        bool const packetInDDMC = particle.radiationState.isDDMC();
        bool convertedIncomingToComoving = false;
        bool const useComovingFrame = comovingFrameActive();

        auto recordDopplerWork = [&](double weightBefore, double weightAfter)
        {
            if(owner_.parameters_.postProcess.enabled && owner_.observer_)
            {
                double const work = weightAfter - weightBefore;
                if(work != 0.0)
                {
                    owner_.observer_->addDopplerWork(work);
                }
            }
        };

        auto finalizePolarization = [&](const PointT &finalVelocity)
        {
    #ifdef MONTECARLO_POLARIZATION
            if(owner_.polarizationEnabled())
            {
                ParticleCounterEngine polarizationEngine(
                    particle.rngKey, particle.rngCounter);
                std::uniform_real_distribution<double> polarizationUnit(0.0, 1.0);
                polarization::finalizeAcceleratedPolarizationHistory<PointT>(
                    particle, finalVelocity,
                    owner_.parameters_.postProcess.polarization.manualScatteringsAfterAcceleration,
                    owner_.parameters_.postProcess.polarization.depolarizationScatterings,
                    polarizationEngine, polarizationUnit);
            }
    #else
            (void) finalVelocity;
    #endif
        };

        // A DDMC packet is represented in the cell-comoving frame and has no
        // usable microscopic ray while resident.  Every fallback must restore a
        // complete lab-frame IMC packet before returning false to the caller.
        auto exitDDMCToTransport = [&](bool sampleDirection)
        {
            if(!packetInDDMC && !convertedIncomingToComoving && !particle.radiationState.isDDMC())
            {
                return;
            }

            bool const wasResident = particle.radiationState.isResident();
            bool const wasComoving = particle.radiationState.isComoving();
            if(wasResident || packetInDDMC)
            {
                particle.location = owner_.componentGrid().GetMeshPoint(cellIndex);
                if(sampleDirection)
                {
                    particle.velocity = owner_.lifecycleProcess_->sampleRandomVelocity(
                        owner_.cells_[cellIndex], particle);
                    owner_.notePostProcessStochasticEvent(particle);
                }
    #ifdef MONTECARLO_POLARIZATION
                finalizePolarization(particle.velocity);
    #endif
            }

            if((wasComoving || convertedIncomingToComoving) && useComovingFrame)
            {
                if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
                {
                    double const weightBeforeBoost = particle.weight;
                    radiation_imc_detail::lorentzTransformToLab<PointT>(
                        particle, owner_.cells_[cellIndex],
                        owner_.lightSpeed());
                    recordDopplerWork(weightBeforeBoost, particle.weight);
                }
            }
            particle.radiationState.clearDDMC();
    #ifdef MONTECARLO_POLARIZATION
            if(owner_.polarizationEnabled())
            {
                polarization::initializeIfNeeded<PointT>(particle);
                particle.polarizationBasis = polarization::projectBasisToDirection(
                    particle.polarizationBasis, particle.velocity);
            }
    #endif
        };

        if(!std::isfinite(particle.weight) || particle.weight == 0.0)
        {
            particle.radiationState.clearDDMC();
            functionality.change = ParticleStatus::REMOVE;
            return true;
        }
        if(packetInDDMC && !owner_.parameters_.withDDMC)
        {
            exitDDMCToTransport(true);
            functionality.change = ParticleStatus::NO_CELL_MOVE;
            return true;
        }
        if(cellIndex >= owner_.ddmcCellData_.size())
        {
            exitDDMCToTransport(true);
            return false;
        }
        if(!particle.radiationState.invariantHolds())
        {
            exitDDMCToTransport(true);
            ++owner_.ddmcFallbackCount_;
            return false;
        }
        DDMCCellData const &data = owner_.ddmcCellData_[cellIndex];
        if(!data.eligible || data.totalLeakRate <= 0.0 || data.faceLeaks.empty())
        {
            exitDDMCToTransport(true);
            return false;
        }

        if(not particle.radiationState.isResident() and particle.radiationState.bypassCellID != std::numeric_limits<std::size_t>::max())
        {
            std::size_t const exchangedCellID = (cellIndex < owner_.ddmcPointCellID_.size())? owner_.ddmcPointCellID_[cellIndex] : std::numeric_limits<std::size_t>::max();
            std::size_t const currentCellID = (exchangedCellID == std::numeric_limits<std::size_t>::max())? cellIndex : exchangedCellID;
            if(currentCellID == particle.radiationState.bypassCellID)
            {
                ++owner_.ddmcFallbackCount_;
                return false;
            }
        }

        if(owner_.parameters_.withMultigroupDDMC and owner_.parameters_.withMultigroupOpacity)
        {
            if(data.groupCutoff == 0 or data.groupCutoff > NumGroups)
            {
                exitDDMCToTransport(true);
                ++owner_.ddmcFallbackCount_;
                return false;
            }
            MCParticle frequencyProbe = particle;
            if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
            {
                if(!particle.radiationState.isResident() && useComovingFrame)
                {
                    radiation_imc_detail::lorentzTransformToComoving<PointT>(frequencyProbe, owner_.cells_[cellIndex], owner_.lightSpeed());
                }
            }
            double coFreq = frequencyProbe.frequency;
            owner_.lifecycleProcess_->clampFrequencyToBounds(coFreq);
            if(coFreq >= owner_.energyBoundaries_[data.groupCutoff])
            {
                exitDDMCToTransport(true);
                ++owner_.ddmcFallbackCount_;
                return false;
            }
        }

        if(!particle.radiationState.isResident())
        {
            if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
            {
                if(useComovingFrame)
                {
                    double const weightBeforeBoost = particle.weight;
                    radiation_imc_detail::lorentzTransformToComoving<PointT>(
                        particle, owner_.cells_[cellIndex],
                        owner_.lightSpeed());
                    owner_.lifecycleProcess_->clampFrequencyToBounds(particle.frequency);
                    recordDopplerWork(weightBeforeBoost, particle.weight);
                    convertedIncomingToComoving = true;
                }
            }
        }

    #ifdef MONTECARLO_POLARIZATION
        if(owner_.polarizationEnabled())
        {
            polarization::initializeIfNeeded<PointT>(particle);
            particle.polarizationBasis = polarization::projectBasisToDirection(particle.polarizationBasis, particle.velocity);
        }
    #endif

        auto convertResidentToLab = [&]()
        {
            if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
            {
                if(useComovingFrame)
                {
                    double const weightBeforeBoost = particle.weight;
                    radiation_imc_detail::lorentzTransformToLab<PointT>(particle, owner_.cells_[cellIndex], owner_.lightSpeed());
                    owner_.lifecycleProcess_->clampFrequencyToBounds(particle.frequency);
                    recordDopplerWork(weightBeforeBoost, particle.weight);
                }
            }
    #ifdef MONTECARLO_POLARIZATION
            if(owner_.polarizationEnabled())
            {
                polarization::initializeIfNeeded<PointT>(particle);
                particle.polarizationBasis = polarization::projectBasisToDirection(
                    particle.polarizationBasis, particle.velocity);
            }
    #endif
        };

        double f = owner_.factorFleck_[cellIndex];
        double coFreqInit = particle.frequency;
        if(owner_.parameters_.withMultigroupOpacity)
        {
            owner_.lifecycleProcess_->clampFrequencyToBounds(coFreqInit);
        }
        std::size_t const g0 = owner_.parameters_.withMultigroupOpacity
            ? std::min<std::size_t>(
                  owner_.opacity_->findGroup(coFreqInit, owner_.energyBoundaries_),
                  NumGroups - 1)
            : 0;
        if(owner_.postProcessGroupFleck_)
        {
            f = owner_.transportFleckFor(cellIndex, g0);
        }
        bool const useComptonDDMC = owner_.parameters_.withCompton &&
            owner_.parameters_.withMultigroupDDMC &&
            owner_.parameters_.withMultigroupOpacity &&
            cellIndex < owner_.comptonData_.size() &&
            owner_.comptonData_[cellIndex].active &&
            data.groupCutoff > 0 && data.groupCutoff <= NumGroups &&
            g0 < data.groupCutoff;

        // When Compton DDMC runs with f > 0, evaluate face leak rates using
        // the resident group g0's diffusion coefficient / opacity (blending to
        // the Planck-weighted band at f = 0).
        struct EffectiveFaceRates
        {
            double rate = 0.0;
            double ddmcRate = 0.0;
            double advectiveRate = 0.0;
        };
        bool const useResidentGroupLeak = useComptonDDMC && (f > 0.0);
        std::array<EffectiveFaceRates, 64> stackFaceRates{};
        std::vector<EffectiveFaceRates> heapFaceRates;
        EffectiveFaceRates *effFaceRates = nullptr;
        double effectiveTotalLeakRate = data.totalLeakRate;
        if(useResidentGroupLeak)
        {
            std::size_t const nFaces = data.faceLeaks.size();
            if(nFaces <= stackFaceRates.size())
            {
                effFaceRates = stackFaceRates.data();
            }
            else
            {
                heapFaceRates.resize(nFaces);
                effFaceRates = heapFaceRates.data();
            }
            ComptonCellData const &cdata = owner_.comptonData_[cellIndex];
            double const c = owner_.lightSpeed();
            double const volume = owner_.componentGrid().GetVolume(cellIndex);
            double const sigA_g0 = cdata.absorptionOpacity[g0];
            double const sigS_g0 = std::max(0.0, cdata.comptonOutRate[g0] + cdata.comptonInGroupRate[g0]);
            double const sigT_g0 = sigA_g0 + sigS_g0;
            double const D_g0 = (sigT_g0 > 0.0 && std::isfinite(sigT_g0))
                ? (c / (3.0 * sigT_g0))
                : data.diffusionCoefficient;
            double const D_eff = f * D_g0 + (1.0 - f) * data.diffusionCoefficient;
            double const sigDiff_eff = (D_eff > 0.0 && std::isfinite(D_eff))
                ? (c / (3.0 * D_eff))
                : data.sigmaDiffusion;
            double const omegaEff_g0 = (f * sigA_g0 > 0.0)
                ? (sigS_g0 / (f * sigA_g0 + sigS_g0))
                : 1.0;
            double const omega_eff = std::isfinite(data.singleScatterAlbedo)
                ? (f * omegaEff_g0 + (1.0 - f) * data.singleScatterAlbedo)
                : omegaEff_g0;
            std::size_t const Nlocal = owner_.componentGrid().GetPointNo();
            effectiveTotalLeakRate = 0.0;
            for(std::size_t fi = 0; fi < nFaces; ++fi)
            {
                DDMCFaceLeak const &fl = data.faceLeaks[fi];
                EffectiveFaceRates ef{};
                if(fl.kind == ddmc::FaceKind::ThermalizingBoundary)
                {
                    ef.rate = owner_.postProcessExternalSourceAbsorbInward_
                        ? ddmc::InterfaceBoundaryLeakRate(
                              fl.area, volume, sigDiff_eff, omega_eff,
                              fl.sourceDistanceToFace, c)
                        : ddmc::BoundaryLeakRate(
                              fl.area, volume, sigDiff_eff,
                              fl.sourceDistanceToFace, c);
                }
                else
                {
                    double bRate = ddmc::InterfaceBoundaryLeakRate(
                        fl.area, volume, sigDiff_eff, omega_eff,
                        fl.sourceDistanceToFace, c);
                    if(advectionActive() && fl.kind != ddmc::FaceKind::ThermalizingBoundary &&
                       !owner_.componentGrid().IsPointOutsideBox(fl.nextCellIndex))
                    {
                        double const normalVel = faceNormalVelocity(cellIndex, fl.nextCellIndex, fl.outwardNormal);
                        double const limit = owner_.parameters_.ddmcMaxInterfaceVelocityOverC;
                        double const betaNormal = std::clamp(normalVel * owner_.inverseLightSpeed(), -limit, limit);
                        if(std::isfinite(betaNormal))
                        {
                            bRate *= 1.0 + 2.0 * betaNormal;
                        }
                    }
                    if(fl.kind == ddmc::FaceKind::Internal && fl.targetDDMCEligible)
                    {
                        double const ddmcFrac_g0 = (g0 < fl.targetGroupCutoff) ? 1.0 : 0.0;
                        double const ddmcFracEff = f * ddmcFrac_g0 + (1.0 - f) * fl.ddmcFraction;
                        double intRate = 0.0;
                        if(ddmcFracEff > 0.0 && fl.targetDistanceToFace > 0.0)
                        {
                            double targetD = (fl.nextCellIndex < owner_.ddmcPointDiffusionCoefficient_.size() &&
                                              owner_.ddmcPointDiffusionCoefficient_[fl.nextCellIndex] > 0.0)
                                ? owner_.ddmcPointDiffusionCoefficient_[fl.nextCellIndex]
                                : D_eff;
                            if(fl.nextCellIndex < Nlocal &&
                               fl.nextCellIndex < owner_.comptonData_.size() &&
                               owner_.comptonData_[fl.nextCellIndex].active)
                            {
                                ComptonCellData const &tc = owner_.comptonData_[fl.nextCellIndex];
                                double const tSigT = tc.absorptionOpacity[g0] +
                                    std::max(0.0, tc.comptonOutRate[g0] + tc.comptonInGroupRate[g0]);
                                double const tDg0 = (tSigT > 0.0 && std::isfinite(tSigT))
                                    ? (c / (3.0 * tSigT))
                                    : targetD;
                                double const fTarget = owner_.factorFleck_[fl.nextCellIndex];
                                targetD = fTarget * tDg0 + (1.0 - fTarget) * targetD;
                            }
                            intRate = ddmc::TwoSidedConductance(
                                fl.area, fl.sourceDistanceToFace, D_eff,
                                fl.targetDistanceToFace, targetD) / volume;
                        }
                        ef.ddmcRate = ddmcFracEff * intRate;
                        double const transRate = (1.0 - ddmcFracEff) * bRate;
                        ef.advectiveRate = (fl.ddmcFraction > 0.0)
                            ? (fl.advectiveRate * (ddmcFracEff / fl.ddmcFraction))
                            : 0.0;
                        ef.rate = ef.ddmcRate + transRate + ef.advectiveRate;
                    }
                    else
                    {
                        ef.rate = bRate;
                    }
                }
                if(!std::isfinite(ef.rate) || ef.rate < 0.0)
                {
                    ef.rate = fl.rate;
                    ef.ddmcRate = fl.ddmcRate;
                    ef.advectiveRate = fl.advectiveRate;
                }
                effFaceRates[fi] = ef;
                effectiveTotalLeakRate += ef.rate;
            }
        }

        double comptonExitRate = 0.0;
        std::array<double, NumGroups> comptonExitRates{};
        if(useComptonDDMC && data.groupCutoff < NumGroups)
        {
            ComptonCellData const &cdata = owner_.comptonData_[cellIndex];
            double const c = owner_.lightSpeed();
            for(std::size_t gp = data.groupCutoff; gp < NumGroups; ++gp)
            {
                double const qOut = c * std::max(0.0, cdata.rates[g0][gp] * (1.0 + cdata.occupation[gp]));
                if(std::isfinite(qOut) && qOut > 0.0)
                {
                    comptonExitRates[gp] = qOut;
                    comptonExitRate += qOut;
                }
            }
        }

        double upscatterRate = 0.0;
        bool const cellFleckZero =
            owner_.postProcessForceFleckZero_ ||
            (cellIndex < owner_.postProcessFleckZeroMask_.size() &&
             owner_.postProcessFleckZeroMask_[cellIndex] != 0);
        if(owner_.parameters_.withMultigroupDDMC && data.gamma < 1.0 &&
            data.sigmaEnergyAbs > 0.0 &&
            (f > 0.0 || owner_.postProcessExternalSourceMode_ || cellFleckZero))
        {
            upscatterRate = owner_.lightSpeed() * (1.0 - f) * data.sigmaEnergyAbs *
                (1.0 - data.gamma);
        }
        double eventRate = effectiveTotalLeakRate + upscatterRate + comptonExitRate;
        if(eventRate <= 0.0)
        {
            exitDDMCToTransport(true);
            ++owner_.ddmcFallbackCount_;
            return false;
        }

        double tEvent = -std::log(owner_.lifecycleProcess_->randomUnitOpen(particle)) / eventRate;
        double tCensus = particle.timeLeft;
        double tCutoff = std::numeric_limits<double>::max();
        // Compression time the packet may still receive under the post-process
        // frozen-flow limit (infinite without one): beyond it the shift stops
        // and the band top can no longer be reached by compression.
        double const compressionAllowance =
            owner_.compressionAllowance(particle, data.compressionClockRate);
        // Compression only shifts frequencies when the packet is in the gas
        // frame; the divergence exists even when velocities are ignored.
        if(useComovingFrame && owner_.parameters_.withMultigroupDDMC &&
            data.groupCutoff > 0 && data.groupCutoff <= NumGroups &&
            data.velocityDivergence < 0.0)
        {
            double frequency = particle.frequency;
            owner_.lifecycleProcess_->clampFrequencyToBounds(frequency);
            double const cutoffFrequency = owner_.energyBoundaries_[data.groupCutoff];
            double const growthRate = -data.velocityDivergence / 3.0;
            if(frequency > 0.0 and frequency < cutoffFrequency and growthRate > 0.0)
            {
                tCutoff = std::log(cutoffFrequency / frequency) / growthRate;
                if(tCutoff > compressionAllowance)
                {
                    tCutoff = std::numeric_limits<double>::max();
                }
            }
        }
        double dt = std::min({tEvent, tCensus, tCutoff});
        // The part of this step during which the gas still compresses (or
        // expands) the packet.
        double const compressionDt = std::min(dt, compressionAllowance);
        if(useComovingFrame && data.velocityDivergence != 0.0)
        {
            ++owner_.ddmcCompressionMovingStepCount_;
        }
        if(useComovingFrame && data.velocityDivergence != 0.0 &&
           compressionAllowance > 0.0 && compressionAllowance < dt)
        {
            // The packet's clock runs out during this step.
            ++owner_.ddmcCompressionLimitedStepCount_;
        }
        owner_.advanceCompressionClock(particle, data.compressionClockRate, dt);
        bool const censusEvent = tCensus <= tEvent && tCensus <= tCutoff;
        bool const cutoffEvent = tCutoff < tEvent && tCutoff < tCensus;

    #ifdef MONTECARLO_POLARIZATION
        if(owner_.polarizationEnabled())
        {
            double const fHistory = f;
            double const scatteringOpacity =
                owner_.scatteringOpacities_[cellIndex];
            double const explicitResetOpacity = upscatterRate / owner_.lightSpeed();
            ParticleCounterEngine polarizationEngine(
                particle.rngKey, particle.rngCounter);
            std::uniform_real_distribution<double> polarizationUnit(0.0, 1.0);
            polarization::accumulateAcceleratedPolarizationHistory<PointT>(
                particle, dt,
                scatteringOpacity,
                std::max(0.0, (1.0 - fHistory) * data.sigmaEnergyAbs -
                                    explicitResetOpacity),
                polarizationEngine, polarizationUnit);
        }
    #endif

        if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
        {
            if(useComovingFrame && data.velocityDivergence != 0.0)
            {
                double const logShift = -data.velocityDivergence * compressionDt / 3.0;
                if(std::isfinite(logShift) && logShift != 0.0)
                {
                    double const boundedLogShift = std::clamp(logShift, -50.0, 50.0);
                    double const shift = std::exp(boundedLogShift);
                    double const weightBeforeShift = particle.weight;
                    particle.frequency *= shift;
                    particle.weight *= shift;
                    owner_.lifecycleProcess_->clampFrequencyToBounds(particle.frequency);
                    owner_.notePostProcessDDMCRedistribution(particle);
                    // pdV work of the gas on the packet: no source or sink
                    // tallies it, so the energy budget lists it. (Frame
                    // changes at DDMC exits and IMC scatterings also change
                    // weights and stay untallied.)
                    double const work = particle.weight - weightBeforeShift;
                    if(work > 0.0)
                    {
                        owner_.ddmcCompressionWorkGain_ += work;
                    }
                    else
                    {
                        owner_.ddmcCompressionWorkLoss_ -= work;
                    }
                    if(owner_.parameters_.postProcess.enabled and owner_.observer_)
                    {
                        owner_.observer_->addCompressionWork(work);
                    }
                }
            }
        }

        // Compute resident-group effective-scattering optical depth over dt
        // for fluorescence-weighted Eg_time_avg_ (§3.2) and pure-scattering
        // exit frequency preservation (§4.2).
        double sigA_g0 = data.sigmaEnergyAbs;
        if(owner_.parameters_.withMultigroupOpacity && g0 < NumGroups)
        {
            if(useComptonDDMC)
            {
                sigA_g0 = owner_.comptonData_[cellIndex].absorptionOpacity[g0];
            }
            else
            {
                GroupArray const energyCenters = owner_.opacity_->getEnergyCenters(owner_.energyBoundaries_);
                sigA_g0 = owner_.opacity_->CalcAbsorptionOpacity(owner_.cells_[cellIndex], energyCenters[g0]);
            }
            if(!std::isfinite(sigA_g0) || sigA_g0 < 0.0)
            {
                sigA_g0 = 0.0;
            }
        }
        double const etaThermal = owner_.lightSpeed() * (1.0 - f) * sigA_g0 * dt;
        double const wTh = (etaThermal > 1.0e-8)
            ? std::clamp(1.0 + std::expm1(-etaThermal) / etaThermal, 0.0, 1.0)
            : std::clamp(0.5 * etaThermal, 0.0, 1.0);
        double const pTh = (etaThermal > 0.0)
            ? std::clamp(-std::expm1(-etaThermal), 0.0, 1.0)
            : 0.0;

        std::size_t gCurrent = g0;
        if(useComptonDDMC)
        {
            ComptonCellData const &cdata = owner_.comptonData_[cellIndex];
            double const c = owner_.lightSpeed();
            std::array<std::array<double, NumGroups>, NumGroups> qBand{};
            for(std::size_t g = 0; g < data.groupCutoff; ++g)
            {
                double rowSum = 0.0;
                for(std::size_t gp = 0; gp < data.groupCutoff; ++gp)
                {
                    if(gp == g)
                    {
                        continue;
                    }
                    double const q = c * std::max(0.0, cdata.rates[g][gp] * (1.0 + cdata.occupation[gp]));
                    qBand[g][gp] = std::isfinite(q) ? q : 0.0;
                    rowSum += qBand[g][gp];
                }
                qBand[g][g] = -rowSum;
            }
            auto const bandDist = ddmc::SolveCoupledComptonAbsorptionDistribution<NumGroups>(
                g0, data.groupCutoff, dt, c, f, cdata.absorptionOpacity, qBand);
            if(!bandDist.valid)
            {
                exitDDMCToTransport(true);
                ++owner_.ddmcFallbackCount_;
                return false;
            }

            double const oldWeight = particle.weight;
            double const survival = bandDist.survival;
            double const absorbedEnergy = (1.0 - survival) * oldWeight;

            if(!owner_.parameters_.noHydroFeedback && !owner_.parameters_.postProcess.enabled)
            {
                owner_.lifecycleProcess_->tallyMaterialEnergy(cellIndex, absorbedEnergy);
                if constexpr(radiation_imc_detail::has_member_momentum<ExtensivesT>::value &&
                                radiation_imc_detail::has_member_velocity<CellT>::value)
                {
                    if(useComovingFrame && owner_.parameters_.withHydro &&
                        !owner_.parameters_.diffusionPressureGradient)
                    {
                        owner_.lifecycleProcess_->tallyMomentum(
                            cellIndex, absorbedEnergy * owner_.cells_[cellIndex].velocity *
                            owner_.inverseLightSpeedSquared());
                    }
                }
            }

            double const cG0 = std::max(owner_.comptonGroupCenters_[g0], std::numeric_limits<double>::min());
            double totalIntegrated = 0.0;
            std::array<double, NumGroups> eIntByGroup{};
            for(std::size_t g = 0; g < data.groupCutoff; ++g)
            {
                double const eInt = oldWeight * dt * bandDist.timeAvgProb[g] *
                    (owner_.comptonGroupCenters_[g] / cG0);
                eIntByGroup[g] = eInt;
                totalIntegrated += eInt;
            }
            owner_.lifecycleProcess_->tallyRadiationEnergy(cellIndex, totalIntegrated);

            if((owner_.parameters_.withEgTimeAvg || owner_.parameters_.withCompton) &&
               owner_.parameters_.withMultigroupOpacity)
            {
                double const kT = units::k_boltz * owner_.cells_[cellIndex].temperature;
                std::array<double, NumGroups> fluorWeight{};
                double fluorSum = 0.0;
                if(wTh > 0.0 && kT > 0.0 && std::isfinite(kT))
                {
                    for(std::size_t g = 0; g < data.groupCutoff; ++g)
                    {
                        double const bg = ddmc::PlanckBandMass(owner_.energyBoundaries_, kT, g, g + 1);
                        double const sa = cdata.absorptionOpacity[g];
                        if(bg > 0.0 && sa > 0.0 && std::isfinite(bg) && std::isfinite(sa))
                        {
                            fluorWeight[g] = sa * bg;
                            fluorSum += fluorWeight[g];
                        }
                    }
                }
                if(wTh > 0.0 && fluorSum > 0.0)
                {
                    for(std::size_t g = 0; g < data.groupCutoff; ++g)
                    {
                        double const contribution =
                            (1.0 - wTh) * eIntByGroup[g] +
                            wTh * totalIntegrated * (fluorWeight[g] / fluorSum);
                        if(contribution != 0.0)
                        {
                            owner_.lifecycleProcess_->tallyGroupRadiationEnergy(cellIndex, g, contribution);
                        }
                    }
                }
                else
                {
                    for(std::size_t g = 0; g < data.groupCutoff; ++g)
                    {
                        if(eIntByGroup[g] != 0.0)
                        {
                            owner_.lifecycleProcess_->tallyGroupRadiationEnergy(cellIndex, g, eIntByGroup[g]);
                        }
                    }
                }
            }

            if(owner_.parameters_.postProcess.enabled && owner_.observer_)
            {
                owner_.observer_->addAbsorbedEnergy(absorbedEnergy);
            }

            double const weightAfterAbs = survival * oldWeight;
            std::size_t const gNew = (survival > 0.0)
                ? ddmc::SampleTargetGroupFromBandDistribution<NumGroups>(
                      bandDist.prob, survival, data.groupCutoff, g0,
                      owner_.lifecycleProcess_->randomUnitOpen(particle))
                : g0;

            // Sub-grid top-group cold recoil parity with IMC when single-scatter
            // exit across E_{G-1} is kinematically impossible: evolve exact
            // stochastic compound-Poisson recoil over the conditional dwell time
            // spent in group G-1 (full dt if staying, truncated Exp(qOut) if
            // jumping out) BEFORE applying any g0 -> gNew jump weight ratio!
            double weightAfterRecoil = weightAfterAbs;
            double freqAfterRecoil = particle.frequency;
            if(survival > 0.0 && g0 + 1 == NumGroups && particle.frequency > 0.0 &&
               cdata.comptonInGroupRate[g0] > 0.0)
            {
                double const eOld = particle.frequency;
                double const eLower = owner_.energyBoundaries_[NumGroups - 1];
                double const maxRecoilE = eOld / (1.0 + 2.0 * eOld / units::me_c2);
                double const kBTe = units::k_boltz * std::max(0.0, cdata.temperature);
                if(maxRecoilE > eLower && eOld > 20.0 * kBTe)
                {
                    double dtTop = dt;
                    if(gNew != g0)
                    {
                        double const qOutTop = std::max(0.0, -qBand[g0][g0]);
                        double const uJump = owner_.lifecycleProcess_->randomUnitOpen(particle);
                        double const xJump = qOutTop * dt;
                        dtTop = (qOutTop > 0.0 && xJump > 1.0e-8)
                            ? std::clamp(-std::log1p(uJump * std::expm1(-xJump)) / qOutTop, 0.0, dt)
                            : (uJump * dt);
                    }
                    double const lambdaTop = c * cdata.comptonInGroupRate[g0] * dtTop;
                    if(lambdaTop > 0.0 && std::isfinite(lambdaTop))
                    {
                        std::array<double, 65> stackCdf{};
                        std::vector<double> heapCdf;
                        double const *cdfBegin = nullptr;
                        std::size_t angleBins = 0;
                        if(owner_.parameters_.comptonAngleDependent && owner_.comptonMatrixGen_)
                        {
                            angleBins = owner_.comptonMatrixGen_->GetAngleBinCount();
                            if(angleBins > 0)
                            {
                                std::size_t const needed = angleBins + 1;
                                if(needed <= stackCdf.size())
                                {
                                    if(owner_.comptonMatrixGen_->GetAngleCdf(
                                           cdata.temperature, g0, g0,
                                           stackCdf.data(), stackCdf.size()) == needed)
                                    {
                                        cdfBegin = stackCdf.data();
                                    }
                                }
                                else
                                {
                                    owner_.comptonMatrixGen_->GetAngleCdf(
                                        cdata.temperature, g0, g0, heapCdf);
                                    if(heapCdf.size() == needed)
                                    {
                                        cdfBegin = heapCdf.data();
                                    }
                                }
                            }
                        }
                        auto drawTopCosine = [&]() -> double
                        {
                            double const uCos = owner_.lifecycleProcess_->randomUnitOpen(particle);
                            if(cdfBegin == nullptr || angleBins == 0)
                            {
                                return 2.0 * uCos - 1.0;
                            }
                            double const *const cdfEnd = cdfBegin + angleBins + 1;
                            double const *const it = std::upper_bound(cdfBegin, cdfEnd, uCos);
                            std::size_t bin = (it != cdfBegin)
                                ? static_cast<std::size_t>(std::distance(cdfBegin, it) - 1)
                                : 0;
                            bin = std::min(bin, angleBins - 1);
                            double const lo = cdfBegin[bin];
                            double const hi = cdfBegin[bin + 1];
                            double const frac = (hi > lo) ? std::clamp((uCos - lo) / (hi - lo), 0.0, 1.0) : 0.5;
                            double const binW = 2.0 / static_cast<double>(angleBins);
                            return std::clamp(-1.0 + (static_cast<double>(bin) + frac) * binW, -1.0, 1.0);
                        };
                        auto drawSmallPoisson = [&](double mean) -> std::size_t
                        {
                            double const limit = std::exp(-mean);
                            double prod = 1.0;
                            std::size_t count = 0;
                            while(count < 256)
                            {
                                prod *= owner_.lifecycleProcess_->randomUnitOpen(particle);
                                if(prod <= limit)
                                {
                                    break;
                                }
                                ++count;
                            }
                            return count;
                        };

                        double eCurr = eOld;
                        if(lambdaTop <= 64.0)
                        {
                            std::size_t const nScat = (lambdaTop <= 32.0)
                                ? drawSmallPoisson(lambdaTop)
                                : (drawSmallPoisson(0.5 * lambdaTop) + drawSmallPoisson(0.5 * lambdaTop));
                            for(std::size_t sc = 0; sc < nScat; ++sc)
                            {
                                double const maxRec = eCurr / (1.0 + 2.0 * eCurr / units::me_c2);
                                if(!(maxRec > eLower) || !(eCurr > 20.0 * kBTe))
                                {
                                    break;
                                }
                                double const muCos = drawTopCosine();
                                double const recDen = 1.0 + (eCurr / units::me_c2) * std::max(0.0, 1.0 - muCos);
                                eCurr = std::max(eLower, eCurr / recDen);
                            }
                        }
                        else
                        {
                            double m1 = 1.0;
                            double m2 = 4.0 / 3.0;
                            if(cdfBegin != nullptr && angleBins > 0)
                            {
                                m1 = 0.0;
                                m2 = 0.0;
                                double const binW = 2.0 / static_cast<double>(angleBins);
                                for(std::size_t b = 0; b < angleBins; ++b)
                                {
                                    double const pBin = std::max(0.0, cdfBegin[b + 1] - cdfBegin[b]);
                                    double const oneMinusMu = 1.0 - (-1.0 + (static_cast<double>(b) + 0.5) * binW);
                                    m1 += pBin * oneMinusMu;
                                    m2 += pBin * oneMinusMu * oneMinusMu;
                                }
                            }
                            double const u1 = owner_.lifecycleProcess_->randomUnitOpen(particle);
                            double const u2 = owner_.lifecycleProcess_->randomUnitOpen(particle);
                            constexpr double kTwoPi = 6.283185307179586476925286766559;
                            double const zNorm = std::sqrt(-2.0 * std::log(u1)) * std::cos(kTwoPi * u2);
                            double const sumOneMinusMu = std::max(
                                0.0, lambdaTop * m1 + std::sqrt(lambdaTop * m2) * zNorm);
                            double const eStop = (2.0 * eLower < units::me_c2)
                                ? std::min(eOld, eLower / (1.0 - 2.0 * eLower / units::me_c2))
                                : eOld;
                            double const eFloor = std::max(eStop, 20.0 * kBTe);
                            eCurr = std::max(
                                std::min(eFloor, eOld),
                                eOld / (1.0 + (eOld / units::me_c2) * sumOneMinusMu));
                        }
                        freqAfterRecoil = eCurr;
                        weightAfterRecoil = weightAfterAbs * (eCurr / eOld);
                    }
                }
            }

            double const jumpRatio = (gNew != g0)
                ? (owner_.comptonGroupCenters_[gNew] / cG0)
                : 1.0;
            double const newWeight = weightAfterRecoil * jumpRatio;
            double const stepComptonWork = newWeight - weightAfterAbs;
            particle.weight = newWeight;
            if(stepComptonWork != 0.0)
            {
                if(owner_.parameters_.postProcess.enabled && owner_.observer_)
                {
                    owner_.observer_->addComptonWork(stepComptonWork);
                }
                else if(!owner_.parameters_.noHydroFeedback && !owner_.parameters_.postProcess.enabled)
                {
                    owner_.lifecycleProcess_->tallyMaterialEnergy(cellIndex, -stepComptonWork);
                }
            }
            if(gNew != g0)
            {
                particle.frequency = owner_.comptonProcess_->sampleExactComptonGroupFrequency(
                    cdata, gNew, particle);
                owner_.notePostProcessDDMCRedistribution(particle);
            }
            else if(freqAfterRecoil != particle.frequency)
            {
                particle.frequency = freqAfterRecoil;
            }
            gCurrent = gNew;
            particle.timeLeft -= dt;
        }
        else
        {
            double absRate = data.sigmaEnergyAbs * f * owner_.lightSpeed();
            double oldWeight = particle.weight;
            double expFactor = std::expm1(-dt * absRate);

            if(!owner_.parameters_.noHydroFeedback)
            {
                double const absorbedEnergy = -expFactor * oldWeight;
                owner_.lifecycleProcess_->tallyMaterialEnergy(cellIndex, absorbedEnergy);
                if constexpr(radiation_imc_detail::has_member_momentum<ExtensivesT>::value &&
                                radiation_imc_detail::has_member_velocity<CellT>::value)
                {
                    // The v/c^2 momentum of isotropic comoving radiation exists
                    // only when the packet is carried in the comoving frame
                    // (not under MMC), as in the device path.
                    if(useComovingFrame && owner_.parameters_.withHydro &&
                        !owner_.parameters_.diffusionPressureGradient)
                    {
                        owner_.lifecycleProcess_->tallyMomentum(
                            cellIndex, absorbedEnergy * owner_.cells_[cellIndex].velocity *
                            owner_.inverseLightSpeedSquared());
                    }
                }
            }

            double integratedForTally = (absRate > 0.0)
                ? oldWeight * expFactor * (-1.0 / absRate)
                : oldWeight * dt;
            owner_.lifecycleProcess_->tallyRadiationEnergy(cellIndex, integratedForTally);

            if(owner_.parameters_.withEgTimeAvg && owner_.parameters_.withMultigroupOpacity)
            {
                if(owner_.parameters_.withMultigroupDDMC && data.groupCutoff > 0 &&
                    data.groupCutoff <= NumGroups)
                {
                    double const kT = units::k_boltz *
                        owner_.cells_[cellIndex].temperature;
                    GroupArray const energyCenters = owner_.opacity_->getEnergyCenters(owner_.energyBoundaries_);
                    std::array<double, NumGroups> fluorWeight{};
                    double fluorSum = 0.0;
                    if(wTh > 0.0 && kT > 0.0 && std::isfinite(kT))
                    {
                        for(std::size_t g = 0; g < data.groupCutoff; ++g)
                        {
                            double const bg = ddmc::PlanckBandMass(
                                owner_.energyBoundaries_, kT, g, g + 1);
                            double const sa = owner_.opacity_->CalcAbsorptionOpacity(
                                owner_.cells_[cellIndex], energyCenters[g]);
                            if(bg > 0.0 && sa > 0.0 && std::isfinite(bg) && std::isfinite(sa))
                            {
                                fluorWeight[g] = sa * bg;
                                fluorSum += fluorWeight[g];
                            }
                        }
                    }
                    if(wTh > 0.0 && fluorSum > 0.0)
                    {
                        if(g0 < data.groupCutoff)
                        {
                            owner_.lifecycleProcess_->tallyGroupRadiationEnergy(
                                cellIndex, g0, (1.0 - wTh) * integratedForTally);
                        }
                        for(std::size_t g = 0; g < data.groupCutoff; ++g)
                        {
                            if(fluorWeight[g] > 0.0)
                            {
                                owner_.lifecycleProcess_->tallyGroupRadiationEnergy(
                                    cellIndex, g,
                                    wTh * integratedForTally * (fluorWeight[g] / fluorSum));
                            }
                        }
                    }
                    else if(g0 < NumGroups)
                    {
                        owner_.lifecycleProcess_->tallyGroupRadiationEnergy(
                            cellIndex, g0, integratedForTally);
                    }
                }
                else if(g0 < NumGroups)
                {
                    owner_.lifecycleProcess_->tallyGroupRadiationEnergy(
                        cellIndex, g0, integratedForTally);
                }
            }

            double const weightBeforeAbsorption = particle.weight;
            particle.weight *= 1.0 + expFactor;
            particle.timeLeft -= dt;
            // The observer's energy budget counts what DDMC absorbs, cuts off and
            // leaves at census, as the IMC transport does for its packets.
            if(owner_.parameters_.postProcess.enabled and owner_.observer_)
            {
                owner_.observer_->addAbsorbedEnergy(weightBeforeAbsorption - particle.weight);
            }
        }

        if(std::abs(particle.weight) < particle.initialWeight * owner_.parameters_.weightCutoffFraction)
        {
            if(owner_.parameters_.postProcess.enabled and owner_.observer_)
            {
                owner_.observer_->addCutoffEnergy(particle.weight);
            }
            particle.radiationState.clearDDMC();
            functionality.change = ParticleStatus::REMOVE;
            if(!owner_.parameters_.noHydroFeedback)
            {
                owner_.lifecycleProcess_->tallyMaterialEnergy(cellIndex, particle.weight);
                if constexpr(radiation_imc_detail::has_member_momentum<ExtensivesT>::value &&
                                radiation_imc_detail::has_member_velocity<CellT>::value)
                {
                    if(useComovingFrame && owner_.parameters_.withHydro &&
                        !owner_.parameters_.diffusionPressureGradient)
                    {
                        owner_.lifecycleProcess_->tallyMomentum(cellIndex, particle.weight * owner_.cells_[cellIndex].velocity * owner_.inverseLightSpeedSquared());
                    }
                }
            }
            ++owner_.ddmcStepCount_;
            return true;
        }

        ++owner_.ddmcStepCount_;

        if(cutoffEvent)
        {
            ++owner_.ddmcCompressionCutoffCount_;
            owner_.ddmcCompressionCutoffEnergy_ += particle.weight;
            particle.radiationState.set(RadiationTransportState<PointT>::CompressionConverted);
            particle.frequency = std::nextafter(owner_.energyBoundaries_[data.groupCutoff], std::numeric_limits<double>::max());
            owner_.notePostProcessDDMCRedistribution(particle);
            particle.velocity = owner_.lifecycleProcess_->sampleRandomVelocity(owner_.cells_[cellIndex], particle);
            owner_.notePostProcessStochasticEvent(particle);
            finalizePolarization(particle.velocity);
            convertResidentToLab();
            particle.radiationState.clearDDMC();
            functionality.change = ParticleStatus::NO_CELL_MOVE;
            return true;
        }

        if(!particle.radiationState.isResident())
        {
            // Conversion inside the cell crosses no face, so it adds nothing to
            // the face-flux moment R = sum_f E_f n_f.
            particle.radiationState.set(RadiationTransportState<PointT>::DDMCMode);
            owner_.notePostProcessRepresentation(particle);
            particle.radiationState.set(RadiationTransportState<PointT>::DDMCCellResident);
            particle.radiationState.set(RadiationTransportState<PointT>::DDMCComovingFrame);
            // A DDMC resident has no microscopic location/direction.  Keeping a
            // controlled representative position avoids asking the transport
            // geometry to interpret a stale IMC ray on the next event.
            particle.location = owner_.componentGrid().GetMeshPoint(cellIndex);
            particle.velocity = owner_.lifecycleProcess_->sampleRandomVelocity(owner_.cells_[cellIndex], particle);
            owner_.notePostProcessStochasticEvent(particle);
        }

        if(censusEvent)
        {
            // Census is a representation boundary.  Reconstruct a valid IMC
            // packet before returning it to the manager; the next time step must
            // not carry a stale DDMC direction or frame.
            particle.location = owner_.positionSampler_(owner_.componentGrid(), cellIndex, owner_.rng_, owner_.dist_);
            if(owner_.componentGrid().IsPointOutsideBox(particle.location))
            {
                particle.location = owner_.componentGrid().GetMeshPoint(cellIndex);
            }
            if(owner_.parameters_.withMultigroupOpacity)
            {
                bool const inResidentBand = owner_.parameters_.withMultigroupDDMC &&
                    data.groupCutoff > 0 && data.groupCutoff <= NumGroups &&
                    particle.frequency >= owner_.energyBoundaries_[0] &&
                    particle.frequency < owner_.energyBoundaries_[data.groupCutoff];
                bool const thermalizedOnExit = (pTh > 0.0) &&
                    (owner_.lifecycleProcess_->randomUnitOpen(particle) < pTh);
                if(thermalizedOnExit || !inResidentBand)
                {
                    bool sampledResidentBand = false;
                    if(owner_.parameters_.withMultigroupDDMC and data.groupCutoff > 0 and data.groupCutoff <= NumGroups)
                    {
                        double const kT = units::k_boltz *
                            owner_.cells_[cellIndex].temperature;
                        double const bandMass = ddmc::PlanckBandMass(
                            owner_.energyBoundaries_, kT, 0, data.groupCutoff);
                        if(bandMass > 0.0)
                        {
                            double remaining = owner_.lifecycleProcess_->randomUnitOpen(particle) * bandMass;
                            for(std::size_t group = 0; group < data.groupCutoff; ++group)
                            {
                                double const groupMass = ddmc::PlanckBandMass(
                                    owner_.energyBoundaries_, kT, group, group + 1);
                                if(remaining <= groupMass || group + 1 == data.groupCutoff)
                                {
                                    double const localRandom = groupMass > 0.0
                                        ? std::clamp(remaining / groupMass, 0.0, 1.0)
                                        : owner_.lifecycleProcess_->randomUnitOpen(particle);
                                    particle.frequency = owner_.opacity_->SampleThermalEnergyInGroup(
                                        owner_.cells_[cellIndex], group, localRandom,
                                        owner_.energyBoundaries_);
                                    double const upperBand = owner_.energyBoundaries_[data.groupCutoff];
                                    particle.frequency = std::min(particle.frequency, std::nextafter(upperBand, owner_.energyBoundaries_[0]));
                                    owner_.notePostProcessDDMCRedistribution(particle);
                                    sampledResidentBand = true;
                                    break;
                                }
                                remaining -= groupMass;
                            }
                        }
                        else if(!useComptonDDMC)
                        {
                            StormError eo("RadiationIMC DDMC census has no resident-band Planck mass");
                            eo.addEntry("Cell index", cellIndex);
                            eo.addEntry("Group cutoff", data.groupCutoff);
                            throw eo;
                        }
                    }
                    if(!sampledResidentBand && !inResidentBand)
                    {
                        particle.frequency = owner_.opacity_->GetThermalEnergy(owner_.cells_[cellIndex], owner_.lifecycleProcess_->randomUnitOpen(particle), owner_.energyBoundaries_);
                        owner_.notePostProcessDDMCRedistribution(particle);
                    }
                }
                owner_.lifecycleProcess_->clampFrequencyToBounds(particle.frequency);
            }
            particle.velocity = owner_.lifecycleProcess_->sampleRandomVelocity(owner_.cells_[cellIndex], particle);
            owner_.notePostProcessStochasticEvent(particle);
            finalizePolarization(particle.velocity);
            convertResidentToLab();
            particle.radiationState.clearDDMC();
            if(owner_.observer_)
            {
                owner_.observer_->addTimedOutEnergy(particle.weight);
            }
            functionality.change = ParticleStatus::DONE;
            ++owner_.ddmcCensusCount_;
            return true;
        }

        double eventPick = owner_.lifecycleProcess_->randomUnitOpen(particle) * eventRate;
        if(eventPick <= effectiveTotalLeakRate)
        {
            double facePick = owner_.lifecycleProcess_->randomUnitOpen(particle) * effectiveTotalLeakRate;
            const DDMCFaceLeak *chosen = nullptr;
            std::size_t chosenIdx = 0;
            for(std::size_t fi = 0; fi < data.faceLeaks.size(); ++fi)
            {
                double const flRate = useResidentGroupLeak ? effFaceRates[fi].rate : data.faceLeaks[fi].rate;
                facePick -= flRate;
                if(facePick <= 0.0)
                {
                    chosen = &data.faceLeaks[fi];
                    chosenIdx = fi;
                    break;
                }
            }
            if(!chosen && !data.faceLeaks.empty())
            {
                chosenIdx = data.faceLeaks.size() - 1;
                chosen = &data.faceLeaks.back();
            }
            if(!chosen)
            {
                StormError eo("RadiationIMC DDMC could not resolve its selected leakage face");
                eo.addEntry("Cell index", cellIndex);
                eo.addEntry("Total leak rate", effectiveTotalLeakRate);
                eo.addEntry("Face count", data.faceLeaks.size());
                eo.addEntry("Event rate", eventRate);
                throw eo;
            }
            double const chosenRate = useResidentGroupLeak ? effFaceRates[chosenIdx].rate : chosen->rate;
            double const chosenDdmcRate = useResidentGroupLeak ? effFaceRates[chosenIdx].ddmcRate : chosen->ddmcRate;
            double const chosenAdvectiveRate = useResidentGroupLeak ? effFaceRates[chosenIdx].advectiveRate : chosen->advectiveRate;

            PointT leakFaceCenter = owner_.componentGrid().FaceCM(chosen->faceIndex);
            PointT nOut = chosen->outwardNormal;
            double nOutMag = fastabs(nOut);
            if(!(nOutMag > 0.0) || !std::isfinite(nOutMag))
            {
                StormError eo("RadiationIMC DDMC selected a face with an invalid outward normal");
                eo.addEntry("Cell index", cellIndex);
                eo.addEntry("Face index", chosen->faceIndex);
                eo.addEntry("Normal magnitude", nOutMag);
                eo.addEntry("Total leak rate", data.totalLeakRate);
                throw eo;
            }
            nOut = nOut / nOutMag;

            if(chosen->kind == ddmc::FaceKind::ThermalizingBoundary)
            {
                if(owner_.postProcessExternalSourceAbsorbInward_)
                {
                    double const sinkWeight = particle.weight;
                    if(owner_.parameters_.postProcess.enabled && owner_.observer_)
                    {
                        owner_.observer_->addCoreSinkEnergy(sinkWeight);
                    }
                    particle.radiationState.clearDDMC();
                    functionality.change = ParticleStatus::REMOVE;
                    ++owner_.ddmcExternalSourceThermalizationCount_;
                    owner_.ddmcExternalSourceThermalizedEnergy_ += std::abs(sinkWeight);
                    ++owner_.ddmcLeakCount_;
                    ++owner_.ddmcTransportLeakCount_;
                    return true;
                }

                auto const sourceFace = owner_.postProcessExternalSourceFaceIndex_.find(chosen->faceIndex);
                if(sourceFace == owner_.postProcessExternalSourceFaceIndex_.end() ||
                    sourceFace->second >= owner_.postProcessExternalSources_.size())
                {
                    throw StormError("DDMC selected an external-source face without an installed source");
                }
                PostProcessExternalSource const &source =
                    owner_.postProcessExternalSources_[sourceFace->second];
                if(radiation_imc_detail::ddmcStableCellID(
                        owner_.componentGrid(), cellIndex, owner_.cells_[cellIndex]) !=
                    source.cellID)
                {
                    throw StormError("DDMC selected an external-source face from the wrong transport cell");
                }

                nOut = source.outwardNormal / std::max(fastabs(source.outwardNormal), std::numeric_limits<double>::min());
                double const eventEnergy = std::abs(particle.weight);
                ++owner_.ddmcExternalSourceThermalizationCount_;
                owner_.ddmcExternalSourceThermalizedEnergy_ += eventEnergy;
                if(owner_.parameters_.withMultigroupOpacity)
                {
                    if constexpr(has_external_source_reflection_frequency<
                                     std::decay_t<decltype(*owner_.observerProcess_)>,
                                     CellT, PostProcessExternalSource, MCParticle>::value)
                    {
                        particle.frequency = owner_.observerProcess_->samplePostProcessExternalSourceReflectionFrequency(
                            owner_.cells_[cellIndex], source, particle);
                    }
                    else
                    {
                        particle.frequency = owner_.observerProcess_->samplePostProcessExternalSourcePlanckFrequency(
                            owner_.cells_[cellIndex]);
                    }
                    owner_.lifecycleProcess_->clampFrequencyToBounds(particle.frequency);
                    owner_.notePostProcessDDMCRedistribution(particle);
                }

                bool const leaveDDMCBand = owner_.parameters_.withMultigroupDDMC and
                                            data.groupCutoff < NumGroups and
                                            particle.frequency >= owner_.energyBoundaries_[data.groupCutoff];
                if(leaveDDMCBand)
                {
                    particle.velocity = owner_.lightSpeed() * owner_.observerProcess_->samplePostProcessExternalSourceDirection(nOut, particle);
    #ifdef MONTECARLO_POLARIZATION
                    if(owner_.polarizationEnabled())
                    {
                        particle.stokesQ = 0.0;
                        particle.stokesU = 0.0;
                        particle.polarizationInitialized = false;
                    }
    #endif
                    if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
                    {
                        if(useComovingFrame)
                        {
                            double const weightBeforeBoost = particle.weight;
                            radiation_imc_detail::lorentzTransformToLab<PointT>(particle, owner_.cells_[cellIndex], owner_.lightSpeed());
                            owner_.lifecycleProcess_->clampFrequencyToBounds(particle.frequency);
                            recordDopplerWork(weightBeforeBoost, particle.weight);
                        }
                    }
                    static constexpr double nudge = 1.0e-8;
                    particle.location = (1.0 - nudge) * source.location + nudge * owner_.componentGrid().GetMeshPoint(cellIndex);
                    particle.radiationState.clearDDMC();
                    functionality.change = ParticleStatus::NO_CELL_MOVE;
                    ++owner_.ddmcExternalSourceToIMCCount_;
                    owner_.ddmcExternalSourceToIMCEnergy_ += eventEnergy;
                    ++owner_.ddmcLeakCount_;
                    ++owner_.ddmcTransportLeakCount_;
                    return true;
                }

                particle.location = owner_.componentGrid().GetMeshPoint(cellIndex);
                particle.velocity = owner_.lifecycleProcess_->sampleRandomVelocity(owner_.cells_[cellIndex], particle);
                owner_.notePostProcessStochasticEvent(particle);
    #ifdef MONTECARLO_POLARIZATION
                if(owner_.polarizationEnabled())
                {
                    particle.stokesQ = 0.0;
                    particle.stokesU = 0.0;
                    particle.polarizationInitialized = false;
                }
    #endif
                particle.radiationState.set(RadiationTransportState<PointT>::DDMCMode);
                owner_.notePostProcessRepresentation(particle);
                particle.radiationState.set(RadiationTransportState<PointT>::DDMCCellResident);
                particle.radiationState.set(RadiationTransportState<PointT>::DDMCComovingFrame);
                functionality.change = ParticleStatus::NO_CELL_MOVE;
                ++owner_.ddmcExternalSourceStayDDMCCount_;
                ++owner_.ddmcLeakCount_;
                ++owner_.ddmcResidentLeakCount_;
                return true;
            }

            constexpr double DDMC_PI = 3.14159265358979323846;
            // Channels of the face: advection, DDMC diffusion, transport. A face
            // without advection draws exactly as before.
            bool advectiveHop = false;
            bool useDDMCChannel = false;
            if(chosenAdvectiveRate > 0.0)
            {
                double const channelPick = owner_.lifecycleProcess_->randomUnitOpen(particle) * chosenRate;
                advectiveHop = channelPick < chosenAdvectiveRate;
                useDDMCChannel = !advectiveHop && chosenDdmcRate > 0.0 &&
                    channelPick < chosenAdvectiveRate + chosenDdmcRate;
            }
            else
            {
                useDDMCChannel = chosenDdmcRate > 0.0 and
                    owner_.lifecycleProcess_->randomUnitOpen(particle) < chosenDdmcRate / chosenRate;
            }
            if(useComptonDDMC && chosen->targetDDMCEligible && gCurrent >= chosen->targetGroupCutoff)
            {
                advectiveHop = false;
                useDDMCChannel = false;
            }
            if(advectiveHop)
            {
                // Carried by the gas into the downstream DDMC cell. The resident
                // keeps its comoving weight and frequency (neighbouring comoving
                // frames differ at O(beta^2) for isotropic radiation) and adds
                // nothing to the face-flux moment, which estimates the diffusive
                // flux F0.
                particle.location = leakFaceCenter;
                particle.velocity = owner_.lifecycleProcess_->sampleRandomVelocity(owner_.cells_[cellIndex], particle);
                owner_.notePostProcessStochasticEvent(particle);
                particle.radiationState.set(RadiationTransportState<PointT>::DDMCMode);
                owner_.notePostProcessRepresentation(particle);
                particle.radiationState.set(RadiationTransportState<PointT>::DDMCCellResident);
                particle.radiationState.set(RadiationTransportState<PointT>::DDMCComovingFrame);
                functionality.change = ParticleStatus::CELL_MOVE;
                functionality.nextCellIndex = chosen->nextCellIndex;
                functionality.boundaryCrossing = owner_.componentGrid().IsPointOutsideBox(chosen->nextCellIndex);
                ++owner_.ddmcResidentLeakCount_;
                if(chosen->nextCellIndex >= owner_.componentGrid().GetPointNo())
                {
                    ++owner_.ddmcRemoteResidentLeakCount_;
                }
                ++owner_.ddmcAdvectiveLeakCount_;
                ++owner_.ddmcLeakCount_;
                return true;
            }
            double mu = useDDMCChannel
                ? SampleAsymptoticMu(owner_.lifecycleProcess_->randomUnitOpen(particle))
                : std::sqrt(owner_.lifecycleProcess_->randomUnitOpen(particle));
            double phiLeak = 2.0 * DDMC_PI * owner_.lifecycleProcess_->randomUnitOpen(particle);
            double sinTheta = std::sqrt(std::max(0.0, 1.0 - mu * mu));

            PointT helper = (std::abs(ScalarProd(
                nOut, PointT(1.0, 0.0, 0.0))) < 0.9)
                ? PointT(1.0, 0.0, 0.0)
                : PointT(0.0, 1.0, 0.0);
            PointT e1 = helper - ScalarProd(helper, nOut) * nOut;
            double e1Mag = fastabs(e1);
            if(e1Mag > 0.0)
            {
                e1 = e1 / e1Mag;
            }
            PointT e2 = CrossProduct(nOut, e1);
            double e2Mag = fastabs(e2);
            if(e2Mag > 0.0)
            {
                e2 = e2 / e2Mag;
            }

            PointT dir = mu * nOut + sinTheta * std::cos(phiLeak) * e1 + sinTheta * std::sin(phiLeak) * e2;
            double dirMag = fastabs(dir);
            if(dirMag > 0.0)
            {
                dir = dir / dirMag;
            }

            particle.location = leakFaceCenter;
            particle.velocity = dir * owner_.lightSpeed();

            bool const targetDDMC = useDDMCChannel && chosen->targetDDMCEligible;
            if(!targetDDMC and owner_.parameters_.withMultigroupDDMC and owner_.parameters_.withMultigroupOpacity)
            {
                std::size_t beginGroup = 0;
                if(chosen->targetDDMCEligible and chosen->targetGroupCutoff > 0 and chosen->targetGroupCutoff < data.groupCutoff)
                {
                    beginGroup = chosen->targetGroupCutoff;
                }
                bool const inExitBand =
                    particle.frequency >= owner_.energyBoundaries_[beginGroup] &&
                    particle.frequency < owner_.energyBoundaries_[data.groupCutoff];
                bool const thermalizedOnExit = (pTh > 0.0) &&
                    (owner_.lifecycleProcess_->randomUnitOpen(particle) < pTh);
                if(thermalizedOnExit || !inExitBand)
                {
                    double const kT = units::k_boltz * owner_.cells_[cellIndex].temperature;
                    double const bandMass = ddmc::PlanckBandMass(owner_.energyBoundaries_, kT, beginGroup, data.groupCutoff);
                    if(bandMass > 0.0)
                    {
                        double remaining = owner_.lifecycleProcess_->randomUnitOpen(particle) * bandMass;
                        for(std::size_t group = beginGroup; group < data.groupCutoff; ++group)
                        {
                            double const groupMass = ddmc::PlanckBandMass(owner_.energyBoundaries_, kT, group, group + 1);
                            if(remaining <= groupMass || group + 1 == data.groupCutoff)
                            {
                                double const localRandom = groupMass > 0.0
                                    ? std::clamp(remaining / groupMass, 0.0, 1.0)
                                    : owner_.lifecycleProcess_->randomUnitOpen(particle);
                                particle.frequency = owner_.opacity_->SampleThermalEnergyInGroup(owner_.cells_[cellIndex], group, localRandom, owner_.energyBoundaries_);
                                owner_.notePostProcessDDMCRedistribution(particle);
                                break;
                            }
                            remaining -= groupMass;
                        }
                    }
                }
            }

            if(!targetDDMC)
            {
                finalizePolarization(particle.velocity);
            }

            double const fluxWeightComoving = particle.weight;
            if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
            {
                if(useComovingFrame && !targetDDMC)
                {
                    CellT sourceCell = owner_.cells_[cellIndex];
                    sourceCell.velocity = owner_.cells_[cellIndex].velocity;
                    MCParticle transportParticle = particle;
                    radiation_imc_detail::lorentzTransformToLab<PointT>(transportParticle, sourceCell, owner_.lightSpeed());
                    recordDopplerWork(fluxWeightComoving, transportParticle.weight);
                    particle.velocity = transportParticle.velocity;
                    particle.frequency = transportParticle.frequency;
                    particle.weight = transportParticle.weight;
                }
            }

            std::size_t const diagnosticGroup = (targetDDMC or not owner_.parameters_.withMultigroupOpacity)?
                DDMC_DIAGNOSTIC_GREY_GROUP : owner_.opacity_->findGroup(particle.frequency, owner_.energyBoundaries_);
            this->recordDDMCDiagnosticEvent(targetDDMC ? DDMCDiagnosticEventKind::DDMCToDDMC : DDMCDiagnosticEventKind::DDMCToIMC,
                                            cellIndex, chosen->nextCellIndex, chosen->faceIndex,
                                            diagnosticGroup, fluxWeightComoving, data.groupCutoff,
                                            chosen->targetGroupCutoff,
                                            std::numeric_limits<double>::quiet_NaN(),
                                            std::numeric_limits<double>::quiet_NaN());

            // The face-flux moment needs the energy crossing each face along its
            // normal, R = sum_f E_f n_f, so that M F dt = R is the least-squares
            // fit of F.n_f = E_f/(A_f dt).  The sampled exit direction would bias
            // R by <mu> (about 0.71 for the asymptotic exit law).  The same vector
            // enters the target cell, whose outward normal on this face is -nOut.
            PointT const fluxContribution = fluxWeightComoving * nOut;
            this->addDDMCFluxContribution(cellIndex, fluxContribution);
            if(targetDDMC)
            {
                if(chosen->nextCellIndex < owner_.componentGrid().GetPointNo())
                {
                    this->addDDMCFluxContribution(chosen->nextCellIndex, fluxContribution);
                }
                else
                {
                    particle.radiationState.pendingFlux = fluxContribution;
                    particle.radiationState.set(RadiationTransportState<PointT>::PendingFlux);
                    owner_.notePostProcessRepresentation(particle);
                }
            }

            if(targetDDMC)
            {
                particle.radiationState.set(RadiationTransportState<PointT>::DDMCMode);
                owner_.notePostProcessRepresentation(particle);
                particle.radiationState.set(RadiationTransportState<PointT>::DDMCCellResident);
                particle.radiationState.set(RadiationTransportState<PointT>::DDMCComovingFrame);
            }
            else
            {
                particle.radiationState.clearDDMC();
            }

            functionality.change = ParticleStatus::CELL_MOVE;
            functionality.nextCellIndex = chosen->nextCellIndex;
            functionality.boundaryCrossing = owner_.componentGrid().IsPointOutsideBox(chosen->nextCellIndex);
            if(targetDDMC)
            {
                ++owner_.ddmcResidentLeakCount_;
                if(chosen->nextCellIndex >= owner_.componentGrid().GetPointNo())
                {
                    ++owner_.ddmcRemoteResidentLeakCount_;
                }
            }
            else
            {
                ++owner_.ddmcTransportLeakCount_;
            }
            ++owner_.ddmcLeakCount_;
        }
        else if(comptonExitRate > 0.0 && eventPick > effectiveTotalLeakRate + upscatterRate)
        {
            // Causal out-of-band Compton breakout: packet jumped above groupCutoff
            // at its hitting time dt with remaining particle.timeLeft > 0.
            double exitPick = owner_.lifecycleProcess_->randomUnitOpen(particle) * comptonExitRate;
            std::size_t targetGroup = data.groupCutoff;
            for(std::size_t gp = data.groupCutoff; gp < NumGroups; ++gp)
            {
                if(comptonExitRates[gp] > 0.0)
                {
                    targetGroup = gp;
                    exitPick -= comptonExitRates[gp];
                    if(exitPick <= 0.0)
                    {
                        break;
                    }
                }
            }
            ComptonCellData const &cdata = owner_.comptonData_[cellIndex];
            double const wBeforeExit = particle.weight;
            double const exitRatio = owner_.comptonGroupCenters_[targetGroup] /
                std::max(owner_.comptonGroupCenters_[gCurrent], std::numeric_limits<double>::min());
            particle.weight = wBeforeExit * exitRatio;
            double const exitComptonWork = particle.weight - wBeforeExit;
            if(exitComptonWork != 0.0)
            {
                if(owner_.parameters_.postProcess.enabled && owner_.observer_)
                {
                    owner_.observer_->addComptonWork(exitComptonWork);
                }
                else if(!owner_.parameters_.noHydroFeedback && !owner_.parameters_.postProcess.enabled)
                {
                    owner_.lifecycleProcess_->tallyMaterialEnergy(cellIndex, -exitComptonWork);
                }
            }
            particle.frequency = owner_.comptonProcess_->sampleExactComptonGroupFrequency(
                cdata, targetGroup, particle);
            owner_.lifecycleProcess_->clampFrequencyToBounds(particle.frequency);
            owner_.notePostProcessDDMCRedistribution(particle);
            particle.velocity = owner_.lifecycleProcess_->sampleRandomVelocity(
                owner_.cells_[cellIndex], particle);
            owner_.notePostProcessStochasticEvent(particle);
            exitDDMCToTransport(false);
            functionality.change = ParticleStatus::NO_CELL_MOVE;
            ++owner_.ddmcUpscatterCount_;
            return true;
        }
        else
        {
            if(!owner_.parameters_.withMultigroupDDMC)
            {
                finalizePolarization(particle.velocity);
                particle.radiationState.clearDDMC();
                if(owner_.observer_)
                {
                    owner_.observer_->addTimedOutEnergy(particle.weight);
                }
                functionality.change = ParticleStatus::DONE;
                ++owner_.ddmcCensusCount_;
                return true;
            }
            CellT &cell = owner_.cells_[cellIndex];
            GroupArray const cumulativeOpacity = owner_.opacity_->GetCumulativeOpacity(cell, owner_.energyBoundaries_);
            double const opacityCdfCoordinate =
                ddmc::UpperBandOpacityCdfCoordinate(cumulativeOpacity, data.groupCutoff, owner_.lifecycleProcess_->randomUnitOpen(particle));
            if(!std::isfinite(opacityCdfCoordinate))
            {
                StormError eo("RadiationIMC DDMC upscatter has no opacity-weighted upper frequency band");
                eo.addEntry("Cell index", cellIndex);
                eo.addEntry("Group cutoff", data.groupCutoff);
                eo.addEntry("Total emission weight", cumulativeOpacity.back());
                double const weightThroughCutoff = (data.groupCutoff > 0 and data.groupCutoff <= cumulativeOpacity.size())? cumulativeOpacity[data.groupCutoff - 1] : 0.0;
                eo.addEntry("Emission weight through cutoff", weightThroughCutoff);
                throw eo;
            }
            particle.frequency = owner_.opacity_->GetThermalEnergy(
                cell, opacityCdfCoordinate, owner_.energyBoundaries_);
            owner_.lifecycleProcess_->clampFrequencyToBounds(particle.frequency);
            owner_.notePostProcessDDMCRedistribution(particle);
            particle.velocity = owner_.lifecycleProcess_->sampleRandomVelocity(cell, particle);
            owner_.notePostProcessStochasticEvent(particle);
            exitDDMCToTransport(false);
            functionality.change = ParticleStatus::NO_CELL_MOVE;
            ++owner_.ddmcUpscatterCount_;
            return true;
        }
        return true;
    }

    void recordDDMCDiagnosticEvent(
        DDMCDiagnosticEventKind kind,
        std::size_t sourceCellIndex,
        std::size_t targetCellIndex,
        std::size_t faceIndex,
        std::size_t group,
        double energy,
        std::size_t sourceGroupCutoff,
        std::size_t targetGroupCutoff,
        double mu,
        double admissionProbability)
    {
        if(not owner_.parameters_.withDDMC or not owner_.parameters_.ddmcInterfaceDiagnostics)
        {
            return;
        }

        auto pointID = [this](std::size_t index)
        {
            if(index < owner_.ddmcPointCellID_.size() &&
                owner_.ddmcPointCellID_[index] !=
                    std::numeric_limits<std::size_t>::max())
            {
                return owner_.ddmcPointCellID_[index];
            }
            if(index < owner_.cells_.size())
            {
                return radiation_imc_detail::ddmcStableCellID(
                    owner_.componentGrid(), index, owner_.cells_[index]);
            }
            return std::numeric_limits<std::size_t>::max();
        };
        auto pointX = [this](std::size_t index)
        {
            if(index < owner_.componentGrid().getMeshPoints().size())
            {
                return static_cast<double>(owner_.componentGrid().GetMeshPoint(index)[0]);
            }
            return std::numeric_limits<double>::quiet_NaN();
        };

        std::size_t const sourceCellID = pointID(sourceCellIndex);
        std::size_t const targetCellID = pointID(targetCellIndex);
        DDMCDiagnosticEventKey const key{kind, faceIndex, sourceCellID, targetCellID, group};
        auto inserted = owner_.ddmcDiagnosticEvents_.emplace(key, DDMCDiagnosticEventAccumulator{});
        DDMCDiagnosticEventAccumulator &entry = inserted.first->second;
        if(inserted.second)
        {
            entry.faceIndex = faceIndex;
            entry.sourceCellID = sourceCellID;
            entry.targetCellID = targetCellID;
            entry.group = group;
            entry.sourceGroupCutoff = sourceGroupCutoff;
            entry.targetGroupCutoff = targetGroupCutoff;
            entry.faceX = owner_.componentGrid().FaceCM(faceIndex)[0];
            entry.sourceGeneratorX = pointX(sourceCellIndex);
            entry.targetGeneratorX = pointX(targetCellIndex);
        }

        ++entry.count;
        if(std::isfinite(energy))
        {
            entry.signedEnergy += energy;
            entry.absoluteEnergy += std::abs(energy);
        }
        if(std::isfinite(mu))
        {
            entry.muSum += mu;
            ++entry.muCount;
        }
        if(std::isfinite(admissionProbability))
        {
            entry.admissionProbabilitySum += admissionProbability;
            ++entry.admissionProbabilityCount;
        }
    }

    bool tryIMCToDDMCInterface(
        MCParticle &particle,
        Functionality &functionality,
        std::vector<MCParticle> &particlesToAdd,
        std::size_t sourceCellIndex,
        std::size_t targetCellIndex,
        std::size_t faceIndex)
    {
        if(sourceCellIndex >= owner_.cells_.size() ||
            targetCellIndex >= owner_.ddmcPointEligible_.size() ||
            owner_.componentGrid().IsPointOutsideBox(targetCellIndex) ||
            owner_.ddmcPointEligible_[targetCellIndex] == 0)
        {
            return false;
        }

        std::size_t const exchangedTargetID = owner_.ddmcPointCellID_[targetCellIndex];
        // A cell type without an explicit stable ID still needs a serial-safe
        // bypass key.  Distributed grids should provide the exchanged owner ID;
        // the point index is only a fallback for the local-only case.
        std::size_t const targetID = exchangedTargetID ==
            std::numeric_limits<std::size_t>::max()
            ? targetCellIndex : exchangedTargetID;
        if(particle.radiationState.bypassCellID == targetID)
        {
            return false;
        }

        PointT normal = owner_.componentGrid().Normal(faceIndex);
        double const normalMagnitude = fastabs(normal);
        if(!(normalMagnitude > 0.0) || !std::isfinite(normalMagnitude))
        {
            return false;
        }
        normal = normal / normalMagnitude;

        PointT const sourceCenter = owner_.componentGrid().GetMeshPoint(sourceCellIndex);
        PointT const targetCenter = owner_.componentGrid().GetMeshPoint(targetCellIndex);
        if(ScalarProd(normal, targetCenter - sourceCenter) < 0.0)
        {
            normal = -normal;
        }

        PointT faceVelocity{};
        if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
        {
            PointT targetVelocity = owner_.ddmcPointVelocity_[targetCellIndex];
            double const sourceDistance = std::abs(ScalarProd(
                owner_.componentGrid().FaceCM(faceIndex) - sourceCenter, normal));
            double const targetDistance = std::abs(ScalarProd(
                targetCenter - owner_.componentGrid().FaceCM(faceIndex), normal));
            double const distanceSum = sourceDistance + targetDistance;
            faceVelocity = distanceSum > 0.0
                ? (targetDistance * owner_.cells_[sourceCellIndex].velocity +
                    sourceDistance * targetVelocity) / distanceSum
                : 0.5 * (owner_.cells_[sourceCellIndex].velocity + targetVelocity);
        }

        MCParticle faceComoving = particle;
        MCParticle targetComoving = particle;
    #ifdef MONTECARLO_POLARIZATION
        if(owner_.polarizationEnabled())
        {
            polarization::initializeIfNeeded<PointT>(faceComoving);
        }
    #endif
        bool useVelocityFrames = false;
        if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
        {
            if((owner_.parameters_.withHydro && !owner_.parameters_.MMC &&
                !owner_.parameters_.staticScatterers) ||
                (owner_.parameters_.postProcess.enabled && owner_.parameters_.postProcess.useCellVelocities))
            {
                CellT faceCell = owner_.cells_[sourceCellIndex];
                CellT targetCell = faceCell;
                faceCell.velocity = faceVelocity;
                targetCell.velocity = owner_.ddmcPointVelocity_[targetCellIndex];
                radiation_imc_detail::lorentzTransformToComoving<PointT>(
                    faceComoving, faceCell, owner_.lightSpeed());
    #ifdef MONTECARLO_POLARIZATION
                if(owner_.polarizationEnabled())
                {
                    faceComoving.polarizationBasis = polarization::projectBasisToDirection(
                        faceComoving.polarizationBasis, faceComoving.velocity);
                }
    #endif
                targetComoving = faceComoving;
                radiation_imc_detail::lorentzTransformToLab<PointT>(
                    targetComoving, faceCell, owner_.lightSpeed());
                radiation_imc_detail::lorentzTransformToComoving<PointT>(
                    targetComoving, targetCell, owner_.lightSpeed());
                useVelocityFrames = true;
            }
        }

        std::size_t const sourceGroupCutoff = (sourceCellIndex < owner_.ddmcPointGroupCutoff_.size())? owner_.ddmcPointGroupCutoff_[sourceCellIndex] : 0;
        std::size_t const targetGroupCutoff = (targetCellIndex < owner_.ddmcPointGroupCutoff_.size())? owner_.ddmcPointGroupCutoff_[targetCellIndex] : 0;
        std::size_t const diagnosticGroup = owner_.parameters_.withMultigroupOpacity? owner_.opacity_->findGroup(targetComoving.frequency, owner_.energyBoundaries_) : DDMC_DIAGNOSTIC_GREY_GROUP;
        this->recordDDMCDiagnosticEvent(
            DDMCDiagnosticEventKind::IMCCandidate, sourceCellIndex,
            targetCellIndex, faceIndex, diagnosticGroup, faceComoving.weight,
            sourceGroupCutoff, targetGroupCutoff,
            std::numeric_limits<double>::quiet_NaN(),
            std::numeric_limits<double>::quiet_NaN());

        if(owner_.parameters_.withMultigroupDDMC and owner_.parameters_.withMultigroupOpacity)
        {
            std::size_t const cutoff = owner_.ddmcPointGroupCutoff_[targetCellIndex];
            double frequency = targetComoving.frequency;
            owner_.lifecycleProcess_->clampFrequencyToBounds(frequency);
            if(cutoff == 0 or cutoff > NumGroups or frequency >= owner_.energyBoundaries_[cutoff])
            {
                this->recordDDMCDiagnosticEvent(
                    DDMCDiagnosticEventKind::IMCFrequencyReject,
                    sourceCellIndex, targetCellIndex, faceIndex,
                    diagnosticGroup, faceComoving.weight, sourceGroupCutoff,
                    targetGroupCutoff,
                    std::numeric_limits<double>::quiet_NaN(),
                    std::numeric_limits<double>::quiet_NaN());
                return false;
            }
        }

        double const speed = fastabs(faceComoving.velocity);
        if(!(speed > 0.0) || !std::isfinite(speed))
        {
            return false;
        }
        double const mu = ScalarProd(faceComoving.velocity / speed, normal);
        if(!(mu > 0.0) || !std::isfinite(mu))
        {
            return false;
        }
        ++owner_.ddmcInterfaceIncidentCount_;
        owner_.ddmcInterfaceMinimumMu_ = std::min(owner_.ddmcInterfaceMinimumMu_, mu);

        double movingFactor = 1.0;
        auto bypassMovingInterface = [&]()
        {
            this->recordDDMCDiagnosticEvent(
                DDMCDiagnosticEventKind::IMCBypass, sourceCellIndex,
                targetCellIndex, faceIndex, diagnosticGroup, faceComoving.weight,
                sourceGroupCutoff, targetGroupCutoff, mu,
                std::numeric_limits<double>::quiet_NaN());
            ++owner_.ddmcMovingInterfaceBypassCount_;
            ++owner_.ddmcInterfaceBypassCount_;
            functionality.change = ParticleStatus::CELL_MOVE;
            functionality.nextCellIndex = targetCellIndex;
            return true;
        };

        if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
        {
            if(useVelocityFrames and owner_.parameters_.ddmcUseMovingInterfaceCorrection)
            {
                double const betaNormal = -ScalarProd(faceVelocity, normal) * owner_.inverseLightSpeed();
                if(not std::isfinite(betaNormal) or std::abs(betaNormal) > owner_.parameters_.ddmcMaxInterfaceVelocityOverC)
                {
                    ++owner_.ddmcInterfaceGuFallbackCount_;
                    particle.radiationState.bypassCellID = targetID;
                    return bypassMovingInterface();
                }
                movingFactor = ddmc::MovingFactor(mu, betaNormal);
                if(std::isfinite(movingFactor))
                {
                    owner_.ddmcMovingInterfaceMaxFactor_ = std::max(owner_.ddmcMovingInterfaceMaxFactor_, movingFactor);
                }
                if(!(movingFactor > 0.0) or not std::isfinite(movingFactor) or movingFactor > owner_.parameters_.ddmcMaxMovingInterfaceWeightCorrection)
                {
                    ++owner_.ddmcInterfaceGuFallbackCount_;
                    particle.radiationState.bypassCellID = targetID;
                    return bypassMovingInterface();
                }
                ++owner_.ddmcInterfaceGuAppliedCount_;
            }
        }

        double const targetWeight = owner_.parameters_.ddmcInterfaceTargetWeightRatio * std::max(std::abs(particle.weight), std::numeric_limits<double>::min());
        std::size_t requiredSplitCount = 1;
        if(targetWeight > 0.0)
        {
            requiredSplitCount = static_cast<std::size_t>(std::ceil(std::abs(faceComoving.weight * movingFactor) / targetWeight));
            requiredSplitCount = std::max<std::size_t>(1, requiredSplitCount);
        }
        if(requiredSplitCount > std::max<std::size_t>(1, owner_.parameters_.ddmcMaxInterfaceSplits))
        {
            particle.radiationState.bypassCellID = targetID;
            return bypassMovingInterface();
        }

        double const targetOpacity = owner_.ddmcPointSigmaDiffusion_[targetCellIndex];
        double const targetDistance = std::abs(ScalarProd(targetCenter - owner_.componentGrid().FaceCM(faceIndex), normal));
        double admission = ddmc::StaticAdmissionProbability(mu, targetOpacity, targetDistance);
        if(targetCellIndex < owner_.ddmcPointSingleScatterAlbedo_.size())
        {
            const double coefficient = ddmc::Densmore2006CellCoefficient(targetOpacity, owner_.ddmcPointSingleScatterAlbedo_[targetCellIndex], targetDistance);
            if(ddmc::IsProbabilisticDensmore2006Coefficient(coefficient))
            {
                admission = ddmc::Densmore2006AdmissionProbability(mu, coefficient);
            }
            // Outside Eq. (59)'s probabilistic range, retain the paired
            // legacy admission probability initialized above.
        }
        this->recordDDMCDiagnosticEvent(
            DDMCDiagnosticEventKind::IMCIncident, sourceCellIndex,
            targetCellIndex, faceIndex, diagnosticGroup, faceComoving.weight,
            sourceGroupCutoff, targetGroupCutoff, mu, admission);

        if(owner_.lifecycleProcess_->randomUnitOpen(particle) > admission)
        {
            ++owner_.ddmcInterfaceReflectedCount_;
            // Diffuse-albedo rejection stays in the source IMC cell.  The
            // incoming direction is not reflected specularly at a transport-
            // diffusion interface.
            constexpr double pi = 3.14159265358979323846;
            double const reflectedMu = std::sqrt(owner_.lifecycleProcess_->randomUnitOpen(particle));
            owner_.notePostProcessStochasticEvent(particle);
            double const sinTheta = std::sqrt(
                std::max(0.0, 1.0 - reflectedMu * reflectedMu));
            double const phi = 2.0 * pi * owner_.lifecycleProcess_->randomUnitOpen(particle);
            PointT helper = std::abs(ScalarProd(normal, PointT(1.0, 0.0, 0.0))) < 0.9
                ? PointT(1.0, 0.0, 0.0) : PointT(0.0, 1.0, 0.0);
            PointT e1 = helper - ScalarProd(helper, normal) * normal;
            e1 = e1 / std::max(fastabs(e1), std::numeric_limits<double>::min());
            PointT e2 = CrossProduct(normal, e1);
            e2 = e2 / std::max(fastabs(e2), std::numeric_limits<double>::min());
            PointT const reflectedDir =
                -reflectedMu * normal +
                sinTheta * std::cos(phi) * e1 +
                sinTheta * std::sin(phi) * e2;
            if(owner_.compressionClockExpired(particle))
            {
                // Frozen-flow dynamical-time budget exhausted: reflect in the
                // lab frame so repeated interface bounces cannot compound weight.
                particle.velocity = owner_.lightSpeed() * reflectedDir;
            }
            else
            {
                double const weightBeforeReflect = particle.weight;
                faceComoving.velocity = owner_.lightSpeed() * reflectedDir;
                if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
                {
                    if(useVelocityFrames)
                    {
                        CellT faceCell = owner_.cells_[sourceCellIndex];
                        faceCell.velocity = faceVelocity;
                        radiation_imc_detail::lorentzTransformToLab<PointT>(
                            faceComoving, faceCell, owner_.lightSpeed());
                    }
                }
                particle.velocity = faceComoving.velocity;
                particle.frequency = faceComoving.frequency;
                particle.weight = faceComoving.weight;
                if(owner_.parameters_.postProcess.enabled && owner_.observer_)
                {
                    double const work = particle.weight - weightBeforeReflect;
                    if(work != 0.0)
                    {
                        owner_.observer_->addDopplerWork(work);
                    }
                }
            }
    #ifdef MONTECARLO_POLARIZATION
            if(owner_.polarizationEnabled())
            {
                // The reflected light is the diffusive side's isotropic
                // re-emission, which carries no memory of the incident
                // polarization: unpolarized, as on the leak paths. Keeping
                // the incident Q/U on the new direction (with the basis
                // projected onto it) made up polarization oriented by the
                // projection geometry.
                particle.stokesQ = 0.0;
                particle.stokesU = 0.0;
                particle.polarizationInitialized = false;
            }
    #endif
            particle.location = (1.0 - 1.0e-10) * owner_.componentGrid().FaceCM(faceIndex) +
                1.0e-10 * sourceCenter;
            functionality.change = ParticleStatus::NO_CELL_MOVE;
            this->recordDDMCDiagnosticEvent(
                DDMCDiagnosticEventKind::IMCReflected, sourceCellIndex,
                targetCellIndex, faceIndex, diagnosticGroup, faceComoving.weight,
                sourceGroupCutoff, targetGroupCutoff, mu, admission);
            return true;
        }

        double const weightBeforeAdmit = particle.weight;
        faceComoving.weight *= movingFactor;
        targetComoving = faceComoving;
        ++owner_.ddmcInterfaceAdmittedCount_;
        if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
        {
            if(useVelocityFrames)
            {
                CellT faceCell = owner_.cells_[sourceCellIndex];
                CellT targetCell = faceCell;
                faceCell.velocity = faceVelocity;
                targetCell.velocity = owner_.ddmcPointVelocity_[targetCellIndex];
                targetComoving = faceComoving;
                radiation_imc_detail::lorentzTransformToLab<PointT>(
                    targetComoving, faceCell, owner_.lightSpeed());
                radiation_imc_detail::lorentzTransformToComoving<PointT>(
                    targetComoving, targetCell, owner_.lightSpeed());
    #ifdef MONTECARLO_POLARIZATION
                if(owner_.polarizationEnabled())
                {
                    targetComoving.polarizationBasis = polarization::projectBasisToDirection(
                        targetComoving.polarizationBasis, targetComoving.velocity);
                }
    #endif
            }
        }
        double const admittedTargetWeight = targetComoving.weight;
        if(owner_.parameters_.postProcess.enabled && owner_.observer_)
        {
            double const work = admittedTargetWeight - weightBeforeAdmit;
            if(work != 0.0)
            {
                owner_.observer_->addDopplerWork(work);
            }
        }
        std::size_t splitCount = requiredSplitCount;
        // Additional packets are inserted directly into a local target.  A
        // remote target keeps one unbiased corrected-weight packet.
        if(targetCellIndex >= owner_.componentGrid().GetPointNo())
        {
            splitCount = 1;
        }
        targetComoving.weight /= static_cast<double>(splitCount);
        particle.weight = targetComoving.weight;
        particle.frequency = targetComoving.frequency;
        // initialWeight is the packet's emission weight and stays fixed through the
        // time step; a split only divides it among the copies by their number.
        // The moving-interface correction (movingFactor) and frame changes alter
        // the weight but not this reference, so w/w0 changes by those factors.
        particle.initialWeight /= static_cast<double>(splitCount);
    #ifdef MONTECARLO_POLARIZATION
        if(owner_.polarizationEnabled())
        {
            particle.stokesQ = targetComoving.stokesQ;
            particle.stokesU = targetComoving.stokesU;
            particle.polarizationBasis = targetComoving.polarizationBasis;
            particle.polarizationInitialized = targetComoving.polarizationInitialized;
        }
    #endif
        particle.radiationState.set(RadiationTransportState<PointT>::DDMCMode);
        owner_.notePostProcessRepresentation(particle);
        particle.radiationState.set(
            RadiationTransportState<PointT>::DDMCCellResident);
        particle.radiationState.set(
            RadiationTransportState<PointT>::DDMCComovingFrame);
        particle.radiationState.clearPendingFlux();
        {
            // Energy entering the target counts as -E n_out in the face-flux
            // moment; `normal` points into the target, so n_out = -normal.
            PointT const contribution = admittedTargetWeight * normal;
            if(targetCellIndex < owner_.componentGrid().GetPointNo())
            {
                this->addDDMCFluxContribution(targetCellIndex, contribution);
                ++owner_.ddmcInterfaceFluxTallyCount_;
            }
            else
            {
                particle.radiationState.pendingFlux = contribution;
                particle.radiationState.set(
                    RadiationTransportState<PointT>::PendingFlux);
                owner_.notePostProcessRepresentation(particle);
            }
        }
        particle.location = owner_.componentGrid().FaceCM(faceIndex);
        particle.velocity = owner_.lifecycleProcess_->sampleRandomVelocity(
            owner_.cells_[sourceCellIndex], particle);
        owner_.notePostProcessStochasticEvent(particle);
    #ifdef MONTECARLO_POLARIZATION
        if(owner_.polarizationEnabled())
        {
            particle.polarizationBasis = polarization::projectBasisToDirection(
                particle.polarizationBasis, particle.velocity);
        }
    #endif
        functionality.change = ParticleStatus::CELL_MOVE;
        functionality.nextCellIndex = targetCellIndex;
        for(std::size_t copy = 1; copy < splitCount; ++copy)
        {
            MCParticle extra = particle;
            extra.id = std::numeric_limits<std::size_t>::max();
            extra.cellID = targetID;
            extra.cellIndex = targetCellIndex;
            extra.location = targetCenter;
            particlesToAdd.push_back(std::move(extra));
            ++owner_.ddmcInterfaceSplitPacketCount_;
        }
        this->recordDDMCDiagnosticEvent(
            DDMCDiagnosticEventKind::IMCAdmitted, sourceCellIndex,
            targetCellIndex, faceIndex, diagnosticGroup, admittedTargetWeight,
            sourceGroupCutoff, targetGroupCutoff, mu, admission);
        return true;
    }

    bool keepDDMCThermalBoundaryParticle(MCParticle &particle)
    {
        std::size_t const cellIndex = particle.cellIndex;
        if(!owner_.parameters_.withDDMC || !owner_.componentBoundary() ||
           cellIndex >= owner_.componentGrid().GetPointNo() ||
           cellIndex >= owner_.ddmcCellData_.size() ||
           !owner_.ddmcCellData_[cellIndex].eligible)
        {
            return true;
        }

        PointT const cellCenter =
            owner_.componentGrid().GetMeshPoint(cellIndex);
        std::size_t sourceFace = std::numeric_limits<std::size_t>::max();
        PointT outwardNormal{};
        double centerToFaceDistance = 0.0;
        double closestPlaneDistance = std::numeric_limits<double>::infinity();
        for(std::size_t faceIdx :
            owner_.componentGrid().GetCellFaces(cellIndex))
        {
            const std::pair<std::size_t, std::size_t> &neighbors =
                owner_.componentGrid().GetFaceNeighbors(faceIdx);
            std::size_t const nextCellIndex =
                neighbors.first == cellIndex
                ? neighbors.second : neighbors.first;
            if(!owner_.componentGrid().IsPointOutsideBox(nextCellIndex) ||
               owner_.componentBoundary()->getDDMCBoundaryFaceBehavior(
                   faceIdx, cellIndex, nextCellIndex) !=
                   DDMCBoundaryFaceBehavior::ThermalSource)
            {
                continue;
            }

            PointT normal = owner_.componentGrid().Normal(faceIdx);
            double const normalMagnitude = fastabs(normal);
            if(!(normalMagnitude > 0.0) ||
               !std::isfinite(normalMagnitude))
            {
                continue;
            }
            normal = normal / normalMagnitude;
            if(ScalarProd(
                   normal,
                   owner_.componentGrid().GetMeshPoint(nextCellIndex) -
                       cellCenter) < 0.0)
            {
                normal = -normal;
            }

            double const speed = fastabs(particle.velocity);
            if(!(speed > 0.0) ||
               ScalarProd(particle.velocity / speed, normal) >= 0.0)
            {
                continue;
            }
            double const cellDistance = std::abs(ScalarProd(
                owner_.componentGrid().FaceCM(faceIdx) - cellCenter, normal));
            double const planeDistance = std::abs(ScalarProd(
                particle.location - owner_.componentGrid().FaceCM(faceIdx),
                normal));
            double const faceScale = std::max(
                {cellDistance,
                 std::sqrt(owner_.componentGrid().GetArea(faceIdx)),
                 std::numeric_limits<double>::min()});
            if(planeDistance <= 1.0e-8 * faceScale &&
               planeDistance < closestPlaneDistance)
            {
                sourceFace = faceIdx;
                outwardNormal = normal;
                centerToFaceDistance = cellDistance;
                closestPlaneDistance = planeDistance;
            }
        }
        if(sourceFace == std::numeric_limits<std::size_t>::max())
        {
            return true;
        }

        MCParticle targetComoving = particle;
        if constexpr(has_member_velocity<CellT>::value)
        {
            if((owner_.parameters_.withHydro &&
                !owner_.parameters_.MMC &&
                !owner_.parameters_.staticScatterers) ||
               (owner_.parameters_.postProcess.enabled &&
                owner_.parameters_.postProcess.useCellVelocities))
            {
                lorentzTransformToComoving<PointT>(
                    targetComoving, owner_.cells_[cellIndex],
                    owner_.lightSpeed());
            }
        }
        if(owner_.parameters_.withMultigroupOpacity)
        {
            owner_.lifecycleProcess_->clampFrequencyToBounds(targetComoving.frequency);
        }
        // Only multigroup DDMC has a diffusive band; grey DDMC leaves
        // groupCutoff at zero and admits every frequency.
        if(owner_.parameters_.withMultigroupDDMC &&
           owner_.parameters_.withMultigroupOpacity)
        {
            std::size_t const groupCutoff =
                owner_.ddmcCellData_[cellIndex].groupCutoff;
            if(groupCutoff == 0 || groupCutoff > NumGroups ||
               targetComoving.frequency >=
                   owner_.energyBoundaries_[groupCutoff])
            {
                return true;
            }
        }

        double const speed = fastabs(targetComoving.velocity);
        if(!(speed > 0.0) || !std::isfinite(speed))
        {
            return true;
        }
        double const mu = std::clamp(
            -ScalarProd(
                targetComoving.velocity / speed, outwardNormal),
            0.0, 1.0);
        DDMCCellData const &data = owner_.ddmcCellData_[cellIndex];
        double admission = ddmc::StaticAdmissionProbability(
            mu, data.sigmaDiffusion, centerToFaceDistance);
        double const coefficient = ddmc::Densmore2006CellCoefficient(
            data.sigmaDiffusion, data.singleScatterAlbedo,
            centerToFaceDistance);
        if(std::isfinite(coefficient))
        {
            admission = ddmc::Densmore2006AdmissionProbability(
                mu, coefficient);
        }

        if(particle.rngKey == std::numeric_limits<std::uint64_t>::max())
        {
            owner_.lifecycleProcess_->initializeParticleRNG(particle);
        }
        if(owner_.lifecycleProcess_->randomUnitOpen(particle) > admission)
        {
            return false;
        }

        particle.velocity = targetComoving.velocity;
        particle.frequency = targetComoving.frequency;
        particle.weight = targetComoving.weight;
        // Energy entering through the source face counts as -E n_out.
        this->addDDMCFluxContribution(cellIndex, -particle.weight * outwardNormal);
        particle.radiationState.set(RadiationTransportState<PointT>::DDMCMode);
        owner_.notePostProcessRepresentation(particle);
        particle.radiationState.set(RadiationTransportState<PointT>::DDMCCellResident);
        particle.radiationState.set(RadiationTransportState<PointT>::DDMCComovingFrame);
        particle.location = cellCenter;
        particle.velocity = owner_.lifecycleProcess_->sampleRandomVelocity(owner_.cells_[cellIndex], particle);
        owner_.notePostProcessStochasticEvent(particle);
        return true;
    }

    std::string getDDMCFaceDiagnosticsTSV(double xMin, double xMax) const
    {
        std::ostringstream out;
        out << std::setprecision(17);
        if(not owner_.parameters_.withDDMC or not owner_.parameters_.ddmcInterfaceDiagnostics)
        {
            return out.str();
        }
        for(std::size_t cellIndex = 0; cellIndex < owner_.ddmcCellData_.size(); ++cellIndex)
        {
            DDMCCellData const &data = owner_.ddmcCellData_[cellIndex];
            std::size_t const sourceID = cellIndex < owner_.ddmcPointCellID_.size()
                ? owner_.ddmcPointCellID_[cellIndex]
                : radiation_imc_detail::ddmcStableCellID(
                    owner_.componentGrid(), cellIndex, owner_.cells_[cellIndex]);
            double const sourceGeneratorX =
                owner_.componentGrid().GetMeshPoint(cellIndex)[0];
            double const sourceCellCMX = owner_.componentGrid().GetCellCM(cellIndex)[0];
            double const volume = owner_.componentGrid().GetVolume(cellIndex);
            for(DDMCFaceLeak const &face :
                data.faceLeaks)
            {
                PointT const center = owner_.componentGrid().FaceCM(face.faceIndex);
                if(center[0] < xMin || center[0] > xMax)
                {
                    continue;
                }

                std::size_t const target = face.nextCellIndex;
                std::size_t const targetID = target < owner_.ddmcPointCellID_.size()
                    ? owner_.ddmcPointCellID_[target]
                    : std::numeric_limits<std::size_t>::max();
                double const targetGeneratorX =
                    target < owner_.componentGrid().getMeshPoints().size()
                    ? static_cast<double>(owner_.componentGrid().GetMeshPoint(target)[0])
                    : std::numeric_limits<double>::quiet_NaN();
                int const targetEligible = target < owner_.ddmcPointEligible_.size()
                    ? owner_.ddmcPointEligible_[target] : 0;
                double const targetSigma =
                    target < owner_.ddmcPointSigmaDiffusion_.size()
                    ? owner_.ddmcPointSigmaDiffusion_[target] : 0.0;
                double const targetD =
                    target < owner_.ddmcPointDiffusionCoefficient_.size()
                    ? owner_.ddmcPointDiffusionCoefficient_[target] : 0.0;

                out << sourceID << '\t' << targetID
                    << '\t' << face.faceIndex
                    << '\t' << sourceGeneratorX
                    << '\t' << sourceCellCMX
                    << '\t' << targetGeneratorX
                    << '\t' << center[0]
                    << '\t' << volume
                    << '\t' << data.groupCutoff
                    << '\t' << face.targetGroupCutoff
                    << '\t' << (data.eligible ? 1 : 0)
                    << '\t' << targetEligible
                    << '\t' << data.sigmaDiffusion
                    << '\t' << targetSigma
                    << '\t' << data.diffusionCoefficient
                    << '\t' << targetD
                    << '\t' << face.sourceDistanceToFace
                    << '\t' << face.targetDistanceToFace
                    << '\t' << face.area
                    << '\t' << face.conductance
                    << '\t' << face.internalRate
                    << '\t' << face.boundaryRate
                    << '\t' << face.sourceBandMass
                    << '\t' << face.commonBandMass
                    << '\t' << face.ddmcFraction
                    << '\t' << face.ddmcRate
                    << '\t' << face.transportRate
                    << '\t' << face.rate
                    << '\n';
            }
        }
        return out.str();
    }

    std::string getDDMCInterfaceEventDiagnosticsTSV(double xMin, double xMax) const
    {
        std::ostringstream out;
        out << std::setprecision(17);
        if(not owner_.parameters_.withDDMC or not owner_.parameters_.ddmcInterfaceDiagnostics)
        {
            return out.str();
        }

        auto eventName = [](DDMCDiagnosticEventKind kind)
        {
            switch(kind)
            {
                case DDMCDiagnosticEventKind::IMCCandidate:
                    return "imc_candidate";
                case DDMCDiagnosticEventKind::IMCFrequencyReject:
                    return "imc_frequency_reject";
                case DDMCDiagnosticEventKind::IMCIncident:
                    return "imc_incident";
                case DDMCDiagnosticEventKind::IMCAdmitted:
                    return "imc_admitted";
                case DDMCDiagnosticEventKind::IMCReflected:
                    return "imc_reflected";
                case DDMCDiagnosticEventKind::IMCBypass:
                    return "imc_bypass";
                case DDMCDiagnosticEventKind::DDMCToDDMC:
                    return "ddmc_to_ddmc";
                case DDMCDiagnosticEventKind::DDMCToIMC:
                    return "ddmc_to_imc";
            }
            return "unknown";
        };

        for(auto const &item : owner_.ddmcDiagnosticEvents_)
        {
            DDMCDiagnosticEventKey const &key = item.first;
            DDMCDiagnosticEventAccumulator const &entry = item.second;
            if(entry.faceX < xMin || entry.faceX > xMax)
            {
                continue;
            }
            long long const outputGroup = key.group == DDMC_DIAGNOSTIC_GREY_GROUP
                ? -1LL : static_cast<long long>(key.group);
            out << eventName(key.kind)
                << '\t' << entry.sourceCellID
                << '\t' << entry.targetCellID
                << '\t' << entry.faceIndex
                << '\t' << entry.sourceGeneratorX
                << '\t' << entry.targetGeneratorX
                << '\t' << entry.faceX
                << '\t' << outputGroup
                << '\t' << entry.sourceGroupCutoff
                << '\t' << entry.targetGroupCutoff
                << '\t' << entry.count
                << '\t' << entry.signedEnergy
                << '\t' << entry.absoluteEnergy
                << '\t' << entry.muSum
                << '\t' << entry.muCount
                << '\t' << entry.admissionProbabilitySum
                << '\t' << entry.admissionProbabilityCount
                << '\n';
        }
        return out.str();
    }

};

} // namespace STORM::radiation_imc_detail

#endif // STORM_RADIATION_DDMCENGINE_HPP
