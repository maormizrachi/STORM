// RadiationIMC's member functions for the DDMC accelerator (declared in RadiationIMC.hpp)
#ifndef STORM_RADIATION_IMC_DDMC_HPP
#define STORM_RADIATION_IMC_DDMC_HPP

#include "../RadiationIMC.hpp"

namespace STORM {

// DDMC residents are carried in the comoving frame of their cell.
STORM_RADIATION_IMC_TEMPLATE
bool STORM_RADIATION_IMC::comovingFrameActive() const
{
    if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
    {
        return (this->parameters_.withHydro && !this->parameters_.MMC &&
                !this->parameters_.staticScatterers) ||
               (this->parameters_.postProcess.enabled &&
                this->parameters_.postProcess.useCellVelocities);
    }
    return false;
}

// div(v E0): packets keep lab positions on a mesh frozen during transport,
// so the gas carries DDMC radiation only through these upwind leaks.
STORM_RADIATION_IMC_TEMPLATE
bool STORM_RADIATION_IMC::advectionActive() const
{
    return this->parameters_.ddmcAdvection && comovingFrameActive();
}

// Gas velocity across a face along `normal`, the mean of the two cells'.
// The velocity divergence and the advection leaks share it, so that the
// leak rates out of a cell minus those into it sum to its divergence.
STORM_RADIATION_IMC_TEMPLATE
double STORM_RADIATION_IMC::faceNormalVelocity(std::size_t cellIndex, std::size_t nextCellIndex, const PointT &normal) const
{
    if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
    {
        return 0.5 * ScalarProd(
            this->cells_[cellIndex].velocity + this->ddmcPointVelocity_[nextCellIndex], normal);
    }
    else
    {
        (void) cellIndex;
        (void) nextCellIndex;
        (void) normal;
        return 0.0;
    }
}

STORM_RADIATION_IMC_TEMPLATE
double STORM_RADIATION_IMC::computeDDMCFaceDiffusionCoefficient(const CellT &cell, double faceTemperature,
    std::size_t groupCutoff) const
{
    if(!(faceTemperature > 0.0) || !std::isfinite(faceTemperature))
    {
        return 0.0;
    }

    if constexpr(NumGroups == 1)
    {
        const double sigmaTotal = this->opacity_->CalcPlanckOpacityAtTemperature(cell, faceTemperature) +
                                    this->opacity_->CalcScatteringOpacityAtTemperature(cell, faceTemperature);
        return (sigmaTotal > 0.0 and std::isfinite(sigmaTotal))? this->lightSpeed() / (3.0 * sigmaTotal) : 0.0;
    }
    else
    {
        const GroupArray energyCenters = this->opacity_->getEnergyCenters(this->energyBoundaries_);
        const std::size_t cutoff = std::min(groupCutoff, NumGroups);
        const double kT = units::k_boltz * faceTemperature;
        double totalBandMass = 0.0;
        double weightedInverseOpacity = 0.0;
        for(std::size_t group = 0; group < cutoff; ++group)
        {
            const double absorption = this->opacity_->CalcAbsorptionOpacityAtTemperature(cell, energyCenters[group], faceTemperature);
            const double scattering = this->opacity_->CalcScatteringOpacityAtTemperature(cell, energyCenters[group], faceTemperature);
            const double sigmaTotal = absorption + scattering;
            const double bandMass = ddmc::PlanckBandMass(this->energyBoundaries_, kT, group, group + 1);
            if(!(sigmaTotal > 0.0) or not std::isfinite(sigmaTotal) or not (bandMass >= 0.0) or not std::isfinite(bandMass))
            {
                return 0.0;
            }
            totalBandMass += bandMass;
            weightedInverseOpacity += bandMass / sigmaTotal;
        }
        return (totalBandMass > 0.0 and weightedInverseOpacity > 0.0)? (this->lightSpeed() / 3.0) * weightedInverseOpacity / totalBandMass : 0.0;
    }
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::precomputeDDMCData()
{
    const std::size_t Ncells = this->grid.GetPointNo();
    this->ddmcCellData_.assign(Ncells, DDMCCellData{});
    this->ddmcDiagnostics_.leakReciprocityResidualMax = 0.0;
    this->ddmcDiagnostics_.leakReciprocityCheckCount = 0;
    this->ddmcDiagnostics_.residentLeakCount = 0;
    this->ddmcDiagnostics_.transportLeakCount = 0;
    this->ddmcDiagnostics_.remoteResidentLeakCount = 0;
    this->ddmcDiagnostics_.mpiFaceFluxReductionCount = 0;
    this->ddmcDiagnostics_.leakInvalidGeometryCount = 0;
    this->ddmcDiagnostics_.unsupportedBoundaryFaceCount = 0;
    this->ddmcDiagnostics_.interfaceIncidentCount = 0;
    this->ddmcDiagnostics_.interfaceAdmittedCount = 0;
    this->ddmcDiagnostics_.interfaceReflectedCount = 0;
    this->ddmcDiagnostics_.interfaceGuAppliedCount = 0;
    this->ddmcDiagnostics_.interfaceGuFallbackCount = 0;
    this->ddmcDiagnostics_.interfaceBypassCount = 0;
    this->ddmcDiagnostics_.interfaceSplitPacketCount = 0;
    this->ddmcDiagnostics_.interfaceFluxTallyCount = 0;
    this->ddmcDiagnostics_.interfaceMinimumMu = std::numeric_limits<double>::infinity();
    this->ddmcDiagnostics_.diagnosticEvents.clear();
    this->ddmcDiagnostics_.externalSourceCandidateFaceCount = 0;
    this->ddmcDiagnostics_.externalSourceAcceleratedFaceCount = 0;
    this->ddmcDiagnostics_.externalSourceExplicitFallbackFaceCount = 0;
    this->ddmcDiagnostics_.externalSourceInteriorExcludedCellCount = 0;
    this->ddmcDiagnostics_.externalSourceThermalizationCount = 0;
    this->ddmcDiagnostics_.externalSourceStayDDMCCount = 0;
    this->ddmcDiagnostics_.externalSourceToIMCCount = 0;
    this->ddmcDiagnostics_.externalSourceThermalizedEnergy = 0.0;
    this->ddmcDiagnostics_.externalSourceToIMCEnergy = 0.0;
    this->ddmcDiagnostics_.externalSourceMinimumFaceOpticalDepth = std::numeric_limits<double>::infinity();
    this->ddmcDiagnostics_.advectionDominatedCellCount = 0;
    this->ddmcDiagnostics_.maxCellAdvectionPeclet = 0.0;
    this->ddmcDiagnostics_.advectionPecletHistogram.fill(0);

    // Eligibility is exchanged separately from the local cell data.  This
    // is important for Voronoi/MPI grids: a ghost index is not a local cell
    // index and must never index ddmcCellData_.
    const std::size_t pointCount = std::max(this->grid.GetTotalPointNumber(), this->grid.getMeshPoints().size());
    this->ddmcPointEligible_.assign(pointCount, 0);
    this->ddmcPointDiffusionCoefficient_.assign(pointCount, 0.0);
    this->ddmcPointSigmaDiffusion_.assign(pointCount, 0.0);
    this->ddmcPointSingleScatterAlbedo_.assign(
        pointCount, std::numeric_limits<double>::quiet_NaN());
    this->ddmcPointSigmaParticleGate_.assign(pointCount, 0.0);
    this->ddmcPointGroupCutoff_.assign(pointCount, 0);
    this->ddmcPointVelocity_.assign(pointCount, PointT{});
    this->ddmcPointCellID_.assign(pointCount, std::numeric_limits<std::size_t>::max());

    for(std::size_t i = 0; i < Ncells; ++i)
    {
        DDMCCellData &data = this->ddmcCellData_[i];
        const CellT &cell = this->cells_[i];
        data.eligibilityReason = ddmc::EligibilityReason::InvalidGeometry;
        double scatOp = this->scatteringOpacities_[i];
        if(not std::isfinite(scatOp) or scatOp < 0.0)
        {
            StormError eo("RadiationIMC DDMC precompute received an invalid scattering opacity");
            eo.addEntry("Cell index", i);
            eo.addEntry("Scattering opacity", scatOp);
            throw eo;
        }
        double volume = this->grid.GetVolume(i);
        double surfaceArea = this->computeCellSurfaceArea(i);
        if(volume <= 0.0 or surfaceArea <= 0.0)
        {
            continue;
        }
        double meanChordLength = 4.0 * volume / surfaceArea;

        if(this->parameters_.withMultigroupDDMC and this->parameters_.withMultigroupOpacity)
        {
            GroupArray energyCenters = this->opacity_->getEnergyCenters(this->energyBoundaries_);
            double kT = units::k_boltz * cell.temperature;
            if(kT <= 0.0)
            {
                data.eligibilityReason = ddmc::EligibilityReason::InvalidThermalState;
                continue;
            }
            double totalBgDiff = 0.0;
            double totalSigABg = 0.0;
            double sumBgSigADiff = 0.0;
            double sumBgSigTDiff = 0.0;
            double sumBgOverSigTDiff = 0.0;
            std::size_t cutoff = 0;
            bool foundNonDiffusive = false;
            for(std::size_t g = 0; g < NumGroups; ++g)
            {
                double sigA_g = this->opacity_->CalcAbsorptionOpacity(cell, energyCenters[g]);
                double scatOp_g = this->opacity_->CalcScatteringOpacity(cell, energyCenters[g]);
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
                double Bg = ddmc::PlanckBandMass(this->energyBoundaries_, kT, g, g + 1);
                totalSigABg += sigA_g * Bg;
                if(not foundNonDiffusive &&
                    g < this->parameters_.ddmcMaxGroupCutoff &&
                    sigT_g * meanChordLength >= this->parameters_.ddmcMinCellOpticalDepth)
                {
                    cutoff = g + 1;
                    totalBgDiff += Bg;
                    sumBgSigADiff += Bg * sigA_g;
                    sumBgSigTDiff += Bg * sigT_g;
                    if(sigT_g > 0.0)
                    {
                        sumBgOverSigTDiff += Bg / sigT_g;
                    }
                }
                else
                {
                    foundNonDiffusive = true;
                }
            }
            if(cutoff > 0 and totalBgDiff > 0.0)
            {
                data.groupCutoff = cutoff;
                data.sigmaA = sumBgSigADiff / totalBgDiff;
                data.sigmaT = sumBgSigTDiff / totalBgDiff;
                data.sigmaEnergyAbs = data.sigmaA;
                data.sigmaDiffusion = ddmc::RosselandOpacityFromBandSums(
                    totalBgDiff, sumBgOverSigTDiff);
                // With F_g = -(c/3 kappa_g) grad E_g and E_g proportional
                // to b_g, the band force sum_g kappa_g F_g / c equals
                // kappa_R F / c for the band flux F, so the force uses the
                // same flux (Rosseland-type) mean as the diffusion
                // coefficient, not the Planck mean of the total opacity.
                data.sigmaMomentum = data.sigmaDiffusion;
                data.sigmaParticleGate = data.sigmaT;
                data.sigmaGroupExit = data.sigmaT;
                data.diffusionCoefficient = data.sigmaDiffusion > 0.0
                    ? this->lightSpeed() / (3.0 * data.sigmaDiffusion) : 0.0;
                data.gamma = (totalSigABg > 0.0)? sumBgSigADiff / totalSigABg : 1.0;
                data.eligible = data.sigmaParticleGate > 0.0 and
                                data.sigmaParticleGate * meanChordLength >= this->parameters_.ddmcMinCellOpticalDepth and
                                data.diffusionCoefficient > 0.0;
            }
        }
        else
        {
            data.sigmaA = this->planckOpacities_[i];
            data.sigmaT = data.sigmaA + scatOp;
            data.sigmaEnergyAbs = data.sigmaA;
            data.sigmaMomentum = data.sigmaT;
            data.sigmaDiffusion = data.sigmaT;
            data.sigmaParticleGate = data.sigmaT;
            data.sigmaGroupExit = data.sigmaT;
            data.diffusionCoefficient = (data.sigmaDiffusion > 0.0)? this->lightSpeed() / (3.0 * data.sigmaDiffusion) : 0.0;
            data.gamma = 1.0;
            data.eligible = (data.sigmaParticleGate * meanChordLength >= this->parameters_.ddmcMinCellOpticalDepth and data.diffusionCoefficient > 0.0);
        }

        if(data.sigmaDiffusion > 0.0)
        {
            const double effectiveAbsorptionOpacity =
                this->factorFleck_[i] * data.sigmaEnergyAbs;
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
            for(std::size_t faceIdx : this->grid.GetCellFaces(i))
            {
                const std::pair<std::size_t, std::size_t> &neighbors = this->grid.GetFaceNeighbors(faceIdx);
                std::size_t const next = (neighbors.first == i)? neighbors.second : neighbors.first;
                if(this->grid.IsPointOutsideBox(next))
                {
                    DDMCBoundaryFaceBehavior const behavior = this->boundary->getDDMCBoundaryFaceBehavior(faceIdx, i, next);
                    if(behavior == DDMCBoundaryFaceBehavior::ReflectingRigid)
                    {
                        ++data.rigidBoundaryFaceCount;
                    }
                    else if(behavior != DDMCBoundaryFaceBehavior::ThermalSource)
                    {
                        ++data.unsupportedBoundaryFaceCount;
                        ++this->ddmcDiagnostics_.unsupportedBoundaryFaceCount;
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
                    this->ddmcDiagnostics_.maxCellAdvectionPeclet = std::max(this->ddmcDiagnostics_.maxCellAdvectionPeclet, peclet);
                    std::size_t bin = 0;
                    for(double edge = 0.01; bin + 1 < this->ddmcDiagnostics_.advectionPecletHistogram.size() && peclet >= edge; edge *= 10.0)
                    {
                        ++bin;
                    }
                    ++this->ddmcDiagnostics_.advectionPecletHistogram[bin];
                }
                if(!(peclet <= this->parameters_.ddmcMaxCellAdvectionPeclet))
                {
                    data.eligible = false;
                    data.eligibilityReason = ddmc::EligibilityReason::AdvectionDominated;
                    ++this->ddmcDiagnostics_.advectionDominatedCellCount;
                }
            }
        }

        this->ddmcPointEligible_[i] = data.eligible ? 1 : 0;
        this->ddmcPointDiffusionCoefficient_[i] = data.diffusionCoefficient;
        this->ddmcPointSigmaDiffusion_[i] = data.sigmaDiffusion;
        this->ddmcPointSingleScatterAlbedo_[i] =
            data.singleScatterAlbedo;
        this->ddmcPointSigmaParticleGate_[i] = data.sigmaParticleGate;
        this->ddmcPointGroupCutoff_[i] = data.groupCutoff;
        this->ddmcPointCellID_[i] = radiation_imc_detail::ddmcStableCellID(this->grid, i, cell);
        if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
        {
            this->ddmcPointVelocity_[i] = cell.velocity;
        }
    }

    if(this->postProcessExternalSourceMode_)
    {
        if(this->postProcessExternalSourceLocalCellIndices_.size() != this->postProcessExternalSources_.size())
        {
            throw StormError("DDMC external source-to-cell map has inconsistent size");
        }
        for(std::size_t i = 0; i < Ncells; ++i)
        {
            DDMCCellData &data = this->ddmcCellData_[i];
            std::size_t const cellID = radiation_imc_detail::ddmcStableCellID(this->grid, i, this->cells_[i]);
            if(this->postProcessExternalSourceInteriorCellIDs_.count(cellID))
            {
                data.externalSourceInteriorExcluded = true;
                data.eligible = false;
                this->ddmcPointEligible_[i] = 0;
                ++this->ddmcDiagnostics_.externalSourceInteriorExcludedCellCount;
            }
        }
        for(std::size_t sourceIndex = 0; sourceIndex < this->postProcessExternalSources_.size(); sourceIndex++)
        {
            PostProcessExternalSource const &source = this->postProcessExternalSources_[sourceIndex];
            std::size_t const i = this->postProcessExternalSourceLocalCellIndices_[sourceIndex];
            if(i >= Ncells)
            {
                throw StormError("DDMC external source-to-cell map is stale");
            }
            DDMCCellData &data = this->ddmcCellData_[i];
            ++data.externalSourceBoundaryFaceCount;
            ++this->ddmcDiagnostics_.externalSourceCandidateFaceCount;
            PointT const normal = source.outwardNormal / std::max(fastabs(source.outwardNormal), std::numeric_limits<double>::min());
            double const faceDistance = std::abs(ScalarProd(this->grid.FaceCM(source.faceIndex) - this->grid.GetMeshPoint(i), normal));
            double const faceTau = data.sigmaDiffusion * faceDistance;
            double const diagnosticFaceTau = (faceTau >= 0.0 && std::isfinite(faceTau)) ? faceTau : 0.0;
            data.minExternalSourceFaceOpticalDepth = std::min(data.minExternalSourceFaceOpticalDepth, diagnosticFaceTau);
            this->ddmcDiagnostics_.externalSourceMinimumFaceOpticalDepth = std::min(this->ddmcDiagnostics_.externalSourceMinimumFaceOpticalDepth, diagnosticFaceTau);
            if(not (faceTau >= this->parameters_.ddmcExternalSourceMinFaceOpticalDepth) or not std::isfinite(faceTau))
            {
                data.externalSourceFaceOpticalDepthExcluded = true;
                data.eligible = false;
                this->ddmcPointEligible_[i] = 0;
            }
        }
        for(DDMCCellData const &data : this->ddmcCellData_)
        {
            if(data.externalSourceBoundaryFaceCount > 0 and not data.eligible)
            {
                this->ddmcDiagnostics_.externalSourceExplicitFallbackFaceCount += data.externalSourceBoundaryFaceCount;
            }
        }
    }

#ifdef STORM_WITH_MPI
    STORM::MPI_exchange_data(this->grid, this->ddmcPointEligible_, true);
    STORM::MPI_exchange_data(this->grid, this->ddmcPointDiffusionCoefficient_, true);
    STORM::MPI_exchange_data(this->grid, this->ddmcPointSigmaDiffusion_, true);
    STORM::MPI_exchange_data(this->grid, this->ddmcPointSingleScatterAlbedo_, true);
    STORM::MPI_exchange_data(this->grid, this->ddmcPointSigmaParticleGate_, true);
    STORM::MPI_exchange_data(this->grid, this->ddmcPointGroupCutoff_, true);
    STORM::MPI_exchange_data(this->grid, this->ddmcPointVelocity_, true);
    STORM::MPI_exchange_data(this->grid, this->ddmcPointCellID_, true);
#endif
    if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
    {
        // Compute the velocity-divergence operator after ghost velocities are
        // available.  Static cells simply compile this block away.
        for(std::size_t i = 0; i < Ncells; ++i)
        {
            DDMCCellData &data = this->ddmcCellData_[i];
            double const volume = this->grid.GetVolume(i);
            if(!(volume > 0.0))
            {
                continue;
            }
            PointT const center = this->grid.GetMeshPoint(i);
            double divergence = 0.0;
            double maxJump = 0.0;
            for(std::size_t faceIndex : this->grid.GetCellFaces(i))
            {
                std::pair<std::size_t, std::size_t> const &neighbors =
                    this->grid.GetFaceNeighbors(faceIndex);
                std::size_t const next = neighbors.first == i
                    ? neighbors.second : neighbors.first;
                if(this->grid.IsPointOutsideBox(next))
                {
                    continue;
                }
                PointT normal = this->grid.Normal(faceIndex);
                double const normalMagnitude = fastabs(normal);
                if(!(normalMagnitude > 0.0))
                {
                    continue;
                }
                normal = normal / normalMagnitude;
                PointT const targetCenter = this->grid.GetMeshPoint(next);
                if(ScalarProd(normal, targetCenter - center) < 0.0)
                {
                    normal = -normal;
                }
                PointT targetVelocity = this->ddmcPointVelocity_[next];
                // A CER source face re-emits in the outer cell's comoving
                // frame, as the IMC transport does, so the radiation there
                // works against that cell's gas alone.
                bool const sourceFace = this->postProcessExternalSourceMode_ &&
                    this->postProcessExternalSourceFaceIndex_.count(faceIndex) > 0;
                double const normalVelocity = sourceFace
                    ? ScalarProd(this->cells_[i].velocity, normal)
                    : faceNormalVelocity(i, next, normal);
                divergence += normalVelocity *
                    this->grid.GetArea(faceIndex);
                maxJump = std::max(maxJump,
                    fastabs(targetVelocity - this->cells_[i].velocity) *
                    this->inverseLightSpeed());
            }
            data.velocityDivergence = divergence / volume;
            data.maxFaceVelocityJumpOverC = maxJump;
            // Clock rate of the frozen-flow compression limit: the faster
            // of the cell's compression rate |div v| and its flow rate
            // |v| / r about the post-process center, with r at least the
            // cell size so cells at the center do not divide by zero.
            auto const &clockCenter = this->parameters_.postProcess.compressionCenter;
            PointT const compressionCenter(clockCenter[0], clockCenter[1], clockCenter[2]);
            double const clockRadius = std::max(
                static_cast<double>(fastabs(center - compressionCenter)), std::cbrt(volume));
            double const flowRate =
                static_cast<double>(fastabs(this->cells_[i].velocity)) / clockRadius;
            data.compressionClockRate = std::max(std::abs(data.velocityDivergence), flowRate);
        }
    }

    for(std::size_t i = 0; i < Ncells; ++i)
    {
        DDMCCellData &data = this->ddmcCellData_[i];
        if(!data.eligible)
        {
            continue;
        }
        double volume = this->grid.GetVolume(i);
        PointT const cellCenter = this->grid.GetMeshPoint(i);
        double const sourceBandMass =
            (this->parameters_.withMultigroupDDMC &&
                this->parameters_.withMultigroupOpacity)
            ? ddmc::PlanckBandMass(
                this->energyBoundaries_, units::k_boltz * this->cells_[i].temperature,
                0, data.groupCutoff) : 1.0;
        for(std::size_t faceIdx : this->grid.GetCellFaces(i))
        {
            auto const sourceFace =
                this->postProcessExternalSourceFaceIndex_.find(faceIdx);
            if(this->postProcessExternalSourceMode_ &&
                sourceFace != this->postProcessExternalSourceFaceIndex_.end())
            {
                if(sourceFace->second >=
                    this->postProcessExternalSources_.size())
                {
                    throw StormError(
                        "DDMC external-source face map contains an invalid source index");
                }
                PostProcessExternalSource const &source =
                    this->postProcessExternalSources_[sourceFace->second];
                if(radiation_imc_detail::ddmcStableCellID(
                        this->grid, i, this->cells_[i]) != source.cellID)
                {
                    throw StormError(
                        "DDMC attempted to build an external-source leak from the interior side");
                }
                PointT sourceNormal = source.outwardNormal /
                    std::max(fastabs(source.outwardNormal),
                                std::numeric_limits<double>::min());
                double const sourceDistanceToFace = std::abs(ScalarProd(
                    this->grid.FaceCM(faceIdx) - cellCenter, sourceNormal));
                double const area = this->grid.GetArea(faceIdx);
                double const boundaryRate = ddmc::BoundaryLeakRate(
                    area, volume, data.sigmaDiffusion,
                    sourceDistanceToFace, this->lightSpeed());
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
                ++this->ddmcDiagnostics_.externalSourceAcceleratedFaceCount;
                continue;
            }
            const std::pair<std::size_t, std::size_t> &neighbors =
                this->grid.GetFaceNeighbors(faceIdx);
            std::size_t nextCellIndex = (neighbors.first == i) ? neighbors.second : neighbors.first;
            if(this->grid.IsPointOutsideBox(nextCellIndex))
            {
                DDMCBoundaryFaceBehavior const behavior =
                    this->boundary->getDDMCBoundaryFaceBehavior(
                        faceIdx, i, nextCellIndex);
                if(behavior == DDMCBoundaryFaceBehavior::ReflectingRigid)
                {
                    // No leak channel, but the wall's zero-flux condition
                    // enters the flux-moment fit with E_f = 0.
                    PointT wallNormal = this->grid.Normal(faceIdx);
                    double const wallNormalMag = fastabs(wallNormal);
                    double const wallArea = this->grid.GetArea(faceIdx);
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

                PointT normal = this->grid.Normal(faceIdx);
                double const normalMagnitude = fastabs(normal);
                double const area = this->grid.GetArea(faceIdx);
                if(!(normalMagnitude > 0.0) || !std::isfinite(normalMagnitude) ||
                    !(area > 0.0) || !std::isfinite(area))
                {
                    ++this->ddmcDiagnostics_.leakInvalidGeometryCount;
                    data.boundaryExcluded = true;
                    continue;
                }
                normal = normal / normalMagnitude;
                if(ScalarProd(
                        normal,
                        this->grid.GetMeshPoint(nextCellIndex) -
                            cellCenter) < 0.0)
                {
                    normal = -normal;
                }

                double const sourceDistanceToFace = std::abs(ScalarProd(
                    this->grid.FaceCM(faceIdx) - cellCenter,
                    normal));
                double const boundaryRate =
                    ddmc::InterfaceBoundaryLeakRate(
                        area, volume, data.sigmaDiffusion,
                        data.singleScatterAlbedo, sourceDistanceToFace,
                        this->lightSpeed());
                if(!(boundaryRate > 0.0) ||
                    !std::isfinite(boundaryRate))
                {
                    ++this->ddmcDiagnostics_.leakInvalidGeometryCount;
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
            PointT normal = this->grid.Normal(faceIdx);
            double const normalMag = fastabs(normal);
            double const area = this->grid.GetArea(faceIdx);
            if(!(normalMag > 0.0) || !std::isfinite(normalMag) ||
                !(area > 0.0) || !std::isfinite(area))
            {
                ++this->ddmcDiagnostics_.leakInvalidGeometryCount;
                continue;
            }
            normal = normal / normalMag;
            PointT faceCenter = this->grid.FaceCM(faceIdx);
            PointT outwardReference = this->grid.IsPointOutsideBox(nextCellIndex)
                ? faceCenter - cellCenter
                : this->grid.GetMeshPoint(nextCellIndex) - cellCenter;
            if(ScalarProd(normal, outwardReference) < 0.0)
            {
                normal = -normal;
            }
            double sourceDistance = std::abs(ScalarProd(
                faceCenter - cellCenter, normal));
            if(sourceDistance <= 0.0)
            {
                sourceDistance = 0.5 * std::abs(ScalarProd(
                    this->grid.GetMeshPoint(nextCellIndex) - cellCenter,
                    normal));
            }
            if(!(sourceDistance > 0.0) || !std::isfinite(sourceDistance))
            {
                ++this->ddmcDiagnostics_.leakInvalidGeometryCount;
                continue;
            }

            double targetDistance = 0.0;
            if(nextCellIndex < this->grid.getMeshPoints().size())
            {
                targetDistance = std::abs(ScalarProd(
                    this->grid.GetMeshPoint(nextCellIndex) - faceCenter,
                    normal));
            }

            bool const targetEligible =
                nextCellIndex < this->ddmcPointEligible_.size() &&
                this->ddmcPointEligible_[nextCellIndex] != 0;
            double internalRate = 0.0;
            double conductance = 0.0;
            if(targetEligible && targetDistance > 0.0)
            {
                double sourceDiffusion = data.diffusionCoefficient;
                double targetDiffusion =
                    this->ddmcPointDiffusionCoefficient_[nextCellIndex];
                if(nextCellIndex < this->cells_.size() &&
                    nextCellIndex <
                        this->ddmcPointGroupCutoff_.size())
                {
                    const double faceTemperature =
                        ddmc::RadiationTemperatureAverage(
                            this->cells_[i].temperature,
                            this->cells_[nextCellIndex].temperature);
                    const double sourceFaceDiffusion =
                        this->computeDDMCFaceDiffusionCoefficient(
                            this->cells_[i], faceTemperature,
                            data.groupCutoff);
                    const double targetFaceDiffusion =
                        this->computeDDMCFaceDiffusionCoefficient(
                            this->cells_[nextCellIndex],
                            faceTemperature,
                            this->ddmcPointGroupCutoff_[
                                nextCellIndex]);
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
                this->lightSpeed());
            // Gas moving through an interface to IMC carries radiation
            // across it: the DDMC side must emit cE0/4 + u_n E0/2 for the
            // net flux to be u_n E0 (the IMC side brings cE0/4 - u_n E0/2).
            if(advectionActive())
            {
                double const normalVelocity = faceNormalVelocity(i, nextCellIndex, normal);
                double const limit = this->parameters_.ddmcMaxInterfaceVelocityOverC;
                double const betaNormal = std::clamp(normalVelocity * this->inverseLightSpeed(), -limit, limit);
                if(std::isfinite(betaNormal))
                {
                    boundaryRate *= 1.0 + 2.0 * betaNormal;
                }
            }
            std::size_t const targetCutoff =
                nextCellIndex < this->ddmcPointGroupCutoff_.size()
                ? this->ddmcPointGroupCutoff_[nextCellIndex] : 0;
            double ddmcFraction = 0.0;
            if(targetEligible && internalRate > 0.0)
            {
                if(!(this->parameters_.withMultigroupDDMC &&
                        this->parameters_.withMultigroupOpacity) ||
                    targetCutoff >= data.groupCutoff)
                {
                    ddmcFraction = 1.0;
                }
                else if(targetCutoff > 0 && sourceBandMass > 0.0)
                {
                    ddmcFraction = std::clamp(
                        ddmc::PlanckBandMass(
                            this->energyBoundaries_,
                            units::k_boltz * this->cells_[i].temperature,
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
                this->ddmcPointEligible_.size() &&
                this->ddmcPointEligible_[face.nextCellIndex] != 0;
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
        this->ddmcPointEligible_[i] =
            this->ddmcCellData_[i].eligible ? 1 : 0;
    }
#ifdef STORM_WITH_MPI
    STORM::MPI_exchange_data(this->grid, this->ddmcPointEligible_, true);
#endif
    for(std::size_t i = 0; i < Ncells; ++i)
    {
        refreshMixedFaceChannels(this->ddmcCellData_[i]);
    }
    for(std::size_t i = 0; i < Ncells; ++i)
    {
        this->ddmcPointEligible_[i] =
            this->ddmcCellData_[i].eligible ? 1 : 0;
    }
#ifdef STORM_WITH_MPI
    STORM::MPI_exchange_data(this->grid, this->ddmcPointEligible_, true);
#endif
    for(std::size_t i = 0; i < Ncells; ++i)
    {
        refreshMixedFaceChannels(this->ddmcCellData_[i]);
    }

    // Deterministic local reciprocity check.  The same identity is used by
    // the distributed validation, where target coefficients come from the
    // exchanged ghost arrays above.
    for(std::size_t i = 0; i < Ncells; ++i)
    {
        for(const DDMCFaceLeak &forward : this->ddmcCellData_[i].faceLeaks)
        {
            std::size_t const j = forward.nextCellIndex;
            if(forward.kind != ddmc::FaceKind::Internal || j >= Ncells || j <= i)
            {
                continue;
            }
            for(const DDMCFaceLeak &reverse : this->ddmcCellData_[j].faceLeaks)
            {
                if(reverse.faceIndex != forward.faceIndex ||
                    reverse.nextCellIndex != i ||
                    reverse.kind != ddmc::FaceKind::Internal)
                {
                    continue;
                }
                double const residual = ddmc::ReciprocityResidual(
                    this->grid.GetVolume(i), forward.internalRate,
                    this->grid.GetVolume(j), reverse.internalRate);
                this->ddmcDiagnostics_.leakReciprocityResidualMax = std::max(
                    this->ddmcDiagnostics_.leakReciprocityResidualMax, residual);
                ++this->ddmcDiagnostics_.leakReciprocityCheckCount;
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
        for(std::size_t bin = 0; bin < this->ddmcDiagnostics_.advectionPecletHistogram.size(); ++bin)
        {
            counts[bin] = this->ddmcDiagnostics_.advectionPecletHistogram[bin];
        }
        counts[6] = this->ddmcDiagnostics_.advectionDominatedCellCount;
        double maxPeclet = this->ddmcDiagnostics_.maxCellAdvectionPeclet;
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

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::addDDMCFluxContribution(std::size_t cellIndex, const PointT &contribution)
{
    if(cellIndex < this->ddmcFluxRhsIntegrated_.size())
    {
        this->ddmcFluxRhsIntegrated_[cellIndex] += contribution;
    }
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::applyDDMCMomentumFeedback(double fullDt)
{
    (void)fullDt;
    if constexpr(not radiation_imc_detail::has_member_momentum<ExtensivesT>::value)
    {
        return;
    }
    else
    {
        if(this->parameters_.noHydroFeedback or not this->parameters_.withHydro or this->parameters_.diffusionPressureGradient)
        {
            return;
        }

#ifdef STORM_WITH_MPI
        STORM::MPI_reduce_ghost_data(this->grid, this->ddmcFluxRhsIntegrated_);
        ++this->ddmcDiagnostics_.mpiFaceFluxReductionCount;
#endif
        for(std::size_t i = 0; i < this->grid.GetPointNo(); ++i)
        {
            if(i >= this->ddmcCellData_.size() or i >= this->ddmcFluxRhsIntegrated_.size())
            {
                continue;
            }
            DDMCCellData const &data = this->ddmcCellData_[i];
            PointT const rhs = this->ddmcFluxRhsIntegrated_[i];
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
                ++this->ddmcDiagnostics_.momentumMatrixFallbackCount;
            }

            PointT const deltaP = this->parameters_.momentumForCoupling(data.sigmaMomentum * this->grid.GetVolume(i) * this->inverseLightSpeed() * fluxDt);
            if(not (std::isfinite(deltaP[0]) and std::isfinite(deltaP[1]) and std::isfinite(deltaP[2])))
            {
                continue;
            }
            // The kick raises the kinetic energy and leaves the internal
            // energy alone; the radiation already paid this work through
            // the adiabatic drift.  Keep E = E_int + p^2/2m here rather
            // than relying on the later synchronizeMaterialCell().
            auto &ext = this->extensives_[i];
            double const kineticChange =
                (ScalarProd(ext.momentum, deltaP) + 0.5 * ScalarProd(deltaP, deltaP)) / ext.mass;
            ext.momentum += deltaP;
            radiation_imc_detail::addTotalEnergyIfPresent(ext, kineticChange);
            ++this->ddmcDiagnostics_.momentumFeedbackCount;
        }
    }
}

STORM_RADIATION_IMC_TEMPLATE
bool STORM_RADIATION_IMC::tryDDMCStep(MCParticle &particle, Functionality &functionality)
{
    std::size_t cellIndex = particle.cellIndex;
    bool const packetInDDMC = particle.radiationState.isDDMC();
    bool convertedIncomingToComoving = false;
    bool const useComovingFrame = comovingFrameActive();

    auto finalizePolarization = [&](const PointT &finalVelocity)
    {
#ifdef MONTECARLO_POLARIZATION
        if(this->polarizationEnabled())
        {
            ParticleCounterEngine polarizationEngine(
                particle.rngKey, particle.rngCounter);
            std::uniform_real_distribution<double> polarizationUnit(0.0, 1.0);
            polarization::finalizeAcceleratedPolarizationHistory<PointT>(
                particle, finalVelocity,
                this->parameters_.postProcess.polarization.manualScatteringsAfterAcceleration,
                this->parameters_.postProcess.polarization.depolarizationScatterings,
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
        if(!packetInDDMC && !convertedIncomingToComoving)
        {
            return;
        }

        bool const wasResident = particle.radiationState.isResident();
        bool const wasComoving = particle.radiationState.isComoving();
        if(wasResident || packetInDDMC)
        {
            particle.location = this->grid.GetMeshPoint(cellIndex);
            if(sampleDirection)
            {
                particle.velocity = this->sampleRandomVelocity(
                    this->cells_[cellIndex], particle);
                this->notePostProcessStochasticEvent(particle);
            }
#ifdef MONTECARLO_POLARIZATION
            finalizePolarization(particle.velocity);
#endif
        }

        if((wasComoving || convertedIncomingToComoving) && useComovingFrame)
        {
            if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
            {
                radiation_imc_detail::lorentzTransformToLab<PointT>(
                    particle, this->cells_[cellIndex],
                    this->lightSpeed());
            }
        }
        particle.radiationState.clearDDMC();
#ifdef MONTECARLO_POLARIZATION
        if(this->polarizationEnabled())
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
    if(packetInDDMC && !this->parameters_.withDDMC)
    {
        exitDDMCToTransport(true);
        functionality.change = ParticleStatus::NO_CELL_MOVE;
        return true;
    }
    if(cellIndex >= this->ddmcCellData_.size())
    {
        exitDDMCToTransport(true);
        return false;
    }
    if(!particle.radiationState.invariantHolds())
    {
        exitDDMCToTransport(true);
        ++this->ddmcDiagnostics_.fallbackCount;
        return false;
    }
    DDMCCellData const &data = this->ddmcCellData_[cellIndex];
    if(!data.eligible || data.totalLeakRate <= 0.0 || data.faceLeaks.empty())
    {
        exitDDMCToTransport(true);
        return false;
    }

    if(not particle.radiationState.isResident() and particle.radiationState.bypassCellID != std::numeric_limits<std::size_t>::max())
    {
        std::size_t const exchangedCellID = (cellIndex < this->ddmcPointCellID_.size())? this->ddmcPointCellID_[cellIndex] : std::numeric_limits<std::size_t>::max();
        std::size_t const currentCellID = (exchangedCellID == std::numeric_limits<std::size_t>::max())? cellIndex : exchangedCellID;
        if(currentCellID == particle.radiationState.bypassCellID)
        {
            ++this->ddmcDiagnostics_.fallbackCount;
            return false;
        }
    }

    if(this->parameters_.withMultigroupDDMC and this->parameters_.withMultigroupOpacity)
    {
        if(data.groupCutoff == 0 or data.groupCutoff > NumGroups)
        {
            exitDDMCToTransport(true);
            ++this->ddmcDiagnostics_.fallbackCount;
            return false;
        }
        MCParticle frequencyProbe = particle;
        if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
        {
            if(!particle.radiationState.isResident() && useComovingFrame)
            {
                radiation_imc_detail::lorentzTransformToComoving<PointT>(frequencyProbe, this->cells_[cellIndex], this->lightSpeed());
            }
        }
        double coFreq = frequencyProbe.frequency;
        this->clampFrequencyToBounds(coFreq);
        if(coFreq >= this->energyBoundaries_[data.groupCutoff])
        {
            exitDDMCToTransport(true);
            ++this->ddmcDiagnostics_.fallbackCount;
            return false;
        }
    }

    if(!particle.radiationState.isResident())
    {
        if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
        {
            if(useComovingFrame)
            {
                radiation_imc_detail::lorentzTransformToComoving<PointT>(
                    particle, this->cells_[cellIndex],
                    this->lightSpeed());
                this->clampFrequencyToBounds(particle.frequency);
                convertedIncomingToComoving = true;
            }
        }
    }

#ifdef MONTECARLO_POLARIZATION
    if(this->polarizationEnabled())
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
                radiation_imc_detail::lorentzTransformToLab<PointT>(particle, this->cells_[cellIndex], this->lightSpeed());
                this->clampFrequencyToBounds(particle.frequency);
            }
        }
#ifdef MONTECARLO_POLARIZATION
        if(this->polarizationEnabled())
        {
            polarization::initializeIfNeeded<PointT>(particle);
            particle.polarizationBasis = polarization::projectBasisToDirection(
                particle.polarizationBasis, particle.velocity);
        }
#endif
    };

    double f = this->factorFleck_[cellIndex];
    if(this->postProcessGroupFleck_)
    {
        double frequencyForGroup = particle.frequency;
        this->clampFrequencyToBounds(frequencyForGroup);
        f = this->transportFleckFor(cellIndex,
            this->opacity_->findGroup(frequencyForGroup, this->energyBoundaries_));
    }
    double upscatterRate = 0.0;
    if(this->parameters_.withMultigroupDDMC && data.gamma < 1.0 &&
        data.sigmaEnergyAbs > 0.0 &&
        (f > 0.0 || this->postProcessExternalSourceMode_))
    {
        upscatterRate = this->lightSpeed() * (1.0 - f) * data.sigmaEnergyAbs *
            (1.0 - data.gamma);
    }
    double eventRate = data.totalLeakRate + upscatterRate;
    if(eventRate <= 0.0)
    {
        exitDDMCToTransport(true);
        ++this->ddmcDiagnostics_.fallbackCount;
        return false;
    }

    double tEvent = -std::log(this->randomUnitOpen(particle)) / eventRate;
    double tCensus = particle.timeLeft;
    double tCutoff = std::numeric_limits<double>::max();
    // Compression time the packet may still receive under the post-process
    // frozen-flow limit (infinite without one): beyond it the shift stops
    // and the band top can no longer be reached by compression.
    double const compressionAllowance =
        this->compressionAllowance(particle, data.compressionClockRate);
    // Compression only shifts frequencies when the packet is in the gas
    // frame; the divergence exists even when velocities are ignored.
    if(useComovingFrame && this->parameters_.withMultigroupDDMC &&
        data.groupCutoff > 0 && data.groupCutoff <= NumGroups &&
        data.velocityDivergence < 0.0)
    {
        double frequency = particle.frequency;
        this->clampFrequencyToBounds(frequency);
        double const cutoffFrequency = this->energyBoundaries_[data.groupCutoff];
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
        ++this->ddmcDiagnostics_.compressionMovingStepCount;
    }
    if(useComovingFrame && data.velocityDivergence != 0.0 &&
       compressionAllowance > 0.0 && compressionAllowance < dt)
    {
        // The packet's clock runs out during this step.
        ++this->ddmcDiagnostics_.compressionLimitedStepCount;
    }
    this->advanceCompressionClock(particle, data.compressionClockRate, dt);
    bool const censusEvent = tCensus <= tEvent && tCensus <= tCutoff;
    bool const cutoffEvent = tCutoff < tEvent && tCutoff < tCensus;

#ifdef MONTECARLO_POLARIZATION
    if(this->polarizationEnabled())
    {
        double const fHistory = f;
        double const scatteringOpacity =
            this->scatteringOpacities_[cellIndex];
        double const explicitResetOpacity = upscatterRate / this->lightSpeed();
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
                this->clampFrequencyToBounds(particle.frequency);
                this->notePostProcessDDMCRedistribution(particle);
                // pdV work of the gas on the packet: no source or sink
                // tallies it, so the energy budget lists it. (Frame
                // changes at DDMC exits and IMC scatterings also change
                // weights and stay untallied.)
                double const work = particle.weight - weightBeforeShift;
                if(work > 0.0)
                {
                    this->ddmcDiagnostics_.compressionWorkGain += work;
                }
                else
                {
                    this->ddmcDiagnostics_.compressionWorkLoss -= work;
                }
                if(this->parameters_.postProcess.enabled and this->observer_)
                {
                    this->observer_->addCompressionWork(work);
                }
            }
        }
    }

    double absRate = data.sigmaEnergyAbs * f * this->lightSpeed();
    double oldWeight = particle.weight;
    double expFactor = std::expm1(-dt * absRate);

    if(!this->parameters_.noHydroFeedback)
    {
        double const absorbedEnergy = -expFactor * oldWeight;
        this->tallyMaterialEnergy(cellIndex, absorbedEnergy);
        if constexpr(radiation_imc_detail::has_member_momentum<ExtensivesT>::value &&
                        radiation_imc_detail::has_member_velocity<CellT>::value)
        {
            // The v/c^2 momentum of isotropic comoving radiation exists
            // only when the packet is carried in the comoving frame
            // (not under MMC), as in the device path.
            if(useComovingFrame && this->parameters_.withHydro &&
                !this->parameters_.diffusionPressureGradient)
            {
                this->tallyMomentum(
                    cellIndex, absorbedEnergy * this->cells_[cellIndex].velocity *
                    this->inverseLightSpeedSquared());
            }
        }
    }

    double integratedForTally = (absRate > 0.0)
        ? oldWeight * expFactor * (-1.0 / absRate)
        : oldWeight * dt;
    this->tallyRadiationEnergy(cellIndex, integratedForTally);

    if(this->parameters_.withEgTimeAvg && this->parameters_.withMultigroupOpacity)
    {
        if(this->parameters_.withMultigroupDDMC && data.groupCutoff > 0 &&
            data.groupCutoff <= NumGroups)
        {
            double const kT = units::k_boltz *
                this->cells_[cellIndex].temperature;
            double const bandMass = ddmc::PlanckBandMass(
                this->energyBoundaries_, kT, 0, data.groupCutoff);
            if(bandMass > 0.0)
            {
                for(std::size_t g = 0; g < data.groupCutoff; ++g)
                {
                    double const groupMass = ddmc::PlanckBandMass(
                        this->energyBoundaries_, kT, g, g + 1);
                    this->tallyGroupRadiationEnergy(
                        cellIndex, g,
                        integratedForTally * groupMass / bandMass);
                }
            }
        }
        else
        {
            std::size_t g = this->opacity_->findGroup(
                particle.frequency, this->energyBoundaries_);
            if(g < NumGroups)
            {
                this->tallyGroupRadiationEnergy(
                    cellIndex, g, integratedForTally);
            }
        }
    }

    double const weightBeforeAbsorption = particle.weight;
    particle.weight *= 1.0 + expFactor;
    particle.timeLeft -= dt;
    // The observer's energy budget counts what DDMC absorbs, cuts off and
    // leaves at census, as the IMC transport does for its packets.
    if(this->parameters_.postProcess.enabled and this->observer_)
    {
        this->observer_->addAbsorbedEnergy(weightBeforeAbsorption - particle.weight);
    }

    if(std::abs(particle.weight) < particle.initialWeight * this->parameters_.weightCutoffFraction)
    {
        if(this->parameters_.postProcess.enabled and this->observer_)
        {
            this->observer_->addCutoffEnergy(particle.weight);
        }
        particle.radiationState.clearDDMC();
        functionality.change = ParticleStatus::REMOVE;
        if(!this->parameters_.noHydroFeedback)
        {
            this->tallyMaterialEnergy(cellIndex, particle.weight);
            if constexpr(radiation_imc_detail::has_member_momentum<ExtensivesT>::value &&
                            radiation_imc_detail::has_member_velocity<CellT>::value)
            {
                if(useComovingFrame && this->parameters_.withHydro &&
                    !this->parameters_.diffusionPressureGradient)
                {
                    this->tallyMomentum(cellIndex, particle.weight * this->cells_[cellIndex].velocity * this->inverseLightSpeedSquared());
                }
            }
        }
        ++this->ddmcDiagnostics_.stepCount;
        return true;
    }

    ++this->ddmcDiagnostics_.stepCount;

    if(cutoffEvent)
    {
        ++this->ddmcDiagnostics_.compressionCutoffCount;
        this->ddmcDiagnostics_.compressionCutoffEnergy += particle.weight;
        particle.radiationState.set(RadiationTransportState<PointT>::CompressionConverted);
        particle.frequency = std::nextafter(this->energyBoundaries_[data.groupCutoff], std::numeric_limits<double>::max());
        this->notePostProcessDDMCRedistribution(particle);
        particle.velocity = this->sampleRandomVelocity(this->cells_[cellIndex], particle);
        this->notePostProcessStochasticEvent(particle);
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
        this->notePostProcessRepresentation(particle);
        particle.radiationState.set(RadiationTransportState<PointT>::DDMCCellResident);
        particle.radiationState.set(RadiationTransportState<PointT>::DDMCComovingFrame);
        // A DDMC resident has no microscopic location/direction.  Keeping a
        // controlled representative position avoids asking the transport
        // geometry to interpret a stale IMC ray on the next event.
        particle.location = this->grid.GetMeshPoint(cellIndex);
        particle.velocity = this->sampleRandomVelocity(this->cells_[cellIndex], particle);
        this->notePostProcessStochasticEvent(particle);
    }

    if(censusEvent)
    {
        // Census is a representation boundary.  Reconstruct a valid IMC
        // packet before returning it to the manager; the next time step must
        // not carry a stale DDMC direction or frame.
        particle.location = this->positionSampler_(this->grid, cellIndex, this->rng_, this->dist_);
        if(this->grid.IsPointOutsideBox(particle.location))
        {
            particle.location = this->grid.GetMeshPoint(cellIndex);
        }
        if(this->parameters_.withMultigroupOpacity)
        {
            bool sampledResidentBand = false;
            if(this->parameters_.withMultigroupDDMC and data.groupCutoff > 0 and data.groupCutoff <= NumGroups)
            {
                double const kT = units::k_boltz *
                    this->cells_[cellIndex].temperature;
                double const bandMass = ddmc::PlanckBandMass(
                    this->energyBoundaries_, kT, 0, data.groupCutoff);
                if(not (bandMass > 0.0))
                {
                    StormError eo("RadiationIMC DDMC census has no resident-band Planck mass");
                    eo.addEntry("Cell index", cellIndex);
                    eo.addEntry("Group cutoff", data.groupCutoff);
                    throw eo;
                }
                double remaining = this->randomUnitOpen(particle) * bandMass;
                for(std::size_t group = 0; group < data.groupCutoff; ++group)
                {
                    double const groupMass = ddmc::PlanckBandMass(
                        this->energyBoundaries_, kT, group, group + 1);
                    if(remaining <= groupMass || group + 1 == data.groupCutoff)
                    {
                        double const localRandom = groupMass > 0.0
                            ? std::clamp(remaining / groupMass, 0.0, 1.0)
                            : this->randomUnitOpen(particle);
                        particle.frequency = this->opacity_->SampleThermalEnergyInGroup(
                            this->cells_[cellIndex], group, localRandom,
                            this->energyBoundaries_);
                        double const upperBand = this->energyBoundaries_[data.groupCutoff];
                        particle.frequency = std::min(particle.frequency, std::nextafter(upperBand, this->energyBoundaries_[0]));
                        this->notePostProcessDDMCRedistribution(particle);
                        sampledResidentBand = true;
                        break;
                    }
                    remaining -= groupMass;
                }
            }
            if(!sampledResidentBand)
            {
                particle.frequency = this->opacity_->GetThermalEnergy(this->cells_[cellIndex], this->randomUnitOpen(particle), this->energyBoundaries_);
                this->notePostProcessDDMCRedistribution(particle);
            }
            this->clampFrequencyToBounds(particle.frequency);
        }
        particle.velocity = this->sampleRandomVelocity(this->cells_[cellIndex], particle);
        this->notePostProcessStochasticEvent(particle);
        finalizePolarization(particle.velocity);
        convertResidentToLab();
        particle.radiationState.clearDDMC();
        if(this->observer_)
        {
            this->observer_->addTimedOutEnergy(particle.weight);
        }
        functionality.change = ParticleStatus::DONE;
        ++this->ddmcDiagnostics_.censusCount;
        return true;
    }

    double eventPick = this->randomUnitOpen(particle) * eventRate;
    if(eventPick <= data.totalLeakRate)
    {
        double facePick = this->randomUnitOpen(particle) * data.totalLeakRate;
        const DDMCFaceLeak *chosen = nullptr;
        for(const DDMCFaceLeak &fl : data.faceLeaks)
        {
            facePick -= fl.rate;
            if(facePick <= 0.0)
            {
                chosen = &fl;
                break;
            }
        }
        if(!chosen && !data.faceLeaks.empty())
        {
            chosen = &data.faceLeaks.back();
        }
        if(!chosen)
        {
            StormError eo("RadiationIMC DDMC could not resolve its selected leakage face");
            eo.addEntry("Cell index", cellIndex);
            eo.addEntry("Total leak rate", data.totalLeakRate);
            eo.addEntry("Face count", data.faceLeaks.size());
            eo.addEntry("Event rate", eventRate);
            throw eo;
        }

        PointT leakFaceCenter = this->grid.FaceCM(chosen->faceIndex);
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
            auto const sourceFace = this->postProcessExternalSourceFaceIndex_.find(chosen->faceIndex);
            if(sourceFace == this->postProcessExternalSourceFaceIndex_.end() ||
                sourceFace->second >= this->postProcessExternalSources_.size())
            {
                throw StormError("DDMC selected an external-source face without an installed source");
            }
            PostProcessExternalSource const &source =
                this->postProcessExternalSources_[sourceFace->second];
            if(radiation_imc_detail::ddmcStableCellID(
                    this->grid, cellIndex, this->cells_[cellIndex]) !=
                source.cellID)
            {
                throw StormError("DDMC selected an external-source face from the wrong transport cell");
            }

            nOut = source.outwardNormal / std::max(fastabs(source.outwardNormal), std::numeric_limits<double>::min());
            double const eventEnergy = std::abs(particle.weight);
            ++this->ddmcDiagnostics_.externalSourceThermalizationCount;
            this->ddmcDiagnostics_.externalSourceThermalizedEnergy += eventEnergy;
            if(this->parameters_.withMultigroupOpacity)
            {
                particle.frequency = this->samplePostProcessExternalSourcePlanckFrequency(this->cells_[cellIndex]);
                this->clampFrequencyToBounds(particle.frequency);
                this->notePostProcessDDMCRedistribution(particle);
            }

            bool const leaveDDMCBand = this->parameters_.withMultigroupDDMC and
                                        data.groupCutoff < NumGroups and
                                        particle.frequency >= this->energyBoundaries_[data.groupCutoff];
            if(leaveDDMCBand)
            {
                particle.velocity = this->lightSpeed() * this->samplePostProcessExternalSourceDirection(nOut, particle);
#ifdef MONTECARLO_POLARIZATION
                if(this->polarizationEnabled())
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
                        radiation_imc_detail::lorentzTransformToLab<PointT>(particle, this->cells_[cellIndex], this->lightSpeed());
                        this->clampFrequencyToBounds(particle.frequency);
                    }
                }
                static constexpr double nudge = 1.0e-8;
                particle.location = (1.0 - nudge) * source.location + nudge * this->grid.GetMeshPoint(cellIndex);
                particle.radiationState.clearDDMC();
                functionality.change = ParticleStatus::NO_CELL_MOVE;
                ++this->ddmcDiagnostics_.externalSourceToIMCCount;
                this->ddmcDiagnostics_.externalSourceToIMCEnergy += eventEnergy;
                ++this->ddmcDiagnostics_.leakCount;
                ++this->ddmcDiagnostics_.transportLeakCount;
                return true;
            }

            particle.location = this->grid.GetMeshPoint(cellIndex);
            particle.velocity = this->sampleRandomVelocity(this->cells_[cellIndex], particle);
            this->notePostProcessStochasticEvent(particle);
#ifdef MONTECARLO_POLARIZATION
            if(this->polarizationEnabled())
            {
                particle.stokesQ = 0.0;
                particle.stokesU = 0.0;
                particle.polarizationInitialized = false;
            }
#endif
            particle.radiationState.set(RadiationTransportState<PointT>::DDMCMode);
            this->notePostProcessRepresentation(particle);
            particle.radiationState.set(RadiationTransportState<PointT>::DDMCCellResident);
            particle.radiationState.set(RadiationTransportState<PointT>::DDMCComovingFrame);
            functionality.change = ParticleStatus::NO_CELL_MOVE;
            ++this->ddmcDiagnostics_.externalSourceStayDDMCCount;
            ++this->ddmcDiagnostics_.leakCount;
            ++this->ddmcDiagnostics_.residentLeakCount;
            return true;
        }

        constexpr double DDMC_PI = 3.14159265358979323846;
        // Channels of the face: advection, DDMC diffusion, transport. A face
        // without advection draws exactly as before.
        bool advectiveHop = false;
        bool useDDMCChannel = false;
        if(chosen->advectiveRate > 0.0)
        {
            double const channelPick = this->randomUnitOpen(particle) * chosen->rate;
            advectiveHop = channelPick < chosen->advectiveRate;
            useDDMCChannel = !advectiveHop && chosen->ddmcRate > 0.0 &&
                channelPick < chosen->advectiveRate + chosen->ddmcRate;
        }
        else
        {
            useDDMCChannel = chosen->ddmcRate > 0.0 and this->randomUnitOpen(particle) < chosen->ddmcRate / chosen->rate;
        }
        if(advectiveHop)
        {
            // Carried by the gas into the downstream DDMC cell. The resident
            // keeps its comoving weight and frequency (neighbouring comoving
            // frames differ at O(beta^2) for isotropic radiation) and adds
            // nothing to the face-flux moment, which estimates the diffusive
            // flux F0.
            particle.location = leakFaceCenter;
            particle.velocity = this->sampleRandomVelocity(this->cells_[cellIndex], particle);
            this->notePostProcessStochasticEvent(particle);
            particle.radiationState.set(RadiationTransportState<PointT>::DDMCMode);
            this->notePostProcessRepresentation(particle);
            particle.radiationState.set(RadiationTransportState<PointT>::DDMCCellResident);
            particle.radiationState.set(RadiationTransportState<PointT>::DDMCComovingFrame);
            functionality.change = ParticleStatus::CELL_MOVE;
            functionality.nextCellIndex = chosen->nextCellIndex;
            functionality.boundaryCrossing = this->grid.IsPointOutsideBox(chosen->nextCellIndex);
            ++this->ddmcDiagnostics_.residentLeakCount;
            if(chosen->nextCellIndex >= this->grid.GetPointNo())
            {
                ++this->ddmcDiagnostics_.remoteResidentLeakCount;
            }
            ++this->ddmcDiagnostics_.advectiveLeakCount;
            ++this->ddmcDiagnostics_.leakCount;
            return true;
        }
        double mu = useDDMCChannel
            ? SampleAsymptoticMu(this->randomUnitOpen(particle))
            : std::sqrt(this->randomUnitOpen(particle));
        double phiLeak = 2.0 * DDMC_PI * this->randomUnitOpen(particle);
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
        particle.velocity = dir * this->lightSpeed();

        bool const targetDDMC = useDDMCChannel && chosen->targetDDMCEligible;
        if(!targetDDMC and this->parameters_.withMultigroupDDMC and this->parameters_.withMultigroupOpacity)
        {
            std::size_t beginGroup = 0;
            if(chosen->targetDDMCEligible and chosen->targetGroupCutoff > 0 and chosen->targetGroupCutoff < data.groupCutoff)
            {
                beginGroup = chosen->targetGroupCutoff;
            }
            double const kT = units::k_boltz * this->cells_[cellIndex].temperature;
            double const bandMass = ddmc::PlanckBandMass(this->energyBoundaries_, kT, beginGroup, data.groupCutoff);
            if(bandMass > 0.0)
            {
                double remaining = this->randomUnitOpen(particle) * bandMass;
                for(std::size_t group = beginGroup; group < data.groupCutoff; ++group)
                {
                    double const groupMass = ddmc::PlanckBandMass(this->energyBoundaries_, kT, group, group + 1);
                    if(remaining <= groupMass || group + 1 == data.groupCutoff)
                    {
                        double const localRandom = groupMass > 0.0
                            ? std::clamp(remaining / groupMass, 0.0, 1.0)
                            : this->randomUnitOpen(particle);
                        particle.frequency = this->opacity_->SampleThermalEnergyInGroup(this->cells_[cellIndex], group, localRandom, this->energyBoundaries_);
                        this->notePostProcessDDMCRedistribution(particle);
                        break;
                    }
                    remaining -= groupMass;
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
                CellT sourceCell = this->cells_[cellIndex];
                sourceCell.velocity = this->cells_[cellIndex].velocity;
                MCParticle transportParticle = particle;
                radiation_imc_detail::lorentzTransformToLab<PointT>(transportParticle, sourceCell, this->lightSpeed());
                particle.velocity = transportParticle.velocity;
                particle.frequency = transportParticle.frequency;
                particle.weight = transportParticle.weight;
            }
        }

        std::size_t const diagnosticGroup = (targetDDMC or not this->parameters_.withMultigroupOpacity)?
            DDMC_DIAGNOSTIC_GREY_GROUP : this->opacity_->findGroup(particle.frequency, this->energyBoundaries_);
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
            if(chosen->nextCellIndex < this->grid.GetPointNo())
            {
                this->addDDMCFluxContribution(chosen->nextCellIndex, fluxContribution);
            }
            else
            {
                particle.radiationState.pendingFlux = fluxContribution;
                particle.radiationState.set(RadiationTransportState<PointT>::PendingFlux);
                this->notePostProcessRepresentation(particle);
            }
        }

        if(targetDDMC)
        {
            particle.radiationState.set(RadiationTransportState<PointT>::DDMCMode);
            this->notePostProcessRepresentation(particle);
            particle.radiationState.set(RadiationTransportState<PointT>::DDMCCellResident);
            particle.radiationState.set(RadiationTransportState<PointT>::DDMCComovingFrame);
        }
        else
        {
            particle.radiationState.clearDDMC();
        }

        functionality.change = ParticleStatus::CELL_MOVE;
        functionality.nextCellIndex = chosen->nextCellIndex;
        functionality.boundaryCrossing = this->grid.IsPointOutsideBox(chosen->nextCellIndex);
        if(targetDDMC)
        {
            ++this->ddmcDiagnostics_.residentLeakCount;
            if(chosen->nextCellIndex >= this->grid.GetPointNo())
            {
                ++this->ddmcDiagnostics_.remoteResidentLeakCount;
            }
        }
        else
        {
            ++this->ddmcDiagnostics_.transportLeakCount;
        }
        ++this->ddmcDiagnostics_.leakCount;
    }
    else
    {
        if(!this->parameters_.withMultigroupDDMC)
        {
            finalizePolarization(particle.velocity);
            particle.radiationState.clearDDMC();
            if(this->observer_)
            {
                this->observer_->addTimedOutEnergy(particle.weight);
            }
            functionality.change = ParticleStatus::DONE;
            ++this->ddmcDiagnostics_.censusCount;
            return true;
        }
        CellT &cell = this->cells_[cellIndex];
        GroupArray const cumulativeOpacity = this->opacity_->GetCumulativeOpacity(cell, this->energyBoundaries_);
        double const opacityCdfCoordinate =
            ddmc::UpperBandOpacityCdfCoordinate(cumulativeOpacity, data.groupCutoff, this->randomUnitOpen(particle));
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
        particle.frequency = this->opacity_->GetThermalEnergy(
            cell, opacityCdfCoordinate, this->energyBoundaries_);
        this->clampFrequencyToBounds(particle.frequency);
        this->notePostProcessDDMCRedistribution(particle);
        particle.velocity = this->sampleRandomVelocity(cell, particle);
        this->notePostProcessStochasticEvent(particle);
        exitDDMCToTransport(false);
        functionality.change = ParticleStatus::NO_CELL_MOVE;
        ++this->ddmcDiagnostics_.upscatterCount;
        return true;
    }
    return true;
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::recordDDMCDiagnosticEvent(DDMCDiagnosticEventKind kind, std::size_t sourceCellIndex,
    std::size_t targetCellIndex, std::size_t faceIndex, std::size_t group, double energy, std::size_t sourceGroupCutoff,
    std::size_t targetGroupCutoff, double mu, double admissionProbability)
{
    if(not this->parameters_.withDDMC or not this->parameters_.ddmcInterfaceDiagnostics)
    {
        return;
    }

    auto pointID = [this](std::size_t index)
    {
        if(index < this->ddmcPointCellID_.size() &&
            this->ddmcPointCellID_[index] !=
                std::numeric_limits<std::size_t>::max())
        {
            return this->ddmcPointCellID_[index];
        }
        if(index < this->cells_.size())
        {
            return radiation_imc_detail::ddmcStableCellID(
                this->grid, index, this->cells_[index]);
        }
        return std::numeric_limits<std::size_t>::max();
    };
    auto pointX = [this](std::size_t index)
    {
        if(index < this->grid.getMeshPoints().size())
        {
            return static_cast<double>(this->grid.GetMeshPoint(index)[0]);
        }
        return std::numeric_limits<double>::quiet_NaN();
    };

    std::size_t const sourceCellID = pointID(sourceCellIndex);
    std::size_t const targetCellID = pointID(targetCellIndex);
    DDMCDiagnosticEventKey const key{kind, faceIndex, sourceCellID, targetCellID, group};
    auto inserted = this->ddmcDiagnostics_.diagnosticEvents.emplace(key, DDMCDiagnosticEventAccumulator{});
    DDMCDiagnosticEventAccumulator &entry = inserted.first->second;
    if(inserted.second)
    {
        entry.faceIndex = faceIndex;
        entry.sourceCellID = sourceCellID;
        entry.targetCellID = targetCellID;
        entry.group = group;
        entry.sourceGroupCutoff = sourceGroupCutoff;
        entry.targetGroupCutoff = targetGroupCutoff;
        entry.faceX = this->grid.FaceCM(faceIndex)[0];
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

STORM_RADIATION_IMC_TEMPLATE
bool STORM_RADIATION_IMC::tryIMCToDDMCInterface(MCParticle &particle, Functionality &functionality,
    std::vector<MCParticle> &particlesToAdd, std::size_t sourceCellIndex, std::size_t targetCellIndex,
    std::size_t faceIndex)
{
    if(sourceCellIndex >= this->cells_.size() ||
        targetCellIndex >= this->ddmcPointEligible_.size() ||
        this->grid.IsPointOutsideBox(targetCellIndex) ||
        this->ddmcPointEligible_[targetCellIndex] == 0)
    {
        return false;
    }

    std::size_t const exchangedTargetID = this->ddmcPointCellID_[targetCellIndex];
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

    PointT normal = this->grid.Normal(faceIndex);
    double const normalMagnitude = fastabs(normal);
    if(!(normalMagnitude > 0.0) || !std::isfinite(normalMagnitude))
    {
        return false;
    }
    normal = normal / normalMagnitude;

    PointT const sourceCenter = this->grid.GetMeshPoint(sourceCellIndex);
    PointT const targetCenter = this->grid.GetMeshPoint(targetCellIndex);
    if(ScalarProd(normal, targetCenter - sourceCenter) < 0.0)
    {
        normal = -normal;
    }

    PointT faceVelocity{};
    if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
    {
        PointT targetVelocity = this->ddmcPointVelocity_[targetCellIndex];
        double const sourceDistance = std::abs(ScalarProd(
            this->grid.FaceCM(faceIndex) - sourceCenter, normal));
        double const targetDistance = std::abs(ScalarProd(
            targetCenter - this->grid.FaceCM(faceIndex), normal));
        double const distanceSum = sourceDistance + targetDistance;
        faceVelocity = distanceSum > 0.0
            ? (targetDistance * this->cells_[sourceCellIndex].velocity +
                sourceDistance * targetVelocity) / distanceSum
            : 0.5 * (this->cells_[sourceCellIndex].velocity + targetVelocity);
    }

    MCParticle faceComoving = particle;
    MCParticle targetComoving = particle;
#ifdef MONTECARLO_POLARIZATION
    if(this->polarizationEnabled())
    {
        polarization::initializeIfNeeded<PointT>(faceComoving);
    }
#endif
    bool useVelocityFrames = false;
    if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
    {
        if((this->parameters_.withHydro && !this->parameters_.MMC &&
            !this->parameters_.staticScatterers) ||
            (this->parameters_.postProcess.enabled && this->parameters_.postProcess.useCellVelocities))
        {
            CellT faceCell = this->cells_[sourceCellIndex];
            CellT targetCell = faceCell;
            faceCell.velocity = faceVelocity;
            targetCell.velocity = this->ddmcPointVelocity_[targetCellIndex];
            radiation_imc_detail::lorentzTransformToComoving<PointT>(
                faceComoving, faceCell, this->lightSpeed());
#ifdef MONTECARLO_POLARIZATION
            if(this->polarizationEnabled())
            {
                faceComoving.polarizationBasis = polarization::projectBasisToDirection(
                    faceComoving.polarizationBasis, faceComoving.velocity);
            }
#endif
            targetComoving = faceComoving;
            radiation_imc_detail::lorentzTransformToLab<PointT>(
                targetComoving, faceCell, this->lightSpeed());
            radiation_imc_detail::lorentzTransformToComoving<PointT>(
                targetComoving, targetCell, this->lightSpeed());
            useVelocityFrames = true;
        }
    }

    std::size_t const sourceGroupCutoff = (sourceCellIndex < this->ddmcPointGroupCutoff_.size())? this->ddmcPointGroupCutoff_[sourceCellIndex] : 0;
    std::size_t const targetGroupCutoff = (targetCellIndex < this->ddmcPointGroupCutoff_.size())? this->ddmcPointGroupCutoff_[targetCellIndex] : 0;
    std::size_t const diagnosticGroup = this->parameters_.withMultigroupOpacity? this->opacity_->findGroup(targetComoving.frequency, this->energyBoundaries_) : DDMC_DIAGNOSTIC_GREY_GROUP;
    this->recordDDMCDiagnosticEvent(
        DDMCDiagnosticEventKind::IMCCandidate, sourceCellIndex,
        targetCellIndex, faceIndex, diagnosticGroup, faceComoving.weight,
        sourceGroupCutoff, targetGroupCutoff,
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::quiet_NaN());

    if(this->parameters_.withMultigroupDDMC and this->parameters_.withMultigroupOpacity)
    {
        std::size_t const cutoff = this->ddmcPointGroupCutoff_[targetCellIndex];
        double frequency = targetComoving.frequency;
        this->clampFrequencyToBounds(frequency);
        if(cutoff == 0 or cutoff > NumGroups or frequency >= this->energyBoundaries_[cutoff])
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
    ++this->ddmcDiagnostics_.interfaceIncidentCount;
    this->ddmcDiagnostics_.interfaceMinimumMu = std::min(this->ddmcDiagnostics_.interfaceMinimumMu, mu);

    double movingFactor = 1.0;
    auto bypassMovingInterface = [&]()
    {
        this->recordDDMCDiagnosticEvent(
            DDMCDiagnosticEventKind::IMCBypass, sourceCellIndex,
            targetCellIndex, faceIndex, diagnosticGroup, faceComoving.weight,
            sourceGroupCutoff, targetGroupCutoff, mu,
            std::numeric_limits<double>::quiet_NaN());
        ++this->ddmcDiagnostics_.movingInterfaceBypassCount;
        ++this->ddmcDiagnostics_.interfaceBypassCount;
        functionality.change = ParticleStatus::CELL_MOVE;
        functionality.nextCellIndex = targetCellIndex;
        return true;
    };

    if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
    {
        if(useVelocityFrames and this->parameters_.ddmcUseMovingInterfaceCorrection)
        {
            double const betaNormal = -ScalarProd(faceVelocity, normal) * this->inverseLightSpeed();
            if(not std::isfinite(betaNormal) or std::abs(betaNormal) > this->parameters_.ddmcMaxInterfaceVelocityOverC)
            {
                ++this->ddmcDiagnostics_.interfaceGuFallbackCount;
                particle.radiationState.bypassCellID = targetID;
                return bypassMovingInterface();
            }
            movingFactor = ddmc::MovingFactor(mu, betaNormal);
            if(std::isfinite(movingFactor))
            {
                this->ddmcDiagnostics_.movingInterfaceMaxFactor = std::max(this->ddmcDiagnostics_.movingInterfaceMaxFactor, movingFactor);
            }
            if(!(movingFactor > 0.0) or not std::isfinite(movingFactor) or movingFactor > this->parameters_.ddmcMaxMovingInterfaceWeightCorrection)
            {
                ++this->ddmcDiagnostics_.interfaceGuFallbackCount;
                particle.radiationState.bypassCellID = targetID;
                return bypassMovingInterface();
            }
            ++this->ddmcDiagnostics_.interfaceGuAppliedCount;
        }
    }

    double const targetWeight = this->parameters_.ddmcInterfaceTargetWeightRatio * std::max(std::abs(particle.weight), std::numeric_limits<double>::min());
    std::size_t requiredSplitCount = 1;
    if(targetWeight > 0.0)
    {
        requiredSplitCount = static_cast<std::size_t>(std::ceil(std::abs(faceComoving.weight * movingFactor) / targetWeight));
        requiredSplitCount = std::max<std::size_t>(1, requiredSplitCount);
    }
    if(requiredSplitCount > std::max<std::size_t>(1, this->parameters_.ddmcMaxInterfaceSplits))
    {
        particle.radiationState.bypassCellID = targetID;
        return bypassMovingInterface();
    }

    double const targetOpacity = this->ddmcPointSigmaDiffusion_[targetCellIndex];
    double const targetDistance = std::abs(ScalarProd(targetCenter - this->grid.FaceCM(faceIndex), normal));
    double admission = ddmc::StaticAdmissionProbability(mu, targetOpacity, targetDistance);
    if(targetCellIndex < this->ddmcPointSingleScatterAlbedo_.size())
    {
        const double coefficient = ddmc::Densmore2006CellCoefficient(targetOpacity, this->ddmcPointSingleScatterAlbedo_[targetCellIndex], targetDistance);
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

    if(this->randomUnitOpen(particle) > admission)
    {
        ++this->ddmcDiagnostics_.interfaceReflectedCount;
        // Diffuse-albedo rejection stays in the source IMC cell.  The
        // incoming direction is not reflected specularly at a transport-
        // diffusion interface.
        constexpr double pi = 3.14159265358979323846;
        double const reflectedMu = std::sqrt(this->randomUnitOpen(particle));
        this->notePostProcessStochasticEvent(particle);
        double const sinTheta = std::sqrt(
            std::max(0.0, 1.0 - reflectedMu * reflectedMu));
        double const phi = 2.0 * pi * this->randomUnitOpen(particle);
        PointT helper = std::abs(ScalarProd(normal, PointT(1.0, 0.0, 0.0))) < 0.9
            ? PointT(1.0, 0.0, 0.0) : PointT(0.0, 1.0, 0.0);
        PointT e1 = helper - ScalarProd(helper, normal) * normal;
        e1 = e1 / std::max(fastabs(e1), std::numeric_limits<double>::min());
        PointT e2 = CrossProduct(normal, e1);
        e2 = e2 / std::max(fastabs(e2), std::numeric_limits<double>::min());
        faceComoving.velocity = this->lightSpeed() *
            (-reflectedMu * normal +
                sinTheta * std::cos(phi) * e1 +
                sinTheta * std::sin(phi) * e2);
        if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
        {
            if(useVelocityFrames)
            {
                CellT faceCell = this->cells_[sourceCellIndex];
                faceCell.velocity = faceVelocity;
                radiation_imc_detail::lorentzTransformToLab<PointT>(
                    faceComoving, faceCell, this->lightSpeed());
            }
        }
        particle.velocity = faceComoving.velocity;
        particle.frequency = faceComoving.frequency;
        particle.weight = faceComoving.weight;
#ifdef MONTECARLO_POLARIZATION
        if(this->polarizationEnabled())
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
        particle.location = (1.0 - 1.0e-10) * this->grid.FaceCM(faceIndex) +
            1.0e-10 * sourceCenter;
        functionality.change = ParticleStatus::NO_CELL_MOVE;
        this->recordDDMCDiagnosticEvent(
            DDMCDiagnosticEventKind::IMCReflected, sourceCellIndex,
            targetCellIndex, faceIndex, diagnosticGroup, faceComoving.weight,
            sourceGroupCutoff, targetGroupCutoff, mu, admission);
        return true;
    }

    faceComoving.weight *= movingFactor;
    targetComoving = faceComoving;
    ++this->ddmcDiagnostics_.interfaceAdmittedCount;
    if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
    {
        if(useVelocityFrames)
        {
            CellT faceCell = this->cells_[sourceCellIndex];
            CellT targetCell = faceCell;
            faceCell.velocity = faceVelocity;
            targetCell.velocity = this->ddmcPointVelocity_[targetCellIndex];
            targetComoving = faceComoving;
            radiation_imc_detail::lorentzTransformToLab<PointT>(
                targetComoving, faceCell, this->lightSpeed());
            radiation_imc_detail::lorentzTransformToComoving<PointT>(
                targetComoving, targetCell, this->lightSpeed());
#ifdef MONTECARLO_POLARIZATION
            if(this->polarizationEnabled())
            {
                targetComoving.polarizationBasis = polarization::projectBasisToDirection(
                    targetComoving.polarizationBasis, targetComoving.velocity);
            }
#endif
        }
    }
    double const admittedTargetWeight = targetComoving.weight;
    std::size_t splitCount = requiredSplitCount;
    // Additional packets are inserted directly into a local target.  A
    // remote target keeps one unbiased corrected-weight packet.
    if(targetCellIndex >= this->grid.GetPointNo())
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
    if(this->polarizationEnabled())
    {
        particle.stokesQ = targetComoving.stokesQ;
        particle.stokesU = targetComoving.stokesU;
        particle.polarizationBasis = targetComoving.polarizationBasis;
        particle.polarizationInitialized = targetComoving.polarizationInitialized;
    }
#endif
    particle.radiationState.set(RadiationTransportState<PointT>::DDMCMode);
    this->notePostProcessRepresentation(particle);
    particle.radiationState.set(
        RadiationTransportState<PointT>::DDMCCellResident);
    particle.radiationState.set(
        RadiationTransportState<PointT>::DDMCComovingFrame);
    particle.radiationState.clearPendingFlux();
    {
        // Energy entering the target counts as -E n_out in the face-flux
        // moment; `normal` points into the target, so n_out = -normal.
        PointT const contribution = admittedTargetWeight * normal;
        if(targetCellIndex < this->grid.GetPointNo())
        {
            this->addDDMCFluxContribution(targetCellIndex, contribution);
            ++this->ddmcDiagnostics_.interfaceFluxTallyCount;
        }
        else
        {
            particle.radiationState.pendingFlux = contribution;
            particle.radiationState.set(
                RadiationTransportState<PointT>::PendingFlux);
            this->notePostProcessRepresentation(particle);
        }
    }
    particle.location = this->grid.FaceCM(faceIndex);
    particle.velocity = this->sampleRandomVelocity(
        this->cells_[sourceCellIndex], particle);
    this->notePostProcessStochasticEvent(particle);
#ifdef MONTECARLO_POLARIZATION
    if(this->polarizationEnabled())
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
        ++this->ddmcDiagnostics_.interfaceSplitPacketCount;
    }
    this->recordDDMCDiagnosticEvent(
        DDMCDiagnosticEventKind::IMCAdmitted, sourceCellIndex,
        targetCellIndex, faceIndex, diagnosticGroup, admittedTargetWeight,
        sourceGroupCutoff, targetGroupCutoff, mu, admission);
    return true;
}

STORM_RADIATION_IMC_TEMPLATE
bool STORM_RADIATION_IMC::keepDDMCThermalBoundaryParticle(MCParticle &particle)
{
    std::size_t const cellIndex = particle.cellIndex;
    if(!this->parameters_.withDDMC || !this->boundary ||
       cellIndex >= this->grid.GetPointNo() ||
       cellIndex >= this->ddmcCellData_.size() ||
       !this->ddmcCellData_[cellIndex].eligible)
    {
        return true;
    }

    PointT const cellCenter =
        this->grid.GetMeshPoint(cellIndex);
    std::size_t sourceFace = std::numeric_limits<std::size_t>::max();
    PointT outwardNormal{};
    double centerToFaceDistance = 0.0;
    double closestPlaneDistance = std::numeric_limits<double>::infinity();
    for(std::size_t faceIdx :
        this->grid.GetCellFaces(cellIndex))
    {
        const std::pair<std::size_t, std::size_t> &neighbors =
            this->grid.GetFaceNeighbors(faceIdx);
        std::size_t const nextCellIndex =
            neighbors.first == cellIndex
            ? neighbors.second : neighbors.first;
        if(!this->grid.IsPointOutsideBox(nextCellIndex) ||
           this->boundary->getDDMCBoundaryFaceBehavior(
               faceIdx, cellIndex, nextCellIndex) !=
               DDMCBoundaryFaceBehavior::ThermalSource)
        {
            continue;
        }

        PointT normal = this->grid.Normal(faceIdx);
        double const normalMagnitude = fastabs(normal);
        if(!(normalMagnitude > 0.0) ||
           !std::isfinite(normalMagnitude))
        {
            continue;
        }
        normal = normal / normalMagnitude;
        if(ScalarProd(
               normal,
               this->grid.GetMeshPoint(nextCellIndex) -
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
            this->grid.FaceCM(faceIdx) - cellCenter, normal));
        double const planeDistance = std::abs(ScalarProd(
            particle.location - this->grid.FaceCM(faceIdx),
            normal));
        double const faceScale = std::max(
            {cellDistance,
             std::sqrt(this->grid.GetArea(faceIdx)),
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
    if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
    {
        if((this->parameters_.withHydro &&
            !this->parameters_.MMC &&
            !this->parameters_.staticScatterers) ||
           (this->parameters_.postProcess.enabled &&
            this->parameters_.postProcess.useCellVelocities))
        {
            radiation_imc_detail::lorentzTransformToComoving<PointT>(
                targetComoving, this->cells_[cellIndex],
                this->lightSpeed());
        }
    }
    if(this->parameters_.withMultigroupOpacity)
    {
        this->clampFrequencyToBounds(targetComoving.frequency);
    }
    // Only multigroup DDMC has a diffusive band; grey DDMC leaves
    // groupCutoff at zero and admits every frequency.
    if(this->parameters_.withMultigroupDDMC &&
       this->parameters_.withMultigroupOpacity)
    {
        std::size_t const groupCutoff =
            this->ddmcCellData_[cellIndex].groupCutoff;
        if(groupCutoff == 0 || groupCutoff > NumGroups ||
           targetComoving.frequency >=
               this->energyBoundaries_[groupCutoff])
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
    DDMCCellData const &data = this->ddmcCellData_[cellIndex];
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
        this->initializeParticleRNG(particle);
    }
    if(this->randomUnitOpen(particle) > admission)
    {
        return false;
    }

    particle.velocity = targetComoving.velocity;
    particle.frequency = targetComoving.frequency;
    particle.weight = targetComoving.weight;
    // Energy entering through the source face counts as -E n_out.
    this->addDDMCFluxContribution(cellIndex, -particle.weight * outwardNormal);
    particle.radiationState.set(RadiationTransportState<PointT>::DDMCMode);
    this->notePostProcessRepresentation(particle);
    particle.radiationState.set(RadiationTransportState<PointT>::DDMCCellResident);
    particle.radiationState.set(RadiationTransportState<PointT>::DDMCComovingFrame);
    particle.location = cellCenter;
    particle.velocity = this->sampleRandomVelocity(this->cells_[cellIndex], particle);
    this->notePostProcessStochasticEvent(particle);
    return true;
}

STORM_RADIATION_IMC_TEMPLATE
std::string STORM_RADIATION_IMC::getDDMCFaceDiagnosticsTSV(double xMin, double xMax) const
{
    std::ostringstream out;
    out << std::setprecision(17);
    if(not this->parameters_.withDDMC or not this->parameters_.ddmcInterfaceDiagnostics)
    {
        return out.str();
    }
    for(std::size_t cellIndex = 0; cellIndex < this->ddmcCellData_.size(); ++cellIndex)
    {
        DDMCCellData const &data = this->ddmcCellData_[cellIndex];
        std::size_t const sourceID = cellIndex < this->ddmcPointCellID_.size()
            ? this->ddmcPointCellID_[cellIndex]
            : radiation_imc_detail::ddmcStableCellID(
                this->grid, cellIndex, this->cells_[cellIndex]);
        double const sourceGeneratorX =
            this->grid.GetMeshPoint(cellIndex)[0];
        double const sourceCellCMX = this->grid.GetCellCM(cellIndex)[0];
        double const volume = this->grid.GetVolume(cellIndex);
        for(DDMCFaceLeak const &face :
            data.faceLeaks)
        {
            PointT const center = this->grid.FaceCM(face.faceIndex);
            if(center[0] < xMin || center[0] > xMax)
            {
                continue;
            }

            std::size_t const target = face.nextCellIndex;
            std::size_t const targetID = target < this->ddmcPointCellID_.size()
                ? this->ddmcPointCellID_[target]
                : std::numeric_limits<std::size_t>::max();
            double const targetGeneratorX =
                target < this->grid.getMeshPoints().size()
                ? static_cast<double>(this->grid.GetMeshPoint(target)[0])
                : std::numeric_limits<double>::quiet_NaN();
            int const targetEligible = target < this->ddmcPointEligible_.size()
                ? this->ddmcPointEligible_[target] : 0;
            double const targetSigma =
                target < this->ddmcPointSigmaDiffusion_.size()
                ? this->ddmcPointSigmaDiffusion_[target] : 0.0;
            double const targetD =
                target < this->ddmcPointDiffusionCoefficient_.size()
                ? this->ddmcPointDiffusionCoefficient_[target] : 0.0;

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

STORM_RADIATION_IMC_TEMPLATE
std::string STORM_RADIATION_IMC::getDDMCInterfaceEventDiagnosticsTSV(double xMin, double xMax) const
{
    std::ostringstream out;
    out << std::setprecision(17);
    if(not this->parameters_.withDDMC or not this->parameters_.ddmcInterfaceDiagnostics)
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

    for(auto const &item : this->ddmcDiagnostics_.diagnosticEvents)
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

} // namespace STORM

#endif // STORM_RADIATION_IMC_DDMC_HPP
