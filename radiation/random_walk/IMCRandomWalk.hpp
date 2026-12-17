// RadiationIMC's member functions for the random walk accelerator (declared in RadiationIMC.hpp)
#ifndef STORM_RADIATION_IMC_RANDOM_WALK_HPP
#define STORM_RADIATION_IMC_RANDOM_WALK_HPP

#include "../RadiationIMC.hpp"

namespace STORM {

STORM_RADIATION_IMC_TEMPLATE
double STORM_RADIATION_IMC::computeMinDistanceToFaces(std::size_t cellIndex, const PointT &location) const
{
    double Ro = std::numeric_limits<double>::max();
    const std::size_t begin = this->gridData.cellFaceOffsets[cellIndex];
    const std::size_t end = this->gridData.cellFaceOffsets[cellIndex + 1];
    for(std::size_t f = begin; f < end; ++f)
    {
        double d = ScalarProd(location - this->gridData.pointsOnFaces[f],
                              this->gridData.normals[f]);
        Ro = std::min(Ro, d);
    }
    return (Ro > 0.0) ? Ro : 0.0;
}

STORM_RADIATION_IMC_TEMPLATE
double STORM_RADIATION_IMC::computeCellSurfaceArea(std::size_t cellIndex) const
{
    double surfaceArea = 0.0;
    for(std::size_t faceIdx : this->grid.GetCellFaces(cellIndex))
    {
        surfaceArea += this->grid.GetArea(faceIdx);
    }
    return surfaceArea;
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::precomputeRandomWalkData()
{
    const std::size_t Ncells = this->grid.GetPointNo();
    this->rwCellEligible_.assign(Ncells, false);
    this->rwCellTotalOpacity_.assign(Ncells, 0.0);
    if(this->parameters_.withMultigroupOpacity)
    {
        this->rwCellData_.resize(Ncells);
    }

    for(std::size_t i = 0; i < Ncells; ++i)
    {
        const CellT &cell = this->cells_[i];
        double scatOp = this->scatteringOpacities_[i];
        if(!std::isfinite(scatOp) || scatOp < 0.0)
        {
            StormError eo("RadiationIMC random-walk precompute received an invalid scattering opacity");
            eo.addEntry("Cell index", i);
            eo.addEntry("Scattering opacity", scatOp);
            throw eo;
        }
        double sigmaT_gray = this->planckOpacities_[i] + scatOp;
        this->rwCellTotalOpacity_[i] = sigmaT_gray;

        double surfaceArea = this->computeCellSurfaceArea(i);
        double volume = this->grid.GetVolume(i);
        double meanChordLength = (surfaceArea > 0.0) ? 4.0 * volume / surfaceArea : 0.0;

        if(!this->parameters_.withMultigroupOpacity)
        {
            this->rwCellEligible_[i] = (sigmaT_gray * meanChordLength >= this->parameters_.rwMinCellOpticalDepth);
        }
        else
        {
            GroupArray energyCenters = this->opacity_->getEnergyCenters(this->energyBoundaries_);
            double kT = units::k_boltz * cell.temperature;

            double totalSigABgAll = 0.0;
            double totalBgDiff = 0.0, sumBgSigADiff = 0.0, sumBgSigTDiff = 0.0, sumBgOverSigTDiff = 0.0;
            std::size_t cutoff = 0;
            bool foundNonDiffusive = false;

            for(std::size_t g = 0; g < NumGroups; ++g)
            {
                double Bg = ddmc::PlanckBandMass(
                    this->energyBoundaries_, kT, g, g + 1);
                double sigA_g = this->opacity_->CalcAbsorptionOpacity(cell, energyCenters[g]);
                double scatOp_g = this->opacity_->CalcScatteringOpacity(
                    cell, energyCenters[g]);
                if(!std::isfinite(sigA_g) || sigA_g < 0.0 ||
                   !std::isfinite(scatOp_g) || scatOp_g < 0.0)
                {
                    StormError eo("RadiationIMC random-walk precompute received an invalid multigroup opacity");
                    eo.addEntry("Cell index", i);
                    eo.addEntry("Group", g);
                    eo.addEntry("Absorption opacity", sigA_g);
                    eo.addEntry("Scattering opacity", scatOp_g);
                    throw eo;
                }
                double sigT_g = sigA_g + scatOp_g;

                totalSigABgAll += sigA_g * Bg;

                if(!foundNonDiffusive && sigT_g * meanChordLength >= this->parameters_.rwMinCellOpticalDepth)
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

            PGRWCellData &data = this->rwCellData_[i];
            if(cutoff > 0 && totalBgDiff > 0.0)
            {
                data.groupCutoff = cutoff;
                data.sigmaA_bar = sumBgSigADiff / totalBgDiff;
                data.sigmaT_bar = sumBgSigTDiff / totalBgDiff;
                data.D = (this->lightSpeed() / 3.0) * sumBgOverSigTDiff / totalBgDiff;
                data.gamma = (totalSigABgAll > 0.0) ? sumBgSigADiff / totalSigABgAll : 1.0;
                this->rwCellTotalOpacity_[i] = data.sigmaT_bar;
                this->rwCellEligible_[i] = true;
            }
            else
            {
                data = PGRWCellData{};
                this->rwCellEligible_[i] = false;
            }
        }
    }
}

STORM_RADIATION_IMC_TEMPLATE
bool STORM_RADIATION_IMC::tryRandomWalkStep(MCParticle &particle, Functionality &functionality)
{
    std::size_t cellIndex = particle.cellIndex;
    CellT &cell = this->cells_[cellIndex];

    if(this->WaveRandomWalkEligible() and this->sharedTransport())
    {
        const wave::GreyIMCViews<PointT> &views = this->GetHostTransportViews();
        transport::RandomWalkResult result = transport::TryAdvanceRandomWalk(particle, views);
        if(result.invalid)
        {
            StormError eo("RadiationIMC GPU-compatible random walk received invalid data");
            eo.addEntry("Cell index", particle.cellIndex);
            throw eo;
        }
        if(!result.taken)
        {
            return false;
        }
        functionality = result.step;
        return true;
    }

    double Ro = this->computeMinDistanceToFaces(cellIndex, particle.location);

    double sigmaT, sigma_a_eff, D_phys, gamma_rw;
    bool isPGRW = this->parameters_.withMultigroupOpacity;
    std::size_t groupCutoff = 0;

    if(isPGRW)
    {
        const PGRWCellData &rwd = this->rwCellData_[cellIndex];
        sigmaT = rwd.sigmaT_bar;
        sigma_a_eff = rwd.sigmaA_bar;
        D_phys = rwd.D;
        gamma_rw = rwd.gamma;
        groupCutoff = rwd.groupCutoff;
    }
    else
    {
        sigmaT = this->rwCellTotalOpacity_[cellIndex];
        sigma_a_eff = this->planckOpacities_[cellIndex];
        D_phys = (sigmaT > 0.0) ? this->lightSpeed() / (3.0 * sigmaT) : 0.0;
        gamma_rw = 1.0;
    }

    bool doRW = (Ro > 0.0 and sigmaT > 0.0 and D_phys > 0.0 and Ro * sigmaT >= this->parameters_.rwMinParticleOpticalDepth);

    if(doRW and isPGRW)
    {
        double cutoffEnergy = this->energyBoundaries_[groupCutoff];
        double coFreq = particle.frequency;
        if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
        {
            if(this->parameters_.withHydro and not this->parameters_.MMC and not this->parameters_.staticScatterers)
            {
                double dopplerShift =
                    radiation_imc_detail::computeDopplerShift<PointT>(
                        particle, cell, this->lightSpeed());
                coFreq *= dopplerShift;
            }
        }
        this->clampFrequencyToBounds(coFreq);
        if(coFreq >= cutoffEnergy)
        {
            doRW = false;
        }
    }

    if(!doRW)
    {
        return false;
    }

    PointT oldVelocity = particle.velocity;
    double oldWeight = particle.weight;
    double f = this->factorFleck_[cellIndex];
    double tauLeak = SampleRandomWalkLeakTime(this->randomWalk_->Tables(), this->randomUnitOpen(particle));
    double tLeak = tauLeak * Ro * Ro / D_phys;

    double tCensus = particle.timeLeft;

    double tUpscatter = std::numeric_limits<double>::max();
    if(isPGRW and gamma_rw < 1.0 and sigma_a_eff > 0.0 and f > 0.0)
    {
        double xiUp = this->randomUnitOpen(particle);
        tUpscatter = -std::log(xiUp) / (this->lightSpeed() * (1.0 - f) * sigma_a_eff * (1.0 - gamma_rw));
    }

    enum { RW_LEAK, RW_CENSUS, RW_UPSCATTER };
    int rwEvent;
    double dt;
    if(tLeak <= tCensus && tLeak <= tUpscatter)
    {
        rwEvent = RW_LEAK;
        dt = tLeak;
    }
    else if(tCensus <= tUpscatter)
    {
        rwEvent = RW_CENSUS;
        dt = tCensus;
    }
    else
    {
        rwEvent = RW_UPSCATTER;
        dt = tUpscatter;
    }

    double rwAbsRate = sigma_a_eff * f * this->lightSpeed();
    double rwExp = std::expm1(-dt * rwAbsRate);
    // Material energy and momentum are tallied once at the end of the walk
    // from the packet's total lab-frame weight and direction change.
    if(rwAbsRate > 0.0)
    {
        this->tallyRadiationEnergy(cellIndex, particle.weight * rwExp * (-1.0 / rwAbsRate));
        if(this->parameters_.withEgTimeAvg && this->parameters_.withMultigroupOpacity)
        {
            std::size_t g = this->opacity_->findGroup(particle.frequency, this->energyBoundaries_);
            if(g < NumGroups)
            {
                this->tallyGroupRadiationEnergy(cellIndex, g, particle.weight * rwExp * (-1.0 / rwAbsRate));
            }
        }
    }
    particle.weight *= 1.0 + rwExp;

    particle.timeLeft -= dt;

    if(std::abs(particle.weight) < particle.initialWeight * 1e-4)
    {
        functionality.change = ParticleStatus::REMOVE;
        if(!this->parameters_.noHydroFeedback)
        {
            this->tallyMaterialEnergy(cellIndex, oldWeight);
            if constexpr(radiation_imc_detail::has_member_momentum<ExtensivesT>::value)
            {
                if(this->parameters_.withHydro && !this->parameters_.MMC &&
                   !this->parameters_.diffusionPressureGradient)
                {
                    this->tallyMomentum(cellIndex, oldWeight * oldVelocity * this->inverseLightSpeedSquared());
                }
            }
        }
        return true;
    }

    constexpr double RW_PI = 3.14159265358979323846;
    double cosTheta = 2.0 * this->randomUnitOpen(particle) - 1.0;
    double sinTheta = std::sqrt(std::max(0.0, 1.0 - cosTheta * cosTheta));
    double phi = 2.0 * RW_PI * this->randomUnitOpen(particle);
    PointT posDir(sinTheta * std::cos(phi), sinTheta * std::sin(phi), cosTheta);

    double displacement;
    if(rwEvent == RW_LEAK)
    {
        displacement = Ro;
    }
    else
    {
        double tauPos = D_phys * dt / (Ro * Ro);
        displacement = Ro * SampleRandomWalkRadius(this->randomWalk_->Tables(), tauPos, this->randomUnitOpen(particle));
    }

    if(displacement > Ro * (1.0 + 1e-12))
    {
        displacement = Ro;
    }

    PointT rwCenter = particle.location;
    particle.location = rwCenter + displacement * posDir;

    static constexpr double nudge = 1e-6;
    particle.location = particle.location * (1.0 - nudge) + nudge * this->grid.GetMeshPoint(cellIndex);

    const std::size_t faceBegin = this->gridData.cellFaceOffsets[cellIndex];
    const std::size_t faceEnd = this->gridData.cellFaceOffsets[cellIndex + 1];
    for(std::size_t fi = faceBegin; fi < faceEnd; ++fi)
    {
        double d = ScalarProd(
            particle.location - this->gridData.pointsOnFaces[fi],
            this->gridData.normals[fi]);
        if(d < 0.0)
        {
            displacement *= 0.99;
            particle.location = rwCenter + displacement * posDir;
            fi = faceBegin - 1;
        }
    }

    particle.velocity = this->sampleRandomVelocity(cell, particle);

#ifdef MONTECARLO_POLARIZATION
    if(this->polarizationEnabled())
    {
        MCParticle polarizationParticle = particle;
        polarizationParticle.velocity = oldVelocity;
        double dtCo = dt;
        if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
        {
            if(this->parameters_.withHydro && !this->parameters_.MMC &&
                !this->parameters_.staticScatterers)
            {
                dtCo *= radiation_imc_detail::computeDopplerShift<PointT>(
                    polarizationParticle, cell, this->lightSpeed());
                radiation_imc_detail::lorentzTransformToComoving<PointT>(
                    polarizationParticle, cell, this->lightSpeed());
            }
        }
        ParticleCounterEngine polarizationEngine(
            particle.rngKey, particle.rngCounter);
        std::uniform_real_distribution<double> polarizationUnit(0.0, 1.0);
        polarization::applyAcceleratedPolarizationHistory<PointT>(
            polarizationParticle, dtCo,
            std::max(0.0, sigmaT - sigma_a_eff),
            std::max(0.0, (1.0 - f) * sigma_a_eff),
            particle.velocity,
            this->parameters_.postProcess.polarization.manualScatteringsAfterAcceleration,
            this->parameters_.postProcess.polarization.depolarizationScatterings,
            polarizationEngine, polarizationUnit);
        particle.stokesQ = polarizationParticle.stokesQ;
        particle.stokesU = polarizationParticle.stokesU;
        particle.polarizationBasis = polarizationParticle.polarizationBasis;
        particle.polarizationInitialized = polarizationParticle.polarizationInitialized;
        particle.radiationState.pendingMeanScatterings =
            polarizationParticle.radiationState.pendingMeanScatterings;
        particle.polarizationBasis = polarization::projectBasisToDirection(
            particle.polarizationBasis, particle.velocity);
    }
#endif
    if(rwEvent == RW_UPSCATTER && isPGRW)
    {
        GroupArray cumOp = this->opacity_->GetCumulativeOpacity(cell, this->energyBoundaries_);
        double cdfAtCutoff = cumOp[groupCutoff - 1];
        double cdfTotal = cumOp[NumGroups - 1];
        if(cdfTotal > cdfAtCutoff)
        {
            double lo = cdfAtCutoff / cdfTotal;
            double xi = this->randomUnitOpen(particle);
            particle.frequency = this->opacity_->GetThermalEnergy(cell, lo + xi * (1.0 - lo), this->energyBoundaries_);
        }
        else
        {
            particle.frequency = std::nextafter(this->energyBoundaries_[groupCutoff], std::numeric_limits<double>::max());
        }
        this->clampFrequencyToBounds(particle.frequency);
    }

    if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
    {
        if(this->parameters_.withHydro && !this->parameters_.MMC &&
            !this->parameters_.staticScatterers)
        {
            radiation_imc_detail::lorentzTransformToLab<PointT>(particle, cell, this->lightSpeed());
            if(this->parameters_.withMultigroupOpacity)
            {
                this->clampFrequencyToBounds(particle.frequency);
            }
#ifdef MONTECARLO_POLARIZATION
            if(this->polarizationEnabled())
            {
                particle.polarizationBasis = polarization::projectBasisToDirection(particle.polarizationBasis, particle.velocity);
            }
#endif
        }
    }

    if(!this->parameters_.noHydroFeedback)
    {
        this->tallyMaterialEnergy(cellIndex, oldWeight - particle.weight);
        if constexpr(radiation_imc_detail::has_member_momentum<ExtensivesT>::value)
        {
            if(this->parameters_.withHydro && !this->parameters_.MMC &&
               !this->parameters_.diffusionPressureGradient)
            {
                this->tallyMomentum(cellIndex, (oldWeight * oldVelocity - particle.weight * particle.velocity) * this->inverseLightSpeedSquared());
            }
        }
    }

    if(rwEvent == RW_CENSUS)
    {
        functionality.change = ParticleStatus::DONE;
    }
    return true;
}

} // namespace STORM

#endif // STORM_RADIATION_IMC_RANDOM_WALK_HPP
