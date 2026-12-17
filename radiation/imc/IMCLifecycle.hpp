// RadiationIMC's member functions for the step's lifecycle: preparation, random draws, tallies and the material exchange (declared in RadiationIMC.hpp)
#ifndef STORM_RADIATION_IMC_LIFECYCLE_HPP
#define STORM_RADIATION_IMC_LIFECYCLE_HPP

#include "../RadiationIMC.hpp"

namespace STORM {

STORM_RADIATION_IMC_TEMPLATE
double STORM_RADIATION_IMC::randomUnitOpen()
{
    double value = this->dist_(this->rng_);
    if(value <= 0.0)
    {
        return std::numeric_limits<double>::min();
    }
    if(value >= 1.0)
    {
        return std::nextafter(1.0, 0.0);
    }
    return value;
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::validateGridSizedState() const
{
    const std::size_t Ncells = this->grid.GetPointNo();
    if(this->cells_.size() < Ncells)
    {
        StormError eo("RadiationIMC cells vector is smaller than the grid cell count");
        eo.addEntry("Grid cells", Ncells);
        eo.addEntry("Cells size", this->cells_.size());
        throw eo;
    }
    if(this->extensives_.size() < Ncells)
    {
        StormError eo("RadiationIMC extensives vector is smaller than the grid cell count");
        eo.addEntry("Grid cells", Ncells);
        eo.addEntry("Extensives size", this->extensives_.size());
        throw eo;
    }
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::validateEnergyBoundaries() const
{
    for(std::size_t g = 0; g < NumGroups; ++g)
    {
        if(!std::isfinite(this->energyBoundaries_[g]) ||
            !std::isfinite(this->energyBoundaries_[g + 1]) ||
            this->energyBoundaries_[g + 1] <= this->energyBoundaries_[g])
        {
            StormError eo("RadiationIMC energy boundaries must be finite and strictly increasing");
            eo.addEntry("Group", g);
            eo.addEntry("Lower", this->energyBoundaries_[g]);
            eo.addEntry("Upper", this->energyBoundaries_[g + 1]);
            throw eo;
        }
    }
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::rejectUnsupportedParameter(const std::string &name) const
{
    StormError eo("RadiationIMC option is planned but not implemented in the initial STORM port");
    eo.addEntry("Unsupported option", name);
    throw eo;
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::rejectUnsupportedParameters() const
{
    if(this->parameters_.withCompton && this->parameters_.withDDMC)
    {
        StormError eo("RadiationIMC configuration is invalid: Compton and DDMC are incompatible");
        eo.addEntry("withCompton", true);
        eo.addEntry("withDDMC", true);
        eo.addEntry("Reason", "Compton group-changing transport has no DDMC derivation");
        throw eo;
    }
    if(this->parameters_.withDDMC && !this->boundary)
    {
        StormError eo("RadiationIMC DDMC requires a boundary-condition object");
        eo.addEntry("Reason", "DDMC precompute must classify every external face");
        throw eo;
    }
    if(this->parameters_.withRandomWalk &&
        (!std::isfinite(this->parameters_.rwMinCellOpticalDepth) ||
        this->parameters_.rwMinCellOpticalDepth <= 0.0))
    {
        StormError eo("RadiationIMC random-walk cell optical-depth threshold must be finite and positive");
        eo.addEntry("rwMinCellOpticalDepth", this->parameters_.rwMinCellOpticalDepth);
        throw eo;
    }
    if(this->parameters_.withRandomWalk &&
        (!std::isfinite(this->parameters_.rwMinParticleOpticalDepth) ||
        this->parameters_.rwMinParticleOpticalDepth <= 0.0))
    {
        StormError eo("RadiationIMC random-walk particle optical-depth threshold must be finite and positive");
        eo.addEntry("rwMinParticleOpticalDepth", this->parameters_.rwMinParticleOpticalDepth);
        throw eo;
    }
    if(this->parameters_.withDDMC &&
        (!std::isfinite(this->parameters_.ddmcMinCellOpticalDepth) ||
        this->parameters_.ddmcMinCellOpticalDepth <= 0.0))
    {
        StormError eo("RadiationIMC DDMC cell optical-depth threshold must be finite and positive");
        eo.addEntry("ddmcMinCellOpticalDepth", this->parameters_.ddmcMinCellOpticalDepth);
        throw eo;
    }
    if(this->parameters_.withDDMC &&
        (!std::isfinite(
            this->parameters_.ddmcExternalSourceMinFaceOpticalDepth) ||
        this->parameters_.ddmcExternalSourceMinFaceOpticalDepth <= 0.0))
    {
        StormError eo(
            "RadiationIMC DDMC external-source face optical-depth threshold must be finite and positive");
        eo.addEntry("ddmcExternalSourceMinFaceOpticalDepth",
                    this->parameters_.ddmcExternalSourceMinFaceOpticalDepth);
        throw eo;
    }
    if(this->parameters_.withDDMC &&
        (!(this->parameters_.ddmcMaxInterfaceVelocityOverC > 0.0) ||
        !std::isfinite(this->parameters_.ddmcMaxInterfaceVelocityOverC) ||
        !(this->parameters_.ddmcInterfaceTargetWeightRatio > 0.0) ||
        !std::isfinite(this->parameters_.ddmcInterfaceTargetWeightRatio) ||
        this->parameters_.ddmcMaxInterfaceSplits == 0 ||
        this->parameters_.ddmcMaxGroupCutoff == 0 ||
        this->parameters_.ddmcMaxGroupCutoff > NumGroups))
    {
        throw StormError(
            "RadiationIMC DDMC interface controls are outside their valid ranges");
    }
    if(this->parameters_.withDDMC &&
        !(this->parameters_.ddmcMaxCellAdvectionPeclet > 0.0))
    {
        StormError eo("RadiationIMC DDMC max cell advection Peclet number must be positive (infinity disables the limit)");
        eo.addEntry("ddmcMaxCellAdvectionPeclet", this->parameters_.ddmcMaxCellAdvectionPeclet);
        throw eo;
    }
    if(this->parameters_.withDDMC &&
        (!std::isfinite(this->parameters_.ddmcMaxMovingInterfaceWeightCorrection) ||
        this->parameters_.ddmcMaxMovingInterfaceWeightCorrection <= 0.0))
    {
        StormError eo("RadiationIMC DDMC moving-interface weight correction cap must be finite and positive");
        eo.addEntry("ddmcMaxMovingInterfaceWeightCorrection",
                    this->parameters_.ddmcMaxMovingInterfaceWeightCorrection);
        throw eo;
    }
    if(this->parameters_.withDDMC && this->parameters_.withMultigroupDDMC &&
        !this->parameters_.withMultigroupOpacity)
    {
        rejectUnsupportedParameter("withMultigroupDDMC requires withMultigroupOpacity");
    }
    if(this->parameters_.withDDMC &&
        this->parameters_.withMultigroupOpacity &&
        !this->parameters_.withMultigroupDDMC)
    {
        rejectUnsupportedParameter(
            "multigroup DDMC requires withMultigroupDDMC");
    }
    if(this->parameters_.withCompton && !this->parameters_.withMultigroupOpacity)
    {
        StormError eo("RadiationIMC Compton transport requires multigroup opacity");
        eo.addEntry("withCompton", true);
        eo.addEntry("withMultigroupOpacity", false);
        throw eo;
    }
    if(this->parameters_.withCompton && this->parameters_.withRandomWalk)
    {
        StormError eo("RadiationIMC configuration is invalid: Compton and random walk are incompatible");
        eo.addEntry("withCompton", true);
        eo.addEntry("withRandomWalk", true);
        eo.addEntry("Reason", "Compton event kernels are not represented by the random-walk closure");
        throw eo;
    }
    if(this->parameters_.postProcess.polarization.enabled &&
        !this->parameters_.postProcess.enabled &&
        !this->parameters_.withPolarization)
    {
        throw StormError("RadiationIMC post-process polarization requires postProcess.enabled");
    }
    if(this->polarizationEnabled())
    {
        if(this->parameters_.withCompton)
        {
            throw StormError("RadiationIMC polarization does not support Compton transport yet");
        }
#ifndef MONTECARLO_POLARIZATION
        throw StormError("RadiationIMC polarization requires a build with MONTECARLO_POLARIZATION");
#else
        const typename Parameters::PostProcessParameters::PolarizationParameters &polarization =
            this->parameters_.postProcess.polarization;
        if(polarization.manualScatteringsAfterAcceleration < 0 ||
            polarization.manualScatteringsAfterAcceleration > 128)
        {
            StormError eo("RadiationIMC polarization manual scatter count must be in [0, 128]");
            eo.addEntry("manualScatteringsAfterAcceleration",
                        polarization.manualScatteringsAfterAcceleration);
            throw eo;
        }
        if(!std::isfinite(polarization.depolarizationScatterings) ||
            polarization.depolarizationScatterings <= 0.0)
        {
            StormError eo("RadiationIMC polarization depolarizationScatterings must be finite and positive");
            eo.addEntry("depolarizationScatterings", polarization.depolarizationScatterings);
            throw eo;
        }
        if(polarization.acceleratedClosure != "damped_last_scatterings")
        {
            StormError eo("RadiationIMC polarization acceleratedClosure is unsupported");
            eo.addEntry("acceleratedClosure", polarization.acceleratedClosure);
            throw eo;
        }
#endif
    }
    if(this->parameters_.postProcess.enabled)
    {
        if(!std::isfinite(this->parameters_.postProcess.sourceDt) ||
            this->parameters_.postProcess.sourceDt <= 0.0)
        {
            StormError eo("RadiationIMC post-process sourceDt must be finite and positive");
            eo.addEntry("sourceDt", this->parameters_.postProcess.sourceDt);
            throw eo;
        }
        if(!std::isfinite(this->parameters_.postProcess.transportTime) ||
            this->parameters_.postProcess.transportTime <= 0.0)
        {
            StormError eo("RadiationIMC post-process transportTime must be finite and positive");
            eo.addEntry("transportTime", this->parameters_.postProcess.transportTime);
            throw eo;
        }
    }
}

STORM_RADIATION_IMC_TEMPLATE
double STORM_RADIATION_IMC::randomUnitOpen(MCParticle &particle)
{
    if(particle.rngKey == std::numeric_limits<std::uint64_t>::max())
    {
        std::uint64_t creationRank = 0;
#ifdef STORM_WITH_MPI
        creationRank = static_cast<std::uint64_t>(
            std::max<rank_t>(particle.rank, 0));
#endif
        particle.rngKey = CounterRNG::makeKey(
            this->particleRngSeed_, creationRank,
            static_cast<std::uint64_t>(particle.id));
        particle.rngCounter = 0;
    }
    return CounterRNG::unitOpen(particle.rngKey, particle.rngCounter++);
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::initializeParticleRNG(MCParticle &particle)
{
    this->initializeParticleRNG(particle, this->CreationRank(), this->sourceRngStreamCounter_++);
}

//! \brief The particle's random stream: source stream `stream` of rank `creationRank`
STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::initializeParticleRNG(MCParticle &particle, std::uint64_t creationRank, std::uint64_t stream) const
{
    particle.rngKey = CounterRNG::makeKey(this->particleRngSeed_, creationRank, stream);
    particle.rngCounter = 0;
}

STORM_RADIATION_IMC_TEMPLATE
PointT STORM_RADIATION_IMC::sampleRandomVelocity(const CellT &cell, MCParticle &particle)
{
    const double random1 = this->randomUnitOpen(particle);
    const double random2 = this->randomUnitOpen(particle);
    PointT velocity = this->opacity_->getRandomVelocity(cell, random1, random2);
    if(this->lightSpeed() == units::clight)
    {
        return velocity;
    }
    const double speed = std::sqrt(ScalarProd(velocity, velocity));
    if(!(speed > 0.0) || !std::isfinite(speed))
    {
        throw StormError("RadiationIMC opacity model returned an invalid random velocity");
    }
    return velocity * (this->lightSpeed() / speed);
}

STORM_RADIATION_IMC_TEMPLATE
PointT STORM_RADIATION_IMC::sampleScatterVelocity(const CellT &cell, MCParticle &particle)
{
    const double random1 = this->randomUnitOpen(particle);
    const double random2 = this->randomUnitOpen(particle);
    PointT velocity = this->opacity_->getNewScatterVelocity(
        cell, particle.velocity, particle.frequency, random1, random2);
    if(this->lightSpeed() == units::clight)
    {
        return velocity;
    }
    const double speed = std::sqrt(ScalarProd(velocity, velocity));
    if(!(speed > 0.0) || !std::isfinite(speed))
    {
        throw StormError(
            "RadiationIMC opacity model returned an invalid scattering velocity");
    }
    return velocity * (this->lightSpeed() / speed);
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::resetTransportTallies(std::size_t cellCount)
{
    this->InvalidateHostTransportViews();
    this->pendingMaterialEnergy_.assign(cellCount, 0.0);
    this->pendingMomentum_.assign(cellCount, PointT{});
    this->transportCellVelocities_.assign(cellCount, PointT{});
    if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
    {
        for(std::size_t i = 0; i < cellCount; ++i)
        {
            if(this->parameters_.planarMomentumX)
            {
                const auto &v = this->cells_[i].velocity;
                // Judge numerical drift relative to the material energy
                // scale, rather than requiring near-exact planar velocity.
                // At this threshold transverse kinetic energy is of order
                // floating-point roundoff in the material energy.
                double materialSpeed = std::abs(v.x);
                if constexpr(radiation_imc_detail::has_member_momentum<ExtensivesT>::value)
                {
                    const auto &ext = this->extensives_[i];
                    materialSpeed = std::max(materialSpeed,
                        std::sqrt(std::max(0.0, ext.internal_energy / ext.mass)));
                }
                const double tolerance = std::max(64.0 * std::numeric_limits<double>::epsilon() * this->lightSpeed(), std::sqrt(std::numeric_limits<double>::epsilon()) * materialSpeed);
                if(!std::isfinite(v.y) || !std::isfinite(v.z) ||
                   std::abs(v.y) > tolerance || std::abs(v.z) > tolerance)
                {
                    StormError eo("Planar momentum coupling requires gas velocity along x");
                    eo.addEntry("Cell index", i);
                    eo.addEntry("Velocity y", v.y);
                    eo.addEntry("Velocity z", v.z);
                    eo.addEntry("Allowed transverse velocity", tolerance);
                    throw eo;
                }
                if constexpr(radiation_imc_detail::has_member_momentum<ExtensivesT>::value)
                {
                    auto &ext = this->extensives_[i];
                    // Enforce the benchmark symmetry before transport.
                    // Keep total energy and px, thermalizing only the tiny
                    // transverse kinetic energy left by the hydro update.
                    ext.internal_energy +=
                        (ext.momentum.y * ext.momentum.y +
                         ext.momentum.z * ext.momentum.z) / (2.0 * ext.mass);
                    ext.momentum.y = ext.momentum.z = 0.0;
                    this->synchronizeMaterialCell(i);
                }
                else
                {
                    this->cells_[i].velocity.y = this->cells_[i].velocity.z = 0.0;
                }
            }
            this->transportCellVelocities_[i] = this->cells_[i].velocity;
        }
    }
    this->pendingRadiationEnergy_.assign(cellCount, 0.0);
    this->pendingGroupRadiationEnergy_.assign(cellCount * NumGroups, 0.0);
    this->spectralAbsorptionScale_.assign(cellCount, 0.0);
    this->groupAbsorptionOpacities_.clear();
    this->thermalKT_.assign(cellCount, 0.0);
    this->thermalEmissionCdf_.assign(cellCount * (NumGroups + 1), 0.0);
}

/// Lab-frame energy the radiation field lost to this cell (packet weight
/// change), not the comoving deposit.
STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::tallyMaterialEnergy(std::size_t cellIndex, double energy)
{
    this->pendingMaterialEnergy_[cellIndex] += energy;
}

/// Lab-frame momentum the radiation field lost to this cell.
STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::tallyMomentum(std::size_t cellIndex, const PointT &momentum)
{
    this->pendingMomentum_[cellIndex] += momentum;
}

/// Hand the material lab-frame energy and momentum that the radiation
/// field lost.  The hydro is Newtonian with fixed mass, so the momentum
/// kick fixes the kinetic-energy change (v.dp + dp^2/2m); the internal
/// energy takes the remainder so that the material total energy changes
/// by exactly `energy` and Sum(material + radiation) is conserved in the
/// lab frame to roundoff.  To O(v/c) this reproduces the comoving deposit
/// e(1 - beta.n); the O(beta^2) difference is the price of a Newtonian
/// kinetic energy.
STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::applyMaterialExchange(std::size_t cellIndex, double energy, const PointT &momentum)
{
    auto &ext = this->extensives_[cellIndex];
    double internalEnergy = energy;
    if constexpr(radiation_imc_detail::has_member_momentum<ExtensivesT>::value)
    {
        // Project transverse MC kicks before updating the material
        // momentum, preserving the one-dimensional benchmark symmetry.
        const PointT dp = this->parameters_.momentumForCoupling(momentum);
        const double dp2 = ScalarProd(dp, dp);
        if(dp2 > 0.0)
        {
            internalEnergy -= (ScalarProd(ext.momentum, dp) + 0.5 * dp2) / ext.mass;
            ext.momentum += dp;
        }
    }
    else
    {
        (void) momentum;
    }
    ext.internal_energy += internalEnergy;
    radiation_imc_detail::addTotalEnergyIfPresent(ext, energy);
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::tallyRadiationEnergy(std::size_t cellIndex, double integratedEnergy)
{
    this->pendingRadiationEnergy_[cellIndex] += integratedEnergy;
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::tallyGroupRadiationEnergy(std::size_t cellIndex, std::size_t group, double integratedEnergy)
{
    this->pendingGroupRadiationEnergy_[cellIndex * NumGroups + group] += integratedEnergy;
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::applyTransportTallies()
{
    for(std::size_t i = 0; i < this->pendingMaterialEnergy_.size(); ++i)
    {
        applyMaterialExchange(i, this->pendingMaterialEnergy_[i], this->pendingMomentum_[i]);
        this->Erad_time_avg_[i] += this->pendingRadiationEnergy_[i];
        if((this->parameters_.withEgTimeAvg ||
            this->parameters_.withCompton) &&
            this->parameters_.withMultigroupOpacity)
        {
            for(std::size_t group = 0; group < NumGroups; ++group)
            {
                this->Eg_time_avg_[i][group] +=
                    this->pendingGroupRadiationEnergy_[
                        i * NumGroups + group];
            }
        }
    }
    this->pendingMaterialEnergy_.clear();
    this->pendingMomentum_.clear();
    this->pendingRadiationEnergy_.clear();
    this->pendingGroupRadiationEnergy_.clear();
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::setInitialWeightFromWeight(MCParticle &particle) const
{
    particle.initialWeight = std::abs(particle.weight);
}

STORM_RADIATION_IMC_TEMPLATE
double STORM_RADIATION_IMC::density(std::size_t cellIndex) const
{
    if constexpr(radiation_imc_detail::has_member_density<CellT>::value)
    {
        return this->cells_[cellIndex].density;
    }
    else
    {
        static_assert(radiation_imc_detail::has_member_mass<ExtensivesT>::value,
                        "RadiationIMC requires CellT::density or ExtensivesT::mass");
        return this->extensives_[cellIndex].mass / this->grid.GetVolume(cellIndex);
    }
}

STORM_RADIATION_IMC_TEMPLATE
double STORM_RADIATION_IMC::specificInternalEnergy(std::size_t cellIndex) const
{
    static_assert(radiation_imc_detail::has_member_mass<ExtensivesT>::value,
                    "RadiationIMC requires ExtensivesT::mass for specific internal energy");
    return this->extensives_[cellIndex].internal_energy / this->extensives_[cellIndex].mass;
}

STORM_RADIATION_IMC_TEMPLATE
double STORM_RADIATION_IMC::totalRadiationEnergy(std::size_t cellIndex) const
{
    if constexpr(radiation_imc_detail::has_member_radiation_energy<CellT>::value &&
                    radiation_imc_detail::has_member_density<CellT>::value)
    {
        return this->cells_[cellIndex].Erad * this->cells_[cellIndex].density * this->grid.GetVolume(cellIndex);
    }
    else
    {
        const double extensiveRadiation = radiation_imc_detail::radiationEnergyIfPresent(this->extensives_[cellIndex]);
        if(extensiveRadiation > 0.0)
        {
            return extensiveRadiation;
        }
        if constexpr(radiation_imc_detail::has_member_radiation_energy<CellT>::value &&
                        radiation_imc_detail::has_member_mass<ExtensivesT>::value)
        {
            return this->cells_[cellIndex].Erad * this->extensives_[cellIndex].mass;
        }
        else
        {
            return 0.0;
        }
    }
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::throwIfNegativeInternalEnergy(std::size_t cellIndex, const std::string &where)
{
    double &E = this->extensives_[cellIndex].internal_energy;
    if(E >= 0.0)
    {
        return;
    }
    double volume = this->grid.GetVolume(cellIndex);
    double thermalScale = units::arad * std::pow(this->cells_[cellIndex].temperature, 4) * volume;
    if(thermalScale < 1e-30)
    {
        thermalScale = 1e-30;
    }
    double ratio = std::abs(E) / thermalScale;
    if(ratio < 0.1)
    {
        // A small negative excursion is Monte-Carlo roundoff/noise.  Do not
        // turn it into a zero-temperature cell: that changes the opacity by
        // many orders of magnitude (the Marshak opacity is proportional to
        // T^-4.5) and creates isolated hot/cold points in profiles.
        // RadiationCell keeps the material energy from before this step, so
        // use it as the positivity floor when available.
        if constexpr(radiation_imc_detail::has_member_internal_energy_density<CellT>::value)
        {
            E = std::max(0.0, this->cells_[cellIndex].internalEnergy);
        }
        else
        {
            E = 0.0;
        }
        return;
    }

    StormError eo("Negative material internal energy in RadiationIMC");
    eo.addEntry("Where", where);
    eo.addEntry("Cell index", cellIndex);
    eo.addEntry("Cell ID", radiation_imc_detail::cellID(this->cells_[cellIndex]));
    eo.addEntry("Internal energy", E);
    if constexpr(radiation_imc_detail::has_member_mass<ExtensivesT>::value)
    {
        eo.addEntry("Mass", this->extensives_[cellIndex].mass);
    }
    eo.addEntry("Density", this->density(cellIndex));
    eo.addEntry("Temperature", this->cells_[cellIndex].temperature);
    throw eo;
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::depositMaterialEnergy(std::size_t cellIndex, double energy)
{
    if(this->parameters_.noHydroFeedback)
    {
        return;
    }
    this->tallyMaterialEnergy(cellIndex, energy);
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::synchronizeMaterialCell(std::size_t cellIndex)
{
    CellT &cell = this->cells_[cellIndex];
    const double volume = this->grid.GetVolume(cellIndex);
    const double specificEnergy = this->specificInternalEnergy(cellIndex);

    if constexpr(radiation_imc_detail::has_member_internal_energy_specific<CellT>::value)
    {
        cell.internal_energy = specificEnergy;
    }
    else if constexpr(radiation_imc_detail::has_member_internal_energy_density<CellT>::value)
    {
        cell.internalEnergy = this->extensives_[cellIndex].internal_energy;
    }

    const auto &tracers = this->traits_.tracers(cell);
    const auto &tracerNames = this->traits_.tracerNames(cell);
    cell.temperature = this->eos_->de2T(this->density(cellIndex), specificEnergy, tracers, tracerNames);
    if constexpr(radiation_imc_detail::has_member_pressure<CellT>::value)
    {
        cell.pressure = this->eos_->de2p(this->density(cellIndex), specificEnergy, tracers, tracerNames);
    }
    if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value && radiation_imc_detail::has_member_momentum<ExtensivesT>::value)
    {
        if(this->parameters_.withHydro)
        {
            cell.velocity = this->extensives_[cellIndex].momentum / this->extensives_[cellIndex].mass;
            if constexpr(radiation_imc_detail::has_member_total_energy<ExtensivesT>::value)
            {
                this->extensives_[cellIndex].energy = this->extensives_[cellIndex].internal_energy
                    + 0.5 * ScalarProd(this->extensives_[cellIndex].momentum, this->extensives_[cellIndex].momentum)
                    / this->extensives_[cellIndex].mass;
            }
        }
    }
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::clampFrequencyToBounds(double &frequency) const
{
    frequency = std::clamp(frequency, this->energyBoundaries_[0], this->energyBoundaries_[NumGroups]);
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::setNewPhotonsPerCell(std::size_t n)
{
    this->parameters_.newPhotonsPerCell = n;
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::setAdaptiveSourceCellScores(std::unordered_map<std::size_t, double> scores, double strength,
    double maxFactor, double learnedReserveFrac, double learnedMinFactor, double observerBudgetMultiplier,
    std::size_t learnedMinPhotons, std::size_t learnedMaxPhotons, double scorePower, double globalScoreSum)
{
    this->adaptiveSourceScores_ = std::move(scores);
    this->adaptiveSourceStrength_ = std::clamp(strength, 0.0, 1.0);
    this->adaptiveSourceMaxFactor_ = std::max(1.0, maxFactor);
    this->adaptiveSourceLearnedReserveFrac_ = std::clamp(learnedReserveFrac, 0.0, 1.0);
    this->adaptiveSourceLearnedMinFactor_ = std::max(1.0, learnedMinFactor);
    this->adaptiveSourceObserverBudgetMultiplier_ = std::max(1.0, observerBudgetMultiplier);
    this->adaptiveSourceLearnedMinPhotons_ = learnedMinPhotons;
    this->adaptiveSourceLearnedMaxPhotons_ = learnedMaxPhotons;
    this->adaptiveSourceScorePower_ =
        (scorePower > 0.0 && std::isfinite(scorePower)) ? scorePower : 1.0;
    // With a global sum the map holds only this rank's cells (the
    // caller's learned set is sharded), and a rank with no learned
    // cell of its own still runs the learned allocation.
    this->adaptiveSourceGlobalScoreSum_ = globalScoreSum;
    this->adaptiveSourceScoresEnabled_ = !this->adaptiveSourceScores_.empty() ||
        (std::isfinite(globalScoreSum) && globalScoreSum > 0.0);
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::clearAdaptiveSourceCellScores()
{
    this->adaptiveSourceScores_.clear();
    this->adaptiveSourceGlobalScoreSum_ = std::numeric_limits<double>::quiet_NaN();
    this->adaptiveSourceScoresEnabled_ = false;
    this->adaptiveSourceStrength_ = 0.0;
    this->adaptiveSourceMaxFactor_ = 1.0;
    this->adaptiveSourceLearnedReserveFrac_ = 0.0;
    this->adaptiveSourceLearnedMinFactor_ = 1.0;
    this->adaptiveSourceObserverBudgetMultiplier_ = 1.0;
    this->adaptiveSourceLearnedMinPhotons_ = 0;
    this->adaptiveSourceLearnedMaxPhotons_ = 0;
    this->adaptiveSourceScorePower_ = 1.0;
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::setAdaptiveSourceCellGroupScores(std::unordered_map<std::size_t, GroupArray> scores,
    double strength, double pdfFloor, double maxBias, double maxWeightCorrection)
{
    this->adaptiveSourceCellGroupScores_ = std::move(scores);
    this->adaptiveGroupStrength_ = std::clamp(strength, 0.0, 1.0);
    this->adaptiveGroupPdfFloor_ = std::clamp(pdfFloor, 0.0, 1.0);
    this->adaptiveGroupMaxBias_ = std::max(1.0, maxBias);
    this->adaptiveGroupMaxWeightCorrection_ = std::max(1.0, maxWeightCorrection);
    this->adaptiveSourceCellGroupScoresEnabled_ = !this->adaptiveSourceCellGroupScores_.empty() && this->adaptiveGroupStrength_ > 0.0;
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::clearAdaptiveSourceCellGroupScores()
{
    this->adaptiveSourceCellGroupScores_.clear();
    this->adaptiveSourceCellGroupScoresEnabled_ = false;
    this->adaptiveGroupStrength_ = 0.0;
    this->adaptiveGroupPdfFloor_ = 0.0;
    this->adaptiveGroupMaxBias_ = 1.0;
    this->adaptiveGroupMaxWeightCorrection_ = 1.0;
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::setSourceEmissionControl(bool useLearnedScores, bool includeUniformBase,
    std::size_t baseMultiplier, std::size_t learnedBoostFactor, std::size_t learnedExtraBudget)
{
    this->sourceEmissionControlEnabled_ = true;
    this->sourceEmissionUseLearnedScores_ = useLearnedScores;
    this->sourceEmissionIncludeUniformBase_ = includeUniformBase;
    this->sourceEmissionBaseMultiplier_ = std::max<std::size_t>(1, baseMultiplier);
    this->sourceEmissionLearnedBoostFactor_ = std::max<std::size_t>(1, learnedBoostFactor);
    this->sourceEmissionLearnedExtraBudget_ = learnedExtraBudget;
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::clearSourceEmissionControl()
{
    this->sourceEmissionControlEnabled_ = false;
    this->sourceEmissionUseLearnedScores_ = false;
    this->sourceEmissionIncludeUniformBase_ = true;
    this->sourceEmissionBaseMultiplier_ = 1;
    this->sourceEmissionLearnedBoostFactor_ = 20;
    this->sourceEmissionLearnedExtraBudget_ = 0;
}

STORM_RADIATION_IMC_TEMPLATE
double STORM_RADIATION_IMC::preparePreStepTables(double fullDt)
{
    if(!std::isfinite(fullDt) || fullDt <= 0.0)
    {
        StormError eo("RadiationIMC::preStep requires a finite, positive timestep");
        eo.addEntry("Full dt", fullDt);
        throw eo;
    }
    const std::size_t Ncells = this->grid.GetPointNo();
    this->resetTransportTallies(Ncells);
    double const fleckDt = this->parameters_.postProcess.enabled
        ? this->parameters_.postProcess.sourceDt : fullDt;
    double const sourceDt = this->parameters_.postProcess.enabled
        ? this->parameters_.postProcess.sourceDt : fullDt;
    bool const reuseComptonPrecompute =
        !this->parameters_.postProcess.enabled &&
        this->parameters_.withCompton &&
        this->parameters_.withMultigroupOpacity &&
        this->comptonDataReusableInPreStep_ &&
        this->comptonData_.size() == Ncells &&
        this->factorFleck_.size() == Ncells &&
        this->planckOpacities_.size() == Ncells &&
        this->comptonRiskPrecomputeDt_ == sourceDt;
    if(!reuseComptonPrecompute)
    {
        this->planckOpacities_.assign(Ncells, 0.0);
        this->factorFleck_.assign(Ncells, 1.0);
    }
    this->scatteringOpacities_.assign(Ncells, 0.0);
    this->Erad_time_avg_.assign(Ncells, 0.0);
    if((this->parameters_.withEgTimeAvg ||
        this->parameters_.withCompton) &&
        this->parameters_.withMultigroupOpacity)
    {
        GroupArray zeros{};
        this->Eg_time_avg_.assign(Ncells, zeros);
    }

    for(std::size_t i = 0; i < Ncells; ++i)
    {
        CellT &cell = this->cells_[i];

        double const volume = this->grid.GetVolume(i);
        if(!std::isfinite(volume) || volume <= 0.0)
        {
            StormError eo("RadiationIMC::preStep requires finite, positive cell volumes");
            eo.addEntry("Cell index", i);
            eo.addEntry("Volume", volume);
            throw eo;
        }

        double gamma = 1.0;
        if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
        {
            if((this->parameters_.withHydro && !this->parameters_.MMC &&
                !this->parameters_.staticScatterers) ||
                (this->parameters_.postProcess.enabled && this->parameters_.postProcess.useCellVelocities))
            {
                gamma = 1.0 / std::sqrt(
                    1.0 - ScalarProd(cell.velocity, cell.velocity) *
                    this->inverseLightSpeedSquared());
            }
        }

        if(this->parameters_.withCompton)
        {
            if(!reuseComptonPrecompute)
            {
                this->planckOpacities_[i] = 0.0;
                this->factorFleck_[i] = 1.0;
            }
            continue;
        }

        this->planckOpacities_[i] = this->opacity_->CalcPlanckOpacity(cell);
        if(!std::isfinite(this->planckOpacities_[i]) ||
            this->planckOpacities_[i] < 0.0)
        {
            StormError eo("RadiationIMC::preStep received an invalid Planck opacity");
            eo.addEntry("Cell index", i);
            eo.addEntry("Planck opacity", this->planckOpacities_[i]);
            throw eo;
        }
        this->scatteringOpacities_[i] =
            this->opacity_->CalcScatteringOpacity(cell);
        if(!std::isfinite(this->scatteringOpacities_[i]) ||
            this->scatteringOpacities_[i] < 0.0)
        {
            StormError eo("RadiationIMC::preStep received an invalid scattering opacity");
            eo.addEntry("Cell index", i);
            eo.addEntry("Scattering opacity", this->scatteringOpacities_[i]);
            throw eo;
        }
        const auto &tracers = this->traits_.tracers(cell);
        const auto &tracerNames = this->traits_.tracerNames(cell);
        double cv = this->eos_->dT2cv(this->density(i), cell.temperature, tracers, tracerNames);
        if(!std::isfinite(cv) || cv <= 0.0)
        {
            StormError eo("RadiationIMC::preStep requires a finite, positive heat capacity");
            eo.addEntry("Cell index", i);
            eo.addEntry("cv", cv);
            throw eo;
        }
        // The Fleck linearization acts on the material internal energy,
        // which evolves in the fluid's proper time, dtau = dt / gamma
        // (Roth et al. 2022, ApJ 933, 226, Eq. 44).
        this->factorFleck_[i] = 1.0 / (1.0 + this->parameters_.fleckArgumentScale * (4.0 * units::arad * boost::math::pow<3>(cell.temperature) * this->planckOpacities_[i] * this->lightSpeed() * fleckDt / gamma) / cv);
        if(this->postProcessVolumeEmission_)
        {
            // Fixed-temperature post-process with explicit volume
            // emission: absorption is real and emission is the snapshot
            // emissivity everywhere. Deep emission is absorbed within a
            // mean free path (Eddington-Barbier), so nothing has to be
            // transported through thick layers and no packet is immortal.
            this->factorFleck_[i] = 1.0;
        }
        if(!std::isfinite(this->factorFleck_[i]) ||
            this->factorFleck_[i] < 0.0 || this->factorFleck_[i] > 1.0)
        {
            StormError eo("Invalid factor fleck in RadiationIMC::preStep");
            eo.addEntry("Factor fleck", this->factorFleck_[i]);
            eo.addEntry("Planck opacity", this->planckOpacities_[i]);
            eo.addEntry("Temperature", cell.temperature);
            eo.addEntry("Density", this->density(i));
            eo.addEntry("Gamma", gamma);
            eo.addEntry("cv", cv);
            eo.addEntry("Full dt", fleckDt);
            throw eo;
        }
    }

    if(this->parameters_.withMultigroupOpacity && !this->parameters_.withCompton)
    {
        const bool tabulated = this->opacity_->GetPortableAbsorptionLaw() == PortableAbsorptionLaw::PiecewiseConstant;
        if(tabulated)
            this->groupAbsorptionOpacities_.resize(Ncells * NumGroups);
        const double referenceEnergy =
            this->energyBoundaries_[0];
        const double referenceEnergyCubed =
            referenceEnergy * referenceEnergy * referenceEnergy;
        for(std::size_t i = 0; i < Ncells; ++i)
        {
            const double absorption =
                this->opacity_->CalcAbsorptionOpacity(
                    this->cells_[i], referenceEnergy);
            this->spectralAbsorptionScale_[i] =
                absorption * referenceEnergyCubed;
            this->thermalKT_[i] = units::k_boltz * this->cells_[i].temperature;
            if(tabulated)
            {
                for(std::size_t group = 0; group < NumGroups; ++group)
                {
                    const double energy = 0.5 * (this->energyBoundaries_[group] + this->energyBoundaries_[group + 1]);
                    this->groupAbsorptionOpacities_[i * NumGroups + group] = this->opacity_->CalcAbsorptionOpacity(this->cells_[i], energy);
                }
            }
            const GroupArray upper =
                this->opacity_->GetCumulativeOpacity(
                    this->cells_[i], this->energyBoundaries_);
            this->thermalEmissionCdf_[i * (NumGroups + 1)] = 0.0;
            for(std::size_t group = 0; group < NumGroups; ++group)
            {
                this->thermalEmissionCdf_[
                    i * (NumGroups + 1) + group + 1] =
                    upper[group];
            }
        }
    }

    if(this->GreyKernelEligible() ||
        this->WaveIMCEligible() ||
        this->parameters_.withRandomWalk ||
        this->parameters_.withDDMC)
    {
        this->updateGridData();
    }
    if(this->parameters_.withRandomWalk)
    {
        this->precomputeRandomWalkData();
        this->rwStepCount_ = 0;
    }
    if(this->parameters_.withDDMC)
    {
        this->ddmcFluxRhsIntegrated_.assign(Ncells, PointT{});
        this->ddmcDiagnostics_.momentumFeedbackCount = 0;
        this->ddmcDiagnostics_.momentumMatrixFallbackCount = 0;
        this->precomputeDDMCData();
        this->ddmcDiagnostics_.stepCount = 0;
        this->ddmcDiagnostics_.leakCount = 0;
        this->ddmcDiagnostics_.censusCount = 0;
        this->ddmcDiagnostics_.upscatterCount = 0;
        this->ddmcDiagnostics_.fallbackCount = 0;
        this->ddmcDiagnostics_.movingInterfaceBypassCount = 0;
        this->ddmcDiagnostics_.movingInterfaceMaxFactor = 0.0;
        this->ddmcDiagnostics_.advectiveLeakCount = 0;
        this->ddmcDiagnostics_.compressionCutoffCount = 0;
        this->ddmcDiagnostics_.compressionCutoffEnergy = 0.0;
        this->ddmcDiagnostics_.compressionLimitedStepCount = 0;
        this->ddmcDiagnostics_.compressionMovingStepCount = 0;
        this->ddmcDiagnostics_.compressionWorkGain = 0.0;
        this->ddmcDiagnostics_.compressionWorkLoss = 0.0;
    }
    else
    {
        this->ddmcFluxRhsIntegrated_.clear();
    }

    if(this->parameters_.withCompton && !reuseComptonPrecompute)
    {
        this->precomputeComptonData(sourceDt);
    }
    if(this->parameters_.withCompton && this->parameters_.withMultigroupOpacity)
    {
        this->beginThinnedStep(Ncells, reuseComptonPrecompute);
    }
    this->comptonDataReusableInPreStep_ = false;
    this->prepareStep();
    return sourceDt;
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::appendBoundaryParticles(std::vector<MCParticle> &newParticles, double fullDt,
    double transportDt)
{
    if(!this->boundary)
    {
        return;
    }
    std::vector<MCParticle> boundaryParticles = this->boundary->generateNewBoundaryParticles(fullDt);
    // The particles the boundary left without a stream take the next source streams, in their order
    const std::uint64_t unkeyed = std::numeric_limits<std::uint64_t>::max();
    std::vector<std::uint64_t> streams(boundaryParticles.size(), unkeyed);
    for(std::size_t i = 0; i < boundaryParticles.size(); ++i)
    {
        if(boundaryParticles[i].rngKey == unkeyed)
        {
            streams[i] = this->sourceRngStreamCounter_++;
        }
    }
    const std::uint64_t creationRank = this->CreationRank();
    VOLT::HostParallelFor("storm.transport.sources", boundaryParticles.size(), [&](std::size_t i)
    {
        MCParticle &particle = boundaryParticles[i];
        if(streams[i] != unkeyed)
        {
            this->initializeParticleRNG(particle, creationRank, streams[i]);
        }
        if(this->lightSpeed() != units::clight)
        {
            this->normalizeParticleSpeed(particle);
        }
        this->setInitialWeightFromWeight(particle);
        if(this->parameters_.postProcess.enabled)
        {
            particle.timeLeft = transportDt * this->randomUnitOpen(particle);
        }
    });
    boundaryParticles.erase(std::remove_if(boundaryParticles.begin(), boundaryParticles.end(),
                                        [&](MCParticle &particle)
                                        {
                                            return !this->keepDDMCThermalBoundaryParticle(particle);
                                        }),
                            boundaryParticles.end());
    if(newParticles.empty())
    {
        newParticles.swap(boundaryParticles);
    }
    else
    {
        newParticles.insert(newParticles.end(), boundaryParticles.begin(), boundaryParticles.end());
    }
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::recordEmittedEnergy(const std::vector<MCParticle> &newParticles, double extraEnergy)
{
    if(!this->observer_)
    {
        return;
    }
    double emittedEnergy = extraEnergy;
    double emittedPositiveEnergy = extraEnergy > 0.0 ? extraEnergy : 0.0;
    double emittedNegativeEnergy = extraEnergy < 0.0 ? -extraEnergy : 0.0;
    for(const MCParticle &particle : newParticles)
    {
        emittedEnergy += particle.weight;
        if(particle.weight >= 0.0)
        {
            emittedPositiveEnergy += particle.weight;
        }
        else
        {
            emittedNegativeEnergy -= particle.weight;
        }
    }
    this->observer_->addEmittedEnergy(emittedEnergy);
    this->observer_->addEmittedEnergyComponents(
        emittedPositiveEnergy, emittedNegativeEnergy);
}

STORM_RADIATION_IMC_TEMPLATE
auto STORM_RADIATION_IMC::preStep(double fullDt) -> std::vector<MCParticle>
{
    const double sourceDt = this->preparePreStepTables(fullDt);
    const double transportDt = this->parameters_.postProcess.enabled
        ? this->parameters_.postProcess.transportTime : fullDt;
    auto startTransport = [this, transportDt](std::vector<MCParticle> &particles)
    {
        if(this->parameters_.postProcess.enabled)
        {
            for(MCParticle &particle : particles)
            {
                particle.timeLeft = transportDt * this->randomUnitOpen(particle);
            }
        }
    };
    // Generation batching: the source loop hands each finished batch
    // here; it gets its transport times and emitted energy like the
    // last batch below and goes to the manager's sink.
    struct FlushReset
    {
        RadiationIMC &imc;
        ~FlushReset() { imc.sourceBatchFlush_ = nullptr; }
    } flushReset{*this};
    if(this->generationBatchSink_)
    {
        this->sourceBatchFlush_ = [this, startTransport](std::vector<MCParticle> &batch)
        {
            startTransport(batch);
            this->recordEmittedEnergy(batch, 0.0);
            this->generationBatchSink_(batch);
        };
    }
    std::vector<MCParticle> newParticles = this->generateParticles(sourceDt);
    this->sourceBatchFlush_ = nullptr;
    startTransport(newParticles);
    this->appendBoundaryParticles(newParticles, fullDt, transportDt);
    this->recordEmittedEnergy(newParticles, 0.0);
    this->preStepInitialized_ = true;
    return newParticles;
}

STORM_RADIATION_IMC_TEMPLATE
auto STORM_RADIATION_IMC::preStepWave(wave::WaveSourceContext<PointT> &context) -> std::vector<MCParticle>
{
    double sourceDt = 0.0;
    {
        const VOLT::Region profileRegion("storm/generation/tables");
        sourceDt = this->preparePreStepTables(context.fullDt);
    }
    const double transportDt = this->parameters_.postProcess.enabled
        ? this->parameters_.postProcess.transportTime : context.fullDt;
    {
        const VOLT::Region profileRegion("storm/generation/emit");
        this->generateParticles(sourceDt, false);
        context.waveData = this->WaveData();
        this->emitPlanToDevice(context, this->lastSourcePlan_);
    }
    std::vector<MCParticle> boundaryParticles;
    double surfaceEnergy = 0.0;
    {
        const VOLT::Region profileRegion("storm/generation/boundary");
        if(not this->emitSurfaceSource(context, transportDt, surfaceEnergy))
        {
            this->appendBoundaryParticles(boundaryParticles, context.fullDt, transportDt);
        }
    }
    this->recordEmittedEnergy(boundaryParticles, this->lastSourcePlan_.emittedEnergy + surfaceEnergy);
    this->preStepInitialized_ = true;
    return boundaryParticles;
}

/*! \brief Emits the boundary's surface source where the transport runs, when the boundary describes one (and DDMC,
    whose boundary handling takes the packets on the host, is off); its energy in `energy` */
STORM_RADIATION_IMC_TEMPLATE
bool STORM_RADIATION_IMC::emitSurfaceSource(wave::WaveSourceContext<PointT> &context, const double transportDt,
    double &energy)
{
    if(!this->boundary || this->parameters_.withDDMC)
    {
        return false;
    }
    SurfaceSource<PointT> source;
    if(!this->boundary->describeSurfaceSource(context.fullDt, source))
    {
        return false;
    }
    wave::SurfaceEmission emission;
    emission.rank = context.rank;
    emission.firstParticleId = context.firstParticleId + static_cast<particle_id_t>(context.emittedCount);
    emission.seed = this->particleRngSeed_;
    emission.creationRank = this->CreationRank();
    emission.firstStream = this->sourceRngStreamCounter_;
    emission.timeSpan = this->parameters_.postProcess.enabled ? transportDt : context.fullDt;
    emission.speed = this->lightSpeed();
    const std::size_t emitted = wave::EmitSurfaceSource(*context.transport, source, emission);
    this->sourceRngStreamCounter_ += emitted;
    context.emittedCount += emitted;
    // Each cell's packets, for the load balancer, as the volume sources'
    std::vector<std::size_t> &perCell = this->lastSourcePhotonsPerCell_;
    perCell.resize(std::max(perCell.size(), this->grid.GetPointNo()), 0);
    for(const typename SurfaceSource<PointT>::Face &face : source.faces)
    {
        perCell[face.cell] += face.photons;
    }
    energy = source.energy();
    return true;
}

} // namespace STORM

#endif // STORM_RADIATION_IMC_LIFECYCLE_HPP
