#ifndef STORM_RADIATION_IMCLIFECYCLE_PROCESS_HPP
#define STORM_RADIATION_IMCLIFECYCLE_PROCESS_HPP

#include <cmath>
#include <limits>

#include "../imc/IMCComponentBase.hpp"

namespace STORM::radiation_imc_detail {

template<typename Owner>
class IMCLifecycleProcess final : public IMCComponentBase<Owner>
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
    explicit IMCLifecycleProcess(Owner &owner) : Base(owner)
    {}

    double randomUnitOpen()
    {
        double value = owner_.dist_(owner_.rng_);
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

    void validateGridSizedState() const
    {
        const std::size_t Ncells = owner_.componentGrid().GetPointNo();
        if(owner_.cells_.size() < Ncells)
        {
            StormError eo("RadiationIMC cells vector is smaller than the grid cell count");
            eo.addEntry("Grid cells", Ncells);
            eo.addEntry("Cells size", owner_.cells_.size());
            throw eo;
        }
        if(owner_.extensives_.size() < Ncells)
        {
            StormError eo("RadiationIMC extensives vector is smaller than the grid cell count");
            eo.addEntry("Grid cells", Ncells);
            eo.addEntry("Extensives size", owner_.extensives_.size());
            throw eo;
        }
    }

    void validateEnergyBoundaries() const
    {
        for(std::size_t g = 0; g < NumGroups; ++g)
        {
            if(!std::isfinite(owner_.energyBoundaries_[g]) ||
                !std::isfinite(owner_.energyBoundaries_[g + 1]) ||
                owner_.energyBoundaries_[g + 1] <= owner_.energyBoundaries_[g])
            {
                StormError eo("RadiationIMC energy boundaries must be finite and strictly increasing");
                eo.addEntry("Group", g);
                eo.addEntry("Lower", owner_.energyBoundaries_[g]);
                eo.addEntry("Upper", owner_.energyBoundaries_[g + 1]);
                throw eo;
            }
        }
    }

    void rejectUnsupportedParameter(const std::string &name) const
    {

        StormError eo("RadiationIMC option is planned but not implemented in the initial STORM port");
        eo.addEntry("Unsupported option", name);
        throw eo;
    }

    void rejectUnsupportedParameters() const
    {

        if(owner_.parameters_.withCompton && owner_.parameters_.withDDMC &&
           !(owner_.parameters_.withMultigroupDDMC && owner_.parameters_.withMultigroupOpacity))
        {
            StormError eo("RadiationIMC configuration is invalid: Compton with DDMC requires multigroup DDMC and multigroup opacity");
            eo.addEntry("withCompton", true);
            eo.addEntry("withDDMC", true);
            eo.addEntry("withMultigroupDDMC", owner_.parameters_.withMultigroupDDMC);
            eo.addEntry("withMultigroupOpacity", owner_.parameters_.withMultigroupOpacity);
            throw eo;
        }
        if(owner_.parameters_.withDDMC && !owner_.componentBoundary())
        {
            StormError eo("RadiationIMC DDMC requires a boundary-condition object");
            eo.addEntry("Reason", "DDMC precompute must classify every external face");
            throw eo;
        }
        if(owner_.parameters_.withRandomWalk &&
            (!std::isfinite(owner_.parameters_.rwMinCellOpticalDepth) ||
            owner_.parameters_.rwMinCellOpticalDepth <= 0.0))
        {
            StormError eo("RadiationIMC random-walk cell optical-depth threshold must be finite and positive");
            eo.addEntry("rwMinCellOpticalDepth", owner_.parameters_.rwMinCellOpticalDepth);
            throw eo;
        }
        if(owner_.parameters_.withRandomWalk &&
            (!std::isfinite(owner_.parameters_.rwMinParticleOpticalDepth) ||
            owner_.parameters_.rwMinParticleOpticalDepth <= 0.0))
        {
            StormError eo("RadiationIMC random-walk particle optical-depth threshold must be finite and positive");
            eo.addEntry("rwMinParticleOpticalDepth", owner_.parameters_.rwMinParticleOpticalDepth);
            throw eo;
        }
        if(owner_.parameters_.withDDMC &&
            (!std::isfinite(owner_.parameters_.ddmcMinCellOpticalDepth) ||
            owner_.parameters_.ddmcMinCellOpticalDepth <= 0.0))
        {
            StormError eo("RadiationIMC DDMC cell optical-depth threshold must be finite and positive");
            eo.addEntry("ddmcMinCellOpticalDepth", owner_.parameters_.ddmcMinCellOpticalDepth);
            throw eo;
        }
        if(owner_.parameters_.withDDMC &&
            (!std::isfinite(
                owner_.parameters_.ddmcExternalSourceMinFaceOpticalDepth) ||
            owner_.parameters_.ddmcExternalSourceMinFaceOpticalDepth <= 0.0))
        {
            StormError eo(
                "RadiationIMC DDMC external-source face optical-depth threshold must be finite and positive");
            eo.addEntry("ddmcExternalSourceMinFaceOpticalDepth",
                        owner_.parameters_.ddmcExternalSourceMinFaceOpticalDepth);
            throw eo;
        }
        if(owner_.parameters_.withDDMC &&
            (!(owner_.parameters_.ddmcMaxInterfaceVelocityOverC > 0.0) ||
            !std::isfinite(owner_.parameters_.ddmcMaxInterfaceVelocityOverC) ||
            !(owner_.parameters_.ddmcInterfaceTargetWeightRatio > 0.0) ||
            !std::isfinite(owner_.parameters_.ddmcInterfaceTargetWeightRatio) ||
            owner_.parameters_.ddmcMaxInterfaceSplits == 0 ||
            owner_.parameters_.ddmcMaxGroupCutoff == 0 ||
            owner_.parameters_.ddmcMaxGroupCutoff > NumGroups))
        {
            throw StormError(
                "RadiationIMC DDMC interface controls are outside their valid ranges");
        }
        if(owner_.parameters_.withDDMC &&
            !(owner_.parameters_.ddmcMaxCellAdvectionPeclet > 0.0))
        {
            StormError eo("RadiationIMC DDMC max cell advection Peclet number must be positive (infinity disables the limit)");
            eo.addEntry("ddmcMaxCellAdvectionPeclet", owner_.parameters_.ddmcMaxCellAdvectionPeclet);
            throw eo;
        }
        if(owner_.parameters_.withDDMC &&
            (!std::isfinite(owner_.parameters_.ddmcMaxMovingInterfaceWeightCorrection) ||
            owner_.parameters_.ddmcMaxMovingInterfaceWeightCorrection <= 0.0))
        {
            StormError eo("RadiationIMC DDMC moving-interface weight correction cap must be finite and positive");
            eo.addEntry("ddmcMaxMovingInterfaceWeightCorrection",
                        owner_.parameters_.ddmcMaxMovingInterfaceWeightCorrection);
            throw eo;
        }
        if(owner_.parameters_.withDDMC && owner_.parameters_.withMultigroupDDMC &&
            !owner_.parameters_.withMultigroupOpacity)
        {
            rejectUnsupportedParameter("withMultigroupDDMC requires withMultigroupOpacity");
        }
        if(owner_.parameters_.withDDMC &&
            owner_.parameters_.withMultigroupOpacity &&
            !owner_.parameters_.withMultigroupDDMC)
        {
            rejectUnsupportedParameter(
                "multigroup DDMC requires withMultigroupDDMC");
        }
        if(owner_.parameters_.withCompton && !owner_.parameters_.withMultigroupOpacity)
        {
            StormError eo("RadiationIMC Compton transport requires multigroup opacity");
            eo.addEntry("withCompton", true);
            eo.addEntry("withMultigroupOpacity", false);
            throw eo;
        }
        if(owner_.parameters_.withCompton && owner_.parameters_.withRandomWalk)
        {
            StormError eo("RadiationIMC configuration is invalid: Compton and random walk are incompatible");
            eo.addEntry("withCompton", true);
            eo.addEntry("withRandomWalk", true);
            eo.addEntry("Reason", "Compton event kernels are not represented by the random-walk closure");
            throw eo;
        }
        if(owner_.parameters_.postProcess.polarization.enabled &&
            !owner_.parameters_.postProcess.enabled &&
            !owner_.parameters_.withPolarization)
        {
            throw StormError("RadiationIMC post-process polarization requires postProcess.enabled");
        }
        if(owner_.polarizationEnabled())
        {
    #ifndef MONTECARLO_POLARIZATION
            throw StormError("RadiationIMC polarization requires a build with MONTECARLO_POLARIZATION");
    #else
            const typename Parameters::PostProcessParameters::PolarizationParameters &polarization =
                owner_.parameters_.postProcess.polarization;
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
        if(owner_.parameters_.postProcess.enabled)
        {
            if(!std::isfinite(owner_.parameters_.postProcess.sourceDt) ||
                owner_.parameters_.postProcess.sourceDt <= 0.0)
            {
                StormError eo("RadiationIMC post-process sourceDt must be finite and positive");
                eo.addEntry("sourceDt", owner_.parameters_.postProcess.sourceDt);
                throw eo;
            }
            if(!std::isfinite(owner_.parameters_.postProcess.transportTime) ||
                owner_.parameters_.postProcess.transportTime <= 0.0)
            {
                StormError eo("RadiationIMC post-process transportTime must be finite and positive");
                eo.addEntry("transportTime", owner_.parameters_.postProcess.transportTime);
                throw eo;
            }
        }
    }

    double randomUnitOpen(MCParticle &particle)
    {
        if(particle.rngKey == std::numeric_limits<std::uint64_t>::max())
        {
            std::uint64_t creationRank = 0;
    #ifdef STORM_WITH_MPI
            creationRank = static_cast<std::uint64_t>(
                std::max<rank_t>(particle.rank, 0));
    #endif
            particle.rngKey = CounterRNG::makeKey(
                owner_.particleRngSeed_, creationRank,
                static_cast<std::uint64_t>(particle.id));
            particle.rngCounter = 0;
        }
        return CounterRNG::unitOpen(particle.rngKey, particle.rngCounter++);
    }

    void initializeParticleRNG(MCParticle &particle)
    {
        this->initializeParticleRNG(particle, owner_.CreationRank(), owner_.sourceRngStreamCounter_++);
    }

    //! \brief The particle's random stream: source stream `stream` of rank `creationRank`
    void initializeParticleRNG(MCParticle &particle, std::uint64_t creationRank, std::uint64_t stream) const
    {
        particle.rngKey = CounterRNG::makeKey(owner_.particleRngSeed_, creationRank, stream);
        particle.rngCounter = 0;
    }

    PointT sampleRandomVelocity(const CellT &cell, MCParticle &particle)
    {
        const double random1 = this->randomUnitOpen(particle);
        const double random2 = this->randomUnitOpen(particle);
        PointT velocity = owner_.opacity_->getRandomVelocity(cell, random1, random2);
        if(owner_.lightSpeed() == units::clight)
        {
            return velocity;
        }
        const double speed = std::sqrt(ScalarProd(velocity, velocity));
        if(!(speed > 0.0) || !std::isfinite(speed))
        {
            throw StormError("RadiationIMC opacity model returned an invalid random velocity");
        }
        return velocity * (owner_.lightSpeed() / speed);
    }

    PointT sampleScatterVelocity(const CellT &cell, MCParticle &particle)
    {
        const double random1 = this->randomUnitOpen(particle);
        const double random2 = this->randomUnitOpen(particle);
        PointT velocity = owner_.opacity_->getNewScatterVelocity(
            cell, particle.velocity, particle.frequency, random1, random2);
        if(owner_.lightSpeed() == units::clight)
        {
            return velocity;
        }
        const double speed = std::sqrt(ScalarProd(velocity, velocity));
        if(!(speed > 0.0) || !std::isfinite(speed))
        {
            throw StormError(
                "RadiationIMC opacity model returned an invalid scattering velocity");
        }
        return velocity * (owner_.lightSpeed() / speed);
    }

    void resetTransportTallies(std::size_t cellCount)
    {
        owner_.waveTransport_->InvalidateHostTransportViews();
        owner_.pendingMaterialEnergy_.assign(cellCount, 0.0);
        owner_.pendingMomentum_.assign(cellCount, PointT{});
        owner_.transportCellVelocities_.assign(cellCount, PointT{});
        if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
        {
            for(std::size_t i = 0; i < cellCount; ++i)
            {
                if(owner_.parameters_.planarMomentumX)
                {
                    const auto &v = owner_.cells_[i].velocity;
                    // Judge numerical drift relative to the material energy
                    // scale, rather than requiring near-exact planar velocity.
                    // At this threshold transverse kinetic energy is of order
                    // floating-point roundoff in the material energy.
                    double materialSpeed = std::abs(v.x);
                    if constexpr(radiation_imc_detail::has_member_momentum<ExtensivesT>::value)
                    {
                        const auto &ext = owner_.extensives_[i];
                        materialSpeed = std::max(materialSpeed,
                            std::sqrt(std::max(0.0, ext.internal_energy / ext.mass)));
                    }
                    const double tolerance = std::max(64.0 * std::numeric_limits<double>::epsilon() * owner_.lightSpeed(), std::sqrt(std::numeric_limits<double>::epsilon()) * materialSpeed);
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
                        auto &ext = owner_.extensives_[i];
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
                        owner_.cells_[i].velocity.y = owner_.cells_[i].velocity.z = 0.0;
                    }
                }
                owner_.transportCellVelocities_[i] = owner_.cells_[i].velocity;
            }
        }
        owner_.pendingRadiationEnergy_.assign(cellCount, 0.0);
        owner_.pendingGroupRadiationEnergy_.assign(cellCount * NumGroups, 0.0);
        owner_.spectralAbsorptionScale_.assign(cellCount, 0.0);
        owner_.groupAbsorptionOpacities_.clear();
        owner_.thermalKT_.assign(cellCount, 0.0);
        owner_.thermalEmissionCdf_.assign(cellCount * (NumGroups + 1), 0.0);
    }

    /// Lab-frame energy the radiation field lost to this cell (packet weight
    /// change), not the comoving deposit.
    void tallyMaterialEnergy(std::size_t cellIndex, double energy)
    {
        owner_.pendingMaterialEnergy_[cellIndex] += energy;
    }

    /// Lab-frame momentum the radiation field lost to this cell.
    void tallyMomentum(std::size_t cellIndex, const PointT &momentum)
    {
        owner_.pendingMomentum_[cellIndex] += momentum;
    }

    /// Hand the material lab-frame energy and momentum that the radiation
    /// field lost.  The hydro is Newtonian with fixed mass, so the momentum
    /// kick fixes the kinetic-energy change (v.dp + dp^2/2m); the internal
    /// energy takes the remainder so that the material total energy changes
    /// by exactly `energy` and Sum(material + radiation) is conserved in the
    /// lab frame to roundoff.  To O(v/c) this reproduces the comoving deposit
    /// e(1 - beta.n); the O(beta^2) difference is the price of a Newtonian
    /// kinetic energy.
    void applyMaterialExchange(std::size_t cellIndex, double energy, const PointT &momentum)
    {
        auto &ext = owner_.extensives_[cellIndex];
        double internalEnergy = energy;
        if constexpr(radiation_imc_detail::has_member_momentum<ExtensivesT>::value)
        {
            // Project transverse MC kicks before updating the material
            // momentum, preserving the one-dimensional benchmark symmetry.
            const PointT dp = owner_.parameters_.momentumForCoupling(momentum);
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

    void tallyRadiationEnergy(std::size_t cellIndex, double integratedEnergy)
    {
        owner_.pendingRadiationEnergy_[cellIndex] += integratedEnergy;
    }

    void tallyGroupRadiationEnergy(std::size_t cellIndex, std::size_t group, double integratedEnergy)
    {
        owner_.pendingGroupRadiationEnergy_[cellIndex * NumGroups + group] += integratedEnergy;
    }

    void applyTransportTallies()
    {
        for(std::size_t i = 0; i < owner_.pendingMaterialEnergy_.size(); ++i)
        {
            applyMaterialExchange(i, owner_.pendingMaterialEnergy_[i], owner_.pendingMomentum_[i]);
            owner_.Erad_time_avg_[i] += owner_.pendingRadiationEnergy_[i];
            if((owner_.parameters_.withEgTimeAvg ||
                owner_.parameters_.withCompton) &&
                owner_.parameters_.withMultigroupOpacity)
            {
                for(std::size_t group = 0; group < NumGroups; ++group)
                {
                    owner_.Eg_time_avg_[i][group] +=
                        owner_.pendingGroupRadiationEnergy_[
                            i * NumGroups + group];
                }
            }
        }
        owner_.pendingMaterialEnergy_.clear();
        owner_.pendingMomentum_.clear();
        owner_.pendingRadiationEnergy_.clear();
        owner_.pendingGroupRadiationEnergy_.clear();
    }

    void setInitialWeightFromWeight(MCParticle &particle) const
    {
        particle.initialWeight = std::abs(particle.weight);
    }

    double density(std::size_t cellIndex) const
    {
        if constexpr(radiation_imc_detail::has_member_density<CellT>::value)
        {
            return owner_.cells_[cellIndex].density;
        }
        else
        {
            static_assert(radiation_imc_detail::has_member_mass<ExtensivesT>::value,
                            "RadiationIMC requires CellT::density or ExtensivesT::mass");
            return owner_.extensives_[cellIndex].mass / owner_.componentGrid().GetVolume(cellIndex);
        }
    }

    double specificInternalEnergy(std::size_t cellIndex) const
    {
        static_assert(radiation_imc_detail::has_member_mass<ExtensivesT>::value,
                        "RadiationIMC requires ExtensivesT::mass for specific internal energy");
        return owner_.extensives_[cellIndex].internal_energy / owner_.extensives_[cellIndex].mass;
    }

    double totalRadiationEnergy(std::size_t cellIndex) const
    {
        if constexpr(radiation_imc_detail::has_member_radiation_energy<CellT>::value &&
                        radiation_imc_detail::has_member_density<CellT>::value)
        {
            return owner_.cells_[cellIndex].Erad * owner_.cells_[cellIndex].density * owner_.componentGrid().GetVolume(cellIndex);
        }
        else
        {
            const double extensiveRadiation = radiation_imc_detail::radiationEnergyIfPresent(owner_.extensives_[cellIndex]);
            if(extensiveRadiation > 0.0)
            {
                return extensiveRadiation;
            }
            if constexpr(radiation_imc_detail::has_member_radiation_energy<CellT>::value &&
                            radiation_imc_detail::has_member_mass<ExtensivesT>::value)
            {
                return owner_.cells_[cellIndex].Erad * owner_.extensives_[cellIndex].mass;
            }
            else
            {
                return 0.0;
            }
        }
    }

    void throwIfNegativeInternalEnergy(std::size_t cellIndex, const std::string &where)
    {

            double &E = owner_.extensives_[cellIndex].internal_energy;
            if(E >= 0.0)
            {
                return;
            }
            double volume = owner_.componentGrid().GetVolume(cellIndex);
            double thermalScale = units::arad * std::pow(owner_.cells_[cellIndex].temperature, 4) * volume;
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
                    E = std::max(0.0, owner_.cells_[cellIndex].internalEnergy);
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
            eo.addEntry("Cell ID", radiation_imc_detail::cellID(owner_.cells_[cellIndex]));
            eo.addEntry("Internal energy", E);
            if constexpr(radiation_imc_detail::has_member_mass<ExtensivesT>::value)
            {
                eo.addEntry("Mass", owner_.extensives_[cellIndex].mass);
            }
            eo.addEntry("Density", this->density(cellIndex));
            eo.addEntry("Temperature", owner_.cells_[cellIndex].temperature);
            throw eo;
    }

    void depositMaterialEnergy(std::size_t cellIndex, double energy)
    {

            if(owner_.parameters_.noHydroFeedback)
            {
                return;
            }
            this->tallyMaterialEnergy(cellIndex, energy);
    }

    void synchronizeMaterialCell(std::size_t cellIndex)
    {

            CellT &cell = owner_.cells_[cellIndex];
            const double specificEnergy = this->specificInternalEnergy(cellIndex);

            if constexpr(radiation_imc_detail::has_member_internal_energy_specific<CellT>::value)
            {
                cell.internal_energy = specificEnergy;
            }
            else if constexpr(radiation_imc_detail::has_member_internal_energy_density<CellT>::value)
            {
                cell.internalEnergy = owner_.extensives_[cellIndex].internal_energy;
            }

            const auto &tracers = owner_.traits_.tracers(cell);
            const auto &tracerNames = owner_.traits_.tracerNames(cell);
            cell.temperature = owner_.eos_->de2T(this->density(cellIndex), specificEnergy, tracers, tracerNames);
            if constexpr(radiation_imc_detail::has_member_pressure<CellT>::value)
            {
                cell.pressure = owner_.eos_->de2p(this->density(cellIndex), specificEnergy, tracers, tracerNames);
            }
            if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value && radiation_imc_detail::has_member_momentum<ExtensivesT>::value)
            {
                if(owner_.parameters_.withHydro)
                {
                    cell.velocity = owner_.extensives_[cellIndex].momentum / owner_.extensives_[cellIndex].mass;
                    if constexpr(radiation_imc_detail::has_member_total_energy<ExtensivesT>::value)
                    {
                        owner_.extensives_[cellIndex].energy = owner_.extensives_[cellIndex].internal_energy
                            + 0.5 * ScalarProd(owner_.extensives_[cellIndex].momentum, owner_.extensives_[cellIndex].momentum)
                            / owner_.extensives_[cellIndex].mass;
                    }
                }
            }
    }

    void clampFrequencyToBounds(double &frequency) const
    {

            frequency = std::clamp(frequency, owner_.energyBoundaries_[0], owner_.energyBoundaries_[NumGroups]);
    }

    void setNewPhotonsPerCell(std::size_t n)
    {

            owner_.parameters_.newPhotonsPerCell = n;
    }

    void setAdaptiveSourceCellScores(
        std::unordered_map<std::size_t, double> scores, double strength, double maxFactor,
        double learnedReserveFrac, double learnedMinFactor,
        double observerBudgetMultiplier, std::size_t learnedMinPhotons = 0,
        std::size_t learnedMaxPhotons = 0, double scorePower = 1.0,
        double globalScoreSum = std::numeric_limits<double>::quiet_NaN())
    {

            owner_.adaptiveSourceScores_ = std::move(scores);
            owner_.adaptiveSourceStrength_ = std::clamp(strength, 0.0, 1.0);
            owner_.adaptiveSourceMaxFactor_ = std::max(1.0, maxFactor);
            owner_.adaptiveSourceLearnedReserveFrac_ = std::clamp(learnedReserveFrac, 0.0, 1.0);
            owner_.adaptiveSourceLearnedMinFactor_ = std::max(1.0, learnedMinFactor);
            owner_.adaptiveSourceObserverBudgetMultiplier_ = std::max(1.0, observerBudgetMultiplier);
            owner_.adaptiveSourceLearnedMinPhotons_ = learnedMinPhotons;
            owner_.adaptiveSourceLearnedMaxPhotons_ = learnedMaxPhotons;
            owner_.adaptiveSourceScorePower_ =
                (scorePower > 0.0 && std::isfinite(scorePower)) ? scorePower : 1.0;
            // With a global sum the map holds only this rank's cells (the
            // caller's learned set is sharded), and a rank with no learned
            // cell of its own still runs the learned allocation.
            owner_.adaptiveSourceGlobalScoreSum_ = globalScoreSum;
            owner_.adaptiveSourceScoresEnabled_ = !owner_.adaptiveSourceScores_.empty() ||
                (std::isfinite(globalScoreSum) && globalScoreSum > 0.0);
    }

    void clearAdaptiveSourceCellScores()
    {

            owner_.adaptiveSourceScores_.clear();
            owner_.adaptiveSourceGlobalScoreSum_ = std::numeric_limits<double>::quiet_NaN();
            owner_.adaptiveSourceScoresEnabled_ = false;
            owner_.adaptiveSourceStrength_ = 0.0;
            owner_.adaptiveSourceMaxFactor_ = 1.0;
            owner_.adaptiveSourceLearnedReserveFrac_ = 0.0;
            owner_.adaptiveSourceLearnedMinFactor_ = 1.0;
            owner_.adaptiveSourceObserverBudgetMultiplier_ = 1.0;
            owner_.adaptiveSourceLearnedMinPhotons_ = 0;
            owner_.adaptiveSourceLearnedMaxPhotons_ = 0;
            owner_.adaptiveSourceScorePower_ = 1.0;
    }

    void setAdaptiveSourceCellGroupScores(std::unordered_map<std::size_t, GroupArray> scores, double strength, double pdfFloor, double maxBias, double maxWeightCorrection)
    {
        owner_.adaptiveSourceCellGroupScores_ = std::move(scores);
        owner_.adaptiveGroupStrength_ = std::clamp(strength, 0.0, 1.0);
        owner_.adaptiveGroupPdfFloor_ = std::clamp(pdfFloor, 0.0, 1.0);
        owner_.adaptiveGroupMaxBias_ = std::max(1.0, maxBias);
        owner_.adaptiveGroupMaxWeightCorrection_ = std::max(1.0, maxWeightCorrection);
        owner_.adaptiveSourceCellGroupScoresEnabled_ = !owner_.adaptiveSourceCellGroupScores_.empty() && owner_.adaptiveGroupStrength_ > 0.0;
    }

    void clearAdaptiveSourceCellGroupScores()
    {
        owner_.adaptiveSourceCellGroupScores_.clear();
        owner_.adaptiveSourceCellGroupScoresEnabled_ = false;
        owner_.adaptiveGroupStrength_ = 0.0;
        owner_.adaptiveGroupPdfFloor_ = 0.0;
        owner_.adaptiveGroupMaxBias_ = 1.0;
        owner_.adaptiveGroupMaxWeightCorrection_ = 1.0;
    }

    void setSourceEmissionControl(bool useLearnedScores, bool includeUniformBase, std::size_t baseMultiplier, std::size_t learnedBoostFactor = 20, std::size_t learnedExtraBudget = 0)
    {
        owner_.sourceEmissionControlEnabled_ = true;
        owner_.sourceEmissionUseLearnedScores_ = useLearnedScores;
        owner_.sourceEmissionIncludeUniformBase_ = includeUniformBase;
        owner_.sourceEmissionBaseMultiplier_ = std::max<std::size_t>(1, baseMultiplier);
        owner_.sourceEmissionLearnedBoostFactor_ = std::max<std::size_t>(1, learnedBoostFactor);
        owner_.sourceEmissionLearnedExtraBudget_ = learnedExtraBudget;
    }

    void clearSourceEmissionControl()
    {
        owner_.sourceEmissionControlEnabled_ = false;
        owner_.sourceEmissionUseLearnedScores_ = false;
        owner_.sourceEmissionIncludeUniformBase_ = true;
        owner_.sourceEmissionBaseMultiplier_ = 1;
        owner_.sourceEmissionLearnedBoostFactor_ = 20;
        owner_.sourceEmissionLearnedExtraBudget_ = 0;
    }

    double preparePreStepTables(double fullDt)
    {
        if(!std::isfinite(fullDt) || fullDt <= 0.0)
        {
            StormError eo("RadiationIMC::preStep requires a finite, positive timestep");
            eo.addEntry("Full dt", fullDt);
            throw eo;
        }
        const std::size_t Ncells = owner_.componentGrid().GetPointNo();
        this->resetTransportTallies(Ncells);
        double const fleckDt = owner_.parameters_.postProcess.enabled
            ? owner_.parameters_.postProcess.sourceDt : fullDt;
        double const sourceDt = owner_.parameters_.postProcess.enabled
            ? owner_.parameters_.postProcess.sourceDt : fullDt;
        bool const reuseComptonPrecompute =
            !owner_.parameters_.postProcess.enabled &&
            owner_.parameters_.withCompton &&
            owner_.parameters_.withMultigroupOpacity &&
            owner_.comptonDataReusableInPreStep_ &&
            owner_.comptonData_.size() == Ncells &&
            owner_.factorFleck_.size() == Ncells &&
            owner_.planckOpacities_.size() == Ncells &&
            owner_.comptonRiskPrecomputeDt_ == sourceDt;
        if(!reuseComptonPrecompute)
        {
            owner_.planckOpacities_.assign(Ncells, 0.0);
            owner_.factorFleck_.assign(Ncells, 1.0);
        }
        owner_.scatteringOpacities_.assign(Ncells, 0.0);
        owner_.Erad_time_avg_.assign(Ncells, 0.0);
        if((owner_.parameters_.withEgTimeAvg ||
            owner_.parameters_.withCompton) &&
            owner_.parameters_.withMultigroupOpacity)
        {
            GroupArray zeros{};
            owner_.Eg_time_avg_.assign(Ncells, zeros);
        }

        for(std::size_t i = 0; i < Ncells; ++i)
        {
            CellT &cell = owner_.cells_[i];

            double const volume = owner_.componentGrid().GetVolume(i);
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
                if((owner_.parameters_.withHydro && !owner_.parameters_.MMC &&
                    !owner_.parameters_.staticScatterers) ||
                    (owner_.parameters_.postProcess.enabled && owner_.parameters_.postProcess.useCellVelocities))
                {
                    gamma = 1.0 / std::sqrt(
                        1.0 - ScalarProd(cell.velocity, cell.velocity) *
                        owner_.inverseLightSpeedSquared());
                }
            }

            if(owner_.parameters_.withCompton)
            {
                if(!reuseComptonPrecompute)
                {
                    owner_.planckOpacities_[i] = 0.0;
                    owner_.factorFleck_[i] = 1.0;
                }
                continue;
            }

            owner_.planckOpacities_[i] = owner_.opacity_->CalcPlanckOpacity(cell);
            if(!std::isfinite(owner_.planckOpacities_[i]) ||
                owner_.planckOpacities_[i] < 0.0)
            {
                StormError eo("RadiationIMC::preStep received an invalid Planck opacity");
                eo.addEntry("Cell index", i);
                eo.addEntry("Planck opacity", owner_.planckOpacities_[i]);
                throw eo;
            }
            owner_.scatteringOpacities_[i] =
                owner_.opacity_->CalcScatteringOpacity(cell);
            if(!std::isfinite(owner_.scatteringOpacities_[i]) ||
                owner_.scatteringOpacities_[i] < 0.0)
            {
                StormError eo("RadiationIMC::preStep received an invalid scattering opacity");
                eo.addEntry("Cell index", i);
                eo.addEntry("Scattering opacity", owner_.scatteringOpacities_[i]);
                throw eo;
            }
            const auto &tracers = owner_.traits_.tracers(cell);
            const auto &tracerNames = owner_.traits_.tracerNames(cell);
            double cv = owner_.eos_->dT2cv(this->density(i), cell.temperature, tracers, tracerNames);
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
            owner_.factorFleck_[i] = 1.0 / (1.0 + owner_.parameters_.fleckArgumentScale * (4.0 * units::arad * boost::math::pow<3>(cell.temperature) * owner_.planckOpacities_[i] * owner_.lightSpeed() * fleckDt / gamma) / cv);
            bool const forceCellFleckZero =
                owner_.postProcessForceFleckZero_ ||
                (i < owner_.postProcessFleckZeroMask_.size() && owner_.postProcessFleckZeroMask_[i] != 0);
            if(forceCellFleckZero)
            {
                // Radiative-equilibrium post-process (Lucy temperature
                // relaxation): every absorption is immediately re-emitted
                // isotropically and unpolarized so packet energy is
                // conserved through the envelope.
                owner_.factorFleck_[i] = 0.0;
            }
            else if(owner_.postProcessVolumeEmission_)
            {
                // Fixed-temperature post-process with explicit volume
                // emission: absorption is real and emission is the snapshot
                // emissivity everywhere. Deep emission is absorbed within a
                // mean free path (Eddington-Barbier), so nothing has to be
                // transported through thick layers and no packet is immortal.
                owner_.factorFleck_[i] = 1.0;
            }
            if(!std::isfinite(owner_.factorFleck_[i]) ||
                owner_.factorFleck_[i] < 0.0 || owner_.factorFleck_[i] > 1.0)
            {
                StormError eo("Invalid factor fleck in RadiationIMC::preStep");
                eo.addEntry("Factor fleck", owner_.factorFleck_[i]);
                eo.addEntry("Planck opacity", owner_.planckOpacities_[i]);
                eo.addEntry("Temperature", cell.temperature);
                eo.addEntry("Density", this->density(i));
                eo.addEntry("Gamma", gamma);
                eo.addEntry("cv", cv);
                eo.addEntry("Full dt", fleckDt);
                throw eo;
            }
        }

        if(owner_.parameters_.withMultigroupOpacity && !owner_.parameters_.withCompton)
        {
            const bool tabulated = owner_.opacity_->GetPortableAbsorptionLaw() == PortableAbsorptionLaw::PiecewiseConstant;
            if(tabulated)
                owner_.groupAbsorptionOpacities_.resize(Ncells * NumGroups);
            const double referenceEnergy =
                owner_.energyBoundaries_[0];
            const double referenceEnergyCubed =
                referenceEnergy * referenceEnergy * referenceEnergy;
            for(std::size_t i = 0; i < Ncells; ++i)
            {
                const double absorption =
                    owner_.opacity_->CalcAbsorptionOpacity(
                        owner_.cells_[i], referenceEnergy);
                owner_.spectralAbsorptionScale_[i] =
                    absorption * referenceEnergyCubed;
                owner_.thermalKT_[i] = units::k_boltz * owner_.cells_[i].temperature;
                if(tabulated)
                {
                    for(std::size_t group = 0; group < NumGroups; ++group)
                    {
                        const double energy = 0.5 * (owner_.energyBoundaries_[group] + owner_.energyBoundaries_[group + 1]);
                        owner_.groupAbsorptionOpacities_[i * NumGroups + group] = owner_.opacity_->CalcAbsorptionOpacity(owner_.cells_[i], energy);
                    }
                }
                const GroupArray upper =
                    owner_.opacity_->GetCumulativeOpacity(
                        owner_.cells_[i], owner_.energyBoundaries_);
                owner_.thermalEmissionCdf_[i * (NumGroups + 1)] = 0.0;
                for(std::size_t group = 0; group < NumGroups; ++group)
                {
                    owner_.thermalEmissionCdf_[
                        i * (NumGroups + 1) + group + 1] =
                        upper[group];
                }
            }
        }

        if(owner_.parameters_.withCompton && !reuseComptonPrecompute)
        {
            owner_.comptonProcess_->precomputeComptonData(sourceDt);
        }
        if(owner_.parameters_.withCompton && owner_.comptonData_.size() == Ncells)
        {
            // Populate Planck-mean MACE scattering opacity before DDMC precompute
            // so DDMC polarization history and diagnostics see the active Compton
            // scattering rate rather than zero or stale elastic opacity.
            for(std::size_t i = 0; i < Ncells; ++i)
            {
                ComptonCellData const &cdata = owner_.comptonData_[i];
                double planckScat = 0.0;
                double planckNorm = 0.0;
                for(std::size_t g = 0; g < NumGroups; ++g)
                {
                    double const sigS_g = std::max(0.0, cdata.comptonOutRate[g] + cdata.comptonInGroupRate[g]);
                    double const bg = std::max(0.0, cdata.planckFraction[g]);
                    planckScat += sigS_g * bg;
                    planckNorm += bg;
                }
                if(planckNorm > 0.0 && std::isfinite(planckScat))
                {
                    owner_.scatteringOpacities_[i] = planckScat / planckNorm;
                }
                else
                {
                    double meanScat = 0.0;
                    for(std::size_t g = 0; g < NumGroups; ++g)
                    {
                        meanScat += std::max(0.0, cdata.comptonOutRate[g] + cdata.comptonInGroupRate[g]);
                    }
                    owner_.scatteringOpacities_[i] = meanScat / static_cast<double>(NumGroups);
                }
            }
        }
        if(owner_.parameters_.withCompton && owner_.parameters_.withMultigroupOpacity)
        {
            owner_.comptonProcess_->beginThinnedStep(Ncells, reuseComptonPrecompute);
        }
        owner_.comptonDataReusableInPreStep_ = false;

        if(owner_.waveTransport_->GreyKernelEligible() ||
            owner_.waveTransport_->WaveIMCEligible() ||
            owner_.parameters_.withRandomWalk ||
            owner_.parameters_.withDDMC ||
            owner_.postProcessForceFleckZero_ ||
            !owner_.postProcessFleckZeroMask_.empty())
        {
            owner_.updateGridData();
        }
        if(owner_.parameters_.withRandomWalk)
        {
            owner_.randomWalkProcess_->precomputeRandomWalkData();
            owner_.rwStepCount_ = 0;
        }
        if(owner_.parameters_.withDDMC)
        {
            owner_.ddmcFluxRhsIntegrated_.assign(Ncells, PointT{});
            owner_.ddmcMomentumFeedbackCount_ = 0;
            owner_.ddmcMomentumMatrixFallbackCount_ = 0;
            owner_.ddmcEngine_->precomputeDDMCData();
            owner_.ddmcStepCount_ = 0;
            owner_.ddmcLeakCount_ = 0;
            owner_.ddmcCensusCount_ = 0;
            owner_.ddmcUpscatterCount_ = 0;
            owner_.ddmcFallbackCount_ = 0;
            owner_.ddmcMovingInterfaceBypassCount_ = 0;
            owner_.ddmcMovingInterfaceMaxFactor_ = 0.0;
            owner_.ddmcAdvectiveLeakCount_ = 0;
            owner_.ddmcCompressionCutoffCount_ = 0;
            owner_.ddmcCompressionCutoffEnergy_ = 0.0;
            owner_.ddmcCompressionLimitedStepCount_ = 0;
            owner_.ddmcCompressionMovingStepCount_ = 0;
            owner_.ddmcCompressionWorkGain_ = 0.0;
            owner_.ddmcCompressionWorkLoss_ = 0.0;
        }
        else
        {
            owner_.ddmcFluxRhsIntegrated_.clear();
        }
        owner_.postProcessImcClockExpiredSteps_ = 0;
        owner_.ddmcEngine_->precomputePostProcessCompressionClockRates();

        owner_.waveTransport_->prepareStep();
        return sourceDt;
    }

void appendBoundaryParticles(std::vector<MCParticle> &newParticles, double fullDt, double transportDt)
{
        if(!owner_.componentBoundary())
        {
            return;
        }
        std::vector<MCParticle> boundaryParticles = owner_.componentBoundary()->generateNewBoundaryParticles(fullDt);
        // The particles the boundary left without a stream take the next source streams, in their order
        const std::uint64_t unkeyed = std::numeric_limits<std::uint64_t>::max();
        std::vector<std::uint64_t> streams(boundaryParticles.size(), unkeyed);
        for(std::size_t i = 0; i < boundaryParticles.size(); ++i)
        {
            if(boundaryParticles[i].rngKey == unkeyed)
            {
                streams[i] = owner_.sourceRngStreamCounter_++;
            }
        }
        const std::uint64_t creationRank = owner_.CreationRank();
        VOLT::HostParallelFor("storm.transport.sources", boundaryParticles.size(), [&](std::size_t i)
        {
            MCParticle &particle = boundaryParticles[i];
            if(streams[i] != unkeyed)
            {
                this->initializeParticleRNG(particle, creationRank, streams[i]);
            }
            if(owner_.lightSpeed() != units::clight)
            {
                owner_.normalizeParticleSpeed(particle);
            }
            this->setInitialWeightFromWeight(particle);
            if(owner_.parameters_.postProcess.enabled)
            {
                particle.timeLeft = transportDt;
            }
        });
        boundaryParticles.erase(std::remove_if(boundaryParticles.begin(), boundaryParticles.end(),
                                            [&](MCParticle &particle)
                                            {
                                                return !owner_.ddmcEngine_->keepDDMCThermalBoundaryParticle(particle);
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

    void recordEmittedEnergy(const std::vector<MCParticle> &newParticles, double extraEnergy)
    {
        if(!owner_.observer_)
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
        owner_.observer_->addEmittedEnergy(emittedEnergy);
        owner_.observer_->addEmittedEnergyComponents(
            emittedPositiveEnergy, emittedNegativeEnergy);
    }

    std::vector<typename Owner::MCParticle> preStep(double fullDt)
    {
        const double sourceDt = this->preparePreStepTables(fullDt);
        const double transportDt = owner_.parameters_.postProcess.enabled
            ? owner_.parameters_.postProcess.transportTime : fullDt;
        auto startTransport = [transportDt, this](std::vector<MCParticle> &particles)
        {
            if(owner_.parameters_.postProcess.enabled)
            {
                for(MCParticle &particle : particles)
                {
                    particle.timeLeft = transportDt;
                }
            }
        };
        // Generation batching: the source loop hands each finished batch
        // here; it gets its transport times and emitted energy like the
        // last batch below and goes to the manager's sink.
        struct FlushReset
        {
            Owner &owner;
            ~FlushReset() { owner.sourceBatchFlush_ = nullptr; }
        } flushReset{owner_};
        if(owner_.generationBatchSink_)
        {
            owner_.sourceBatchFlush_ = [this, startTransport](std::vector<MCParticle> &batch)
            {
                startTransport(batch);
                this->recordEmittedEnergy(batch, 0.0);
                owner_.generationBatchSink_(batch);
            };
        }
        std::vector<MCParticle> newParticles = owner_.sourceProcess_->generateParticles(sourceDt);
        owner_.sourceBatchFlush_ = nullptr;
        startTransport(newParticles);
        this->appendBoundaryParticles(newParticles, fullDt, transportDt);
        this->recordEmittedEnergy(newParticles, 0.0);
        owner_.preStepInitialized_ = true;
        return newParticles;
    }

    std::vector<typename Owner::MCParticle> preStepWave(wave::WaveSourceContext &context)
    {
        double sourceDt = 0.0;
        {
            const VOLT::Region profileRegion("storm/generation/tables");
            sourceDt = this->preparePreStepTables(context.fullDt);
        }
        const double transportDt = owner_.parameters_.postProcess.enabled
            ? owner_.parameters_.postProcess.transportTime : context.fullDt;
        {
            const VOLT::Region profileRegion("storm/generation/emit");
            owner_.sourceProcess_->generateParticles(sourceDt, false);
            context.waveData = owner_.waveTransport_->WaveData();
            owner_.sourceProcess_->emitPlanToDevice(context, owner_.lastSourcePlan_);
        }
        std::vector<MCParticle> boundaryParticles;
        {
            const VOLT::Region profileRegion("storm/generation/boundary");
            this->appendBoundaryParticles(boundaryParticles, context.fullDt, transportDt);
        }
        this->recordEmittedEnergy(boundaryParticles, owner_.lastSourcePlan_.emittedEnergy);
        owner_.preStepInitialized_ = true;
        return boundaryParticles;
    }

};

} // namespace STORM::radiation_imc_detail

#endif // STORM_RADIATION_IMCLIFECYCLE_PROCESS_HPP
