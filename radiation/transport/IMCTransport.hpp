// RadiationIMC's member functions for the host transport step, the observer and the post-step tallies (declared in RadiationIMC.hpp)
#ifndef STORM_RADIATION_IMC_TRANSPORT_HPP
#define STORM_RADIATION_IMC_TRANSPORT_HPP

#include "../RadiationIMC.hpp"

namespace STORM {

STORM_RADIATION_IMC_TEMPLATE
auto STORM_RADIATION_IMC::step(MCParticle &particle, std::vector<MCParticle> &particlesToAdd) -> Functionality
{
#ifndef STORM_IMC_DIFF
    applyPostProcessWeightSplit(particle, particlesToAdd);
    return this->stepImpl(particle, particlesToAdd);
#else
    return this->stepCompared(particle, particlesToAdd);
#endif
}

#ifdef STORM_IMC_DIFF
/*! \brief The differential harness (built with -DSTORM_IMC_DIFF; the wave transport is then off, so every event
  comes here): an event runs twice from the same state, through the shared transport (AdvanceIMC, AdvanceDDMC,
  TryAdvanceRandomWalk, as usual) and through the host-only transport, and the particle, its random stream, the
  particles it adds and every transport tally must agree. The run goes on with the host-only result. The first
  STORM_IMC_DIFF_EVENTS events (environment; 200000 by default) are compared, then the shared transport runs alone. */
STORM_RADIATION_IMC_TEMPLATE
auto STORM_RADIATION_IMC::stepCompared(MCParticle &particle, std::vector<MCParticle> &particlesToAdd) -> Functionality
{
    if(this->postProcessSplitMaxWeight_ > 0.0)
    {
        throw StormError("The post-process weight window is not supported in the STORM_IMC_DIFF harness");
    }
    static const std::size_t maximumEvents = []
    {
        const char *value = std::getenv("STORM_IMC_DIFF_EVENTS");
        return (value != nullptr and *value != '\0') ? std::stoull(value) : std::size_t(200000);
    }();
    if(this->imcDiffEvents_ >= maximumEvents)
    {
        return this->stepImpl(particle, particlesToAdd);
    }
    ++this->imcDiffEvents_;

    // Everything an event may change besides the particle
    struct Tallies
    {
        std::vector<double> material, radiation, groups, ledger;
        std::vector<PointT> momentum, ddmcFlux;
        radiation_imc_detail::DDMCDiagnostics ddmc;
        std::size_t randomWalkSteps;
    };
    auto snapshot = [this]()
    {
        return Tallies{this->pendingMaterialEnergy_, this->pendingRadiationEnergy_,
                       this->pendingGroupRadiationEnergy_, this->comptonLedger_, this->pendingMomentum_,
                       this->ddmcFluxRhsIntegrated_, this->ddmcDiagnostics_, this->rwStepCount_};
    };
    auto restore = [this](const Tallies &tallies)
    {
        this->pendingMaterialEnergy_ = tallies.material;
        this->pendingRadiationEnergy_ = tallies.radiation;
        this->pendingGroupRadiationEnergy_ = tallies.groups;
        this->comptonLedger_ = tallies.ledger;
        this->pendingMomentum_ = tallies.momentum;
        this->ddmcFluxRhsIntegrated_ = tallies.ddmcFlux;
        this->ddmcDiagnostics_ = tallies.ddmc;
        this->rwStepCount_ = tallies.randomWalkSteps;
    };

    const Tallies before = snapshot();
    const MCParticle particleBefore = particle;
    MCParticle sharedParticle = particle;
    std::vector<MCParticle> sharedAdd;
    const Functionality sharedResult = this->stepImpl(sharedParticle, sharedAdd);
    const Tallies sharedTallies = snapshot();

    restore(before);
    MCParticle hostParticle = particle;
    std::vector<MCParticle> hostAdd;
    this->imcDiffForceLegacy_ = true;
    Functionality hostResult;
    try
    {
        hostResult = this->stepImpl(hostParticle, hostAdd);
    }
    catch(...)
    {
        this->imcDiffForceLegacy_ = false;
        throw;
    }
    this->imcDiffForceLegacy_ = false;
    const Tallies hostTallies = snapshot();

    std::ostringstream mismatch;
    mismatch << std::setprecision(17);
    auto differs = [](double a, double b)
    {
        return std::abs(a - b) > 1.0e-11 * std::max({1.0e-300, std::abs(a), std::abs(b)});
    };
    auto checkScalar = [&](const std::string &name, double a, double b)
    {
        if(differs(a, b))
        {
            mismatch << " " << name << ": shared=" << a << " host=" << b << ";";
        }
    };
    auto checkExact = [&](const std::string &name, auto a, auto b)
    {
        if(a != b)
        {
            mismatch << " " << name << ": shared=" << +a << " host=" << +b << ";";
        }
    };
    auto checkPoint = [&](const std::string &name, const PointT &a, const PointT &b)
    {
        checkScalar(name + ".x", a.x, b.x);
        checkScalar(name + ".y", a.y, b.y);
        checkScalar(name + ".z", a.z, b.z);
    };
    auto checkArray = [&](const std::string &name, const auto &a, const auto &b, auto check)
    {
        if(a.size() != b.size())
        {
            mismatch << " " << name << " size: shared=" << a.size() << " host=" << b.size() << ";";
            return;
        }
        for(std::size_t i = 0; i < a.size(); ++i)
        {
            check(name + "[" + std::to_string(i) + "]", a[i], b[i]);
        }
    };
    auto checkParticle = [&](const std::string &name, const MCParticle &a, const MCParticle &b)
    {
        checkScalar(name + "weight", a.weight, b.weight);
        checkScalar(name + "initialWeight", a.initialWeight, b.initialWeight);
        checkScalar(name + "timeLeft", a.timeLeft, b.timeLeft);
        checkScalar(name + "frequency", a.frequency, b.frequency);
        checkPoint(name + "location", a.location, b.location);
        checkPoint(name + "velocity", a.velocity, b.velocity);
        checkExact(name + "cellIndex", a.cellIndex, b.cellIndex);
        checkExact(name + "rngCounter", a.rngCounter, b.rngCounter);
        checkExact(name + "radiationFlags", a.radiationState.flags, b.radiationState.flags);
        checkPoint(name + "pendingFlux", a.radiationState.pendingFlux, b.radiationState.pendingFlux);
    };

    // A reflecting face: the shared transport reflects there, the host-only one hands the crossing to the manager,
    // whose boundary reflects it the same way; all but the move itself must agree
    const bool reflectedHere = sharedResult.change == ParticleStatus::NO_CELL_MOVE and
                               hostResult.change == ParticleStatus::CELL_MOVE and hostResult.boundaryCrossing;
    if(reflectedHere)
    {
        ++this->imcDiffReflections_;
        MCParticle moved = sharedParticle;
        moved.location = hostParticle.location;
        moved.velocity = hostParticle.velocity;
        checkParticle("", moved, hostParticle);
    }
    else
    {
        checkExact("change", static_cast<int>(sharedResult.change), static_cast<int>(hostResult.change));
        if(sharedResult.change == ParticleStatus::CELL_MOVE and hostResult.change == ParticleStatus::CELL_MOVE)
        {
            checkExact("nextCellIndex", sharedResult.nextCellIndex, hostResult.nextCellIndex);
            checkExact("boundaryCrossing", sharedResult.boundaryCrossing, hostResult.boundaryCrossing);
        }
        checkParticle("", sharedParticle, hostParticle);
    }
    checkExact("added", sharedAdd.size(), hostAdd.size());
    for(std::size_t i = 0; i < std::min(sharedAdd.size(), hostAdd.size()); ++i)
    {
        checkParticle("added[" + std::to_string(i) + "].", sharedAdd[i], hostAdd[i]);
    }
    checkArray("material", sharedTallies.material, hostTallies.material, checkScalar);
    checkArray("radiation", sharedTallies.radiation, hostTallies.radiation, checkScalar);
    checkArray("groups", sharedTallies.groups, hostTallies.groups, checkScalar);
    checkArray("ledger", sharedTallies.ledger, hostTallies.ledger, checkScalar);
    checkArray("momentum", sharedTallies.momentum, hostTallies.momentum, checkPoint);
    checkArray("ddmcFlux", sharedTallies.ddmcFlux, hostTallies.ddmcFlux, checkPoint);

    const std::string differences = mismatch.str();
    if(not differences.empty())
    {
        if(this->imcDiffMismatches_ < 20)
        {
            std::ostringstream report;
            report << std::setprecision(17) << "[IMC-DIFF] event " << this->imcDiffEvents_ << ", cell "
                   << particleBefore.cellIndex << ", in: weight=" << particleBefore.weight << " timeLeft="
                   << particleBefore.timeLeft << " frequency=" << particleBefore.frequency << " flags="
                   << +particleBefore.radiationState.flags << " rngCounter=" << particleBefore.rngCounter
                   << " | change shared=" << static_cast<int>(sharedResult.change) << " host="
                   << static_cast<int>(hostResult.change) << " |" << differences.substr(0, 2000) << "\n";
            std::cerr << report.str();
        }
        ++this->imcDiffMismatches_;
    }
    if(this->imcDiffEvents_ % 50000 == 0 or this->imcDiffEvents_ == maximumEvents)
    {
        std::cerr << "[IMC-DIFF] " << this->imcDiffEvents_ << " events compared, " << this->imcDiffMismatches_
                  << " differ (" << this->imcDiffReflections_ << " reflections at a face)" << std::endl;
    }

    particle = hostParticle;
    particlesToAdd = hostAdd;
    return hostResult;
}

#endif
// Post-process weight window (postprocess_split::apply, installed by
// RadiationIMC::setPostProcessWeightSplit and setPostProcessGroupWindow).
STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::applyPostProcessWeightSplit(MCParticle &particle, std::vector<MCParticle> &particlesToAdd)
{
    if(!(this->postProcessSplitMaxWeight_ > 0.0))
    {
        return;
    }
    postprocess_split::Inputs<NumGroups> inputs;
    inputs.scalarWindow = this->postProcessSplitMaxWeight_;
    inputs.importance = &this->postProcessSplitImportance_;
    inputs.maxCopies = this->postProcessSplitMaxCopies_;
    inputs.copyBudget = this->postProcessSplitCopyBudget_;
    inputs.groupWindow = &this->postProcessGroupWindow_;
    postprocess_split::apply<NumGroups>(
        particle, particlesToAdd, inputs,
        this->postProcessSplitCounters_, this->postProcessGroupSplitCounters_,
        [this](double frequency) { return this->postProcessLabGroup(frequency); },
        [this](MCParticle &extra) { this->initializeParticleRNG(extra); });
}

//! \brief Whether events take the shared transport (AdvanceIMC, AdvanceDDMC) where it applies: always, but while
//! the differential harness runs the host-only transport
STORM_RADIATION_IMC_TEMPLATE
bool STORM_RADIATION_IMC::sharedTransport() const
{
#ifdef STORM_IMC_DIFF
    return not this->imcDiffForceLegacy_;
#else
    return true;
#endif
}

STORM_RADIATION_IMC_TEMPLATE
auto STORM_RADIATION_IMC::stepImpl(MCParticle &particle, std::vector<MCParticle> &particlesToAdd) -> Functionality
{
    Functionality functionality;
    const bool shared = this->sharedTransport();

    std::size_t cellIndex = particle.cellIndex;
    CellT &cell = this->cells_[cellIndex];

    if(particle.radiationState.hasPendingFlux() and cellIndex < this->grid.GetPointNo())
    {
        this->addDDMCFluxContribution(cellIndex, particle.radiationState.pendingFlux);
        particle.radiationState.clearPendingFlux();
    }

    double dopplerShift = 1.0;
    bool useComovingTransportFrame = false;
    if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
    {
        if((this->parameters_.withHydro && !this->parameters_.MMC &&
            !this->parameters_.staticScatterers) ||
           (this->parameters_.postProcess.enabled && this->parameters_.postProcess.useCellVelocities))
        {
            useComovingTransportFrame = true;
            dopplerShift = radiation_imc_detail::computeDopplerShift<PointT>(
                particle, cell, this->lightSpeed());
        }
    }

    if(!particle.radiationState.isDDMC() &&
       this->parameters_.withRandomWalk && !this->parameters_.withCompton &&
       this->randomWalk_ && this->rwCellEligible_[cellIndex])
    {
        double const timeBeforeRandomWalk = particle.timeLeft;
        if(this->tryRandomWalkStep(particle, functionality))
        {
            ++this->rwStepCount_;
            this->notePostProcessStochasticEvent(particle);
            // Random-walk time counts on the compression clock too.
            if(this->parameters_.withDDMC && cellIndex < this->ddmcCellData_.size())
            {
                this->advanceCompressionClock(
                    particle, this->ddmcCellData_[cellIndex].compressionClockRate,
                    timeBeforeRandomWalk - particle.timeLeft);
            }
            return functionality;
        }
    }

    if((shared and this->WaveDDMCEligible()) or particle.radiationState.isDDMC() or
        (this->parameters_.withDDMC and cellIndex < this->ddmcCellData_.size() and this->ddmcCellData_[cellIndex].eligible))
    {
        const bool sharedDDMC = shared and this->WaveDDMCEligible();
        const bool sharedDDMCEvent =
            shared and this->WaveDDMCEventEligible();
        if(sharedDDMCEvent)
        {
            const ddmc::AdvanceResult<PointT> result = ddmc::AdvanceDDMC(particle, this->GetHostTransportViews());
            if(result.error != ddmc::AdvanceError::None)
            {
                if(result.error == ddmc::AdvanceError::HostFallback)
                {
                    if(this->tryDDMCStep(particle, functionality))
                    {
                        return functionality;
                    }
                }
                StormError eo("RadiationIMC DDMC transport failed");
                eo.addEntry("Cell index", particle.cellIndex);
                eo.addEntry("DDMC error", static_cast<int>(result.error));
                throw eo;
            }
            if(result.taken)
            {
                // The observer's energy budget counts what DDMC absorbs,
                // cuts off and leaves at census, as on the host path.
                if(this->parameters_.postProcess.enabled and this->observer_)
                {
                    this->observer_->addAbsorbedEnergy(result.absorbedEnergy);
                    if(result.compressionWork != 0.0)
                    {
                        this->observer_->addCompressionWork(result.compressionWork);
                    }
                    if(result.event == ddmc::AdvanceEvent::Census)
                    {
                        this->observer_->addTimedOutEnergy(particle.weight);
                    }
                    else if(result.event == ddmc::AdvanceEvent::AbsorptionCutoff)
                    {
                        this->observer_->addCutoffEnergy(particle.weight);
                    }
                }
                ++this->ddmcDiagnostics_.stepCount;
                if(result.event == ddmc::AdvanceEvent::Census)
                {
                    ++this->ddmcDiagnostics_.censusCount;
                }
                else if(result.event == ddmc::AdvanceEvent::DDMCLeak)
                {
                    ++this->ddmcDiagnostics_.leakCount;
                    ++this->ddmcDiagnostics_.residentLeakCount;
                    if(result.remotePendingFlux)
                        ++this->ddmcDiagnostics_.remoteResidentLeakCount;
                }
                else if(result.event == ddmc::AdvanceEvent::IMCLeak)
                {
                    ++this->ddmcDiagnostics_.leakCount;
                    ++this->ddmcDiagnostics_.transportLeakCount;
                }
                else if(result.event == ddmc::AdvanceEvent::Upscatter)
                {
                    ++this->ddmcDiagnostics_.upscatterCount;
                }
                return result.step;
            }
        }
        if(sharedDDMC)
        {
            wave::TransportResult imcResult = transport::AdvanceIMC(particle, this->GetHostTransportViews());
            const ddmc::InterfaceResult interface = wave::ApplyDDMCInterface(particle, imcResult, this->GetHostTransportViews());
            if(interface.taken and interface.event == ddmc::InterfaceEvent::Admitted and interface.extraSplitCount > 0)
            {
                const cell_index_t targetCellIndex = imcResult.step.nextCellIndex;
                const std::size_t targetCell = static_cast<std::size_t>(targetCellIndex);
                cell_id_t targetID = std::numeric_limits<cell_id_t>::max();
                if(targetCell < this->ddmcPointCellID_.size())
                {
                    targetID = static_cast<cell_id_t>(
                        this->ddmcPointCellID_[targetCell]);
                }
                const PointT targetCenter = this->grid.GetMeshPoint(targetCell);
                for(std::size_t copy = 0; copy < interface.extraSplitCount; ++copy)
                {
                    MCParticle extra = particle;
                    extra.id = std::numeric_limits<std::size_t>::max();
                    extra.cellID = targetID;
                    extra.cellIndex = targetCellIndex;
                    extra.location = targetCenter;
                    particlesToAdd.push_back(std::move(extra));
                }
            }
            if(imcResult.error == wave::TransportError::HostFallback)
            {
                if(this->tryDDMCStep(particle, functionality))
                {
                    return functionality;
                }
            }
            if(imcResult.error != wave::TransportError::None)
            {
                StormError eo("RadiationIMC DDMC/IMC transport failed");
                eo.addEntry("Cell index", particle.cellIndex);
                eo.addEntry("IMC transport error", static_cast<int>(imcResult.error));
                throw eo;
            }
            return imcResult.step;
        }
        else if(!sharedDDMCEvent && this->tryDDMCStep(particle, functionality))
        {
            this->notePostProcessStochasticEvent(particle);
            return functionality;
        }
    }

    if(shared and this->GreyKernelEligible())
    {
        wave::TransportResult result = transport::AdvanceIMC(particle, this->GetHostTransportViews());
        if(result.error != wave::TransportError::None)
        {
            StormError eo("RadiationIMC GPU-compatible grey transport failed");
            eo.addEntry("Cell index", particle.cellIndex);
            eo.addEntry("Transport error", static_cast<int>(result.error));
            throw eo;
        }
        return result.step;
    }
    if(shared and this->WaveIMCEligible())
    {
        const SpectralOpacityPolicy opacityPolicy{this};
        const transport::TransportResult result = transport::AdvanceIMC(particle, this->GetHostTransportViews(), opacityPolicy);
        if(result.error != transport::TransportError::None)
        {
            StormError eo("RadiationIMC shared full transport failed");
            eo.addEntry("Cell index", particle.cellIndex);
            eo.addEntry("Transport error", static_cast<int>(result.error));
            throw eo;
        }
        return result.step;
    }

    auto [faceIntersect, timeIntersect, nextCellIndex] = this->getIntersectionDetails(particle);

    double shiftedFrequency = particle.frequency * dopplerShift;
    bool const thinnedCompton = this->parameters_.withCompton and
        this->parameters_.withMultigroupOpacity and this->thinnedEvents();
    if(thinnedCompton)
    {
        // Plan 1b: a comoving frequency outside the grid re-enters next to
        // the near edge, photons kept, before opacity, hazard and tallies.
        this->reenterComptonGrid(cellIndex, particle, dopplerShift);
        shiftedFrequency = particle.frequency * dopplerShift;
    }
    double absorptionOpacity;
    std::size_t group = std::numeric_limits<std::size_t>::max();
    if(this->parameters_.withMultigroupOpacity)
    {
        this->clampFrequencyToBounds(shiftedFrequency);
        group = this->opacity_->findGroup(shiftedFrequency, this->energyBoundaries_);
        absorptionOpacity = this->parameters_.withCompton
            ? this->comptonData_[cellIndex].absorptionOpacity[group]
            : this->opacity_->CalcAbsorptionOpacity(cell, shiftedFrequency);
    }
    else
    {
        absorptionOpacity = this->planckOpacities_[cellIndex];
    }
    double elasticScatteringOpacity = this->parameters_.withCompton
        ? 0.0
        : (this->parameters_.withMultigroupOpacity
            ? this->opacity_->CalcScatteringOpacity(cell, shiftedFrequency)
            : this->scatteringOpacities_[cellIndex]);
    if(!std::isfinite(absorptionOpacity) || absorptionOpacity < 0.0 ||
       !std::isfinite(elasticScatteringOpacity) || elasticScatteringOpacity < 0.0)
    {
        StormError eo("RadiationIMC transport received an invalid opacity");
        eo.addEntry("Cell index", cellIndex);
        eo.addEntry("Frequency", shiftedFrequency);
        eo.addEntry("Absorption opacity", absorptionOpacity);
        eo.addEntry("Scattering opacity", elasticScatteringOpacity);
        throw eo;
    }
    double const transportFleck = (this->parameters_.withCompton and group < NumGroups)? this->comptonData_[cellIndex].fleck : this->transportFleckFor(cellIndex, group);
    double effectiveAbsorptionOpacity = (1.0 - transportFleck) * absorptionOpacity;
    double comptonOpacity = 0.0;
    if(this->parameters_.withCompton && group < NumGroups)
    {
        comptonOpacity = this->comptonData_[cellIndex].comptonOutRate[group] +
            this->comptonData_[cellIndex].comptonInGroupRate[group];
    }
    double eventOpacity = elasticScatteringOpacity + effectiveAbsorptionOpacity + comptonOpacity;
    double scatteringLength = (eventOpacity > 0.0) ? 1.0 / eventOpacity : std::numeric_limits<double>::infinity();
    double _log1p = -std::log1p(this->randomUnitOpen(particle) - 1.0);
    double scatteringDistance = scatteringLength * _log1p / dopplerShift;
    double timeScattering = std::isfinite(scatteringDistance) ? scatteringDistance / fastabs(particle.velocity) : std::numeric_limits<double>::infinity();

    double timeLeft = particle.timeLeft;
    enum Events
    {
        INTERSECTION = 0,
        SCATTERING = 1,
        TIMELEFT = 2,
        OBSERVER = 3
    };
    std::array<std::pair<std::size_t, double>, 4> times;
    times[INTERSECTION] = {INTERSECTION, timeIntersect};
    times[SCATTERING] = {SCATTERING, timeScattering};
    times[TIMELEFT] = {TIMELEFT, timeLeft};
    times[OBSERVER] = {OBSERVER, std::numeric_limits<double>::infinity()};

    ObserverCrossing<PointT> observerCrossing;
    if(this->observer_)
    {
        observerCrossing = this->observer_->nextOutwardCrossing(particle.location, particle.velocity, particle.timeLeft);
        if(observerCrossing.hit)
        {
            times[OBSERVER] = {OBSERVER, observerCrossing.time};
        }
        else
        {
            times[OBSERVER] = {OBSERVER, std::numeric_limits<double>::infinity()};
        }
    }

    std::pair<std::size_t, double> min = *std::min_element(times.begin(), times.end(),
        [](const std::pair<std::size_t, double> &a, const std::pair<std::size_t, double> &b)
        {
            return a.second < b.second;
        });
    double dt = min.second;

    particle.timeLeft -= dt;
    // The post-process compression clock counts time in the frozen
    // flow on IMC (and random-walk) steps too, so packets alternating
    // between them and DDMC cannot exceed their compression budget.
    if(this->parameters_.withDDMC && cellIndex < this->ddmcCellData_.size())
    {
        this->advanceCompressionClock(
            particle, this->ddmcCellData_[cellIndex].compressionClockRate, dt);
    }
    double weightEvolutionOpacity = absorptionOpacity * transportFleck;
    double tmp2 = weightEvolutionOpacity * this->lightSpeed();
    double tmp = -dt * tmp2;
    double expFactor1 = std::expm1(tmp * dopplerShift);
    // The path-length estimator integrates the laboratory weight,
    // which decays at the rate tmp2 * D.
    double const weightRate = tmp2 * dopplerShift;
    double integratedForTally = particle.weight * dt;
    if(std::abs(weightRate * dt) >= 1e-12)
    {
        integratedForTally = particle.weight * expFactor1 * (-1.0 / weightRate);
    }
    particle.location += particle.velocity * dt;
    if(not this->parameters_.noHydroFeedback and not this->parameters_.postProcess.enabled)
    {
        // Tally the lab-frame energy the packet actually loses; the
        // comoving deposit e(1 - beta.n) falls out of the momentum
        // work term in applyMaterialExchange.
        this->tallyMaterialEnergy(cellIndex, -expFactor1 * particle.weight);
        if constexpr(radiation_imc_detail::has_member_momentum<ExtensivesT>::value)
        {
            if(this->parameters_.withHydro and not this->parameters_.diffusionPressureGradient)
            {
                this->tallyMomentum(
                    cellIndex, -expFactor1 * particle.weight *
                    particle.velocity * this->inverseLightSpeedSquared());
            }
        }
    }
    this->tallyRadiationEnergy(cellIndex, integratedForTally);
    if((this->parameters_.withEgTimeAvg or this->parameters_.withCompton) and this->parameters_.withMultigroupOpacity)
    {
        if(this->parameters_.withCompton)
        {
            // Comoving group and energy, as the Compton correction expects.
            if(group < NumGroups)
            {
                this->tallyGroupRadiationEnergy(cellIndex, group, integratedForTally * dopplerShift);
                if(thinnedCompton)
                {
                    // Hazard-weighted (event rate c q D) integrals of w_c and
                    // w_c^2 = (w D)^2 for the drive and the noise predictor.
                    double integratedSquared = particle.weight * particle.weight * dt;
                    if(std::abs(weightRate * dt) >= 1e-12)
                    {
                        integratedSquared = particle.weight * particle.weight *
                            (-std::expm1(-2.0 * weightRate * dt)) / (2.0 * weightRate);
                    }
                    this->tallyThinnedHazard(
                        cellIndex, group, integratedForTally * dopplerShift * dopplerShift,
                        integratedSquared * dopplerShift * dopplerShift * dopplerShift);
                }
            }
        }
        else
        {
            std::size_t g = this->opacity_->findGroup(particle.frequency, this->energyBoundaries_);
            if(g < NumGroups)
            {
                this->tallyGroupRadiationEnergy(cellIndex, g, integratedForTally);
            }
        }
    }
    double const weightBeforeContinuousDecay = particle.weight;
    particle.weight *= 1.0 + expFactor1;
    if(this->parameters_.postProcess.enabled and this->observer_)
    {
        this->observer_->addAbsorbedEnergy(weightBeforeContinuousDecay - particle.weight);
    }

    MCParticle const labParticleBeforeCompton = particle;

    if(std::abs(particle.weight) < particle.initialWeight * this->parameters_.weightCutoffFraction)
    {
        if(this->observer_ and this->parameters_.postProcess.enabled)
        {
            this->observer_->addCutoffEnergy(particle.weight);
        }
        functionality.change = ParticleStatus::REMOVE;
        if(not this->parameters_.noHydroFeedback and not this->parameters_.postProcess.enabled)
        {
            this->tallyMaterialEnergy(cellIndex, particle.weight);
            if constexpr(radiation_imc_detail::has_member_momentum<ExtensivesT>::value)
            {
                if(this->parameters_.withHydro and not this->parameters_.diffusionPressureGradient)
                {
                    this->tallyMomentum(
                        cellIndex, particle.weight * particle.velocity *
                        this->inverseLightSpeedSquared());
                }
            }
        }
        return functionality;
    }

    // An observer crossing is recorded and the packet is pushed past
    // the observer surface along its direction. A straight path crosses
    // the surface outward only once, so the push must keep the packet
    // outside until its direction changes: the only moves that do not
    // change the direction are the nudges toward the next cell's
    // generator at a face crossing or rank transfer (MONTECARLO_EPSILON
    // times the distance to that generator), and a nudge that pulled the
    // packet back inside would record the same crossing twice. The push
    // therefore gains, along the surface normal, twice the nudge at the
    // face ahead (whose next cell is known), and at least twice that of
    // a neighbour up to twice this cell's size (about 4 times the
    // distance to this cell's generator) for faces further on; never
    // less than the old 1e-10 R.
    //
    // When the cell face ahead is closer than the push, the push carries
    // the packet into the next cell; it then crosses that face here,
    // like any face crossing, instead of keeping this cell's index while
    // lying outside it (a packet tracked against the wrong cell's faces
    // can later leave the domain unnoticed).
    bool observerPushCrossesFace = false;
    if(min.first == OBSERVER)
    {
        this->recordObserverCrossing(particle, observerCrossing.point);
        PointT const direction = normalize(particle.velocity);
        double const nudgeDistance = std::max(
            4.0 * fastabs(this->grid.GetMeshPoint(cellIndex) - observerCrossing.point),
            fastabs(this->grid.GetMeshPoint(nextCellIndex) - observerCrossing.point));
        double const outwardCosine = std::max(
            0.01, ScalarProd(direction, observerCrossing.normal));
        double const pushLength = std::max(
            std::max(1.0e-12, 1.0e-10 * std::max(1.0, fastabs(observerCrossing.point))),
            2.0 * MONTECARLO_EPSILON * nudgeDistance / outwardCosine);
        particle.location = observerCrossing.point + direction * pushLength;
        double const faceGap = std::isfinite(timeIntersect)
            ? (timeIntersect - dt) * fastabs(particle.velocity)
            : std::numeric_limits<double>::infinity();
        observerPushCrossesFace = not (pushLength < faceGap);
        if(not observerPushCrossesFace)
        {
            functionality.change = ParticleStatus::NO_CELL_MOVE;
            return functionality;
        }
        if(this->grid.IsPointOutsideBox(nextCellIndex))
        {
            // Never push a domain-boundary crossing past the box face:
            // BoundaryCondition::apply expects the packet on the face.
            double const dtToFace = std::isfinite(timeIntersect)
                ? std::max(0.0, timeIntersect - dt)
                : 0.0;
            particle.location = observerCrossing.point + particle.velocity * dtToFace;
            particle.timeLeft = std::max(0.0, particle.timeLeft - dtToFace);
        }
    }

    if(min.first == INTERSECTION or observerPushCrossesFace)
    {
        if(this->handlePostProcessExternalSourceBoundary(particle, cellIndex, faceIntersect, functionality))
        {
            return functionality;
        }
        if(not particle.radiationState.isDDMC() and this->tryIMCToDDMCInterface(particle, functionality, particlesToAdd, cellIndex, nextCellIndex, faceIntersect))
        {
            return functionality;
        }
        if(particle.radiationState.bypassCellID != std::numeric_limits<std::size_t>::max())
        {
            std::size_t const exchangedCellID = (cellIndex < this->ddmcPointCellID_.size())? this->ddmcPointCellID_[cellIndex] : std::numeric_limits<std::size_t>::max();
            std::size_t const currentCellID = (exchangedCellID == std::numeric_limits<std::size_t>::max())? cellIndex : exchangedCellID;
            if(currentCellID == particle.radiationState.bypassCellID)
            {
                particle.radiationState.bypassCellID = std::numeric_limits<std::size_t>::max();
            }
        }
        functionality.change = ParticleStatus::CELL_MOVE;
        functionality.nextCellIndex = nextCellIndex;
        functionality.boundaryCrossing = this->grid.IsPointOutsideBox(nextCellIndex);
    }
    else if(min.first == SCATTERING)
    {
        PointT oldVelocity = particle.velocity;
        double const weightBeforeScatter = particle.weight;
        std::size_t const provenanceGroupBefore = this->postProcessProvenanceEnabled()
            ? this->postProcessLabGroup(particle.frequency) : 0;
        double D_lab_to_co = dopplerShift;
        double eventRandom = this->randomUnitOpen(particle) * eventOpacity;
        bool isEffectiveScatter = false;
        bool isComptonScatter = false;
        bool comptonTransformedToLab = false;
#ifdef MONTECARLO_POLARIZATION
        MCParticle polarizationMaterialParticle = particle;
        if(this->polarizationEnabled())
        {
            polarization::initializeIfNeeded<PointT>(polarizationMaterialParticle);
            if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
            {
                if(useComovingTransportFrame)
                {
                    radiation_imc_detail::lorentzTransformToComoving<PointT>(
                        polarizationMaterialParticle, cell,
                        this->lightSpeed());
                    polarizationMaterialParticle.polarizationBasis =
                        polarization::projectBasisToDirection(
                            polarizationMaterialParticle.polarizationBasis,
                            polarizationMaterialParticle.velocity);
                }
            }
        }
#endif
        if(eventRandom < elasticScatteringOpacity)
        {
#ifdef MONTECARLO_POLARIZATION
            if(this->polarizationEnabled())
            {
                auto u01 = [&]()
                {
                    return this->randomUnitOpen(particle);
                };
                // Scatters in the frame set above (lab, or the
                // cell's comoving frame).
                polarization::scatterPolarizedThomson<PointT>(
                    polarizationMaterialParticle, u01);
                particle.velocity = polarizationMaterialParticle.velocity;
                particle.stokesQ = polarizationMaterialParticle.stokesQ;
                particle.stokesU = polarizationMaterialParticle.stokesU;
                particle.polarizationBasis = polarizationMaterialParticle.polarizationBasis;
                particle.polarizationInitialized = true;
            }
            else
#endif
            {
            particle.velocity = this->sampleScatterVelocity(cell, particle);
            }
        }
        else if((eventRandom -= elasticScatteringOpacity) < effectiveAbsorptionOpacity)
        {
            particle.velocity = this->sampleScatterVelocity(cell, particle);
            isEffectiveScatter = true;
        }
        else
        {
            if(!this->parameters_.withCompton || group >= NumGroups)
            {
                StormError eo("RadiationIMC selected a Compton event without Compton data");
                eo.addEntry("Cell index", cellIndex);
                eo.addEntry("Group", group);
                throw eo;
            }
            // eventRandom is now in [effectiveAbsorptionOpacity, eventOpacity):
            // group-changing events first, then in-group (direction-only) ones.
            bool const inGroupCompton = eventRandom - effectiveAbsorptionOpacity >=
                this->comptonData_[cellIndex].comptonOutRate[group];
            MCParticle comptonParticle = particle;
            if(useComovingTransportFrame)
            {
                if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
                {
                    radiation_imc_detail::lorentzTransformToComoving<PointT>(
                        comptonParticle, cell, this->lightSpeed());
                    if(!thinnedCompton)
                    {
                        this->clampFrequencyToBounds(comptonParticle.frequency);
                    }
                }
            }
            PointT const comptonOldVelocity = comptonParticle.velocity;
            double const comptonOldWeight = comptonParticle.weight;
            // Mean/Exact: the comoving deposit it returns is not tallied,
            // the material receives the lab-frame weight change below.
            // Thinned: it returns the ledger mismatch x of the event.
            double const comptonEventResult = this->applyComptonScatterEvent(
                    cellIndex,
                    cell,
                    group,
                    comptonParticle,
                    comptonOldVelocity,
                    comptonOldWeight,
                    inGroupCompton);
            if(useComovingTransportFrame)
            {
                if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
                {
                    radiation_imc_detail::lorentzTransformToLab<PointT>(
                        comptonParticle, cell, this->lightSpeed());
                    if(!thinnedCompton)
                    {
                        this->clampFrequencyToBounds(comptonParticle.frequency);
                    }
                }
            }
            radiation_imc_detail::replaceWithEditedCopy(particle, comptonParticle);
            // Thinned (plan 2a): the gas gets the expected exchange, i.e. the
            // actual lab change plus the mismatch x booked as a comoving
            // isotropic deposit (gamma x, gamma x v/c^2); the ledger keeps x.
            double ledgerLabEnergy = 0.0;
            PointT ledgerLabMomentum{};
            if(thinnedCompton && !inGroupCompton &&
               !this->parameters_.noHydroFeedback &&
               !this->parameters_.postProcess.enabled)
            {
                this->comptonLedger_[cellIndex] += comptonEventResult;
                double ledgerGamma = 1.0;
                PointT ledgerVelocity{};
                if(useComovingTransportFrame)
                {
                    if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
                    {
                        ledgerVelocity = cell.velocity;
                        ledgerGamma = 1.0 / std::sqrt(1.0 - ScalarProd(ledgerVelocity, ledgerVelocity) *
                            this->inverseLightSpeedSquared());
                    }
                }
                ledgerLabEnergy = ledgerGamma * comptonEventResult;
                ledgerLabMomentum = ledgerVelocity * (ledgerLabEnergy * this->inverseLightSpeedSquared());
            }
            if(!this->parameters_.noHydroFeedback &&
               !this->parameters_.postProcess.enabled)
            {
                this->tallyMaterialEnergy(
                    cellIndex,
                    labParticleBeforeCompton.weight - particle.weight + ledgerLabEnergy);
                if constexpr(radiation_imc_detail::has_member_momentum<ExtensivesT>::value)
                {
                    if(this->parameters_.withHydro &&
                       !this->parameters_.diffusionPressureGradient)
                    {
                        this->tallyMomentum(
                            cellIndex,
                            (labParticleBeforeCompton.weight *
                                 labParticleBeforeCompton.velocity -
                             particle.weight * particle.velocity) *
                                this->inverseLightSpeedSquared() + ledgerLabMomentum);
                    }
                }
            }
            isComptonScatter = true;
            comptonTransformedToLab = useComovingTransportFrame;
        }
        if(this->parameters_.withMultigroupOpacity)
        {
            if(!isComptonScatter)
            {
                particle.frequency *= dopplerShift;
                if(!thinnedCompton)
                {
                    this->clampFrequencyToBounds(particle.frequency);
                }
            }
            if(isEffectiveScatter)
            {
                if(this->parameters_.withCompton)
                {
                    std::size_t const targetGroup = this->sampleComptonCdf(this->comptonData_[cellIndex].baseSourceCdf, this->randomUnitOpen(particle));
                    particle.frequency = this->frequencyForComptonGroup(targetGroup);
                }
                else
                {
                    double reemitRandom = this->randomUnitOpen(particle);
                    particle.frequency = this->opacity_->GetThermalEnergy(
                        cell, reemitRandom, this->energyBoundaries_);
                }
            }
        }
        if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
        {
            // Scatters are elastic in the comoving frame: the packet
            // goes back to the lab frame whenever it was taken out of
            // it (hydro, or post-process with cell velocities).
            if(useComovingTransportFrame &&
               !isComptonScatter && !comptonTransformedToLab)
            {
                double weightBefore = particle.weight;
                particle.weight *= D_lab_to_co;
                radiation_imc_detail::lorentzTransformToLab<PointT>(
                    particle, cell, this->lightSpeed());
                if(this->parameters_.withMultigroupOpacity && !thinnedCompton)
                {
                    this->clampFrequencyToBounds(particle.frequency);
                }
#ifdef MONTECARLO_POLARIZATION
                if(this->polarizationEnabled())
                {
                    particle.polarizationBasis = polarization::projectBasisToDirection(
                        particle.polarizationBasis, particle.velocity);
                }
#endif
                if(not this->parameters_.noHydroFeedback and not this->parameters_.postProcess.enabled)
                {
                    // Elastic in the comoving frame, so the lab weight
                    // change is pure v.dp work; tally it with the
                    // momentum so the material gains no internal energy.
                    this->tallyMaterialEnergy(cellIndex, weightBefore - particle.weight);
                }
                if constexpr(radiation_imc_detail::has_member_momentum<ExtensivesT>::value)
                {
                    if(not this->parameters_.diffusionPressureGradient and not this->parameters_.noHydroFeedback)
                    {
                        this->tallyMomentum(
                            cellIndex,
                            (weightBefore * oldVelocity -
                             particle.weight * particle.velocity) *
                                this->inverseLightSpeedSquared());
                    }
                }
            }
        }
        if constexpr(radiation_imc_detail::has_member_momentum<ExtensivesT>::value)
        {
            if(this->parameters_.withHydro &&
               this->parameters_.staticScatterers &&
               !this->parameters_.diffusionPressureGradient &&
               !this->parameters_.noHydroFeedback &&
               !isComptonScatter)
            {
                this->tallyMomentum(
                    cellIndex,
                    (weightBeforeScatter * oldVelocity -
                     particle.weight * particle.velocity) *
                        this->inverseLightSpeedSquared());
            }
        }
#ifdef MONTECARLO_POLARIZATION
        if(this->polarizationEnabled())
        {
            if(isEffectiveScatter or isComptonScatter)
            {
                polarization::resetUnpolarized<PointT>(particle);
            }
            polarization::initializeIfNeeded<PointT>(particle);
            particle.polarizationBasis = polarization::projectBasisToDirection(particle.polarizationBasis, particle.velocity);
            polarization::clampLinearPolarization(particle.stokesQ, particle.stokesU);
        }
#endif
        if(this->postProcessProvenanceEnabled())
        {
            this->notePostProcessStochasticEvent(particle);
            if(!isComptonScatter)
            {
                this->notePostProcessGroupChannel(particle, provenanceGroupBefore,
                    isEffectiveScatter ? provenance::kChannelThermal : provenance::kChannelElastic);
            }
        }
        functionality.change = ParticleStatus::NO_CELL_MOVE;
    }
    else if(min.first == TIMELEFT)
    {
        if(this->observer_)
        {
            this->observer_->addTimedOutEnergy(particle.weight);
        }
        functionality.change = ParticleStatus::DONE;
    }

    return functionality;
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::addCensusEnergyToExtensive(std::size_t cellIndex, double energy)
{
    radiation_imc_detail::addRadiationEnergyIfPresent(this->extensives_[cellIndex], energy);
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::addCensusGroupEnergyToExtensive(std::size_t cellIndex, std::size_t group, double energy)
{
    if constexpr(radiation_imc_detail::has_member_group_energy_mutable<ExtensivesT>::value)
    {
        if(group < NumGroups)
        {
            this->extensives_[cellIndex].Eg[group] += energy;
        }
    }
    else
    {
        (void) cellIndex;
        (void) group;
        (void) energy;
    }
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::postStep(const std::vector<MCParticle> &particles, double fullDt)
{
    this->postStepImpl(particles, fullDt, false);
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::postStepWithDeviceCensus(const std::vector<MCParticle> &hostParticles, double fullDt)
{
    this->postStepImpl(hostParticles, fullDt, true);
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::postStepImpl(const std::vector<MCParticle> &particles, double fullDt, bool includeDeviceCensus)
{
    const std::size_t Ncells = this->grid.GetPointNo();
    this->addTallies();
    this->applyTransportTallies();
    double const tallyDt = this->parameters_.postProcess.enabled? this->parameters_.postProcess.transportTime : fullDt;
    for(std::size_t i = 0; i < Ncells; ++i)
    {
        this->Erad_time_avg_[i] /= (tallyDt * this->grid.GetVolume(i));
        if((this->parameters_.withEgTimeAvg ||
            this->parameters_.withCompton) &&
            this->parameters_.withMultigroupOpacity)
        {
            double norm = tallyDt * this->grid.GetVolume(i);
            for(std::size_t g = 0; g < NumGroups; ++g)
            {
                this->Eg_time_avg_[i][g] /= norm;
            }
        }
    }

    // Post-processing is a diagnostic transport pass.  It must not feed
    // packet absorption, Compton residuals, or hydro synchronization back
    // into the snapshot that supplied the source.
    if(this->parameters_.postProcess.enabled)
    {
        return;
    }

    if(not this->parameters_.noHydroFeedback)
    {
        if(this->parameters_.diffusionPressureGradient and this->parameters_.withHydro)
        {
            if constexpr(radiation_imc_detail::has_member_momentum<ExtensivesT>::value)
            {
#ifdef STORM_WITH_MPI
                STORM::MPI_exchange_data(this->grid, this->Erad_time_avg_, true);
#endif
            }
        }

        if(this->parameters_.withDDMC)
        {
            this->applyDDMCMomentumFeedback(fullDt);
        }

        for(std::size_t i = 0; i < Ncells; ++i)
        {
            this->throwIfNegativeInternalEnergy(i, "postStep");
            if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value && radiation_imc_detail::has_member_momentum<ExtensivesT>::value)
            {
                if(this->parameters_.withHydro)
                {
                    if(this->parameters_.diffusionPressureGradient)
                    {
                        PointT const radiationEnergyGradient =
                            radiation_pressure_gradient_detail::
                                reconstructRadiationEnergyGradient<PointT>(
                                    this->grid, this->Erad_time_avg_, i);
                        this->extensives_[i].momentum +=
                            radiationEnergyGradient *
                            (-fullDt * this->grid.GetVolume(i) / 3.0);
                    }
                }
            }
            this->synchronizeMaterialCell(i);
        }
    }

    for(std::size_t i = 0; i < Ncells; ++i)
    {
        radiation_imc_detail::clearRadiationEnergyIfPresent(this->extensives_[i]);
        radiation_imc_detail::clearGroupEnergyIfPresent(this->extensives_[i]);
    }
    if(includeDeviceCensus)
    {
        std::vector<double> censusRadiationEnergy;
        std::vector<double> censusGroupRadiationEnergy;
        if(not this->copyCensusTallies(censusRadiationEnergy, censusGroupRadiationEnergy))
        {
            throw StormError("Device census post-step requested without device census tallies");
        }
        if(censusRadiationEnergy.size() != Ncells)
        {
            throw StormError("Device census radiation-energy tally size mismatch");
        }
        for(std::size_t i = 0; i < Ncells; ++i)
        {
            this->addCensusEnergyToExtensive(i, censusRadiationEnergy[i]);
            if(this->parameters_.withMultigroupOpacity and censusGroupRadiationEnergy.size() == Ncells * NumGroups)
            {
                const std::size_t offset = i * NumGroups;
                for(std::size_t group = 0; group < NumGroups; ++group)
                {
                    this->addCensusGroupEnergyToExtensive(i, group, censusGroupRadiationEnergy[offset + group]);
                }
            }
        }
    }
    for(const MCParticle &particle : particles)
    {
        this->addCensusEnergyToExtensive(particle.cellIndex, particle.weight);
        if(this->parameters_.withMultigroupOpacity)
        {
            if(this->parameters_.withCompton)
            {
                // The Compton correction works with comoving group energies.
                double const dopplerShift = this->comptonComovingDoppler(particle);
                std::size_t const g = this->comptonComovingGroup(particle, dopplerShift);
                this->addCensusGroupEnergyToExtensive(particle.cellIndex, g, particle.weight * dopplerShift);
            }
            else
            {
                std::size_t g = this->opacity_->findGroup(particle.frequency, this->energyBoundaries_);
                this->addCensusGroupEnergyToExtensive(particle.cellIndex, g, particle.weight);
            }
        }
    }

    if(this->parameters_.withCompton)
    {
        // Thinned mode: settle the energy ledgers photon-neutrally first (plan 2c).
        this->settleThinnedLedgers(particles);
        this->applyComptonEndOfStepCorrection(fullDt);
        std::vector<MCParticle> &mutableParticles = const_cast<std::vector<MCParticle> &>(particles);
        this->reconcileComptonParticles(mutableParticles);
        this->endThinnedStep(fullDt);
        if(not this->parameters_.noHydroFeedback)
        {
            for(std::size_t i = 0; i < Ncells; ++i)
            {
                this->synchronizeMaterialCell(i);
            }
        }
    }

    for(std::size_t i = 0; i < Ncells; ++i)
    {
        const double mass = this->extensives_[i].mass;
        const double radiationPerMass = (mass > 0.0)? radiation_imc_detail::radiationEnergyIfPresent(this->extensives_[i]) / mass : 0.0;
        radiation_imc_detail::setCellRadiationEnergyIfPresent(this->cells_[i], radiationPerMass);
        if constexpr(radiation_imc_detail::has_member_group_energy_mutable<CellT>::value)
        {
            for(std::size_t g = 0; g < NumGroups; ++g)
            {
                double groupVal = (mass > 0.0 && radiation_imc_detail::has_member_group_energy_mutable<ExtensivesT>::value)
                    ? this->traits_.extensiveGroupEnergy(this->extensives_[i], g) / mass
                    : 0.0;
                radiation_imc_detail::setCellGroupEnergyIfPresent(this->cells_[i], g, groupVal);
            }
        }
    }
}

STORM_RADIATION_IMC_TEMPLATE
std::string STORM_RADIATION_IMC::getAccelerationDebugInfo(std::size_t cellIndex, double frequency) const
{
    if(cellIndex >= this->ddmcCellData_.size())
    {
        return std::string();
    }
    DDMCCellData const &data = this->ddmcCellData_[cellIndex];
    double internalRate = 0.0;
    double internalConductance = 0.0;
    double boundaryRate = 0.0;
    double ddmcChannelRate = 0.0;
    double transportChannelRate = 0.0;
    std::size_t mixedFaces = 0;
    for(DDMCFaceLeak const &face : data.faceLeaks)
    {
        internalRate += face.internalRate;
        internalConductance += face.conductance;
        boundaryRate += face.boundaryRate;
        ddmcChannelRate += face.ddmcRate;
        transportChannelRate += face.transportRate;
        if(face.ddmcRate > 0.0 && face.transportRate > 0.0)
        {
            ++mixedFaces;
        }
    }
    std::ostringstream out;
    out << std::setprecision(17)
        << "eligible=" << (data.eligible ? 1 : 0)
        << " boundary_excluded=" << (data.boundaryExcluded ? 1 : 0)
        << " rigid_boundary_faces=" << data.rigidBoundaryFaceCount
        << " unsupported_boundary_faces=" << data.unsupportedBoundaryFaceCount
        << " first_unsupported_boundary_face=" << data.firstUnsupportedBoundaryFace
        << " group_cutoff=" << data.groupCutoff
        << " sigmaT=" << data.sigmaT
        << " sigmaA=" << data.sigmaA
        << " sigmaEnergyAbs=" << data.sigmaEnergyAbs
        << " sigmaDiffusion=" << data.sigmaDiffusion
        << " sigmaParticleGate=" << data.sigmaParticleGate
        << " sigmaGroupExit=" << data.sigmaGroupExit
        << " gamma=" << data.gamma
        << " D=" << data.diffusionCoefficient
        << " leak_rate=" << data.totalLeakRate
        << " faces=" << data.faceLeaks.size()
        << " frequency=" << frequency
        << " ddmc_eligible=" << (data.eligible ? 1 : 0)
        << " ddmc_boundary_excluded=" << (data.boundaryExcluded ? 1 : 0)
        << " ddmc_rigid_boundary_faces=" << data.rigidBoundaryFaceCount
        << " ddmc_unsupported_boundary_faces=" << data.unsupportedBoundaryFaceCount
        << " ddmc_first_unsupported_boundary_face=" << data.firstUnsupportedBoundaryFace
        << " ddmc_group_cutoff=" << data.groupCutoff
        << " ddmc_sigmaT=" << data.sigmaT
        << " ddmc_sigmaA=" << data.sigmaA
        << " ddmc_sigmaEnergyAbs=" << data.sigmaEnergyAbs
        << " ddmc_sigmaDiffusion=" << data.sigmaDiffusion
        << " ddmc_sigmaParticleGate=" << data.sigmaParticleGate
        << " ddmc_sigmaGroupExit=" << data.sigmaGroupExit
        << " ddmc_gamma=" << data.gamma
        << " ddmc_D=" << data.diffusionCoefficient
        << " ddmc_total_leak_rate=" << data.totalLeakRate
        << " ddmc_face_count=" << data.faceLeaks.size()
        << " ddmc_internal_leak_rate_sum=" << internalRate
        << " ddmc_internal_conductance_sum=" << internalConductance
        << " ddmc_boundary_rate_sum=" << boundaryRate
        << " ddmc_channel_rate_sum=" << ddmcChannelRate
        << " ddmc_transport_channel_rate_sum=" << transportChannelRate
        << " ddmc_mixed_face_count=" << mixedFaces
        << " ddmc_resident_leaks=" << this->ddmcDiagnostics_.residentLeakCount
        << " ddmc_transport_leaks=" << this->ddmcDiagnostics_.transportLeakCount
        << " ddmc_remote_resident_leaks=" << this->ddmcDiagnostics_.remoteResidentLeakCount
        << " ddmc_mpi_face_flux_reductions=" << this->ddmcDiagnostics_.mpiFaceFluxReductionCount
        << " ddmc_leak_invalid_geometry=" << this->ddmcDiagnostics_.leakInvalidGeometryCount
        << " ddmc_leak_reciprocity_max=" << this->ddmcDiagnostics_.leakReciprocityResidualMax
        << " ddmc_interface_incident=" << this->ddmcDiagnostics_.interfaceIncidentCount
        << " ddmc_interface_admitted=" << this->ddmcDiagnostics_.interfaceAdmittedCount
        << " ddmc_interface_reflected=" << this->ddmcDiagnostics_.interfaceReflectedCount
        << " ddmc_interface_gu_applied=" << this->ddmcDiagnostics_.interfaceGuAppliedCount
        << " ddmc_interface_gu_fallback=" << this->ddmcDiagnostics_.interfaceGuFallbackCount
        << " ddmc_interface_bypass=" << this->ddmcDiagnostics_.interfaceBypassCount
        << " ddmc_interface_split_packets=" << this->ddmcDiagnostics_.interfaceSplitPacketCount
        << " ddmc_interface_min_mu=" << this->ddmcDiagnostics_.interfaceMinimumMu
        << " ddmc_interface_max_gu=" << this->ddmcDiagnostics_.movingInterfaceMaxFactor
        << " ddmc_interface_flux_tallies=" << this->ddmcDiagnostics_.interfaceFluxTallyCount
        << " ddmc_leak_reciprocity_checks=" << this->ddmcDiagnostics_.leakReciprocityCheckCount;
    return out.str();
}

// The observer: a packet that crosses it, and one that leaves the box
STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::recordObserverCrossing(const MCParticle &particle, const PointT &crossingPoint)
{
    if(not this->observer_)
    {
        return;
    }
    ObserverCrossingRecord<PointT> record;
    record.crossingPoint = crossingPoint;
    record.direction = particle.velocity;
    record.weight = particle.weight;
    record.frequency = particle.frequency;
    record.sourceCellID = particle.sourceCellID;
    record.initialWeight = particle.initialWeight;
    record.steps = static_cast<std::size_t>(particle.steps);
    record.splitFactor = static_cast<double>(particle.splitFactor);
    record.compressionConverted = particle.radiationState.has(
        RadiationTransportState<PointT>::CompressionConverted);
    record.birthGroup = particle.birthGroup;
    record.provenance0 = particle.provenance0;
    record.provenance1 = particle.provenance1;
#ifdef MONTECARLO_POLARIZATION
    if(this->polarizationEnabled())
    {
        record.stokesQ = particle.stokesQ;
        record.stokesU = particle.stokesU;
        record.polarizationBasis = particle.polarizationInitialized
            ? polarization::projectBasisToDirection(
                particle.polarizationBasis, particle.velocity)
            : polarization::choosePerpendicularBasis(particle.velocity);
        record.polarizationInitialized = true;
        polarization::clampLinearPolarization(record.stokesQ, record.stokesU);
    }
#endif
    this->observer_->recordCrossing(record);
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::onBoundaryResult(const MCParticle &particle, ParticleStatus status, bool escaped)
{
    if(escaped and status == ParticleStatus::REMOVE and this->observer_)
    {
        this->observer_->addBoxEscapeEnergy(particle.weight);
    }
}

} // namespace STORM

#endif // STORM_RADIATION_IMC_TRANSPORT_HPP
