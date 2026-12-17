// RadiationIMC's member functions for source particles (declared in RadiationIMC.hpp)
#ifndef STORM_RADIATION_IMC_SOURCES_HPP
#define STORM_RADIATION_IMC_SOURCES_HPP

#include "../RadiationIMC.hpp"

namespace STORM {

STORM_RADIATION_IMC_TEMPLATE
source::SampleViews<PointT> STORM_RADIATION_IMC::hostSampleViews() const
{
    source::SampleViews<PointT> views;
    const auto &gridData = this->gridData;
    views.tetOffsets = gridData.tetOffsets.empty()
        ? nullptr : gridData.tetOffsets.data();
    views.tetCumVolumes = gridData.tetCumVolumes.empty()
        ? nullptr : gridData.tetCumVolumes.data();
    views.tetTris = gridData.tetTris.empty()
        ? nullptr : gridData.tetTris.data();
    views.vertices = gridData.vertices.empty()
        ? nullptr : gridData.vertices.data();
    views.cellCenters = gridData.cellCenters.empty()
        ? nullptr : gridData.cellCenters.data();
    views.thermalEmissionCdf = this->thermalEmissionCdf_.empty()
        ? nullptr : this->thermalEmissionCdf_.data();
    views.energyBoundaries = this->energyBoundaries_.data();
    views.cellVelocities = this->transportCellVelocities_.empty()
        ? nullptr : this->transportCellVelocities_.data();
    views.cellCount = this->grid.GetPointNo();
    views.groupCount = this->parameters_.withMultigroupOpacity
        ? NumGroups : 0;
    views.thermalKT = this->thermalKT_.data();
    views.thermalFrequencyLaw = this->opacity_->GetPortableThermalFrequencyLaw();
    views.speedOfLight = this->lightSpeed();
    views.invClight2 = this->inverseLightSpeedSquared();
    views.sampleFrequency =
        (this->parameters_.withMultigroupOpacity &&
         this->thermalEmissionCdf_.size() ==
             views.cellCount * (NumGroups + 1))
            ? 1 : 0;
    views.applyLabFrame = 0;
    if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
    {
        if((this->parameters_.withHydro && !this->parameters_.MMC &&
            !this->parameters_.staticScatterers) ||
           (this->parameters_.postProcess.enabled &&
            this->parameters_.postProcess.useCellVelocities))
        {
            views.applyLabFrame = 1;
        }
    }
    return views;
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::assignPlanRngKeys(source::Plan &plan)
{
    source::AssignEntryRngKeys(plan, this->particleRngSeed_);
}

// The cell loses exactly the lab four-momentum its packets carry.  Each
// packet has a fixed comoving energy w', so E_lab - v.P_lab = w'/gamma
// for every packet whatever its direction: the internal-energy debit is
// the deterministic sum of w'/gamma, and only the bulk momentum (and with
// it the total energy) fluctuates, by the recoil the packets really
// impart.  This mirrors the absorption tallies in IMCTransportProcess.
// entryFourMomentum holds (energy, px, py, pz) per plan entry.
STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::debitPlanEmission(source::Plan &plan, const std::vector<double> &entryFourMomentum)
{
    plan.emittedEnergy = 0.0;
    bool const coupleMomentum = [&]()
    {
        if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
        {
            return this->parameters_.withHydro &&
                !this->parameters_.staticScatterers &&
                !this->parameters_.diffusionPressureGradient;
        }
        return false;
    }();
    std::size_t entry = 0;
    const std::size_t entryCount = plan.entryCount();
    while(entry < entryCount)
    {
        // A cell's entries are contiguous: sum them in entry order and
        // debit the cell once.
        const std::size_t cellIndex = plan.entryCell[entry];
        double energy = 0.0;
        PointT momentum{};
        for(; entry < entryCount && plan.entryCell[entry] == cellIndex; ++entry)
        {
            energy += entryFourMomentum[4 * entry];
            momentum += PointT(entryFourMomentum[4 * entry + 1], entryFourMomentum[4 * entry + 2], entryFourMomentum[4 * entry + 3]);
        }
        plan.emittedEnergy += energy;
        if(!this->parameters_.noHydroFeedback)
        {
            this->applyMaterialExchange(cellIndex, -energy, coupleMomentum ? -1.0 * momentum : PointT{});
        }
    }
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::emitPlanToHost(source::Plan &plan, std::vector<MCParticle> &newParticles, double fullDt)
{
    if(plan.totalPhotons == 0)
    {
        return;
    }
    this->assignPlanRngKeys(plan);
    source::SampleViews<PointT> views = this->hostSampleViews();
    views.fullDt = fullDt;
    views.clampLabFrequency = plan.clampLabFrequency ? 1 : 0;
    const std::size_t firstSlot = newParticles.size();
    const std::size_t entryCount = plan.entryCount();
    newParticles.resize(firstSlot + plan.totalPhotons);
    for(std::size_t slot = 0; slot < plan.totalPhotons; ++slot)
    {
        const std::size_t entry = source::EntryFromPhotonSlot(plan.entryOffsets.data(), entryCount, slot);
        const std::size_t cellIndex = plan.entryCell[entry];
        const std::uint64_t rngKey = source::PhotonRngKey(plan.entryRngKey[entry], slot - plan.entryOffsets[entry]);
        MCParticle &particle = newParticles[firstSlot + slot];
        source::EmitSourcePacket(views, cellIndex, rngKey, plan.energyPerPhoton[entry],
                                 plan.fixedFrequencies ? &plan.fixedFrequency[entry] : nullptr, particle);
        particle.cellID = radiation_imc_detail::cellID(this->cells_[cellIndex]);
        particle.sourceCellID = particle.cellID;
        particle.id = std::numeric_limits<std::size_t>::max();
        particle.steps = 0;
        particle.compressionClock = 0.0;
        particle.radiationState.set(
            RadiationTransportState<PointT>::CompressionConverted, false);
#ifdef MONTECARLO_POLARIZATION
        if(this->polarizationEnabled())
        {
            polarization::resetUnpolarized<PointT>(particle);
        }
#endif
        particle.birthGroup = provenance::kUnknownGroup;
        particle.provenance0 = 0;
        particle.provenance1 = 0;
        if(this->parameters_.postProcess.enabled && this->parameters_.withMultigroupOpacity)
        {
            // Completed birth (shared emitter: volume, physical spectrum).
            std::size_t const birthGroup =
                this->opacity_->findGroup(particle.frequency, this->energyBoundaries_);
            std::size_t const kind = GroupSamplingDiagnostics::birthKind(false, false);
            ++this->lastGroupSamplingDiagnostics_.birthCount[kind][birthGroup];
            this->lastGroupSamplingDiagnostics_.birthEnergy[kind][birthGroup] += particle.weight;
            particle.birthGroup = static_cast<std::uint8_t>(birthGroup);
            particle.provenance0 = provenance::birthBits(static_cast<unsigned>(kind), false);
            if(this->postProcessProvenanceEnabled())
            {
                auto &d = this->lastGroupSamplingDiagnostics_;
                ++d.birthWeightHistogram[kind][GroupSamplingDiagnostics::birthWeightBin(particle.weight)];
                d.birthWeightMax[kind] = std::max(d.birthWeightMax[kind], particle.weight);
            }
        }
    }
    std::vector<double> entryFourMomentum(4 * entryCount, 0.0);
    for(std::size_t entry = 0; entry < entryCount; ++entry)
    {
        double energy = 0.0;
        PointT momentum{};
        for(std::size_t slot = plan.entryOffsets[entry]; slot < plan.entryOffsets[entry + 1]; ++slot)
        {
            const MCParticle &particle = newParticles[firstSlot + slot];
            source::AddPacketFourMomentum(particle.weight, particle.velocity, views.invClight2, energy, momentum);
        }
        entryFourMomentum[4 * entry] = energy;
        entryFourMomentum[4 * entry + 1] = momentum.x;
        entryFourMomentum[4 * entry + 2] = momentum.y;
        entryFourMomentum[4 * entry + 3] = momentum.z;
    }
    this->debitPlanEmission(plan, entryFourMomentum);
    this->sourceRngStreamCounter_ = plan.rngStreamBase + plan.totalPhotons;
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::emitPlanToDevice(wave::WaveSourceContext<PointT> &context, source::Plan &plan)
{
    this->assignPlanRngKeys(plan);
    context.plan = &plan;
    context.particleRngSeed = this->particleRngSeed_;
    context.creationRank = this->CreationRank();
    const source::SampleViews<PointT> views = this->hostSampleViews();
    context.sampleFrequency = views.sampleFrequency;
    context.applyLabFrame = views.applyLabFrame;
    context.speedOfLight = views.speedOfLight;
    context.invClight2 = views.invClight2;
    wave::EmitWaveSources(context);
    this->debitPlanEmission(plan, context.emittedFourMomentum);
    this->sourceRngStreamCounter_ = plan.rngStreamBase + plan.totalPhotons;
}

STORM_RADIATION_IMC_TEMPLATE
auto STORM_RADIATION_IMC::generateSingleParticle(std::size_t cellIndex, const CellT &cell) -> MCParticle
{
    return generateSingleParticle(cellIndex, cell, nullptr);
}

STORM_RADIATION_IMC_TEMPLATE
auto STORM_RADIATION_IMC::generateParticles(double fullDt) -> std::vector<MCParticle>
{
    return this->generateParticles(fullDt, true);
}

STORM_RADIATION_IMC_TEMPLATE
auto STORM_RADIATION_IMC::generateParticles(double fullDt, bool materializeHost) -> std::vector<MCParticle>
{
    // Every emission path below (Compton, shared emitter, per-packet loop)
    // fills this generation's diagnostics.
    this->lastGroupSamplingDiagnostics_ = GroupSamplingDiagnostics{};

    if(this->parameters_.withCompton)
    {
        if(this->postProcessExternalSourceMode_)
        {
            throw StormError("External fixed-flux post-process sources do not support Compton yet");
        }
        // Compton only decides what to emit; packets and the material
        // debit come from the same emitter as thermal emission.
        std::vector<MCParticle> comptonParticles;
        source::Plan &plan = this->lastSourcePlan_;
        plan.reset(this->sourceRngStreamCounter_);
        plan.emissionCall = this->sourceEmissionCall_++;
        this->buildComptonSourcePlan(plan);
        if(materializeHost)
        {
            this->emitPlanToHost(plan, comptonParticles, fullDt);
        }
        return comptonParticles;
    }
    std::vector<MCParticle> newParticles;
    const std::size_t Ncells = this->grid.GetPointNo();

    std::vector<std::size_t> externalSourceOffsets(Ncells + 1, 0);
    std::vector<std::size_t> externalSourceIndices;
    if(this->postProcessExternalSourceMode_)
    {
        if(this->postProcessExternalSourceLocalCellIndices_.size() != this->postProcessExternalSources_.size())
        {
            throw StormError("External source-to-cell map has inconsistent size");
        }
        for(std::size_t sourceIndex = 0;
            sourceIndex < this->postProcessExternalSources_.size();
            ++sourceIndex)
        {
            PostProcessExternalSource const &source =
                this->postProcessExternalSources_[sourceIndex];
            std::size_t const cellIndex =
                this->postProcessExternalSourceLocalCellIndices_[sourceIndex];
            if(source.luminosity > 0.0 && cellIndex < Ncells)
            {
                ++externalSourceOffsets[cellIndex + 1];
            }
        }
        for(std::size_t i = 1; i < externalSourceOffsets.size(); ++i)
        {
            externalSourceOffsets[i] += externalSourceOffsets[i - 1];
        }
        externalSourceIndices.resize(externalSourceOffsets.back());
        std::vector<std::size_t> cursor = externalSourceOffsets;
        for(std::size_t sourceIndex = 0; sourceIndex < this->postProcessExternalSources_.size(); ++sourceIndex)
        {
            PostProcessExternalSource const &source = this->postProcessExternalSources_[sourceIndex];
            std::size_t const cellIndex = this->postProcessExternalSourceLocalCellIndices_[sourceIndex];
            if(source.luminosity > 0.0 && cellIndex < Ncells)
            {
                externalSourceIndices[cursor[cellIndex]++] = sourceIndex;
            }
        }
    }

    std::vector<double> energyToCreateVec(Ncells);
    // Post-process volume emission per cell (already divided by the
    // subsample fraction for included cells; zero otherwise).
    std::vector<double> volumeEnergyVec;
    bool const volumeEmission = this->postProcessExternalSourceMode_ &&
                                this->postProcessVolumeEmission_;
    if(volumeEmission)
    {
        if(this->postProcessVolumeEmissionMask_.size() != Ncells)
        {
            throw StormError("Post-process volume emission mask does not match the cell count");
        }
        volumeEnergyVec.assign(Ncells, 0.0);
        if(!this->postProcessVolumeEmissionScale_.empty() &&
           this->postProcessVolumeEmissionScale_.size() != Ncells)
        {
            throw StormError("Post-process volume emission scale does not match the cell count");
        }
    }
    this->lastVolumeEmissionEnergy_ = 0.0;
    this->lastVolumeEmissionCells_ = 0;
    this->lastVolumeEmissionSelectedCells_ = 0;
    auto subsampleIncludes = [&](std::size_t cellId) -> bool
    {
        double const fraction = this->postProcessVolumeEmissionSubsample_;
        if(fraction >= 1.0)
        {
            return true;
        }
        // splitmix64 of (seed, cellID): the same cell set on every rank
        // that holds the cell, and a fresh set per generation.
        std::uint64_t z = this->postProcessVolumeEmissionSeed_ + 0x9E3779B97F4A7C15ull * (static_cast<std::uint64_t>(cellId) + 1ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        double const u = static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
        return u < fraction;
    };
    double localTotalEnergy = 0.0;
    for(std::size_t i = 0; i < Ncells; ++i)
    {
        CellT &cell = this->cells_[i];
        if(this->postProcessExternalSourceMode_)
        {
            energyToCreateVec[i] = 0.0;
            for(std::size_t offset = externalSourceOffsets[i];
                offset < externalSourceOffsets[i + 1]; ++offset)
            {
                energyToCreateVec[i] +=
                    this->postProcessExternalSources_[
                        externalSourceIndices[offset]].luminosity * fullDt;
            }
            if(volumeEmission && this->postProcessVolumeEmissionMask_[i] != 0)
            {
                // Thermal emission at the snapshot temperature with Fleck
                // factor 1: the instantaneous emissivity of a frozen state.
                // Only the groups outside their own thermalization surface
                // are emitted from this cell (the others cannot escape). The
                // emission opacity is the Planck-weighted sum of the *transport*
                // group opacities over those groups, so emission and absorption
                // use the same (scaled) opacities and a cell in radiative
                // equilibrium is energy neutral. The table's own Planck mean
                // (planckOpacities_) is only used in the grey case.
                double emissionOpacity = this->planckOpacities_[i];
                if(this->parameters_.withMultigroupOpacity)
                {
                    auto const cumulative = this->opacity_->GetCumulativeOpacity(cell, this->energyBoundaries_);
                    std::uint16_t bits = static_cast<std::uint16_t>((1u << NumGroups) - 1u);
                    if(this->postProcessGroupFleck_ && i < this->postProcessGroupOutsideBits_.size())
                    {
                        bits = this->postProcessGroupOutsideBits_[i];
                    }
                    emissionOpacity = 0.0;
                    for(std::size_t g = 0; g < NumGroups; ++g)
                    {
                        if((bits >> g) & 1u)
                        {
                            double const lower = g == 0 ? 0.0 : cumulative[g - 1];
                            double const weight = cumulative[g] - lower;
                            if(weight > 0.0 && std::isfinite(weight))
                            {
                                emissionOpacity += weight;
                            }
                        }
                    }
                }
                double const volumeEnergy = source::CellEmissionEnergy(
                    1.0,
                    this->grid.GetVolume(i),
                    cell.temperature,
                    emissionOpacity,
                    fullDt,
                    units::arad,
                    this->lightSpeed()) *
                    (this->postProcessVolumeEmissionScale_.empty()
                        ? 1.0 : this->postProcessVolumeEmissionScale_[i]);
                if(volumeEnergy > 0.0 && std::isfinite(volumeEnergy))
                {
                    ++this->lastVolumeEmissionCells_;
                    this->lastVolumeEmissionEnergy_ += volumeEnergy;
                    if(subsampleIncludes(radiation_imc_detail::cellID(cell)))
                    {
                        ++this->lastVolumeEmissionSelectedCells_;
                        volumeEnergyVec[i] = volumeEnergy / this->postProcessVolumeEmissionSubsample_;
                        energyToCreateVec[i] += volumeEnergyVec[i];
                    }
                }
            }
        }
        else
        {
            energyToCreateVec[i] = source::CellEmissionEnergy(
                this->factorFleck_[i],
                this->grid.GetVolume(i),
                cell.temperature,
                this->planckOpacities_[i],
                fullDt,
                units::arad,
                this->lightSpeed());
        }
        localTotalEnergy += energyToCreateVec[i];
    }

    double globalTotalEnergy = localTotalEnergy;
    std::size_t globalTotalCells = Ncells;
    std::size_t globalSourceCells = static_cast<std::size_t>(std::count_if(
        energyToCreateVec.begin(), energyToCreateVec.end(),
            [](double energy)
            {
                return energy > 0.0;
            }));
#ifdef STORM_WITH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &globalTotalEnergy, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &globalTotalCells, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &globalSourceCells, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
#endif
    // Most packets the weight bounds below may split one cell into: 1e7
    // shared among the emitting cells, but at least 1e4 per cell, so a few
    // very energetic cells cannot create tens of millions of packets. A
    // capped cell keeps its energy in fewer, heavier packets.
    double const maxPhotonsPerWeightBoundedCell = std::max(
        1.0e7 / static_cast<double>(std::max<std::size_t>(1, globalSourceCells)), 1.0e4);

    std::size_t const budgetCells = this->postProcessExternalSourceMode_
        ? globalSourceCells : globalTotalCells;
    if(this->parameters_.newPhotonsPerCell >
            std::numeric_limits<std::size_t>::max() / 10 ||
        (this->parameters_.newPhotonsPerCell > 0 &&
        budgetCells > std::numeric_limits<std::size_t>::max() /
            (10 * this->parameters_.newPhotonsPerCell)))
    {
        throw StormError("External source particle budget overflow");
    }
    std::size_t totalParticles = budgetCells * this->parameters_.newPhotonsPerCell * 10;
    std::vector<std::size_t> nPhotonsVec(Ncells);
    for(std::size_t i = 0; i < Ncells; ++i)
    {
        std::size_t const baseMin = this->parameters_.emissionFloorPhotonsPerCell > 0
                ? this->parameters_.emissionFloorPhotonsPerCell
                : this->parameters_.newPhotonsPerCell;
        // With explicit volume emission the thick cells hold nearly all the
        // energy but none of the escaping light, so the burn-in explores
        // every cell with the same packet count and leaves importance to the
        // learned allocation.
        std::size_t const baseMax = (this->postProcessVolumeEmission_ && this->postProcessVolumeEmissionExactBase_)
                ? std::max<std::size_t>(baseMin, this->parameters_.newPhotonsPerCell)
                : this->parameters_.newPhotonsPerCell * 20;
        nPhotonsVec[i] = source::PhotonCount(energyToCreateVec[i], globalTotalEnergy, totalParticles, baseMin, baseMax);
    }

    if(this->sourceEmissionControlEnabled_)
    {
        double scoreSum = 0.0;
        if(std::isfinite(this->adaptiveSourceGlobalScoreSum_))
        {
            scoreSum = this->adaptiveSourceGlobalScoreSum_;
        }
        else
        {
            for(std::pair<std::size_t const, double> const &kv : this->adaptiveSourceScores_)
            {
                if(std::isfinite(kv.second) && kv.second > 0.0)
                {
                    scoreSum += std::pow(
                        kv.second, this->adaptiveSourceScorePower_);
                }
            }
        }

        std::size_t const basePhotons = this->parameters_.newPhotonsPerCell * this->sourceEmissionBaseMultiplier_;
        std::size_t const maxPhotons = static_cast<std::size_t>(std::ceil(static_cast<double>(std::max<std::size_t>(1, this->parameters_.newPhotonsPerCell))
            * this->adaptiveSourceMaxFactor_ * this->adaptiveSourceObserverBudgetMultiplier_));
        for(std::size_t i = 0; i < Ncells; ++i)
        {
            // A cell without emission energy never gets packets, whatever the
            // uniform base says. In fixed-flux post-processing this is every
            // cell without a source face, and emitting from it would throw.
            if(!(energyToCreateVec[i] > 0.0))
            {
                nPhotonsVec[i] = 0;
                continue;
            }
            std::size_t cellId = radiation_imc_detail::cellID(this->cells_[i]);
            auto const it = this->adaptiveSourceScores_.find(cellId);
            bool const learned = this->adaptiveSourceScoresEnabled_ and it != this->adaptiveSourceScores_.end() and std::isfinite(it->second) and it->second > 0.0;

            std::size_t photons = this->sourceEmissionIncludeUniformBase_ ? basePhotons : 0;
            if(this->sourceEmissionUseLearnedScores_ and learned)
            {
                std::size_t learnedPhotons = this->parameters_.newPhotonsPerCell * this->sourceEmissionLearnedBoostFactor_;
                if(scoreSum > 0.0 && this->sourceEmissionLearnedExtraBudget_ > 0)
                {
                    learnedPhotons += static_cast<std::size_t>(std::ceil(
                        this->adaptiveSourceStrength_ * static_cast<double>(this->sourceEmissionLearnedExtraBudget_)
                        * std::pow(it->second, this->adaptiveSourceScorePower_) / scoreSum));
                }
                std::size_t const minLearned = static_cast<std::size_t>(std::ceil(
                    static_cast<double>(std::max<std::size_t>(1, this->parameters_.newPhotonsPerCell))
                    * this->adaptiveSourceLearnedMinFactor_));
                learnedPhotons = std::max(learnedPhotons, minLearned);
                if(this->adaptiveSourceLearnedMinPhotons_ > 0)
                {
                    learnedPhotons = std::max(learnedPhotons, this->adaptiveSourceLearnedMinPhotons_);
                }
                if(this->adaptiveSourceLearnedMaxPhotons_ > 0)
                {
                    learnedPhotons = std::min(learnedPhotons, this->adaptiveSourceLearnedMaxPhotons_);
                }
                photons = std::max(photons, learnedPhotons);
            }
            nPhotonsVec[i] = std::min(photons, std::max<std::size_t>(1, maxPhotons));
        }
    }

    std::size_t weightCappedCells = 0;
    std::size_t weightCapExtraPhotons = 0;
    // Exploration-fallback cells, for the provenance birth class only.
    bool const markExploration = this->postProcessProvenanceEnabled();
    if(markExploration)
    {
        this->postProcessExplorationCell_.assign(Ncells, 0);
    }
    else
    {
        this->postProcessExplorationCell_.clear();
    }
    if(this->postProcessExternalSourceMode_)
    {
        for(std::size_t i = 0; i < Ncells; ++i)
        {
            if(energyToCreateVec[i] > 0.0 && nPhotonsVec[i] > 0 &&
                this->postProcessLearnedMaxWeight_ > 0.0)
            {
                // An allocated cell that emits far more than the escaping
                // luminosity but gets few packets (rare escapes leave its
                // learned variance small) would send packets carrying a
                // large fraction of a generation's escaping energy; bound
                // them like exploration packets.
                double const wanted = std::ceil(energyToCreateVec[i] / this->postProcessLearnedMaxWeight_);
                if(std::isfinite(wanted) && wanted > static_cast<double>(nPhotonsVec[i]))
                {
                    std::size_t const raised = static_cast<std::size_t>(
                        std::min(wanted, maxPhotonsPerWeightBoundedCell));
                    if(raised > nPhotonsVec[i])
                    {
                        ++weightCappedCells;
                        weightCapExtraPhotons += raised - nPhotonsVec[i];
                        nPhotonsVec[i] = raised;
                    }
                }
            }
            if(energyToCreateVec[i] > 0.0 && nPhotonsVec[i] == 0)
            {
                // Every emitting cell keeps at least one packet: face cells so
                // the injected flux is conserved, volume cells as an
                // exploration floor so a cell the burn-in never saw escape can
                // still enter the learned set. Deep packets are absorbed within
                // a mean free path, so the floor is cheap. A thick cell holds
                // far more energy than the whole escaping luminosity, so its
                // exploration is split into packets of bounded weight; one
                // rare escape then moves the tally by a bounded amount instead
                // of swamping the generation.
                std::size_t exploration = 1;
                if(this->postProcessExplorationMaxWeight_ > 0.0)
                {
                    double const wanted = std::ceil(energyToCreateVec[i] / this->postProcessExplorationMaxWeight_);
                    if(std::isfinite(wanted) && wanted > 1.0)
                        exploration = static_cast<std::size_t>(
                            std::min(wanted, maxPhotonsPerWeightBoundedCell));
                }
                nPhotonsVec[i] = exploration;
                if(markExploration)
                {
                    this->postProcessExplorationCell_[i] = 1;
                }
            }
        }
    }
    this->lastSourcePhotonsPerCell_ = nPhotonsVec;
    this->lastSourceAllocationSummary_ = SourceAllocationSummary{};
    this->lastSourceAllocationSummary_.weightCappedCells = weightCappedCells;
    this->lastSourceAllocationSummary_.weightCapExtraPhotons = weightCapExtraPhotons;
    this->lastSourceAllocationSummary_.adaptiveEnabled =
        this->sourceEmissionControlEnabled_ && this->sourceEmissionUseLearnedScores_ && this->adaptiveSourceScoresEnabled_;
    std::vector<double> adaptiveScores;
    adaptiveScores.reserve(this->adaptiveSourceScores_.size());
    for(std::pair<std::size_t const, double> const &entry : this->adaptiveSourceScores_)
    {
        if(entry.second > 0.0 && std::isfinite(entry.second))
        {
            adaptiveScores.push_back(entry.second);
        }
    }
    if(!adaptiveScores.empty())
    {
        std::sort(adaptiveScores.begin(), adaptiveScores.end());
        auto percentile = [&adaptiveScores](double quantile)
        {
            double const position = quantile * static_cast<double>(adaptiveScores.size() - 1);
            std::size_t const lower = static_cast<std::size_t>(position);
            std::size_t const upper = std::min(lower + 1, adaptiveScores.size() - 1);
            double const fraction = position - static_cast<double>(lower);
            return (1.0 - fraction) * adaptiveScores[lower] + fraction * adaptiveScores[upper];
        };
        this->lastSourceAllocationSummary_.adaptiveScoreP05 = percentile(0.05);
        this->lastSourceAllocationSummary_.adaptiveScoreP50 = percentile(0.50);
        this->lastSourceAllocationSummary_.adaptiveScoreP95 = percentile(0.95);
        this->lastSourceAllocationSummary_.adaptiveScoreMax = adaptiveScores.back();
        this->lastSourceAllocationSummary_.adaptiveScoreSpanLow = adaptiveScores.front();
        this->lastSourceAllocationSummary_.adaptiveScoreSpanHigh = adaptiveScores.back();
    }
    this->lastSourceAllocationSummary_.minPhotons = std::numeric_limits<std::size_t>::max();
    this->lastSourceAllocationSummary_.learnedMinPhotons = std::numeric_limits<std::size_t>::max();
    for(std::size_t i = 0; i < Ncells; ++i)
    {
        std::size_t const photons = nPhotonsVec[i];
        if(photons == 0)
        {
            continue;
        }
        ++this->lastSourceAllocationSummary_.sourceCells;
        this->lastSourceAllocationSummary_.totalPhotons += photons;
        this->lastSourceAllocationSummary_.minPhotons = std::min(this->lastSourceAllocationSummary_.minPhotons, photons);
        this->lastSourceAllocationSummary_.maxPhotons = std::max(this->lastSourceAllocationSummary_.maxPhotons, photons);
        if(photons > this->parameters_.newPhotonsPerCell)
        {
            ++this->lastSourceAllocationSummary_.boostedCells;
        }

        std::size_t cellId = radiation_imc_detail::cellID(this->cells_[i]);
        auto const it = this->adaptiveSourceScores_.find(cellId);
        bool const learned = this->adaptiveSourceScoresEnabled_ && it != this->adaptiveSourceScores_.end()
            && std::isfinite(it->second) && it->second > 0.0;
        if(learned)
        {
            ++this->lastSourceAllocationSummary_.learnedCells;
            this->lastSourceAllocationSummary_.learnedPhotons += photons;
            this->lastSourceAllocationSummary_.adaptiveScoreSum += it->second;
            this->lastSourceAllocationSummary_.learnedMinPhotons = std::min(this->lastSourceAllocationSummary_.learnedMinPhotons, photons);
            this->lastSourceAllocationSummary_.learnedMaxPhotons = std::max(this->lastSourceAllocationSummary_.learnedMaxPhotons, photons);
            if(photons >= 1000)
            {
                ++this->lastSourceAllocationSummary_.learnedPhotonsAtLeast1000;
            }
            if(photons >= 2000)
            {
                ++this->lastSourceAllocationSummary_.learnedPhotonsAtLeast2000;
            }
            if(photons > this->parameters_.newPhotonsPerCell)
            {
                ++this->lastSourceAllocationSummary_.learnedBoostedCells;
                this->lastSourceAllocationSummary_.learnedExtraPhotons += photons - this->parameters_.newPhotonsPerCell;
            }
        }
    }
    if(this->lastSourceAllocationSummary_.minPhotons == std::numeric_limits<std::size_t>::max())
    {
        this->lastSourceAllocationSummary_.minPhotons = 0;
    }
    if(this->lastSourceAllocationSummary_.learnedMinPhotons == std::numeric_limits<std::size_t>::max())
    {
        this->lastSourceAllocationSummary_.learnedMinPhotons = 0;
    }

    // Generation batching (this->sourceBatchFlush_, set by preStep): the
    // per-packet loop below hands over whole cells in batches and reserves
    // per batch.
    bool const batching = static_cast<bool>(this->sourceBatchFlush_) &&
                          this->generationBatchMaxPerRank_ > 0;
    if(!batching)
    {
        newParticles.reserve(this->lastSourceAllocationSummary_.totalPhotons);
    }

    source::Plan &plan = this->lastSourcePlan_;
    plan.reset(this->sourceRngStreamCounter_);
    plan.emissionCall = this->sourceEmissionCall_++;
    for(std::size_t i = 0; i < Ncells; ++i)
    {
        // One entry per emitting cell with the comoving packet energy; the
        // frequency is sampled from the cell's thermal spectrum.
        const std::size_t nPhotonsCell = nPhotonsVec[i];
        if(nPhotonsCell > 0)
        {
            plan.addEntry(i, nPhotonsCell,
                energyToCreateVec[i] / static_cast<double>(nPhotonsCell));
        }
    }

    const bool useSharedThermalEmit =
        !batching &&
        !this->parameters_.postProcess.enabled &&
        !this->postProcessExternalSourceMode_ &&
        !this->adaptiveSourceCellGroupScoresEnabled_ &&
        (!this->parameters_.withMultigroupOpacity ||
         this->opacity_->GetPortableThermalFrequencyLaw() != ThermalFrequencyLaw::Unsupported);
    if(useSharedThermalEmit)
    {
        if(materializeHost)
        {
            this->emitPlanToHost(plan, newParticles, fullDt);
        }
        return newParticles;
    }

    // The per-packet sampling below (external sources, learned group
    // sampling) is host-only, but it emits the plan's entries and is
    // debited through them like the shared emitter.
    std::vector<double> legacyFourMomentum(4 * plan.entryCount(), 0.0);
    std::size_t legacyEntry = 0;

    // Generation batching: consecutive cells with about
    // generationBatchMaxPerRank_ packets per batch, each handed to
    // sourceBatchFlush_ (transported to completion) before the next is
    // generated; the last batch is returned. The batch count is the
    // largest over the ranks and every rank flushes that many minus one
    // (some possibly empty), since the transport is collective. The
    // packets are those of the unbatched loop, but split copies made
    // while a batch is transported draw random streams from the same
    // counter, so later batches use different (still unique) streams.
    std::vector<std::size_t> batchCellEnds;
    std::vector<std::size_t> batchSizes;
    if(batching)
    {
        (void) this->CreationRank();
        std::size_t localPlanned = 0;
        for(std::size_t i = 0; i < Ncells; ++i)
        {
            localPlanned += nPhotonsVec[i];
        }
        unsigned long long maxPlanned = static_cast<unsigned long long>(localPlanned);
#ifdef STORM_WITH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &maxPlanned, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
#endif
        unsigned long long const limit = this->generationBatchMaxPerRank_;
        std::size_t const batches = static_cast<std::size_t>(
            std::max<unsigned long long>(1, (maxPlanned + limit - 1) / limit));
        std::size_t cumulative = 0;
        std::size_t batch = 1;
        std::size_t batchStart = 0;
        for(std::size_t i = 0; i < Ncells && batch < batches; ++i)
        {
            // Batch b ends before the first cell at which the packets of
            // the cells before it reach b / batches of the local total.
            while(batch < batches &&
                  static_cast<double>(cumulative) * static_cast<double>(batches) >=
                      static_cast<double>(batch) * static_cast<double>(localPlanned))
            {
                batchCellEnds.push_back(i);
                batchSizes.push_back(cumulative - batchStart);
                batchStart = cumulative;
                ++batch;
            }
            cumulative += nPhotonsVec[i];
        }
        while(batchCellEnds.size() + 1 < batches)
        {
            batchCellEnds.push_back(Ncells);
            batchSizes.push_back(localPlanned - batchStart);
            batchStart = localPlanned;
        }
        batchSizes.push_back(localPlanned - batchStart);
        if(this->creationRank_ == 0 && batches > 1)
        {
            std::cout << "SOURCE_GENERATION_BATCHES batches=" << batches
                      << " max_rank_packets=" << maxPlanned
                      << " batch_limit=" << limit << std::endl;
        }
        newParticles.reserve(batchSizes.front());
    }
    std::size_t nextBatch = 0;
    // Flushes every batch that ends at or before `cell`.
    auto flushBatchesBefore = [&](std::size_t cell)
    {
        while(nextBatch < batchCellEnds.size() && batchCellEnds[nextBatch] <= cell)
        {
            this->sourceBatchFlush_(newParticles);
            // The sink moves the batch out; reserve the next one.
            std::vector<MCParticle>().swap(newParticles);
            ++nextBatch;
            newParticles.reserve(batchSizes[nextBatch]);
        }
    };

    for(std::size_t i = 0; i < Ncells; ++i)
    {
        flushBatchesBefore(i);
        CellT &cell = this->cells_[i];
        double energyToCreate = energyToCreateVec[i];
        std::size_t nPhotonsCell = nPhotonsVec[i];
        if(nPhotonsCell == 0)
        {
            continue;
        }

        // The decomposition is identical for every photon emitted from this cell.
        const PositionDecomposition *cellDecomposition = nullptr;
        if constexpr(kSamplerHasDecomposition)
        {
            this->positionSampler_.BuildDecomposition(this->grid, i, this->scratchDecomposition_);
            cellDecomposition = &this->scratchDecomposition_;
        }

        double energyPerPhoton = energyToCreate / static_cast<double>(nPhotonsCell);

        // Face luminosity of cell `cellIndex` per group, summed over its
        // faces (faces with group spectra only).
        auto cellFaceGroupLuminosity = [&](std::size_t cellIndex) {
            GroupArray total{};
            for(std::size_t offset = externalSourceOffsets[cellIndex];
                offset < externalSourceOffsets[cellIndex + 1]; ++offset)
            {
                GroupArray const &groups =
                    this->postProcessExternalSources_[externalSourceIndices[offset]].groupLuminosity;
                for(std::size_t g = 0; g < NumGroups; ++g)
                {
                    total[g] += groups[g];
                }
            }
            return total;
        };

        // Learned group sampling pdf for a cell: the physical pdf (normalized in
        // place) blended with the learned group scores, floored and bounded by
        // the maximum bias and weight correction. False when no valid pdf
        // exists (the caller then samples the physical pdf).
        auto buildGroupSamplingPdf = [&](GroupArray &physical, GroupArray const &learnedScoreRaw,
                                         GroupArray &sampling) -> bool
        {
            sampling = GroupArray{};
            bool valid = false;
            double totalPhys = 0.0;
            std::size_t nPhysGroups = 0;
            for(std::size_t g = 0; g < NumGroups; ++g)
            {
                if(physical[g] > 0.0)
                {
                    ++nPhysGroups;
                    totalPhys += physical[g];
                }
            }
            if(totalPhys > 0.0 && nPhysGroups > 0)
            {
                for(std::size_t g = 0; g < NumGroups; ++g)
                {
                    physical[g] = (physical[g] > 0.0) ? physical[g] / totalPhys : 0.0;
                }
                
                double const scoreFloor = 1e-12;
                GroupArray learnedPdf{};
                double learnedTotal = 0.0;
                for(std::size_t g = 0; g < NumGroups; ++g)
                {
                    if(physical[g] > 0.0)
                    {
                        learnedPdf[g] = std::max(learnedScoreRaw[g], scoreFloor);
                        learnedTotal += learnedPdf[g];
                    }
                }
                if(learnedTotal > 0.0)
                {
                    for(std::size_t g = 0; g < NumGroups; ++g)
                    {
                        learnedPdf[g] /= learnedTotal;
                    }
                    for(std::size_t g = 0; g < NumGroups; ++g)
                    {
                        sampling[g] = (1.0 - this->adaptiveGroupStrength_) * physical[g] + this->adaptiveGroupStrength_ * learnedPdf[g];
                    }
                    double floorPerGroup = (nPhysGroups > 0) ? this->adaptiveGroupPdfFloor_ / static_cast<double>(nPhysGroups) : 0.0;
                    GroupArray lowerBound{};
                    GroupArray upperBound{};
                    double lowerTotal = 0.0;
                    double upperTotal = 0.0;
                    for(std::size_t g = 0; g < NumGroups; ++g)
                    {
                        if(physical[g] > 0.0)
                        {
                            lowerBound[g] = std::max(floorPerGroup, physical[g] / this->adaptiveGroupMaxWeightCorrection_);
                            upperBound[g] = std::min(1.0, this->adaptiveGroupMaxBias_ * physical[g]);
                            lowerBound[g] = std::min(lowerBound[g], upperBound[g]);
                            lowerTotal += lowerBound[g];
                            upperTotal += upperBound[g];
                        }
                        else
                        {
                            sampling[g] = 0.0;
                        }
                    }

                    if(lowerTotal <= 1.0 + 1e-12 && upperTotal >= 1.0 - 1e-12)
                    {
                        std::array<bool, NumGroups> fixed{};
                        double remaining = 1.0;
                        for(std::size_t g = 0; g < NumGroups; ++g)
                        {
                            if(!(physical[g] > 0.0))
                            {
                                fixed[g] = true;
                                sampling[g] = 0.0;
                            }
                        }

                        for(std::size_t iter = 0; iter < NumGroups + 2; ++iter)
                        {
                            double freeTotal = 0.0;
                            for(std::size_t g = 0; g < NumGroups; ++g)
                            {
                                if(!fixed[g])
                                {
                                    freeTotal += std::max(sampling[g], 0.0);
                                }
                            }
                            if(!(freeTotal > 0.0))
                            {
                                valid = false;
                                break;
                            }

                            bool clamped = false;
                            double const scale = remaining / freeTotal;
                            for(std::size_t g = 0; g < NumGroups; ++g)
                            {
                                if(fixed[g])
                                {
                                    continue;
                                }
                                double const candidate = std::max(sampling[g], 0.0) * scale;
                                if(candidate < lowerBound[g])
                                {
                                    sampling[g] = lowerBound[g];
                                    fixed[g] = true;
                                    remaining -= lowerBound[g];
                                    clamped = true;
                                }
                                else if(candidate > upperBound[g])
                                {
                                    sampling[g] = upperBound[g];
                                    fixed[g] = true;
                                    remaining -= upperBound[g];
                                    clamped = true;
                                }
                            }

                            if(!clamped)
                            {
                                for(std::size_t g = 0; g < NumGroups; ++g)
                                {
                                    if(!fixed[g])
                                    {
                                        sampling[g] = std::max(sampling[g], 0.0) * scale;
                                    }
                                }
                                remaining = 0.0;
                                break;
                            }
                            if(remaining < 0.0)
                            {
                                break;
                            }
                        }
                    }
                    else
                    {
                        for(std::size_t g = 0; g < NumGroups; ++g)
                        {
                            sampling[g] = 0.0;
                        }
                    }

                    double sampTotal = 0.0;
                    for(std::size_t g = 0; g < NumGroups; ++g)
                    {
                        sampTotal += sampling[g];
                    }
                    if(sampTotal > 0.0)
                    {
                        for(std::size_t g = 0; g < NumGroups; ++g)
                        {
                            sampling[g] /= sampTotal;
                        }
                        valid = true;
                        for(std::size_t g = 0; g < NumGroups; ++g)
                        {
                            if(physical[g] > 0.0)
                            {
                                double const correction = physical[g] / sampling[g];
                                if(!(sampling[g] > 0.0)
                                    || correction > this->adaptiveGroupMaxWeightCorrection_ * (1.0 + 1e-10)
                                    || sampling[g] > this->adaptiveGroupMaxBias_ * physical[g] * (1.0 + 1e-10))
                                {
                                    valid = false;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            return valid;
        };

        bool useGroupFreqSampling = this->adaptiveSourceCellGroupScoresEnabled_
            && this->parameters_.withMultigroupOpacity
            && !this->parameters_.withCompton;
        GroupArray physicalPdf{};
        GroupArray samplingPdf{};
        bool groupPdfValid = false;
        bool groupScoreAvailable = false;
        // With external sources this pdf serves the face packets (a cell
        // without source faces has no face spectrum to build); volume
        // packets get their own below, from the cell's thermal spectrum.
        bool const cellHasFacePackets = !this->postProcessExternalSourceMode_ ||
            externalSourceOffsets[i] != externalSourceOffsets[i + 1];
        if(useGroupFreqSampling && cellHasFacePackets)
        {
            std::size_t cellId = radiation_imc_detail::cellID(cell);
            auto it = this->adaptiveSourceCellGroupScores_.find(cellId);
            if(it != this->adaptiveSourceCellGroupScores_.end())
            {
                groupScoreAvailable = true;
                physicalPdf = !this->postProcessExternalSourceMode_
                    ? this->opacity_->GetThermalGroupPdf(
                        cell, this->energyBoundaries_)
                    : this->postProcessExternalSourceGroupSpectra_
                        ? cellFaceGroupLuminosity(i)
                        : this->buildPostProcessExternalSourcePlanckPdf(cell);
                groupPdfValid = buildGroupSamplingPdf(physicalPdf, it->second, samplingPdf);
            }
        }
        if(useGroupFreqSampling && groupScoreAvailable && !groupPdfValid)
        {
            ++this->lastGroupSamplingDiagnostics_.invalidPdfFallback;
            this->lastGroupSamplingDiagnostics_.invalidPdfFallbackPackets += nPhotonsCell;
        }
        // Volume packets: the learned group sampling of the cell's thermal
        // emission spectrum over the groups it may emit in, so groups the
        // observers lack (hard bands carrying a tiny share of the light)
        // get more packets, each with the weight correction
        // physical / sampling of its group.
        GroupArray volumePhysicalPdf{};
        GroupArray volumeSamplingPdf{};
        bool volumePdfValid = false;
        if(useGroupFreqSampling && volumeEmission && volumeEnergyVec[i] > 0.0 &&
           this->postProcessGroupFleck_ && i < this->postProcessGroupOutsideBits_.size())
        {
            auto const it = this->adaptiveSourceCellGroupScores_.find(radiation_imc_detail::cellID(cell));
            if(it != this->adaptiveSourceCellGroupScores_.end())
            {
                GroupArray const thermalPdf =
                    this->opacity_->GetThermalGroupPdf(cell, this->energyBoundaries_);
                std::uint16_t const bits = this->postProcessGroupOutsideBits_[i];
                for(std::size_t g = 0; g < NumGroups; ++g)
                {
                    volumePhysicalPdf[g] = ((bits >> g) & 1u) ? thermalPdf[g] : 0.0;
                }
                volumePdfValid = buildGroupSamplingPdf(volumePhysicalPdf, it->second, volumeSamplingPdf);
                if(!volumePdfValid)
                {
                    ++this->lastGroupSamplingDiagnostics_.invalidPdfFallback;
                }
            }
        }

        double cellLabEnergy = 0.0;
        PointT cellLabMomentum{};
        if(legacyEntry >= plan.entryCount() || plan.entryCell[legacyEntry] != i)
        {
            throw StormError("Source emission loop is out of step with the source plan");
        }
        for(std::size_t j = 0; j < nPhotonsCell; ++j)
        {
            MCParticle particle;
            this->initializeParticleRNG(particle);
            bool volumePacket = false;
            // Face packets of faces with group spectra: the group chosen
            // with the face, and the weight correction of that choice.
            std::size_t faceGroup = NumGroups;
            double faceGroupCorrection = 1.0;
            if(this->postProcessExternalSourceMode_)
            {
                std::size_t const begin = externalSourceOffsets[i];
                std::size_t const end = externalSourceOffsets[i + 1];
                double const volumeEnergy = volumeEmission ? volumeEnergyVec[i] : 0.0;
                if(begin == end && !(volumeEnergy > 0.0))
                {
                    throw StormError(
                        "External source cell " + std::to_string(i) +
                        " was allocated " + std::to_string(nPhotonsCell) +
                        " packets with energy " + std::to_string(energyToCreate) +
                        " but has neither source faces nor volume emission");
                }
                // Split packets between the face sources and the volume
                // term in proportion to their energy.
                if(volumeEnergy > 0.0 &&
                   (begin == end || this->randomUnitOpen(particle) * energyToCreate < volumeEnergy))
                {
                    volumePacket = true;
                    particle = this->generateSingleParticle(i, cell, cellDecomposition);
                }
                else if(this->postProcessExternalSourceGroupSpectra_)
                {
                    // The group first (from the learned sampling pdf when
                    // there is one, with its weight correction), then the
                    // face in proportion to its luminosity in that group.
                    GroupArray const cellGroups = cellFaceGroupLuminosity(i);
                    double cellTotal = 0.0;
                    for(double const value : cellGroups)
                    {
                        cellTotal += value;
                    }
                    if(!(cellTotal > 0.0))
                    {
                        throw StormError("External source cell has face packets but no group luminosity");
                    }
                    double const groupTarget = this->randomUnitOpen(particle);
                    double groupCumulative = 0.0;
                    std::size_t group = NumGroups;
                    for(std::size_t g = 0; g < NumGroups; ++g)
                    {
                        groupCumulative += groupPdfValid ? samplingPdf[g] : cellGroups[g] / cellTotal;
                        if(groupTarget <= groupCumulative)
                        {
                            group = g;
                            break;
                        }
                    }
                    if(group == NumGroups || !(cellGroups[group] > 0.0))
                    {
                        // Roundoff at the top of the cumulative sum: the
                        // last group with luminosity.
                        for(std::size_t g = NumGroups; g-- > 0;)
                        {
                            if(cellGroups[g] > 0.0 && (!groupPdfValid || samplingPdf[g] > 0.0))
                            {
                                group = g;
                                break;
                            }
                        }
                    }
                    faceGroup = group;
                    faceGroupCorrection = groupPdfValid? (cellGroups[group] / cellTotal) / samplingPdf[group] : 1.0;
                    double const faceTarget = this->randomUnitOpen(particle) * cellGroups[group];
                    double cumulative = 0.0;
                    std::size_t selectedSource = std::numeric_limits<std::size_t>::max();
                    for(std::size_t offset = begin; offset < end; ++offset)
                    {
                        std::size_t const sourceIndex = externalSourceIndices[offset];
                        double const value = this->postProcessExternalSources_[sourceIndex].groupLuminosity[group];
                        if(!(value > 0.0))
                        {
                            continue;
                        }
                        selectedSource = sourceIndex;
                        cumulative += value;
                        if(faceTarget <= cumulative)
                        {
                            break;
                        }
                    }
                    if(selectedSource == std::numeric_limits<std::size_t>::max())
                    {
                        throw StormError("External source cell has no face with luminosity in the sampled group");
                    }
                    particle = this->generatePostProcessExternalSourceParticle(i, cell, this->postProcessExternalSources_[selectedSource]);
                }
                else
                {
                double const faceEnergy = energyToCreate - volumeEnergy;
                double const totalLuminosity = faceEnergy / fullDt;
                double const target = this->randomUnitOpen(particle) * totalLuminosity;
                double cumulative = 0.0;
                std::size_t selectedSource = externalSourceIndices[end - 1];
                for(std::size_t offset = begin; offset < end; ++offset)
                {
                    std::size_t const sourceIndex = externalSourceIndices[offset];
                    cumulative += this->postProcessExternalSources_[sourceIndex].luminosity;
                    if(target <= cumulative)
                    {
                        selectedSource = sourceIndex;
                        break;
                    }
                }
                particle = this->generatePostProcessExternalSourceParticle(i, cell, this->postProcessExternalSources_[selectedSource]);
                }
            }
            else
            {
                particle = this->generateSingleParticle(i, cell, cellDecomposition);
            }
            // Volume packets sample the thermal emission spectrum of the
            // cell (kappa_a B_nu), not the face Planck spectrum, through
            // their own learned group pdf (volumeSamplingPdf).
            bool const faceSpectrum = this->postProcessExternalSourceMode_ && !volumePacket;
            particle.cellID = radiation_imc_detail::cellID(cell);
            particle.sourceCellID = particle.cellID;
            particle.timeLeft = fullDt * this->randomUnitOpen(particle);

            double weightCorrection = 1.0;
            bool usedGroupFrequencySampling = false;
            // The group came from a learned pdf (birth diagnostics only).
            bool learnedGroup = false;

            if(volumePacket && this->postProcessGroupFleck_ && this->parameters_.withMultigroupOpacity && i < this->postProcessGroupOutsideBits_.size())
            {
                // Volume packets carry only the groups whose Fleck factor
                // is 1 in this cell, weighted by the thermal spectrum.
                GroupArray const thermalPdf =
                    this->opacity_->GetThermalGroupPdf(cell, this->energyBoundaries_);
                std::uint16_t const bits = this->postProcessGroupOutsideBits_[i];
                double allowedTotal = 0.0;
                std::size_t lastAllowed = NumGroups;
                for(std::size_t g = 0; g < NumGroups; ++g)
                {
                    if((bits >> g) & 1u)
                    {
                        allowedTotal += thermalPdf[g];
                        lastAllowed = g;
                    }
                }
                if(allowedTotal > 0.0 && lastAllowed < NumGroups)
                {
                    std::size_t selectedGroup = lastAllowed;
                    if(volumePdfValid)
                    {
                        double const target = this->randomUnitOpen(particle);
                        double cumulative = 0.0;
                        std::size_t lastSampled = NumGroups;
                        selectedGroup = NumGroups;
                        for(std::size_t g = 0; g < NumGroups; ++g)
                        {
                            if(!(volumeSamplingPdf[g] > 0.0))
                            {
                                continue;
                            }
                            lastSampled = g;
                            cumulative += volumeSamplingPdf[g];
                            if(target <= cumulative)
                            {
                                selectedGroup = g;
                                break;
                            }
                        }
                        if(selectedGroup == NumGroups)
                        {
                            // Roundoff at the top of the cumulative sum.
                            selectedGroup = lastSampled;
                        }
                        weightCorrection = volumePhysicalPdf[selectedGroup] / volumeSamplingPdf[selectedGroup];
                        learnedGroup = true;
                        auto &diagnostics = this->lastGroupSamplingDiagnostics_;
                        diagnostics.weightCorrectionMin = diagnostics.weightCorrectionCount == 0
                            ? weightCorrection : std::min(diagnostics.weightCorrectionMin, weightCorrection);
                        diagnostics.weightCorrectionMax = diagnostics.weightCorrectionCount == 0
                            ? weightCorrection : std::max(diagnostics.weightCorrectionMax, weightCorrection);
                        diagnostics.weightCorrectionSum += weightCorrection;
                        ++diagnostics.weightCorrectionCount;
                        ++diagnostics.totalSampled;
                        diagnostics.sampledEnergy += energyPerPhoton;
                    }
                    else
                    {
                        double const target = this->randomUnitOpen(particle) * allowedTotal;
                        double cumulative = 0.0;
                        for(std::size_t g = 0; g < NumGroups; ++g)
                        {
                            if(!((bits >> g) & 1u))
                            {
                                continue;
                            }
                            cumulative += thermalPdf[g];
                            if(target <= cumulative)
                            {
                                selectedGroup = g;
                                break;
                            }
                        }
                    }
                    double const freqCo = this->opacity_->SampleThermalEnergyInGroup(
                        cell, selectedGroup, this->randomUnitOpen(particle),
                        this->energyBoundaries_);
                    if((this->parameters_.withHydro && !this->parameters_.MMC &&
                        !this->parameters_.staticScatterers) ||
                       (this->parameters_.postProcess.enabled && this->parameters_.postProcess.useCellVelocities))
                    {
                        double D = radiation_imc_detail::computeDopplerShift<PointT>(
                            particle, cell, this->lightSpeed());
                        particle.frequency = freqCo / D;
                        particle.weight = energyToCreate / (nPhotonsCell * D) * weightCorrection;
                    }
                    else
                    {
                        particle.frequency = freqCo;
                        particle.weight = energyPerPhoton * weightCorrection;
                    }
                    usedGroupFrequencySampling = true;
                }
            }

            if(faceSpectrum && faceGroup < NumGroups)
            {
                // The face spectrum gives the luminosity per group only:
                // within the group the frequency is uniform in log energy.
                double const left = this->energyBoundaries_[faceGroup];
                double const right = this->energyBoundaries_[faceGroup + 1];
                double freqCo = (left > 0.0 && right > left)
                    ? left * std::pow(right / left, this->randomUnitOpen(particle))
                    : 0.5 * (left + right);
                this->clampFrequencyToBounds(freqCo);
                weightCorrection = faceGroupCorrection;
                if(groupPdfValid)
                {
                    learnedGroup = true;
                    auto &diagnostics = this->lastGroupSamplingDiagnostics_;
                    diagnostics.weightCorrectionMin = diagnostics.weightCorrectionCount == 0
                        ? weightCorrection : std::min(diagnostics.weightCorrectionMin, weightCorrection);
                    diagnostics.weightCorrectionMax = diagnostics.weightCorrectionCount == 0
                        ? weightCorrection : std::max(diagnostics.weightCorrectionMax, weightCorrection);
                    diagnostics.weightCorrectionSum += weightCorrection;
                    ++diagnostics.weightCorrectionCount;
                    ++diagnostics.totalSampled;
                    diagnostics.sampledEnergy += energyPerPhoton;
                }
                if((this->parameters_.withHydro && !this->parameters_.MMC &&
                    !this->parameters_.staticScatterers) ||
                   (this->parameters_.postProcess.enabled && this->parameters_.postProcess.useCellVelocities))
                {
                    double D = radiation_imc_detail::computeDopplerShift<PointT>(
                        particle, cell, this->lightSpeed());
                    particle.frequency = freqCo / D;
                    particle.weight = energyToCreate / (nPhotonsCell * D) * weightCorrection;
                }
                else
                {
                    particle.frequency = freqCo;
                    particle.weight = energyPerPhoton * weightCorrection;
                }
                usedGroupFrequencySampling = true;
            }
            else if(groupPdfValid && !volumePacket)
            {
                double rndGroup = this->randomUnitOpen(particle);
                double cumul = 0.0;
                std::size_t selectedGroup = NumGroups - 1;
                for(std::size_t g = 0; g < NumGroups; ++g)
                {
                    cumul += samplingPdf[g];
                    if(rndGroup <= cumul)
                    {
                        selectedGroup = g;
                        break;
                    }
                }
                double freqCo = 0.0;

                if(samplingPdf[selectedGroup] > 0.0)
                {
                    weightCorrection = physicalPdf[selectedGroup] / samplingPdf[selectedGroup];
                    if(weightCorrection > this->adaptiveGroupMaxWeightCorrection_)
                    {
                        ++this->lastGroupSamplingDiagnostics_.weightCorrectionFallback;
                    }
                    else if(weightCorrection > 0.0 && std::isfinite(weightCorrection))
                    {
                        if(this->lastGroupSamplingDiagnostics_.weightCorrectionCount == 0)
                        {
                            this->lastGroupSamplingDiagnostics_.weightCorrectionMin = weightCorrection;
                        }
                        else
                        {
                            this->lastGroupSamplingDiagnostics_.weightCorrectionMin = std::min(this->lastGroupSamplingDiagnostics_.weightCorrectionMin, weightCorrection);
                        }
                        if(this->lastGroupSamplingDiagnostics_.weightCorrectionCount == 0)
                        {
                            this->lastGroupSamplingDiagnostics_.weightCorrectionMax = weightCorrection;
                        }
                        else
                        {
                            this->lastGroupSamplingDiagnostics_.weightCorrectionMax = std::max(this->lastGroupSamplingDiagnostics_.weightCorrectionMax, weightCorrection);
                        }
                        this->lastGroupSamplingDiagnostics_.weightCorrectionSum += weightCorrection;
                        ++this->lastGroupSamplingDiagnostics_.weightCorrectionCount;
                        ++this->lastGroupSamplingDiagnostics_.totalSampled;
                        this->lastGroupSamplingDiagnostics_.sampledEnergy += energyPerPhoton;
                        double rndFreq = this->randomUnitOpen(particle);
                        freqCo = faceSpectrum
                            ? this->samplePostProcessExternalSourcePlanckFrequencyInGroup(cell, selectedGroup)
                            : this->opacity_->SampleThermalEnergyInGroup(cell, selectedGroup, rndFreq, this->energyBoundaries_);
                        usedGroupFrequencySampling = true;
                        learnedGroup = true;
                    }
                    else
                    {
                        ++this->lastGroupSamplingDiagnostics_.weightCorrectionFallback;
                    }
                }
                else
                {
                    ++this->lastGroupSamplingDiagnostics_.weightCorrectionFallback;
                }

                if(usedGroupFrequencySampling &&
                    ((this->parameters_.withHydro && !this->parameters_.MMC &&
                      !this->parameters_.staticScatterers) ||
                    (this->parameters_.postProcess.enabled && this->parameters_.postProcess.useCellVelocities)))
                {
                    double D = radiation_imc_detail::computeDopplerShift<PointT>(particle, cell, this->lightSpeed());
                    particle.frequency = freqCo / D;
                    particle.weight = energyToCreate / (nPhotonsCell * D) * weightCorrection;
                }
                else if(usedGroupFrequencySampling)
                {
                    particle.frequency = freqCo;
                    particle.weight = energyPerPhoton * weightCorrection;
                }
            }

            if(!usedGroupFrequencySampling &&
                ((this->parameters_.withHydro && !this->parameters_.MMC &&
                  !this->parameters_.staticScatterers) ||
                (this->parameters_.postProcess.enabled && this->parameters_.postProcess.useCellVelocities)))
            {
                double D = radiation_imc_detail::computeDopplerShift<PointT>(particle, cell, this->lightSpeed());
                if(this->parameters_.withMultigroupOpacity)
                {
                    double rnd = this->randomUnitOpen(particle);
                    double freqCo = faceSpectrum?
                                    this->samplePostProcessExternalSourcePlanckFrequency(cell)
                                    : this->opacity_->GetThermalEnergy(cell, rnd, this->energyBoundaries_);
                    particle.frequency = freqCo / D;
                }
                particle.weight = energyToCreate / (nPhotonsCell * D);
            }
            else if(!usedGroupFrequencySampling)
            {
                if(this->parameters_.withMultigroupOpacity)
                {
                    particle.frequency = faceSpectrum
                        ? this->samplePostProcessExternalSourcePlanckFrequency(cell)
                        : this->opacity_->GetThermalEnergy(cell, this->randomUnitOpen(particle), this->energyBoundaries_);
                }
                particle.weight = energyPerPhoton;
            }
            this->setInitialWeightFromWeight(particle);
            particle.birthGroup = provenance::kUnknownGroup;
            particle.provenance0 = 0;
            particle.provenance1 = 0;
            if(this->parameters_.postProcess.enabled && this->parameters_.withMultigroupOpacity)
            {
                // Completed birth: lab-frame group and birth weight.
                std::size_t const birthGroup =
                    this->opacity_->findGroup(particle.frequency, this->energyBoundaries_);
                std::size_t const kind = GroupSamplingDiagnostics::birthKind(faceSpectrum, learnedGroup);
                ++this->lastGroupSamplingDiagnostics_.birthCount[kind][birthGroup];
                this->lastGroupSamplingDiagnostics_.birthEnergy[kind][birthGroup] += particle.weight;
                bool const exploration = i < this->postProcessExplorationCell_.size() &&
                    this->postProcessExplorationCell_[i] != 0;
                particle.birthGroup = static_cast<std::uint8_t>(birthGroup);
                particle.provenance0 = provenance::birthBits(static_cast<unsigned>(kind), exploration);
                if(this->postProcessProvenanceEnabled())
                {
                    std::size_t const birthClass = kind + (exploration ? 4u : 0u);
                    auto &d = this->lastGroupSamplingDiagnostics_;
                    ++d.birthWeightHistogram[birthClass][GroupSamplingDiagnostics::birthWeightBin(particle.weight)];
                    d.birthWeightMax[birthClass] = std::max(d.birthWeightMax[birthClass], particle.weight);
                }
            }
            source::AddPacketFourMomentum(particle.weight, particle.velocity,
                this->inverseLightSpeedSquared(), cellLabEnergy, cellLabMomentum);
            newParticles.push_back(particle);
        }
        legacyFourMomentum[4 * legacyEntry] = cellLabEnergy;
        legacyFourMomentum[4 * legacyEntry + 1] = cellLabMomentum.x;
        legacyFourMomentum[4 * legacyEntry + 2] = cellLabMomentum.y;
        legacyFourMomentum[4 * legacyEntry + 3] = cellLabMomentum.z;
        ++legacyEntry;
    }
    flushBatchesBefore(Ncells);
    this->debitPlanEmission(plan, legacyFourMomentum);

    return newParticles;
}

/// `decomposition` may be null, in which case the sampler rebuilds it internally.
STORM_RADIATION_IMC_TEMPLATE
auto STORM_RADIATION_IMC::generateSingleParticle(std::size_t cellIndex, const CellT &cell,
    const PositionDecomposition *decomposition) -> MCParticle
{
    MCParticle particle;
    this->initializeParticleRNG(particle);
    particle.id = std::numeric_limits<std::size_t>::max();
    particle.cellIndex = cellIndex;
    particle.cellID = radiation_imc_detail::cellID(cell);
    particle.sourceCellID = particle.cellID;
    particle.frequency = 0.0;
    const auto &gridData = this->gridData;
    if(not gridData.tetOffsets.empty() and gridData.tetOffsets.size() == this->grid.GetPointNo() + 1 and not gridData.cellCenters.empty())
    {
        const source::SampleViews<PointT> views = this->hostSampleViews();
        particle.location = source::SamplePositionFromTetTables(views, cellIndex, particle.rngKey, particle.rngCounter);
    }
    else if constexpr(kSamplerHasDecomposition)
    {
        if(decomposition != nullptr)
        {
            particle.location = this->positionSampler_.Sample(this->grid, cellIndex, *decomposition, particle.rngKey, particle.rngCounter);
        }
        else
        {
            this->positionSampler_.BuildDecomposition(this->grid, cellIndex, this->scratchDecomposition_);
            particle.location = this->positionSampler_.Sample(this->grid, cellIndex, this->scratchDecomposition_, particle.rngKey, particle.rngCounter);
        }
    }
    else
    {
        (void) decomposition;
        particle.location = this->positionSampler_(this->grid, cellIndex, this->rng_, this->dist_);
    }
    if(this->grid.IsPointOutsideBox(particle.location))
    {
        PointT meshPoint = this->grid.GetMeshPoint(cellIndex);
        PointT original = particle.location;
        PointT direction = meshPoint - original;
        double t = 1e-8;
        while(this->grid.IsPointOutsideBox(particle.location) && t < 1.0)
        {
            particle.location = original + t * direction;
            t *= 2;
        }
        particle.location = particle.location + 1e-8 * (meshPoint - particle.location);
    }

    particle.velocity = this->sampleRandomVelocity(cell, particle);

#ifdef MONTECARLO_POLARIZATION
    if(this->polarizationEnabled())
    {
        polarization::resetUnpolarized<PointT>(particle);
    }
#endif
    if((this->parameters_.withHydro && !this->parameters_.MMC &&
        !this->parameters_.staticScatterers) ||
        (this->parameters_.postProcess.enabled && this->parameters_.postProcess.useCellVelocities))
    {
        radiation_imc_detail::lorentzTransformToLab<PointT>(
            particle, cell, this->lightSpeed());
#ifdef MONTECARLO_POLARIZATION
        if(this->polarizationEnabled())
        {
            particle.polarizationBasis = polarization::projectBasisToDirection(
                particle.polarizationBasis, particle.velocity);
        }
#endif
    }

    particle.timeLeft = 0.0;
    particle.steps = 0;
    particle.compressionClock = 0.0;
    particle.radiationState.set(
        RadiationTransportState<PointT>::CompressionConverted, false);
    return particle;
}

STORM_RADIATION_IMC_TEMPLATE
auto STORM_RADIATION_IMC::generateInitialParticles(std::size_t particlesPerCell) -> std::vector<MCParticle>
{
    if(particlesPerCell == 0)
    {
        return {};
    }

    std::vector<MCParticle> result;
    const std::size_t Ncells = this->grid.GetPointNo();
    result.reserve(Ncells * particlesPerCell);

    const std::size_t Ngroups = this->energyBoundaries_.empty() ? 0 : this->energyBoundaries_.size() - 1;
    // Thinned Compton births sit at the comoving group centres, like thermal
    // emission and reconciliation, so h = 1/eps exactly (plan section 0).  The
    // centres come from the opacity: comptonGroupCenters_ is set only by the
    // first Compton precomputation, after this census is built.
    bool const centreBirths = this->parameters_.withCompton and this->parameters_.withMultigroupOpacity and
        this->parameters_.comptonThinnedEvents();
    GroupArray birthCentres{};
    if(centreBirths)
    {
        birthCentres = this->opacity_->getEnergyCenters(this->energyBoundaries_);
    }

    for(std::size_t i = 0; i < Ncells; ++i)
    {
        const double totalErad = this->totalRadiationEnergy(i);
        if(totalErad <= 0.0)
        {
            continue;
        }

        std::vector<double> cumulativePlanck;
        if(this->parameters_.withMultigroupOpacity && Ngroups > 0)
        {
            cumulativePlanck.resize(Ngroups + 1);
            cumulativePlanck[0] = 0.0;
            if(this->parameters_.withCompton)
            {
                for(std::size_t g = 1; g <= Ngroups; ++g)
                {
                    double const groupEnergy = std::max(0.0, this->traits_.groupEnergyPerMass(this->cells_[i], g - 1) * this->density(i) * this->grid.GetVolume(i));
                    cumulativePlanck[g] = cumulativePlanck[g - 1] + groupEnergy;
                }
            }
            else
            {
                double const kT =
                    units::k_boltz * this->cells_[i].temperature;
                for(std::size_t g = 1; g <= Ngroups; ++g)
                {
                    double const a = this->energyBoundaries_[g - 1] / kT;
                    double const b = this->energyBoundaries_[g] / kT;
                    cumulativePlanck[g] =
                        planck_integral::planck_integral(a, b) +
                        cumulativePlanck[g - 1];
                }
            }
        }

        const double weightPerPhoton = totalErad / static_cast<double>(particlesPerCell);
        for(std::size_t j = 0; j < particlesPerCell; ++j)
        {
            MCParticle particle = this->generateSingleParticle(i, this->cells_[i]);
            double comovingFrequency = 0.0;
            if(this->parameters_.withMultigroupOpacity and not cumulativePlanck.empty())
            {
                double rnd = this->randomUnitOpen(particle);
                double const total = cumulativePlanck.back();
                if(this->parameters_.withCompton)
                {
                    rnd *= total;
                }
                comovingFrequency = STORM::LinearInterpolation(cumulativePlanck, this->energyBoundaries_, rnd);
                if(centreBirths)
                {
                    auto const upper = std::upper_bound(cumulativePlanck.begin(), cumulativePlanck.end(), rnd);
                    std::size_t group = static_cast<std::size_t>(std::distance(cumulativePlanck.begin(), upper));
                    group = std::min(std::max<std::size_t>(group, 1), Ngroups) - 1;
                    comovingFrequency = birthCentres[group];
                }
            }
            if(this->parameters_.withCompton)
            {
                this->setPacketFromComovingState(particle, this->cells_[i], comovingFrequency, weightPerPhoton);
            }
            else
            {
                particle.weight = weightPerPhoton;
                if(this->parameters_.withMultigroupOpacity and not cumulativePlanck.empty())
                {
                    particle.frequency = comovingFrequency;
                    this->clampFrequencyToBounds(particle.frequency);
                }
            }
            this->setInitialWeightFromWeight(particle);
            result.push_back(particle);
        }
    }
    return result;
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::splitComptonRiskyParticles(std::vector<MCParticle> &particles, double fullDt)
{
    this->comptonDataReusableInPreStep_ = false;
    if(this->parameters_.postProcess.enabled or not this->parameters_.withCompton or not this->parameters_.withMultigroupOpacity)
    {
        return;
    }

    std::size_t const Ncells = this->grid.GetPointNo();
    this->factorFleck_.assign(Ncells, 1.0);
    this->planckOpacities_.assign(Ncells, 0.0);
    this->precomputeComptonData(fullDt);
    this->comptonDataReusableInPreStep_ = true;

    std::vector<std::vector<std::size_t>> bins(Ncells * NumGroups);
    for(std::size_t particleIndex = 0; particleIndex < particles.size(); ++particleIndex)
    {
        MCParticle &particle = particles[particleIndex];
        if(particle.cellIndex >= Ncells or not (particle.weight > 0.0))
        {
            continue;
        }
        double frequency = particle.frequency;
        this->clampFrequencyToBounds(frequency);
        std::size_t const group = this->opacity_->findGroup(frequency, this->energyBoundaries_);
        if(group >= NumGroups or this->comptonData_[particle.cellIndex].riskTargetPackets[group] == 0)
        {
            continue;
        }
        bins[particle.cellIndex * NumGroups + group].push_back(particleIndex);
    }

    std::size_t const maxExtra =
        std::max<std::size_t>(1, particles.size() / 10);
    constexpr std::size_t maxExtraPerCell = 200;
    std::vector<std::size_t> extraPerCell(Ncells, 0);
    std::size_t extraCount = 0;
    particles.reserve(particles.size() + maxExtra);

    for(std::size_t cellIndex = 0;
        cellIndex < Ncells && extraCount < maxExtra; ++cellIndex)
    {
        std::array<std::size_t, NumGroups> riskOrder{};
        for(std::size_t group = 0; group < NumGroups; ++group)
        {
            riskOrder[group] = group;
        }
        std::sort(riskOrder.begin(), riskOrder.end(),
            [&](std::size_t left, std::size_t right)
            {
                return this->comptonData_[cellIndex].riskScore[left] >
                    this->comptonData_[cellIndex].riskScore[right];
            });

        for(std::size_t orderIndex = 0;
            orderIndex < NumGroups && extraCount < maxExtra;
            ++orderIndex)
        {
            std::size_t const group = riskOrder[orderIndex];
            std::size_t const target =
                this->comptonData_[cellIndex].riskTargetPackets[group];
            std::vector<std::size_t> const &bin =
                bins[cellIndex * NumGroups + group];
            std::size_t const count = bin.size();
            if(target == 0 || count == 0 || count >= target)
            {
                continue;
            }

            std::size_t allowed = target - count;
            allowed = std::min(allowed, maxExtra - extraCount);
            allowed = std::min(
                allowed, maxExtraPerCell -
                    std::min(extraPerCell[cellIndex], maxExtraPerCell));
            if(allowed == 0)
            {
                continue;
            }

            std::vector<std::size_t> copiesPerOriginal(count, 0);
            for(std::size_t copy = 0; copy < allowed; ++copy)
            {
                ++copiesPerOriginal[copy % count];
            }
            for(std::size_t index = 0; index < count; ++index)
            {
                std::size_t const copies = copiesPerOriginal[index];
                if(copies == 0)
                {
                    continue;
                }
                std::size_t const particleIndex = bin[index];
                std::size_t const pieces = copies + 1;
                double const splitWeight = particles[particleIndex].weight / static_cast<double>(pieces);
                particles[particleIndex].weight = splitWeight;
                this->setInitialWeightFromWeight(particles[particleIndex]);
                for(std::size_t copy = 0; copy < copies; ++copy)
                {
                    MCParticle duplicate = particles[particleIndex];
                    duplicate.weight = splitWeight;
                    duplicate.id = std::numeric_limits<std::size_t>::max();
                    duplicate.steps = 0;
                    // A copy keeps the parent's RNG key and counter and would
                    // replay its history; give it a fresh, never reused stream.
                    this->initializeParticleRNG(duplicate);
                    this->setInitialWeightFromWeight(duplicate);
                    particles.push_back(duplicate);
                }
            }
            extraCount += allowed;
            extraPerCell[cellIndex] += allowed;
        }
    }
}

STORM_RADIATION_IMC_TEMPLATE
void STORM_RADIATION_IMC::adjustExistingParticles(std::vector<MCParticle> &particles, double fullDt)
{
    if(this->lightSpeed() != units::clight)
    {
        for(MCParticle &particle : particles)
        {
            if(not particle.radiationState.isResident())
            {
                this->normalizeParticleSpeed(particle);
            }
        }
    }
    this->splitComptonRiskyParticles(particles, fullDt);
    if(this->parameters_.withCompton and this->parameters_.withMultigroupOpacity)
    {
        // Thinned mode: census moments and reservoir plan, after splitting.
        this->prepareThinnedCensus(particles, fullDt);
    }
    if(not this->parameters_.MMC)
    {
        return;
    }

    const std::size_t Ncells = this->grid.GetPointNo();
    std::vector<double> divV(Ncells, 0.0);

    if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
    {
        for(std::size_t i = 0; i < Ncells; ++i)
        {
            PointT r_i = this->grid.GetMeshPoint(i);
            for(std::size_t faceIdx : this->grid.GetCellFaces(i))
            {
                const std::pair<std::size_t, std::size_t> &neighbors = this->grid.GetFaceNeighbors(faceIdx);
                std::size_t neighborIdx = (neighbors.first == i) ? neighbors.second : neighbors.first;
                PointT neighborPoint;
                PointT neighborVelocity;
                if(neighborIdx < Ncells and not this->grid.IsPointOutsideBox(neighborIdx))
                {
                    neighborPoint = this->grid.GetMeshPoint(neighborIdx);
                    neighborVelocity = this->cells_[neighborIdx].velocity;
                }
                else
                {
                    neighborPoint = this->grid.FaceCM(faceIdx);
                    neighborVelocity = this->cells_[i].velocity;
                }
                PointT diff = r_i - neighborPoint;
                double distMag = fastabs(diff);
                if(distMag <= 0.0)
                {
                    continue;
                }
                PointT r_ij = diff / distMag;
                double A_ij = this->grid.GetArea(faceIdx);
                divV[i] -= 0.5 * ScalarProd(this->cells_[i].velocity + neighborVelocity, r_ij) * A_ij;
            }
            divV[i] /= this->grid.GetVolume(i);
        }

        const auto [ll, ur] = this->grid.GetBoxCoordinates();

        auto it = particles.begin();
        while(it != particles.end())
        {
            MCParticle &p = *it;
            std::size_t ci = p.cellIndex;
            if(ci < Ncells)
            {
                p.location += this->cells_[ci].velocity * fullDt;
                p.weight += -p.weight * fullDt * divV[ci] / 3.0;
            }

            if(this->grid.IsPointOutsideBox(p.location))
            {
                p.location.x = std::max(ll.x, std::min(ur.x, p.location.x));
                p.location.y = std::max(ll.y, std::min(ur.y, p.location.y));
                p.location.z = std::max(ll.z, std::min(ur.z, p.location.z));
                if(this->boundary)
                {
                    ParticleStatus status = this->boundary->apply(p);
                    if(status == ParticleStatus::REMOVE)
                    {
                        it = particles.erase(it);
                        continue;
                    }
                }
            }
            ++it;
        }
    }
    else
    {
        (void) particles;
        (void) fullDt;
    }

    UpdateNewCells<PointT>(this->grid, particles);
}

} // namespace STORM

#endif // STORM_RADIATION_IMC_SOURCES_HPP
