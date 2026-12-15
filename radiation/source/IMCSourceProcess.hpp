#ifndef STORM_RADIATION_IMCSOURCE_PROCESS_HPP
#define STORM_RADIATION_IMCSOURCE_PROCESS_HPP

#include "../imc/IMCComponentBase.hpp"
#include "../../particle/PacketProvenance.hpp"
#include "SourceCore.hpp"

#include "../ddmc/DDMCWollaegerInterface.hpp"
#include "../../wave/WaveSources.hpp"

namespace STORM::radiation_imc_detail {

template<typename Owner>
class IMCSourceProcess final : public IMCComponentBase<Owner>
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
    using Base::kSamplerHasDecomposition;
public:
    explicit IMCSourceProcess(Owner &owner) : Base(owner)
    {}

    source::SampleViews<PointT> hostSampleViews() const
    {
        source::SampleViews<PointT> views;
        const auto &gridData = owner_.componentGridData();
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
        views.thermalEmissionCdf = owner_.thermalEmissionCdf_.empty()
            ? nullptr : owner_.thermalEmissionCdf_.data();
        views.energyBoundaries = owner_.energyBoundaries_.data();
        views.cellVelocities = owner_.transportCellVelocities_.empty()
            ? nullptr : owner_.transportCellVelocities_.data();
        views.cellCount = owner_.componentGrid().GetPointNo();
        views.groupCount = owner_.parameters_.withMultigroupOpacity
            ? NumGroups : 0;
        views.thermalKT = owner_.thermalKT_.data();
        views.thermalFrequencyLaw = owner_.opacity_->GetPortableThermalFrequencyLaw();
        views.speedOfLight = owner_.lightSpeed();
        views.invClight2 = owner_.inverseLightSpeedSquared();
        views.sampleFrequency =
            (owner_.parameters_.withMultigroupOpacity &&
             owner_.thermalEmissionCdf_.size() ==
                 views.cellCount * (NumGroups + 1))
                ? 1 : 0;
        views.applyLabFrame = 0;
        if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
        {
            if((owner_.parameters_.withHydro && !owner_.parameters_.MMC &&
                !owner_.parameters_.staticScatterers) ||
               (owner_.parameters_.postProcess.enabled &&
                owner_.parameters_.postProcess.useCellVelocities))
            {
                views.applyLabFrame = 1;
            }
        }
        return views;
    }

    void assignPlanRngKeys(source::Plan &plan)
    {
        source::AssignEntryRngKeys(plan, owner_.particleRngSeed_);
    }

    // The cell loses exactly the lab four-momentum its packets carry.  Each
    // packet has a fixed comoving energy w', so E_lab - v.P_lab = w'/gamma
    // for every packet whatever its direction: the internal-energy debit is
    // the deterministic sum of w'/gamma, and only the bulk momentum (and with
    // it the total energy) fluctuates, by the recoil the packets really
    // impart.  This mirrors the absorption tallies in IMCTransportProcess.
    // entryFourMomentum holds (energy, px, py, pz) per plan entry.
    void debitPlanEmission(source::Plan &plan, const std::vector<double> &entryFourMomentum)
    {
        plan.emittedEnergy = 0.0;
        bool const coupleMomentum = [&]()
        {
            if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
            {
                return owner_.parameters_.withHydro &&
                    !owner_.parameters_.staticScatterers &&
                    !owner_.parameters_.diffusionPressureGradient;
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
            if(!owner_.parameters_.noHydroFeedback)
            {
                owner_.lifecycleProcess_->applyMaterialExchange(cellIndex, -energy, coupleMomentum ? -1.0 * momentum : PointT{});
            }
        }
    }

    void emitPlanToHost(
        source::Plan &plan,
        std::vector<MCParticle> &newParticles, double fullDt)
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
            source::EmittedScalars scalars;
            PointT location{};
            PointT velocity{};
            source::EmitSourcePacket(
                views,
                cellIndex,
                rngKey,
                plan.energyPerPhoton[entry],
                plan.fixedFrequencies ? &plan.fixedFrequency[entry] : nullptr,
                location,
                velocity,
                scalars);
            MCParticle &particle = newParticles[firstSlot + slot];
            particle.location = location;
            particle.velocity = velocity;
            particle.frequency = scalars.frequency;
            particle.weight = scalars.weight;
            particle.initialWeight = scalars.initialWeight;
            particle.rngKey = scalars.rngKey;
            particle.rngCounter = scalars.rngCounter;
            particle.cellIndex = scalars.cellIndex;
            particle.cellID = radiation_imc_detail::cellID(owner_.cells_[cellIndex]);
            particle.sourceCellID = particle.cellID;
            particle.id = std::numeric_limits<std::size_t>::max();
            particle.timeLeft = scalars.timeLeft;
            particle.steps = 0;
            particle.compressionClock = 0.0;
            particle.radiationState.set(
                RadiationTransportState<PointT>::CompressionConverted, false);
#ifdef MONTECARLO_POLARIZATION
            if(owner_.polarizationEnabled())
            {
                polarization::resetUnpolarized<PointT>(particle);
            }
#endif
            particle.birthGroup = provenance::kUnknownGroup;
            particle.provenance0 = 0;
            particle.provenance1 = 0;
            if(owner_.parameters_.postProcess.enabled && owner_.parameters_.withMultigroupOpacity)
            {
                // Completed birth (shared emitter: volume, physical spectrum).
                std::size_t const birthGroup =
                    owner_.opacity_->findGroup(particle.frequency, owner_.energyBoundaries_);
                std::size_t const kind = GroupSamplingDiagnostics::birthKind(false, false);
                ++owner_.lastGroupSamplingDiagnostics_.birthCount[kind][birthGroup];
                owner_.lastGroupSamplingDiagnostics_.birthEnergy[kind][birthGroup] += particle.weight;
                particle.birthGroup = static_cast<std::uint8_t>(birthGroup);
                particle.provenance0 = provenance::birthBits(static_cast<unsigned>(kind), false);
                if(owner_.postProcessProvenanceEnabled())
                {
                    auto &d = owner_.lastGroupSamplingDiagnostics_;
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
        owner_.sourceRngStreamCounter_ = plan.rngStreamBase + plan.totalPhotons;
    }

    void emitPlanToDevice(wave::WaveSourceContext &context, source::Plan &plan)
    {
        this->assignPlanRngKeys(plan);
        context.plan = &plan;
        context.particleRngSeed = owner_.particleRngSeed_;
        context.creationRank = owner_.CreationRank();
        const source::SampleViews<PointT> views = this->hostSampleViews();
        context.sampleFrequency = views.sampleFrequency;
        context.applyLabFrame = views.applyLabFrame;
        context.speedOfLight = views.speedOfLight;
        context.invClight2 = views.invClight2;
        wave::EmitWaveSources(context);
        this->debitPlanEmission(plan, context.emittedFourMomentum);
        owner_.sourceRngStreamCounter_ = plan.rngStreamBase + plan.totalPhotons;
    }

    typename Owner::MCParticle
    generateSingleParticle(std::size_t cellIndex, const CellT &cell)
    {
        return generateSingleParticle(cellIndex, cell, nullptr);
    }

    std::vector<typename Owner::MCParticle>
    generateParticles(double fullDt)
    {
        return this->generateParticles(fullDt, true);
    }

    std::vector<typename Owner::MCParticle>
    generateParticles(double fullDt, bool materializeHost)
    {
        // Every emission path below (Compton, shared emitter, per-packet loop)
        // fills this generation's diagnostics.
        owner_.lastGroupSamplingDiagnostics_ = GroupSamplingDiagnostics{};

        if(owner_.parameters_.withCompton &&
           !owner_.parameters_.postProcess.enabled &&
           !owner_.postProcessExternalSourceMode_ &&
           !owner_.postProcessVolumeEmission_)
        {
            // Compton only decides what to emit; packets and the material
            // debit come from the same emitter as thermal emission.
            std::vector<MCParticle> comptonParticles;
            source::Plan &plan = owner_.lastSourcePlan_;
            plan.reset(owner_.sourceRngStreamCounter_);
            plan.emissionCall = owner_.sourceEmissionCall_++;
            owner_.comptonProcess_->buildComptonSourcePlan(plan);
            if(materializeHost)
            {
                this->emitPlanToHost(plan, comptonParticles, fullDt);
            }
            return comptonParticles;
        }
        std::vector<MCParticle> newParticles;
        const std::size_t Ncells = owner_.componentGrid().GetPointNo();

        std::vector<std::size_t> externalSourceOffsets(Ncells + 1, 0);
        std::vector<std::size_t> externalSourceIndices;
        if(owner_.postProcessExternalSourceMode_)
        {
            if(owner_.postProcessExternalSourceLocalCellIndices_.size() != owner_.postProcessExternalSources_.size())
            {
                throw StormError("External source-to-cell map has inconsistent size");
            }
            for(std::size_t sourceIndex = 0;
                sourceIndex < owner_.postProcessExternalSources_.size();
                ++sourceIndex)
            {
                PostProcessExternalSource const &source =
                    owner_.postProcessExternalSources_[sourceIndex];
                std::size_t const cellIndex =
                    owner_.postProcessExternalSourceLocalCellIndices_[sourceIndex];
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
            for(std::size_t sourceIndex = 0; sourceIndex < owner_.postProcessExternalSources_.size(); ++sourceIndex)
            {
                PostProcessExternalSource const &source = owner_.postProcessExternalSources_[sourceIndex];
                std::size_t const cellIndex = owner_.postProcessExternalSourceLocalCellIndices_[sourceIndex];
                if(source.luminosity > 0.0 && cellIndex < Ncells)
                {
                    externalSourceIndices[cursor[cellIndex]++] = sourceIndex;
                }
            }
        }

        std::vector<double> energyToCreateVec(Ncells);
        std::vector<double> faceEnergyVec(Ncells, 0.0);
        // Post-process volume emission per cell (already divided by the
        // subsample fraction for included cells; zero otherwise).
        std::vector<double> volumeEnergyVec;
        bool const volumeEmission = owner_.postProcessExternalSourceMode_ &&
                                    owner_.postProcessVolumeEmission_;
        if(volumeEmission)
        {
            if(owner_.postProcessVolumeEmissionMask_.size() != Ncells)
            {
                throw StormError("Post-process volume emission mask does not match the cell count");
            }
            volumeEnergyVec.assign(Ncells, 0.0);
            if(!owner_.postProcessVolumeEmissionScale_.empty() &&
               owner_.postProcessVolumeEmissionScale_.size() != Ncells)
            {
                throw StormError("Post-process volume emission scale does not match the cell count");
            }
        }
        owner_.lastVolumeEmissionEnergy_ = 0.0;
        owner_.lastVolumeEmissionCells_ = 0;
        owner_.lastVolumeEmissionSelectedCells_ = 0;
        auto subsampleIncludes = [&](std::size_t cellId) -> bool
        {
            double const fraction = owner_.postProcessVolumeEmissionSubsample_;
            if(fraction >= 1.0)
            {
                return true;
            }
            // splitmix64 of (seed, cellID): the same cell set on every rank
            // that holds the cell, and a fresh set per generation.
            std::uint64_t z = owner_.postProcessVolumeEmissionSeed_ + 0x9E3779B97F4A7C15ull * (static_cast<std::uint64_t>(cellId) + 1ull);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            z ^= z >> 31;
            double const u = static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
            return u < fraction;
        };
        double localTotalEnergy = 0.0;
        for(std::size_t i = 0; i < Ncells; ++i)
        {
            CellT &cell = owner_.cells_[i];
            if(owner_.postProcessExternalSourceMode_)
            {
                energyToCreateVec[i] = 0.0;
                for(std::size_t offset = externalSourceOffsets[i];
                    offset < externalSourceOffsets[i + 1]; ++offset)
                {
                    faceEnergyVec[i] +=
                        owner_.postProcessExternalSources_[
                            externalSourceIndices[offset]].luminosity * fullDt;
                }
                energyToCreateVec[i] = faceEnergyVec[i];
                if(volumeEmission && owner_.postProcessVolumeEmissionMask_[i] != 0)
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
                    double emissionOpacity = owner_.planckOpacities_[i];
                    if(owner_.parameters_.withMultigroupOpacity)
                    {
                        auto const cumulative = owner_.opacity_->GetCumulativeOpacity(cell, owner_.energyBoundaries_);
                        std::uint16_t bits = static_cast<std::uint16_t>((1u << NumGroups) - 1u);
                        if(owner_.postProcessGroupFleck_ && i < owner_.postProcessGroupOutsideBits_.size())
                        {
                            bits = owner_.postProcessGroupOutsideBits_[i];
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
                        owner_.componentGrid().GetVolume(i),
                        cell.temperature,
                        emissionOpacity,
                        fullDt,
                        units::arad,
                        owner_.lightSpeed()) *
                        (owner_.postProcessVolumeEmissionScale_.empty()
                            ? 1.0 : owner_.postProcessVolumeEmissionScale_[i]);
                    if(volumeEnergy > 0.0 && std::isfinite(volumeEnergy))
                    {
                        ++owner_.lastVolumeEmissionCells_;
                        owner_.lastVolumeEmissionEnergy_ += volumeEnergy;
                        if(subsampleIncludes(radiation_imc_detail::cellID(cell)))
                        {
                            ++owner_.lastVolumeEmissionSelectedCells_;
                            volumeEnergyVec[i] = volumeEnergy / owner_.postProcessVolumeEmissionSubsample_;
                            energyToCreateVec[i] += volumeEnergyVec[i];
                        }
                    }
                }
            }
            else
            {
                energyToCreateVec[i] = source::CellEmissionEnergy(
                    owner_.factorFleck_[i],
                    owner_.componentGrid().GetVolume(i),
                    cell.temperature,
                    owner_.planckOpacities_[i],
                    fullDt,
                    units::arad,
                    owner_.lightSpeed());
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

        std::size_t const budgetCells = owner_.postProcessExternalSourceMode_
            ? globalSourceCells : globalTotalCells;
        if(owner_.parameters_.newPhotonsPerCell >
                std::numeric_limits<std::size_t>::max() / 10 ||
            (owner_.parameters_.newPhotonsPerCell > 0 &&
            budgetCells > std::numeric_limits<std::size_t>::max() /
                (10 * owner_.parameters_.newPhotonsPerCell)))
        {
            throw StormError("External source particle budget overflow");
        }
        std::size_t totalParticles = budgetCells * owner_.parameters_.newPhotonsPerCell * 10;
        std::vector<std::size_t> nPhotonsVec(Ncells, 0);
        bool const stratifiedBudget =
            owner_.postProcessExternalSourceMode_ &&
            owner_.postProcessStratifiedTotalPackets_ > 0;
        std::vector<std::size_t> nFacePhotonsVec;
        std::vector<std::size_t> nVolumePhotonsVec;
        if(stratifiedBudget)
        {
            nFacePhotonsVec.assign(Ncells, 0);
            nVolumePhotonsVec.assign(Ncells, 0);
            double localFaceEnergy = 0.0;
            double localVolumeEnergy = 0.0;
            unsigned long long localFaceCells = 0;
            unsigned long long localVolumeCells = 0;
            for(std::size_t i = 0; i < Ncells; ++i)
            {
                if(faceEnergyVec[i] > 0.0)
                {
                    localFaceEnergy += faceEnergyVec[i];
                    ++localFaceCells;
                }
                if(volumeEmission && volumeEnergyVec[i] > 0.0)
                {
                    localVolumeEnergy += volumeEnergyVec[i];
                    ++localVolumeCells;
                }
            }
            double globalFaceEnergy = localFaceEnergy;
            double globalVolumeEnergy = localVolumeEnergy;
            unsigned long long globalFaceCells = localFaceCells;
            unsigned long long globalVolumeCells = localVolumeCells;
        #ifdef STORM_WITH_MPI
            MPI_Allreduce(MPI_IN_PLACE, &globalFaceEnergy, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            MPI_Allreduce(MPI_IN_PLACE, &globalVolumeEnergy, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            MPI_Allreduce(MPI_IN_PLACE, &globalFaceCells, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
            MPI_Allreduce(MPI_IN_PLACE, &globalVolumeCells, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        #endif
            double const faceFrac = std::clamp(owner_.postProcessStratifiedFaceFraction_, 0.0, 1.0);
            std::size_t const totalBudget = owner_.postProcessStratifiedTotalPackets_;
            std::size_t faceBudget = 0;
            std::size_t volumeBudget = 0;
            if(globalFaceEnergy > 0.0 && globalVolumeEnergy > 0.0)
            {
                faceBudget = static_cast<std::size_t>(std::llround(static_cast<double>(totalBudget) * faceFrac));
                faceBudget = std::min(faceBudget, totalBudget);
                volumeBudget = totalBudget - faceBudget;
            }
            else if(globalFaceEnergy > 0.0)
            {
                faceBudget = totalBudget;
            }
            else if(globalVolumeEnergy > 0.0)
            {
                volumeBudget = totalBudget;
            }
            std::size_t const faceExtra = faceBudget > static_cast<std::size_t>(globalFaceCells)
                ? (faceBudget - static_cast<std::size_t>(globalFaceCells)) : 0;
            std::size_t const volumeExtra = volumeBudget > static_cast<std::size_t>(globalVolumeCells)
                ? (volumeBudget - static_cast<std::size_t>(globalVolumeCells)) : 0;
            for(std::size_t i = 0; i < Ncells; ++i)
            {
                if(faceEnergyVec[i] > 0.0)
                {
                    std::size_t extra = 0;
                    if(faceExtra > 0 && globalFaceEnergy > 0.0)
                    {
                        double const exact = static_cast<double>(faceExtra) * (faceEnergyVec[i] / globalFaceEnergy);
                        if(std::isfinite(exact) && exact > 0.0)
                        {
                            extra = static_cast<std::size_t>(std::llround(exact));
                        }
                    }
                    nFacePhotonsVec[i] = 1 + extra;
                }
                if(volumeEmission && volumeEnergyVec[i] > 0.0)
                {
                    std::size_t extra = 0;
                    if(volumeExtra > 0 && globalVolumeEnergy > 0.0)
                    {
                        double const exact = static_cast<double>(volumeExtra) * (volumeEnergyVec[i] / globalVolumeEnergy);
                        if(std::isfinite(exact) && exact > 0.0)
                        {
                            extra = static_cast<std::size_t>(std::llround(exact));
                        }
                    }
                    nVolumePhotonsVec[i] = 1 + extra;
                }
                nPhotonsVec[i] = nFacePhotonsVec[i] + nVolumePhotonsVec[i];
            }
        }
        else
        {
            for(std::size_t i = 0; i < Ncells; ++i)
            {
                std::size_t const baseMin = owner_.parameters_.emissionFloorPhotonsPerCell > 0
                        ? owner_.parameters_.emissionFloorPhotonsPerCell
                        : owner_.parameters_.newPhotonsPerCell;
                // With explicit volume emission the thick cells hold nearly all the
                // energy but none of the escaping light, so the burn-in explores
                // every cell with the same packet count and leaves importance to the
                // learned allocation.
                std::size_t const baseMax = (owner_.postProcessVolumeEmission_ && owner_.postProcessVolumeEmissionExactBase_)
                        ? std::max<std::size_t>(baseMin, owner_.parameters_.newPhotonsPerCell)
                        : owner_.parameters_.newPhotonsPerCell * 20;
                nPhotonsVec[i] = source::PhotonCount(energyToCreateVec[i], globalTotalEnergy, totalParticles, baseMin, baseMax);
            }
        }

        if(!stratifiedBudget && owner_.sourceEmissionControlEnabled_)
        {
            double scoreSum = 0.0;
            if(std::isfinite(owner_.adaptiveSourceGlobalScoreSum_))
            {
                scoreSum = owner_.adaptiveSourceGlobalScoreSum_;
            }
            else
            {
                for(std::pair<std::size_t const, double> const &kv : owner_.adaptiveSourceScores_)
                {
                    if(std::isfinite(kv.second) && kv.second > 0.0)
                    {
                        scoreSum += std::pow(
                            kv.second, owner_.adaptiveSourceScorePower_);
                    }
                }
            }

            std::size_t const basePhotons = owner_.parameters_.newPhotonsPerCell * owner_.sourceEmissionBaseMultiplier_;
            std::size_t const maxPhotons = static_cast<std::size_t>(std::ceil(static_cast<double>(std::max<std::size_t>(1, owner_.parameters_.newPhotonsPerCell))
                * owner_.adaptiveSourceMaxFactor_ * owner_.adaptiveSourceObserverBudgetMultiplier_));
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
                std::size_t cellId = radiation_imc_detail::cellID(owner_.cells_[i]);
                auto const it = owner_.adaptiveSourceScores_.find(cellId);
                bool const learned = owner_.adaptiveSourceScoresEnabled_ and it != owner_.adaptiveSourceScores_.end() and std::isfinite(it->second) and it->second > 0.0;

                std::size_t photons = owner_.sourceEmissionIncludeUniformBase_ ? basePhotons : 0;
                if(owner_.sourceEmissionUseLearnedScores_ and learned)
                {
                    std::size_t learnedPhotons = owner_.parameters_.newPhotonsPerCell * owner_.sourceEmissionLearnedBoostFactor_;
                    if(scoreSum > 0.0 && owner_.sourceEmissionLearnedExtraBudget_ > 0)
                    {
                        learnedPhotons += static_cast<std::size_t>(std::ceil(
                            owner_.adaptiveSourceStrength_ * static_cast<double>(owner_.sourceEmissionLearnedExtraBudget_)
                            * std::pow(it->second, owner_.adaptiveSourceScorePower_) / scoreSum));
                    }
                    std::size_t const minLearned = static_cast<std::size_t>(std::ceil(
                        static_cast<double>(std::max<std::size_t>(1, owner_.parameters_.newPhotonsPerCell))
                        * owner_.adaptiveSourceLearnedMinFactor_));
                    learnedPhotons = std::max(learnedPhotons, minLearned);
                    if(owner_.adaptiveSourceLearnedMinPhotons_ > 0)
                    {
                        learnedPhotons = std::max(learnedPhotons, owner_.adaptiveSourceLearnedMinPhotons_);
                    }
                    if(owner_.adaptiveSourceLearnedMaxPhotons_ > 0)
                    {
                        learnedPhotons = std::min(learnedPhotons, owner_.adaptiveSourceLearnedMaxPhotons_);
                    }
                    photons = std::max(photons, learnedPhotons);
                }
                nPhotonsVec[i] = std::min(photons, std::max<std::size_t>(1, maxPhotons));
            }
        }

        std::size_t weightCappedCells = 0;
        std::size_t weightCapExtraPhotons = 0;
        // Exploration-fallback cells, for the provenance birth class only.
        bool const markExploration = owner_.postProcessProvenanceEnabled();
        if(markExploration)
        {
            owner_.postProcessExplorationCell_.assign(Ncells, 0);
        }
        else
        {
            owner_.postProcessExplorationCell_.clear();
        }
        if(owner_.postProcessExternalSourceMode_ && !stratifiedBudget)
        {
            for(std::size_t i = 0; i < Ncells; ++i)
            {
                if(energyToCreateVec[i] > 0.0 && nPhotonsVec[i] > 0 &&
                    owner_.postProcessLearnedMaxWeight_ > 0.0)
                {
                    // An allocated cell that emits far more than the escaping
                    // luminosity but gets few packets (rare escapes leave its
                    // learned variance small) would send packets carrying a
                    // large fraction of a generation's escaping energy; bound
                    // them like exploration packets.
                    double const wanted = std::ceil(energyToCreateVec[i] / owner_.postProcessLearnedMaxWeight_);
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
                    if(owner_.postProcessExplorationMaxWeight_ > 0.0)
                    {
                        double const wanted = std::ceil(energyToCreateVec[i] / owner_.postProcessExplorationMaxWeight_);
                        if(std::isfinite(wanted) && wanted > 1.0)
                            exploration = static_cast<std::size_t>(
                                std::min(wanted, maxPhotonsPerWeightBoundedCell));
                    }
                    nPhotonsVec[i] = exploration;
                    if(markExploration)
                    {
                        owner_.postProcessExplorationCell_[i] = 1;
                    }
                }
            }
        }
        owner_.lastSourcePhotonsPerCell_ = nPhotonsVec;
        owner_.lastSourceAllocationSummary_ = SourceAllocationSummary{};
        owner_.lastSourceAllocationSummary_.weightCappedCells = weightCappedCells;
        owner_.lastSourceAllocationSummary_.weightCapExtraPhotons = weightCapExtraPhotons;
        owner_.lastSourceAllocationSummary_.adaptiveEnabled =
            owner_.sourceEmissionControlEnabled_ && owner_.sourceEmissionUseLearnedScores_ && owner_.adaptiveSourceScoresEnabled_;
        std::vector<double> adaptiveScores;
        adaptiveScores.reserve(owner_.adaptiveSourceScores_.size());
        for(std::pair<std::size_t const, double> const &entry : owner_.adaptiveSourceScores_)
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
            owner_.lastSourceAllocationSummary_.adaptiveScoreP05 = percentile(0.05);
            owner_.lastSourceAllocationSummary_.adaptiveScoreP50 = percentile(0.50);
            owner_.lastSourceAllocationSummary_.adaptiveScoreP95 = percentile(0.95);
            owner_.lastSourceAllocationSummary_.adaptiveScoreMax = adaptiveScores.back();
            owner_.lastSourceAllocationSummary_.adaptiveScoreSpanLow = adaptiveScores.front();
            owner_.lastSourceAllocationSummary_.adaptiveScoreSpanHigh = adaptiveScores.back();
        }
        owner_.lastSourceAllocationSummary_.minPhotons = std::numeric_limits<std::size_t>::max();
        owner_.lastSourceAllocationSummary_.learnedMinPhotons = std::numeric_limits<std::size_t>::max();
        for(std::size_t i = 0; i < Ncells; ++i)
        {
            std::size_t const photons = nPhotonsVec[i];
            if(photons == 0)
            {
                continue;
            }
            ++owner_.lastSourceAllocationSummary_.sourceCells;
            owner_.lastSourceAllocationSummary_.totalPhotons += photons;
            owner_.lastSourceAllocationSummary_.minPhotons = std::min(owner_.lastSourceAllocationSummary_.minPhotons, photons);
            owner_.lastSourceAllocationSummary_.maxPhotons = std::max(owner_.lastSourceAllocationSummary_.maxPhotons, photons);
            if(photons > owner_.parameters_.newPhotonsPerCell)
            {
                ++owner_.lastSourceAllocationSummary_.boostedCells;
            }

            std::size_t cellId = radiation_imc_detail::cellID(owner_.cells_[i]);
            auto const it = owner_.adaptiveSourceScores_.find(cellId);
            bool const learned = owner_.adaptiveSourceScoresEnabled_ && it != owner_.adaptiveSourceScores_.end()
                && std::isfinite(it->second) && it->second > 0.0;
            if(learned)
            {
                ++owner_.lastSourceAllocationSummary_.learnedCells;
                owner_.lastSourceAllocationSummary_.learnedPhotons += photons;
                owner_.lastSourceAllocationSummary_.adaptiveScoreSum += it->second;
                owner_.lastSourceAllocationSummary_.learnedMinPhotons = std::min(owner_.lastSourceAllocationSummary_.learnedMinPhotons, photons);
                owner_.lastSourceAllocationSummary_.learnedMaxPhotons = std::max(owner_.lastSourceAllocationSummary_.learnedMaxPhotons, photons);
                if(photons >= 1000)
                {
                    ++owner_.lastSourceAllocationSummary_.learnedPhotonsAtLeast1000;
                }
                if(photons >= 2000)
                {
                    ++owner_.lastSourceAllocationSummary_.learnedPhotonsAtLeast2000;
                }
                if(photons > owner_.parameters_.newPhotonsPerCell)
                {
                    ++owner_.lastSourceAllocationSummary_.learnedBoostedCells;
                    owner_.lastSourceAllocationSummary_.learnedExtraPhotons += photons - owner_.parameters_.newPhotonsPerCell;
                }
            }
        }
        if(owner_.lastSourceAllocationSummary_.minPhotons == std::numeric_limits<std::size_t>::max())
        {
            owner_.lastSourceAllocationSummary_.minPhotons = 0;
        }
        if(owner_.lastSourceAllocationSummary_.learnedMinPhotons == std::numeric_limits<std::size_t>::max())
        {
            owner_.lastSourceAllocationSummary_.learnedMinPhotons = 0;
        }

        // Generation batching (owner_.sourceBatchFlush_, set by preStep): the
        // per-packet loop below hands over whole cells in batches and reserves
        // per batch.
        bool const batching = static_cast<bool>(owner_.sourceBatchFlush_) &&
                              owner_.generationBatchMaxPerRank_ > 0;
        if(!batching)
        {
            newParticles.reserve(owner_.lastSourceAllocationSummary_.totalPhotons);
        }

        source::Plan &plan = owner_.lastSourcePlan_;
        plan.reset(owner_.sourceRngStreamCounter_);
        plan.emissionCall = owner_.sourceEmissionCall_++;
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
            !owner_.parameters_.postProcess.enabled &&
            !owner_.postProcessExternalSourceMode_ &&
            !owner_.adaptiveSourceCellGroupScoresEnabled_ &&
            (!owner_.parameters_.withMultigroupOpacity ||
             owner_.opacity_->GetPortableThermalFrequencyLaw() != ThermalFrequencyLaw::Unsupported);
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
            (void) owner_.CreationRank();
            std::size_t localPlanned = 0;
            for(std::size_t i = 0; i < Ncells; ++i)
            {
                localPlanned += nPhotonsVec[i];
            }
            unsigned long long maxPlanned = static_cast<unsigned long long>(localPlanned);
    #ifdef STORM_WITH_MPI
            MPI_Allreduce(MPI_IN_PLACE, &maxPlanned, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
    #endif
            unsigned long long const limit = owner_.generationBatchMaxPerRank_;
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
            if(owner_.creationRank_ == 0 && batches > 1)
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
                owner_.sourceBatchFlush_(newParticles);
                // The sink moves the batch out; reserve the next one.
                std::vector<MCParticle>().swap(newParticles);
                ++nextBatch;
                newParticles.reserve(batchSizes[nextBatch]);
            }
        };

        for(std::size_t i = 0; i < Ncells; ++i)
        {
            flushBatchesBefore(i);
            CellT &cell = owner_.cells_[i];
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
                owner_.positionSampler_.BuildDecomposition(
                    owner_.componentGrid(), i, owner_.scratchDecomposition_);
                cellDecomposition = &owner_.scratchDecomposition_;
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
                        owner_.postProcessExternalSources_[externalSourceIndices[offset]].groupLuminosity;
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
                            sampling[g] = (1.0 - owner_.adaptiveGroupStrength_) * physical[g]
                                + owner_.adaptiveGroupStrength_ * learnedPdf[g];
                        }
                        double floorPerGroup = (nPhysGroups > 0) ? owner_.adaptiveGroupPdfFloor_ / static_cast<double>(nPhysGroups) : 0.0;
                        GroupArray lowerBound{};
                        GroupArray upperBound{};
                        double lowerTotal = 0.0;
                        double upperTotal = 0.0;
                        for(std::size_t g = 0; g < NumGroups; ++g)
                        {
                            if(physical[g] > 0.0)
                            {
                                lowerBound[g] = std::max(floorPerGroup, physical[g] / owner_.adaptiveGroupMaxWeightCorrection_);
                                upperBound[g] = std::min(1.0, owner_.adaptiveGroupMaxBias_ * physical[g]);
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
                                        || correction > owner_.adaptiveGroupMaxWeightCorrection_ * (1.0 + 1e-10)
                                        || sampling[g] > owner_.adaptiveGroupMaxBias_ * physical[g] * (1.0 + 1e-10))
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

            bool useGroupFreqSampling = owner_.adaptiveSourceCellGroupScoresEnabled_
                && owner_.parameters_.withMultigroupOpacity
                && (!owner_.parameters_.withCompton || owner_.parameters_.postProcess.enabled);
            GroupArray physicalPdf{};
            GroupArray samplingPdf{};
            bool groupPdfValid = false;
            bool groupScoreAvailable = false;
            // With external sources this pdf serves the face packets (a cell
            // without source faces has no face spectrum to build); volume
            // packets get their own below, from the cell's thermal spectrum.
            bool const cellHasFacePackets = !owner_.postProcessExternalSourceMode_ ||
                externalSourceOffsets[i] != externalSourceOffsets[i + 1];
            GroupArray const *cellGroupScores = nullptr;
            bool cellMultiFaceTempDiffers = false;
            if(useGroupFreqSampling && cellHasFacePackets)
            {
                std::size_t cellId = radiation_imc_detail::cellID(cell);
                auto it = owner_.adaptiveSourceCellGroupScores_.find(cellId);
                if(it != owner_.adaptiveSourceCellGroupScores_.end())
                {
                    groupScoreAvailable = true;
                    cellGroupScores = &it->second;
                    PostProcessExternalSource const *repSource =
                        (owner_.postProcessExternalSourceMode_ &&
                         externalSourceOffsets[i] < externalSourceOffsets[i + 1])
                        ? &owner_.postProcessExternalSources_[externalSourceIndices[externalSourceOffsets[i]]]
                        : nullptr;
                    if(repSource != nullptr && !owner_.postProcessExternalSourceGroupSpectra_)
                    {
                        double const refT = repSource->spectrumTemperature;
                        for(std::size_t off = externalSourceOffsets[i] + 1;
                            off < externalSourceOffsets[i + 1]; ++off)
                        {
                            if(owner_.postProcessExternalSources_[externalSourceIndices[off]].spectrumTemperature != refT)
                            {
                                cellMultiFaceTempDiffers = true;
                                break;
                            }
                        }
                    }
                    physicalPdf = !owner_.postProcessExternalSourceMode_
                        ? owner_.opacity_->GetThermalGroupPdf(
                            cell, owner_.energyBoundaries_)
                        : owner_.postProcessExternalSourceGroupSpectra_
                            ? cellFaceGroupLuminosity(i)
                            : owner_.observerProcess_->buildPostProcessExternalSourcePlanckPdf(cell, repSource);
                    groupPdfValid = buildGroupSamplingPdf(physicalPdf, it->second, samplingPdf);
                }
            }
            if(useGroupFreqSampling && groupScoreAvailable && !groupPdfValid)
            {
                ++owner_.lastGroupSamplingDiagnostics_.invalidPdfFallback;
                owner_.lastGroupSamplingDiagnostics_.invalidPdfFallbackPackets += nPhotonsCell;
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
               owner_.postProcessGroupFleck_ && i < owner_.postProcessGroupOutsideBits_.size())
            {
                auto const it = owner_.adaptiveSourceCellGroupScores_.find(radiation_imc_detail::cellID(cell));
                if(it != owner_.adaptiveSourceCellGroupScores_.end())
                {
                    GroupArray const thermalPdf =
                        owner_.opacity_->GetThermalGroupPdf(cell, owner_.energyBoundaries_);
                    std::uint16_t const bits = owner_.postProcessGroupOutsideBits_[i];
                    for(std::size_t g = 0; g < NumGroups; ++g)
                    {
                        volumePhysicalPdf[g] = ((bits >> g) & 1u) ? thermalPdf[g] : 0.0;
                    }
                    volumePdfValid = buildGroupSamplingPdf(volumePhysicalPdf, it->second, volumeSamplingPdf);
                    if(!volumePdfValid)
                    {
                        ++owner_.lastGroupSamplingDiagnostics_.invalidPdfFallback;
                    }
                }
            }

            double cellLabEnergy = 0.0;
            PointT cellLabMomentum{};
            if(legacyEntry >= plan.entryCount() || plan.entryCell[legacyEntry] != i)
            {
                throw StormError("Source emission loop is out of step with the source plan");
            }
            std::size_t const nFaceCell = stratifiedBudget ? nFacePhotonsVec[i] : 0;
            std::size_t const nVolumeCell = stratifiedBudget ? nVolumePhotonsVec[i] : 0;
            for(std::size_t j = 0; j < nPhotonsCell; ++j)
            {
                MCParticle particle;
                owner_.lifecycleProcess_->initializeParticleRNG(particle);
                bool volumePacket = false;
                double packetEnergy = energyPerPhoton;
                PostProcessExternalSource const *selectedSourcePtr = nullptr;
                // Face packets of faces with group spectra: the group chosen
                // with the face, and the weight correction of that choice.
                std::size_t faceGroup = NumGroups;
                double faceGroupCorrection = 1.0;
                if(owner_.postProcessExternalSourceMode_)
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
                    bool chooseVolume = false;
                    if(stratifiedBudget)
                    {
                        if(j < nFaceCell)
                        {
                            chooseVolume = false;
                            packetEnergy = faceEnergyVec[i] / static_cast<double>(nFaceCell);
                        }
                        else
                        {
                            chooseVolume = true;
                            packetEnergy = volumeEnergy / static_cast<double>(nVolumeCell);
                        }
                    }
                    else
                    {
                        // Split packets between the face sources and the volume
                        // term in proportion to their energy.
                        chooseVolume = volumeEnergy > 0.0 &&
                            (begin == end || owner_.lifecycleProcess_->randomUnitOpen(particle) * energyToCreate < volumeEnergy);
                    }
                    if(chooseVolume)
                    {
                        volumePacket = true;
                        particle = this->generateSingleParticle(i, cell, cellDecomposition);
                    }
                    else if(owner_.postProcessExternalSourceGroupSpectra_)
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
                        double const groupTarget = owner_.lifecycleProcess_->randomUnitOpen(particle);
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
                        faceGroupCorrection = groupPdfValid
                            ? (cellGroups[group] / cellTotal) / samplingPdf[group] : 1.0;
                        double const faceTarget = owner_.lifecycleProcess_->randomUnitOpen(particle) * cellGroups[group];
                        double cumulative = 0.0;
                        std::size_t selectedSource = std::numeric_limits<std::size_t>::max();
                        for(std::size_t offset = begin; offset < end; ++offset)
                        {
                            std::size_t const sourceIndex = externalSourceIndices[offset];
                            double const value = owner_.postProcessExternalSources_[sourceIndex].groupLuminosity[group];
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
                        selectedSourcePtr = &owner_.postProcessExternalSources_[selectedSource];
                        particle = owner_.observerProcess_->generatePostProcessExternalSourceParticle(
                            i, cell, *selectedSourcePtr);
                    }
                    else
                    {
                        double const faceEnergy = faceEnergyVec[i];
                        double const totalLuminosity = faceEnergy / fullDt;
                        double const target = owner_.lifecycleProcess_->randomUnitOpen(particle) * totalLuminosity;
                        double cumulative = 0.0;
                        std::size_t selectedSource = externalSourceIndices[end - 1];
                        for(std::size_t offset = begin; offset < end; ++offset)
                        {
                            std::size_t const sourceIndex = externalSourceIndices[offset];
                            cumulative += owner_.postProcessExternalSources_[sourceIndex].luminosity;
                            if(target <= cumulative)
                            {
                                selectedSource = sourceIndex;
                                break;
                            }
                        }
                        selectedSourcePtr = &owner_.postProcessExternalSources_[selectedSource];
                        particle = owner_.observerProcess_->generatePostProcessExternalSourceParticle(i, cell, *selectedSourcePtr);
                    }
                }
                else
                {
                    particle = this->generateSingleParticle(i, cell, cellDecomposition);
                }
                // Volume packets sample the thermal emission spectrum of the
                // cell (kappa_a B_nu), not the face Planck spectrum, through
                // their own learned group pdf (volumeSamplingPdf).
                bool const faceSpectrum = owner_.postProcessExternalSourceMode_ && !volumePacket;
                bool const stationaryLabFaceEmission =
                    faceSpectrum && owner_.postProcessExternalSourceAbsorbInward_;
                bool const movingFrame =
                    (owner_.parameters_.withHydro && !owner_.parameters_.MMC &&
                     !owner_.parameters_.staticScatterers) ||
                    (owner_.parameters_.postProcess.enabled &&
                     owner_.parameters_.postProcess.useCellVelocities);
                particle.cellID = radiation_imc_detail::cellID(cell);
                particle.sourceCellID = particle.cellID;
                particle.timeLeft = fullDt * owner_.lifecycleProcess_->randomUnitOpen(particle);

                double weightCorrection = 1.0;
                bool usedGroupFrequencySampling = false;
                // The group came from a learned pdf (birth diagnostics only).
                bool learnedGroup = false;

                if(volumePacket && owner_.postProcessGroupFleck_ &&
                   owner_.parameters_.withMultigroupOpacity &&
                   i < owner_.postProcessGroupOutsideBits_.size())
                {
                    // Volume packets carry only the groups whose Fleck factor
                    // is 1 in this cell, weighted by the thermal spectrum.
                    GroupArray const thermalPdf =
                        owner_.opacity_->GetThermalGroupPdf(cell, owner_.energyBoundaries_);
                    std::uint16_t const bits = owner_.postProcessGroupOutsideBits_[i];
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
                            double const target = owner_.lifecycleProcess_->randomUnitOpen(particle);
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
                            auto &diagnostics = owner_.lastGroupSamplingDiagnostics_;
                            diagnostics.weightCorrectionMin = diagnostics.weightCorrectionCount == 0
                                ? weightCorrection : std::min(diagnostics.weightCorrectionMin, weightCorrection);
                            diagnostics.weightCorrectionMax = diagnostics.weightCorrectionCount == 0
                                ? weightCorrection : std::max(diagnostics.weightCorrectionMax, weightCorrection);
                            diagnostics.weightCorrectionSum += weightCorrection;
                            ++diagnostics.weightCorrectionCount;
                            ++diagnostics.totalSampled;
                            diagnostics.sampledEnergy += packetEnergy;
                        }
                        else
                        {
                            double const target = owner_.lifecycleProcess_->randomUnitOpen(particle) * allowedTotal;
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
                        double const freqCo = owner_.opacity_->SampleThermalEnergyInGroup(
                            cell, selectedGroup, owner_.lifecycleProcess_->randomUnitOpen(particle),
                            owner_.energyBoundaries_);
                        if(movingFrame)
                        {
                            double D = radiation_imc_detail::computeDopplerShift<PointT>(
                                particle, cell, owner_.lightSpeed());
                            particle.frequency = freqCo / D;
                            particle.weight = (packetEnergy / D) * weightCorrection;
                        }
                        else
                        {
                            particle.frequency = freqCo;
                            particle.weight = packetEnergy * weightCorrection;
                        }
                        usedGroupFrequencySampling = true;
                    }
                }

                if(faceSpectrum && faceGroup < NumGroups)
                {
                    // The face spectrum gives the luminosity per group only:
                    // within the group the frequency is uniform in log energy.
                    double const left = owner_.energyBoundaries_[faceGroup];
                    double const right = owner_.energyBoundaries_[faceGroup + 1];
                    double freqCo = (left > 0.0 && right > left)
                        ? left * std::pow(right / left, owner_.lifecycleProcess_->randomUnitOpen(particle))
                        : 0.5 * (left + right);
                    owner_.lifecycleProcess_->clampFrequencyToBounds(freqCo);
                    weightCorrection = faceGroupCorrection;
                    if(groupPdfValid)
                    {
                        learnedGroup = true;
                        auto &diagnostics = owner_.lastGroupSamplingDiagnostics_;
                        diagnostics.weightCorrectionMin = diagnostics.weightCorrectionCount == 0
                            ? weightCorrection : std::min(diagnostics.weightCorrectionMin, weightCorrection);
                        diagnostics.weightCorrectionMax = diagnostics.weightCorrectionCount == 0
                            ? weightCorrection : std::max(diagnostics.weightCorrectionMax, weightCorrection);
                        diagnostics.weightCorrectionSum += weightCorrection;
                        ++diagnostics.weightCorrectionCount;
                        ++diagnostics.totalSampled;
                        diagnostics.sampledEnergy += packetEnergy;
                    }
                    if(movingFrame)
                    {
                        double D = radiation_imc_detail::computeDopplerShift<PointT>(
                            particle, cell, owner_.lightSpeed());
                        particle.frequency = freqCo / D;
                        particle.weight = stationaryLabFaceEmission
                            ? (packetEnergy * weightCorrection)
                            : ((packetEnergy / D) * weightCorrection);
                    }
                    else
                    {
                        particle.frequency = freqCo;
                        particle.weight = packetEnergy * weightCorrection;
                    }
                    usedGroupFrequencySampling = true;
                }
                else if(groupPdfValid && !volumePacket)
                {
                    GroupArray facePhysicalPdf = physicalPdf;
                    GroupArray faceSamplingPdf = samplingPdf;
                    bool facePdfValid = true;
                    if(faceSpectrum && cellMultiFaceTempDiffers &&
                       selectedSourcePtr != nullptr && cellGroupScores != nullptr)
                    {
                        facePhysicalPdf = owner_.observerProcess_->buildPostProcessExternalSourcePlanckPdf(
                            cell, selectedSourcePtr);
                        facePdfValid = buildGroupSamplingPdf(facePhysicalPdf, *cellGroupScores, faceSamplingPdf);
                    }
                    if(facePdfValid)
                    {
                        double rndGroup = owner_.lifecycleProcess_->randomUnitOpen(particle);
                        double cumul = 0.0;
                        std::size_t selectedGroup = NumGroups - 1;
                        for(std::size_t g = 0; g < NumGroups; ++g)
                        {
                            cumul += faceSamplingPdf[g];
                            if(rndGroup <= cumul)
                            {
                                selectedGroup = g;
                                break;
                            }
                        }
                        double freqCo = 0.0;

                        if(faceSamplingPdf[selectedGroup] > 0.0)
                        {
                            weightCorrection = facePhysicalPdf[selectedGroup] / faceSamplingPdf[selectedGroup];
                            if(weightCorrection > owner_.adaptiveGroupMaxWeightCorrection_)
                            {
                                ++owner_.lastGroupSamplingDiagnostics_.weightCorrectionFallback;
                            }
                            else if(weightCorrection > 0.0 && std::isfinite(weightCorrection))
                            {
                                if(owner_.lastGroupSamplingDiagnostics_.weightCorrectionCount == 0)
                                {
                                    owner_.lastGroupSamplingDiagnostics_.weightCorrectionMin = weightCorrection;
                                }
                                else
                                {
                                    owner_.lastGroupSamplingDiagnostics_.weightCorrectionMin = std::min(owner_.lastGroupSamplingDiagnostics_.weightCorrectionMin, weightCorrection);
                                }
                                if(owner_.lastGroupSamplingDiagnostics_.weightCorrectionCount == 0)
                                {
                                    owner_.lastGroupSamplingDiagnostics_.weightCorrectionMax = weightCorrection;
                                }
                                else
                                {
                                    owner_.lastGroupSamplingDiagnostics_.weightCorrectionMax = std::max(owner_.lastGroupSamplingDiagnostics_.weightCorrectionMax, weightCorrection);
                                }
                                owner_.lastGroupSamplingDiagnostics_.weightCorrectionSum += weightCorrection;
                                ++owner_.lastGroupSamplingDiagnostics_.weightCorrectionCount;
                                ++owner_.lastGroupSamplingDiagnostics_.totalSampled;
                                owner_.lastGroupSamplingDiagnostics_.sampledEnergy += packetEnergy;
                                double rndFreq = owner_.lifecycleProcess_->randomUnitOpen(particle);
                                freqCo = faceSpectrum
                                    ? (selectedSourcePtr != nullptr
                                        ? owner_.observerProcess_->samplePostProcessExternalSourcePlanckFrequencyInGroup(cell, *selectedSourcePtr, selectedGroup, particle)
                                        : owner_.observerProcess_->samplePostProcessExternalSourcePlanckFrequencyInGroup(cell, selectedGroup))
                                    : owner_.opacity_->SampleThermalEnergyInGroup(cell, selectedGroup, rndFreq, owner_.energyBoundaries_);
                                usedGroupFrequencySampling = true;
                                learnedGroup = true;
                            }
                            else
                            {
                                ++owner_.lastGroupSamplingDiagnostics_.weightCorrectionFallback;
                            }
                        }
                        else
                        {
                            ++owner_.lastGroupSamplingDiagnostics_.weightCorrectionFallback;
                        }

                        if(usedGroupFrequencySampling && movingFrame)
                        {
                            double D = radiation_imc_detail::computeDopplerShift<PointT>(particle, cell, owner_.lightSpeed());
                            particle.frequency = freqCo / D;
                            particle.weight = stationaryLabFaceEmission
                                ? (packetEnergy * weightCorrection)
                                : ((packetEnergy / D) * weightCorrection);
                        }
                        else if(usedGroupFrequencySampling)
                        {
                            particle.frequency = freqCo;
                            particle.weight = packetEnergy * weightCorrection;
                        }
                    }
                }

                if(!usedGroupFrequencySampling && movingFrame)
                {
                    double D = radiation_imc_detail::computeDopplerShift<PointT>(particle, cell, owner_.lightSpeed());
                    if(owner_.parameters_.withMultigroupOpacity)
                    {
                        double rnd = owner_.lifecycleProcess_->randomUnitOpen(particle);
                        double freqCo = faceSpectrum
                            ? (selectedSourcePtr != nullptr
                                ? owner_.observerProcess_->samplePostProcessExternalSourcePlanckFrequency(cell, *selectedSourcePtr, particle)
                                : owner_.observerProcess_->samplePostProcessExternalSourcePlanckFrequency(cell))
                            : owner_.opacity_->GetThermalEnergy(cell, rnd, owner_.energyBoundaries_);
                        particle.frequency = freqCo / D;
                    }
                    particle.weight = stationaryLabFaceEmission
                        ? packetEnergy
                        : (packetEnergy / D);
                }
                else if(!usedGroupFrequencySampling)
                {
                    if(owner_.parameters_.withMultigroupOpacity)
                    {
                        particle.frequency = faceSpectrum
                            ? (selectedSourcePtr != nullptr
                                ? owner_.observerProcess_->samplePostProcessExternalSourcePlanckFrequency(cell, *selectedSourcePtr, particle)
                                : owner_.observerProcess_->samplePostProcessExternalSourcePlanckFrequency(cell))
                            : owner_.opacity_->GetThermalEnergy(cell, owner_.lifecycleProcess_->randomUnitOpen(particle), owner_.energyBoundaries_);
                    }
                    particle.weight = packetEnergy;
                }

                // Marshak (absorbInward) CER birth into a DDMC-eligible cell:
                // AFTER sampling frequency, check whether comoving h*nu_co < E_{g_cut,i}.
                // Only DDMC-band packets enter DDMC directly with weight scaled by the
                // Densmore (2006) conversion coefficient C(tau_f, omega_eff,i); rejected
                // fraction (1 - C) is credited to both emittedEnergy and coreSinkEnergy.
                // Optically thin high-frequency packets (h*nu_co >= E_{g_cut,i}) remain
                // unattenuated in IMC!
                if(stationaryLabFaceEmission &&
                   selectedSourcePtr != nullptr &&
                   owner_.parameters_.withDDMC &&
                   i < owner_.ddmcCellData_.size() &&
                   owner_.ddmcCellData_[i].eligible)
                {
                    auto const &ddmcData = owner_.ddmcCellData_[i];
                    double comovingFreq = particle.frequency;
                    if(movingFrame && owner_.parameters_.withMultigroupOpacity)
                    {
                        MCParticle comovingProbe = particle;
                        radiation_imc_detail::lorentzTransformToComoving<PointT>(
                            comovingProbe, cell, owner_.lightSpeed());
                        comovingFreq = comovingProbe.frequency;
                    }
                    bool inDDMCBand = true;
                    if(owner_.parameters_.withMultigroupDDMC &&
                       owner_.parameters_.withMultigroupOpacity)
                    {
                        if(ddmcData.groupCutoff == 0)
                        {
                            inDDMCBand = false;
                        }
                        else if(ddmcData.groupCutoff < NumGroups)
                        {
                            inDDMCBand = (comovingFreq < owner_.energyBoundaries_[ddmcData.groupCutoff]);
                        }
                    }
                    if(inDDMCBand)
                    {
                        PointT const &cellCenter = owner_.componentGrid().GetMeshPoint(i);
                        PointT srcNormal = selectedSourcePtr->outwardNormal;
                        double const nMag = fastabs(srcNormal);
                        if(nMag > 0.0 && std::isfinite(nMag))
                        {
                            srcNormal = srcNormal / nMag;
                        }
                        double const dFace = std::abs(ScalarProd(selectedSourcePtr->location - cellCenter, srcNormal));
                        double sigDiffForFace = ddmcData.sigmaDiffusion;
                        double omegaForFace = ddmcData.singleScatterAlbedo;
                        if(owner_.parameters_.withCompton &&
                           owner_.parameters_.withMultigroupDDMC &&
                           owner_.parameters_.withMultigroupOpacity &&
                           i < owner_.comptonData_.size() &&
                           owner_.comptonData_[i].active &&
                           i < owner_.factorFleck_.size() &&
                           owner_.factorFleck_[i] > 0.0)
                        {
                            double const f = owner_.factorFleck_[i];
                            std::size_t const g0 = std::min(
                                owner_.opacity_->findGroup(comovingFreq, owner_.energyBoundaries_),
                                ddmcData.groupCutoff > 0 ? ddmcData.groupCutoff - 1 : std::size_t{0});
                            ComptonCellData const &cdata = owner_.comptonData_[i];
                            double const c = owner_.lightSpeed();
                            double const sigA_g0 = cdata.absorptionOpacity[g0];
                            double const sigS_g0 = std::max(0.0, cdata.comptonOutRate[g0] + cdata.comptonInGroupRate[g0]);
                            double const sigT_g0 = sigA_g0 + sigS_g0;
                            double const D_g0 = (sigT_g0 > 0.0 && std::isfinite(sigT_g0))
                                ? (c / (3.0 * sigT_g0))
                                : ddmcData.diffusionCoefficient;
                            double const D_eff = f * D_g0 + (1.0 - f) * ddmcData.diffusionCoefficient;
                            if(D_eff > 0.0 && std::isfinite(D_eff))
                            {
                                sigDiffForFace = c / (3.0 * D_eff);
                            }
                            double const omegaEff_g0 = (f * sigA_g0 > 0.0)
                                ? (sigS_g0 / (f * sigA_g0 + sigS_g0))
                                : 1.0;
                            omegaForFace = std::isfinite(ddmcData.singleScatterAlbedo)
                                ? (f * omegaEff_g0 + (1.0 - f) * ddmcData.singleScatterAlbedo)
                                : omegaEff_g0;
                        }
                        double C = ddmc::Densmore2006CellCoefficient(
                            sigDiffForFace, omegaForFace, dFace);
                        if(!ddmc::IsProbabilisticDensmore2006Coefficient(C))
                        {
                            double const denom = sigDiffForFace * dFace + ddmc::ExtrapolationLength;
                            C = (denom > 0.0 && std::isfinite(denom)) ? (4.0 / (3.0 * denom)) : 1.0;
                        }
                        C = std::clamp(C, 0.0, 1.0);

                        double const w0Lab = particle.weight;
                        double const rejectedEnergy = (1.0 - C) * w0Lab;
                        double const admittedLab = C * w0Lab;

                        particle.weight = admittedLab;
                        if(movingFrame)
                        {
                            radiation_imc_detail::lorentzTransformToComoving<PointT>(
                                particle, cell, owner_.lightSpeed());
                            if(owner_.parameters_.withMultigroupOpacity)
                            {
                                owner_.lifecycleProcess_->clampFrequencyToBounds(particle.frequency);
                            }
                        }
                        double const admittedCo = particle.weight;
                        double const dopplerWork = admittedCo - admittedLab;

                        double const extraEmitted = rejectedEnergy + (admittedLab - admittedCo);
                        if(extraEmitted != 0.0)
                        {
                            std::vector<MCParticle> const emptyParticles;
                            owner_.lifecycleProcess_->recordEmittedEnergy(emptyParticles, extraEmitted);
                        }
                        if(owner_.observer_)
                        {
                            if(rejectedEnergy != 0.0)
                            {
                                owner_.observer_->addCoreSinkEnergy(rejectedEnergy);
                            }
                            if(dopplerWork != 0.0)
                            {
                                owner_.observer_->addDopplerWork(dopplerWork);
                            }
                        }

                        if(!(admittedCo > 0.0))
                        {
                            continue;
                        }

                        particle.location = cellCenter;
                        particle.velocity = owner_.lifecycleProcess_->sampleRandomVelocity(cell, particle);
                    #ifdef MONTECARLO_POLARIZATION
                        if(owner_.polarizationEnabled())
                        {
                            polarization::resetUnpolarized<PointT>(particle);
                        }
                    #endif
                        particle.radiationState.set(RadiationTransportState<PointT>::DDMCMode);
                        particle.radiationState.set(RadiationTransportState<PointT>::DDMCCellResident);
                        particle.radiationState.set(RadiationTransportState<PointT>::DDMCComovingFrame);
                        particle.radiationState.clearPendingFlux();
                        owner_.notePostProcessRepresentation(particle);
                        owner_.notePostProcessStochasticEvent(particle);

                        // Credit -w_co * n_cell_out = +w_co * srcNormal to ddmcFluxRhsIntegrated_[i]
                        // (selectedSourcePtr->outwardNormal points from interior core INTO cell i).
                        if(i < owner_.ddmcFluxRhsIntegrated_.size())
                        {
                            owner_.ddmcFluxRhsIntegrated_[i] += admittedCo * srcNormal;
                        }
                    }
                }
                owner_.lifecycleProcess_->setInitialWeightFromWeight(particle);
                particle.birthGroup = provenance::kUnknownGroup;
                particle.provenance0 = 0;
                particle.provenance1 = 0;
                if(owner_.parameters_.postProcess.enabled && owner_.parameters_.withMultigroupOpacity)
                {
                    // Completed birth: lab-frame group and birth weight.
                    std::size_t const birthGroup =
                        owner_.opacity_->findGroup(particle.frequency, owner_.energyBoundaries_);
                    std::size_t const kind = GroupSamplingDiagnostics::birthKind(faceSpectrum, learnedGroup);
                    ++owner_.lastGroupSamplingDiagnostics_.birthCount[kind][birthGroup];
                    owner_.lastGroupSamplingDiagnostics_.birthEnergy[kind][birthGroup] += particle.weight;
                    bool const exploration = i < owner_.postProcessExplorationCell_.size() &&
                        owner_.postProcessExplorationCell_[i] != 0;
                    particle.birthGroup = static_cast<std::uint8_t>(birthGroup);
                    particle.provenance0 = provenance::birthBits(static_cast<unsigned>(kind), exploration);
                    if(owner_.postProcessProvenanceEnabled())
                    {
                        std::size_t const birthClass = kind + (exploration ? 4u : 0u);
                        auto &d = owner_.lastGroupSamplingDiagnostics_;
                        ++d.birthWeightHistogram[birthClass][GroupSamplingDiagnostics::birthWeightBin(particle.weight)];
                        d.birthWeightMax[birthClass] = std::max(d.birthWeightMax[birthClass], particle.weight);
                    }
                }
                source::AddPacketFourMomentum(particle.weight, particle.velocity,
                    owner_.inverseLightSpeedSquared(), cellLabEnergy, cellLabMomentum);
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
    typename Owner::MCParticle generateSingleParticle(std::size_t cellIndex, const CellT &cell, const PositionDecomposition *decomposition)
    {
        MCParticle particle;
        owner_.lifecycleProcess_->initializeParticleRNG(particle);
        particle.id = std::numeric_limits<std::size_t>::max();
        particle.cellIndex = cellIndex;
        particle.cellID = radiation_imc_detail::cellID(cell);
        particle.sourceCellID = particle.cellID;
        particle.frequency = 0.0;
        const auto &gridData = owner_.componentGridData();
        if(not gridData.tetOffsets.empty() and gridData.tetOffsets.size() == owner_.componentGrid().GetPointNo() + 1 and not gridData.cellCenters.empty())
        {
            const source::SampleViews<PointT> views = this->hostSampleViews();
            particle.location = source::SamplePositionFromTetTables(views, cellIndex, particle.rngKey, particle.rngCounter);
        }
        else if constexpr(kSamplerHasDecomposition)
        {
            if(decomposition != nullptr)
            {
                particle.location = owner_.positionSampler_.Sample(owner_.componentGrid(), cellIndex, *decomposition, particle.rngKey, particle.rngCounter);
            }
            else
            {
                owner_.positionSampler_.BuildDecomposition(owner_.componentGrid(), cellIndex, owner_.scratchDecomposition_);
                particle.location = owner_.positionSampler_.Sample(owner_.componentGrid(), cellIndex, owner_.scratchDecomposition_, particle.rngKey, particle.rngCounter);
            }
        }
        else
        {
            (void) decomposition;
            particle.location = owner_.positionSampler_(owner_.componentGrid(), cellIndex, owner_.rng_, owner_.dist_);
        }
        if(owner_.componentGrid().IsPointOutsideBox(particle.location))
        {
            PointT meshPoint = owner_.componentGrid().GetMeshPoint(cellIndex);
            PointT original = particle.location;
            PointT direction = meshPoint - original;
            double t = 1e-8;
            while(owner_.componentGrid().IsPointOutsideBox(particle.location) && t < 1.0)
            {
                particle.location = original + t * direction;
                t *= 2;
            }
            particle.location = particle.location + 1e-8 * (meshPoint - particle.location);
        }

        particle.velocity = owner_.lifecycleProcess_->sampleRandomVelocity(cell, particle);

    #ifdef MONTECARLO_POLARIZATION
        if(owner_.polarizationEnabled())
        {
            polarization::resetUnpolarized<PointT>(particle);
        }
    #endif

        if((owner_.parameters_.withHydro && !owner_.parameters_.MMC &&
            !owner_.parameters_.staticScatterers) ||
            (owner_.parameters_.postProcess.enabled && owner_.parameters_.postProcess.useCellVelocities))
        {
            radiation_imc_detail::lorentzTransformToLab<PointT>(
                particle, cell, owner_.lightSpeed());
    #ifdef MONTECARLO_POLARIZATION
            if(owner_.polarizationEnabled())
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

    std::vector<typename Owner::MCParticle> generateInitialParticles(std::size_t particlesPerCell)
    {
        if(particlesPerCell == 0)
        {
            return {};
        }

        std::vector<MCParticle> result;
        const std::size_t Ncells = owner_.componentGrid().GetPointNo();
        result.reserve(Ncells * particlesPerCell);

        const std::size_t Ngroups = owner_.energyBoundaries_.empty() ? 0 : owner_.energyBoundaries_.size() - 1;
        // Thinned Compton births sit at the comoving group centres, like thermal
        // emission and reconciliation, so h = 1/eps exactly (plan section 0).  The
        // centres come from the opacity: comptonGroupCenters_ is set only by the
        // first Compton precomputation, after this census is built.
        bool const centreBirths = owner_.parameters_.withCompton and owner_.parameters_.withMultigroupOpacity and
            owner_.parameters_.comptonThinnedEvents();
        GroupArray birthCentres{};
        if(centreBirths)
        {
            birthCentres = owner_.opacity_->getEnergyCenters(owner_.energyBoundaries_);
        }

        for(std::size_t i = 0; i < Ncells; ++i)
        {
            const double totalErad = owner_.lifecycleProcess_->totalRadiationEnergy(i);
            if(totalErad <= 0.0)
            {
                continue;
            }

            std::vector<double> cumulativePlanck;
            if(owner_.parameters_.withMultigroupOpacity && Ngroups > 0)
            {
                cumulativePlanck.resize(Ngroups + 1);
                cumulativePlanck[0] = 0.0;
                if(owner_.parameters_.withCompton)
                {
                    for(std::size_t g = 1; g <= Ngroups; ++g)
                    {
                        double const groupEnergy = std::max(0.0, owner_.traits_.groupEnergyPerMass(owner_.cells_[i], g - 1) * owner_.lifecycleProcess_->density(i) * owner_.componentGrid().GetVolume(i));
                        cumulativePlanck[g] = cumulativePlanck[g - 1] + groupEnergy;
                    }
                }
                else
                {
                    double const kT =
                        units::k_boltz * owner_.cells_[i].temperature;
                    for(std::size_t g = 1; g <= Ngroups; ++g)
                    {
                        double const a = owner_.energyBoundaries_[g - 1] / kT;
                        double const b = owner_.energyBoundaries_[g] / kT;
                        cumulativePlanck[g] =
                            planck_integral::planck_integral(a, b) +
                            cumulativePlanck[g - 1];
                    }
                }
            }

            const double weightPerPhoton = totalErad / static_cast<double>(particlesPerCell);
            for(std::size_t j = 0; j < particlesPerCell; ++j)
            {
                MCParticle particle = this->generateSingleParticle(i, owner_.cells_[i]);
                double comovingFrequency = 0.0;
                if(owner_.parameters_.withMultigroupOpacity and not cumulativePlanck.empty())
                {
                    double rnd = owner_.lifecycleProcess_->randomUnitOpen(particle);
                    double const total = cumulativePlanck.back();
                    if(owner_.parameters_.withCompton)
                    {
                        rnd *= total;
                    }
                    comovingFrequency = STORM::LinearInterpolation(cumulativePlanck, owner_.energyBoundaries_, rnd);
                    if(centreBirths)
                    {
                        auto const upper = std::upper_bound(cumulativePlanck.begin(), cumulativePlanck.end(), rnd);
                        std::size_t group = static_cast<std::size_t>(std::distance(cumulativePlanck.begin(), upper));
                        group = std::min(std::max<std::size_t>(group, 1), Ngroups) - 1;
                        comovingFrequency = birthCentres[group];
                    }
                }
                if(owner_.parameters_.withCompton)
                {
                    owner_.comptonProcess_->setPacketFromComovingState(particle, owner_.cells_[i], comovingFrequency, weightPerPhoton);
                }
                else
                {
                    particle.weight = weightPerPhoton;
                    if(owner_.parameters_.withMultigroupOpacity and not cumulativePlanck.empty())
                    {
                        particle.frequency = comovingFrequency;
                        owner_.lifecycleProcess_->clampFrequencyToBounds(particle.frequency);
                    }
                }
                owner_.lifecycleProcess_->setInitialWeightFromWeight(particle);
                result.push_back(particle);
            }
        }
        return result;
    }

    void splitComptonRiskyParticles(std::vector<MCParticle> &particles, double fullDt)
    {
        owner_.comptonDataReusableInPreStep_ = false;
        if(owner_.parameters_.postProcess.enabled or not owner_.parameters_.withCompton or not owner_.parameters_.withMultigroupOpacity)
        {
            return;
        }

        std::size_t const Ncells = owner_.componentGrid().GetPointNo();
        owner_.factorFleck_.assign(Ncells, 1.0);
        owner_.planckOpacities_.assign(Ncells, 0.0);
        owner_.comptonProcess_->precomputeComptonData(fullDt);
        owner_.comptonDataReusableInPreStep_ = true;

        std::vector<std::vector<std::size_t>> bins(Ncells * NumGroups);
        for(std::size_t particleIndex = 0; particleIndex < particles.size(); ++particleIndex)
        {
            MCParticle &particle = particles[particleIndex];
            if(particle.cellIndex >= Ncells or not (particle.weight > 0.0))
            {
                continue;
            }
            double frequency = particle.frequency;
            owner_.lifecycleProcess_->clampFrequencyToBounds(frequency);
            std::size_t const group = owner_.opacity_->findGroup(frequency, owner_.energyBoundaries_);
            if(group >= NumGroups or owner_.comptonData_[particle.cellIndex].riskTargetPackets[group] == 0)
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
                    return owner_.comptonData_[cellIndex].riskScore[left] >
                        owner_.comptonData_[cellIndex].riskScore[right];
                });

            for(std::size_t orderIndex = 0;
                orderIndex < NumGroups && extraCount < maxExtra;
                ++orderIndex)
            {
                std::size_t const group = riskOrder[orderIndex];
                std::size_t const target =
                    owner_.comptonData_[cellIndex].riskTargetPackets[group];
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
                    owner_.lifecycleProcess_->setInitialWeightFromWeight(particles[particleIndex]);
                    for(std::size_t copy = 0; copy < copies; ++copy)
                    {
                        MCParticle duplicate = particles[particleIndex];
                        duplicate.weight = splitWeight;
                        duplicate.id = std::numeric_limits<std::size_t>::max();
                        duplicate.steps = 0;
                        // A copy keeps the parent's RNG key and counter and would
                        // replay its history; give it a fresh, never reused stream.
                        owner_.lifecycleProcess_->initializeParticleRNG(duplicate);
                        owner_.lifecycleProcess_->setInitialWeightFromWeight(duplicate);
                        particles.push_back(duplicate);
                    }
                }
                extraCount += allowed;
                extraPerCell[cellIndex] += allowed;
            }
        }
    }

    void adjustExistingParticles(std::vector<MCParticle> &particles, double fullDt)
    {
        if(owner_.lightSpeed() != units::clight)
        {
            for(MCParticle &particle : particles)
            {
                if(not particle.radiationState.isResident())
                {
                    owner_.normalizeParticleSpeed(particle);
                }
            }
        }
        this->splitComptonRiskyParticles(particles, fullDt);
        if(owner_.parameters_.withCompton and owner_.parameters_.withMultigroupOpacity)
        {
            // Thinned mode: census moments and reservoir plan, after splitting.
            owner_.comptonProcess_->prepareThinnedCensus(particles, fullDt);
        }
        if(not owner_.parameters_.MMC)
        {
            return;
        }

        const std::size_t Ncells = owner_.componentGrid().GetPointNo();
        std::vector<double> divV(Ncells, 0.0);

        if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
        {
            for(std::size_t i = 0; i < Ncells; ++i)
            {
                PointT r_i = owner_.componentGrid().GetMeshPoint(i);
                for(std::size_t faceIdx : owner_.componentGrid().GetCellFaces(i))
                {
                    const std::pair<std::size_t, std::size_t> &neighbors = owner_.componentGrid().GetFaceNeighbors(faceIdx);
                    std::size_t neighborIdx = (neighbors.first == i) ? neighbors.second : neighbors.first;
                    PointT neighborPoint;
                    PointT neighborVelocity;
                    if(neighborIdx < Ncells and not owner_.componentGrid().IsPointOutsideBox(neighborIdx))
                    {
                        neighborPoint = owner_.componentGrid().GetMeshPoint(neighborIdx);
                        neighborVelocity = owner_.cells_[neighborIdx].velocity;
                    }
                    else
                    {
                        neighborPoint = owner_.componentGrid().FaceCM(faceIdx);
                        neighborVelocity = owner_.cells_[i].velocity;
                    }
                    PointT diff = r_i - neighborPoint;
                    double distMag = fastabs(diff);
                    if(distMag <= 0.0)
                    {
                        continue;
                    }
                    PointT r_ij = diff / distMag;
                    double A_ij = owner_.componentGrid().GetArea(faceIdx);
                    divV[i] -= 0.5 * ScalarProd(owner_.cells_[i].velocity + neighborVelocity, r_ij) * A_ij;
                }
                divV[i] /= owner_.componentGrid().GetVolume(i);
            }

            const auto [ll, ur] = owner_.componentGrid().GetBoxCoordinates();

            auto it = particles.begin();
            while(it != particles.end())
            {
                MCParticle &p = *it;
                std::size_t ci = p.cellIndex;
                if(ci < Ncells)
                {
                    p.location += owner_.cells_[ci].velocity * fullDt;
                    p.weight += -p.weight * fullDt * divV[ci] / 3.0;
                }

                if(owner_.componentGrid().IsPointOutsideBox(p.location))
                {
                    p.location.x = std::max(ll.x, std::min(ur.x, p.location.x));
                    p.location.y = std::max(ll.y, std::min(ur.y, p.location.y));
                    p.location.z = std::max(ll.z, std::min(ur.z, p.location.z));
                    if(owner_.componentBoundary())
                    {
                        ParticleStatus status = owner_.componentBoundary()->apply(p);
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

        UpdateNewCells<PointT>(owner_.componentGrid(), particles);
    }

};

} // namespace STORM::radiation_imc_detail

#endif // STORM_RADIATION_IMCSOURCE_PROCESS_HPP
