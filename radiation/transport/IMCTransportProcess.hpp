#ifndef STORM_RADIATION_IMCTRANSPORT_PROCESS_HPP
#define STORM_RADIATION_IMCTRANSPORT_PROCESS_HPP

#include "../imc/IMCComponentBase.hpp"
#include "../../particle/PacketProvenance.hpp"
#include "../../manager/MonteCarloConfig.hpp"
#include "PostProcessWeightSplit.hpp"

namespace STORM::radiation_imc_detail {

template<typename T, typename = void>
struct has_member_core_sink_energy : std::false_type {};

template<typename T>
struct has_member_core_sink_energy<
    T,
    std::void_t<decltype(std::declval<const T &>().coreSinkEnergy)>>
    : std::true_type {};

template<typename Owner>
class IMCTransportProcess final : public IMCComponentBase<Owner>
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

    // Host-side opacity policy for the IMC event kernel (AdvanceIMC).  Keeping
    // this policy with the transport process avoids making RadiationIMC own
    // transport implementation details while preserving the device-safe
    // interface used by AdvanceIMC.
    struct SpectralOpacityPolicy
    {
        Owner *owner = nullptr;

        template<typename ParticleU, typename ViewsU>
        VOLT_INLINE_FUNCTION
        transport::IMCOpacityState Evaluate(
            const ParticleU &particle,
            const ViewsU &,
            const std::size_t cellIndex,
            const double transportFrequency) const
        {
            (void) particle;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
            (void) cellIndex;
            (void) transportFrequency;
            return {};
#else
            transport::IMCOpacityState result;
            CellT &cell = this->owner->cells_[cellIndex];
            double frequency = transportFrequency;
            this->owner->lifecycleProcess_->clampFrequencyToBounds(frequency);
            result.group = this->owner->opacity_->findGroup(
                frequency, this->owner->energyBoundaries_);
            result.absorption = this->owner->opacity_->CalcAbsorptionOpacity(
                cell, frequency);
            result.scattering = this->owner->opacity_->CalcScatteringOpacity(
                cell, frequency);
            result.fleck = this->owner->transportFleckFor(cellIndex, result.group);
            return result;
#endif
        }

        template<typename ParticleU, typename ViewsU>
        VOLT_INLINE_FUNCTION
        void Scatter(ParticleU &particle,
                     const ViewsU &,
                     const std::size_t cellIndex,
                     const transport::IMCOpacityState &,
                     const bool effectiveScatter,
                     const double dopplerShift) const
        {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
            (void) particle;
            (void) cellIndex;
            (void) effectiveScatter;
            (void) dopplerShift;
#else
            CellT &cell = this->owner->cells_[cellIndex];
            particle.velocity =
                this->owner->lifecycleProcess_->sampleScatterVelocity(cell, particle);
            particle.frequency *= dopplerShift;
            this->owner->lifecycleProcess_->clampFrequencyToBounds(particle.frequency);
            if(effectiveScatter)
            {
                const double reemitRandom =
                    this->owner->lifecycleProcess_->randomUnitOpen(particle);
                particle.frequency = this->owner->opacity_->GetThermalEnergy(
                    cell, reemitRandom, this->owner->energyBoundaries_);
            }
#endif
        }

        template<typename ParticleU, typename ViewsU>
        VOLT_INLINE_FUNCTION
        void TallyGroupRadiation(
            const ParticleU &particle,
            const ViewsU &,
            const std::size_t cellIndex,
            const transport::IMCOpacityState &opacityState,
            const double integratedEnergy) const
        {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
            (void) cellIndex;
            (void) particle;
            (void) opacityState;
            (void) integratedEnergy;
#else
            (void) particle;
            const std::size_t group = opacityState.group;
            if(this->owner->parameters_.withEgTimeAvg &&
               group < NumGroups)
            {
                VOLT::AtomicAdd(&(this->owner->pendingGroupRadiationEnergy_[
                        cellIndex * NumGroups + group]), integratedEnergy);
            }
#endif
        }
    };
public:
    explicit IMCTransportProcess(Owner &owner) : Base(owner)
    {}

    typename Owner::Functionality
    step(
        MCParticle &particle,
        std::vector<MCParticle> &particlesToAdd)
    {

        #ifndef STORM_IMC_DIFF
            applyPostProcessWeightSplit(particle, particlesToAdd);
            return this->stepImpl(particle, particlesToAdd);
        #else
            if(owner_.postProcessSplitMaxWeight_ > 0.0)
            {
                throw StormError("The post-process weight window is not supported in the STORM_IMC_DIFF harness");
            }
            if(!owner_.waveTransport_->WaveIMCEligible())
            {
                return this->stepImpl(particle, particlesToAdd);
            }

            const std::size_t cellIndex = particle.cellIndex;
            struct CellTally
            {
                double material = 0.0;
                double radiation = 0.0;
                GroupArray group{};
            };
            auto snapshot = [&]()
            {
                CellTally t;
                t.material = owner_.pendingMaterialEnergy_[cellIndex];
                t.radiation = owner_.pendingRadiationEnergy_[cellIndex];
                for(std::size_t group = 0; group < NumGroups; ++group)
                {
                    t.group[group] =
                        owner_.pendingGroupRadiationEnergy_[
                            cellIndex * NumGroups + group];
                }
                return t;
            };
            auto restore = [&](const CellTally &t)
            {
                owner_.pendingMaterialEnergy_[cellIndex] = t.material;
                owner_.pendingRadiationEnergy_[cellIndex] = t.radiation;
                for(std::size_t group = 0; group < NumGroups; ++group)
                {
                    owner_.pendingGroupRadiationEnergy_[
                        cellIndex * NumGroups + group] = t.group[group];
                }
            };

            const CellTally before = snapshot();
            const MCParticle particleBefore = particle;

            MCParticle sharedParticle = particle;
            std::vector<MCParticle> sharedAdd;
            const Functionality sharedResult =
                this->stepImpl(sharedParticle, sharedAdd);
            const CellTally sharedTally = snapshot();

            restore(before);
            MCParticle legacyParticle = particle;
            std::vector<MCParticle> legacyAdd;
            owner_.imcDiffForceLegacy_ = true;
            Functionality legacyResult;
            try
            {
                legacyResult = this->stepImpl(legacyParticle, legacyAdd);
            }
            catch(...)
            {
                owner_.imcDiffForceLegacy_ = false;
                throw;
            }
            owner_.imcDiffForceLegacy_ = false;
            const CellTally legacyTally = snapshot();

            auto differs = [](double a, double b)
            {
                const double scale = std::max({1.0e-300, std::abs(a), std::abs(b)});
                return std::abs(a - b) > 1.0e-11 * scale;
            };
            std::string mismatch;
            auto checkScalar = [&](const char *name, double a, double b)
            {
                if(mismatch.empty() && differs(a, b))
                {
                    std::ostringstream os;
                    os << name << ": shared=" << std::setprecision(17) << a
                       << " legacy=" << std::setprecision(17) << b;
                    mismatch = os.str();
                }
            };
            if(sharedResult.change != legacyResult.change)
            {
                std::ostringstream os;
                os << "change: shared=" << static_cast<int>(sharedResult.change)
                   << " legacy=" << static_cast<int>(legacyResult.change);
                mismatch = os.str();
            }
            if(mismatch.empty() &&
               sharedResult.change == ParticleStatus::CELL_MOVE)
            {
                if(sharedResult.nextCellIndex != legacyResult.nextCellIndex)
                {
                    std::ostringstream os;
                    os << "nextCellIndex: shared=" << sharedResult.nextCellIndex
                       << " legacy=" << legacyResult.nextCellIndex;
                    mismatch = os.str();
                }
                else if(sharedResult.boundaryCrossing !=
                        legacyResult.boundaryCrossing)
                {
                    std::ostringstream os;
                    os << "boundaryCrossing: shared="
                       << sharedResult.boundaryCrossing
                       << " legacy=" << legacyResult.boundaryCrossing;
                    mismatch = os.str();
                }
            }
            checkScalar("weight", sharedParticle.weight, legacyParticle.weight);
            checkScalar("timeLeft", sharedParticle.timeLeft, legacyParticle.timeLeft);
            checkScalar("frequency", sharedParticle.frequency, legacyParticle.frequency);
            checkScalar("location.x", sharedParticle.location.x, legacyParticle.location.x);
            checkScalar("location.y", sharedParticle.location.y, legacyParticle.location.y);
            checkScalar("location.z", sharedParticle.location.z, legacyParticle.location.z);
            checkScalar("velocity.x", sharedParticle.velocity.x, legacyParticle.velocity.x);
            checkScalar("velocity.y", sharedParticle.velocity.y, legacyParticle.velocity.y);
            checkScalar("velocity.z", sharedParticle.velocity.z, legacyParticle.velocity.z);
            checkScalar("tally.material", sharedTally.material, legacyTally.material);
            checkScalar("tally.radiation", sharedTally.radiation, legacyTally.radiation);
            for(std::size_t group = 0; group < NumGroups; ++group)
            {
                const std::string name = "tally.group[" + std::to_string(group) + "]";
                checkScalar(name.c_str(), sharedTally.group[group], legacyTally.group[group]);
            }
            if(mismatch.empty() &&
               sharedParticle.rngCounter != legacyParticle.rngCounter)
            {
                std::ostringstream os;
                os << "rngCounter: shared=" << sharedParticle.rngCounter
                   << " legacy=" << legacyParticle.rngCounter;
                mismatch = os.str();
            }

            if(!mismatch.empty() && owner_.imcDiffReports_ < 20)
            {
                ++owner_.imcDiffReports_;
                std::ostringstream os;
                os << std::setprecision(17)
                   << "[IMC-DIFF] " << mismatch << "\n"
                   << "  cell=" << cellIndex
                   << " in.weight=" << particleBefore.weight
                   << " in.initialWeight=" << particleBefore.initialWeight
                   << " in.timeLeft=" << particleBefore.timeLeft
                   << " in.frequency=" << particleBefore.frequency << "\n"
                   << "  in.loc=(" << particleBefore.location.x << ","
                   << particleBefore.location.y << "," << particleBefore.location.z
                   << ") in.vel=(" << particleBefore.velocity.x << ","
                   << particleBefore.velocity.y << "," << particleBefore.velocity.z
                   << ") in.rngCounter=" << particleBefore.rngCounter << "\n"
                   << "  shared: change=" << static_cast<int>(sharedResult.change)
                   << " next=" << sharedResult.nextCellIndex
                   << " bx=" << sharedResult.boundaryCrossing
                   << " w=" << sharedParticle.weight
                   << " tl=" << sharedParticle.timeLeft
                   << " nu=" << sharedParticle.frequency
                   << " dMat=" << (sharedTally.material - before.material)
                   << " dRad=" << (sharedTally.radiation - before.radiation) << "\n"
                   << "  legacy: change=" << static_cast<int>(legacyResult.change)
                   << " next=" << legacyResult.nextCellIndex
                   << " bx=" << legacyResult.boundaryCrossing
                   << " w=" << legacyParticle.weight
                   << " tl=" << legacyParticle.timeLeft
                   << " nu=" << legacyParticle.frequency
                   << " dMat=" << (legacyTally.material - before.material)
                   << " dRad=" << (legacyTally.radiation - before.radiation)
                   << std::endl;
                std::cerr << os.str();
            }

            // The legacy path is the reference: keep its state so the run stays on
            // the known-good trajectory while divergences are collected.
            restore(legacyTally);
            particle = legacyParticle;
            particlesToAdd = legacyAdd;
            return legacyResult;
        #endif
    }

    // Post-process weight window (postprocess_split::apply, installed by
    // RadiationIMC::setPostProcessWeightSplit and setPostProcessGroupWindow).
    void applyPostProcessWeightSplit(
        MCParticle &particle,
        std::vector<MCParticle> &particlesToAdd)
    {
        if(!(owner_.postProcessSplitMaxWeight_ > 0.0))
        {
            return;
        }
        postprocess_split::Inputs<NumGroups> inputs;
        inputs.scalarWindow = owner_.postProcessSplitMaxWeight_;
        inputs.importance = &owner_.postProcessSplitImportance_;
        inputs.maxCopies = owner_.postProcessSplitMaxCopies_;
        inputs.copyBudget = owner_.postProcessSplitCopyBudget_;
        inputs.maxSplitFactor = owner_.postProcessSplitMaxFactor_;
        inputs.groupWindow = &owner_.postProcessGroupWindow_;
        postprocess_split::apply<NumGroups>(
            particle, particlesToAdd, inputs,
            owner_.postProcessSplitCounters_, owner_.postProcessGroupSplitCounters_,
            [this](double frequency) { return owner_.postProcessLabGroup(frequency); },
            [this](MCParticle &extra) { owner_.lifecycleProcess_->initializeParticleRNG(extra); });
    }

    typename Owner::Functionality stepImpl(MCParticle &particle, std::vector<MCParticle> &particlesToAdd)
    {

            Functionality functionality;

            std::size_t cellIndex = particle.cellIndex;
            CellT &cell = owner_.cells_[cellIndex];

            if(particle.radiationState.hasPendingFlux() and cellIndex < owner_.componentGrid().GetPointNo())
            {
                owner_.ddmcEngine_->addDDMCFluxContribution(cellIndex, particle.radiationState.pendingFlux);
                particle.radiationState.clearPendingFlux();
            }

            double dopplerShift = 1.0;
            bool useComovingTransportFrame = false;
            if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
            {
                if((owner_.parameters_.withHydro && !owner_.parameters_.MMC &&
                    !owner_.parameters_.staticScatterers) ||
                   (owner_.parameters_.postProcess.enabled && owner_.parameters_.postProcess.useCellVelocities))
                {
                    if(owner_.compressionClockExpired(particle))
                    {
                        ++owner_.postProcessImcClockExpiredSteps_;
                    }
                    else
                    {
                        useComovingTransportFrame = true;
                        dopplerShift = radiation_imc_detail::computeDopplerShift<PointT>(
                            particle, cell, owner_.lightSpeed());
                    }
                }
            }

            if(!particle.radiationState.isDDMC() &&
               owner_.parameters_.withRandomWalk && !owner_.parameters_.withCompton &&
               owner_.randomWalk_ && owner_.rwCellEligible_[cellIndex])
            {
                double const timeBeforeRandomWalk = particle.timeLeft;
                if(owner_.randomWalkProcess_->tryRandomWalkStep(particle, functionality))
                {
                    ++owner_.rwStepCount_;
                    owner_.notePostProcessStochasticEvent(particle);
                    // Random-walk time counts on the compression clock too.
                    if(cellIndex < owner_.postProcessCompressionClockRate_.size())
                    {
                        owner_.advanceCompressionClock(
                            particle, owner_.postProcessCompressionClockRate_[cellIndex],
                            timeBeforeRandomWalk - particle.timeLeft);
                    }
                    return functionality;
                }
            }

            if(owner_.waveTransport_->WaveDDMCEligible() or particle.radiationState.isDDMC() or
                (owner_.parameters_.withDDMC and cellIndex < owner_.ddmcCellData_.size() and owner_.ddmcCellData_[cellIndex].eligible))
            {
                const bool sharedDDMC = owner_.waveTransport_->WaveDDMCEligible();
                const bool sharedDDMCEvent =
                    owner_.waveTransport_->WaveDDMCEventEligible();
                ddmc::ColdState<PointT> cold;
                cold.pendingFlux = particle.radiationState.pendingFlux;
                if(sharedDDMCEvent)
                {
                    const ddmc::AdvanceResult<PointT> result = ddmc::AdvanceDDMC(particle, cold, owner_.waveTransport_->GetHostTransportViews());
                    particle.radiationState.pendingFlux = cold.pendingFlux;
                    if(result.error != ddmc::AdvanceError::None)
                    {
                        if(result.error == ddmc::AdvanceError::HostFallback)
                        {
                            if(owner_.ddmcEngine_->tryDDMCStep(particle, functionality))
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
                        if(owner_.parameters_.postProcess.enabled and owner_.observer_)
                        {
                            owner_.observer_->addAbsorbedEnergy(result.absorbedEnergy);
                            if(result.compressionWork != 0.0)
                            {
                                owner_.observer_->addCompressionWork(result.compressionWork);
                            }
                            if constexpr(has_member_core_sink_energy<std::decay_t<decltype(result)>>::value)
                            {
                                if(result.coreSinkEnergy != 0.0)
                                {
                                    owner_.observer_->addCoreSinkEnergy(result.coreSinkEnergy);
                                }
                            }
                            if(result.event == ddmc::AdvanceEvent::Census)
                            {
                                owner_.observer_->addTimedOutEnergy(particle.weight);
                            }
                            else if(result.event == ddmc::AdvanceEvent::AbsorptionCutoff)
                            {
                                owner_.observer_->addCutoffEnergy(particle.weight);
                            }
                        }
                        ++owner_.ddmcStepCount_;
                        if(result.event == ddmc::AdvanceEvent::Census)
                        {
                            ++owner_.ddmcCensusCount_;
                        }
                        else if(result.event == ddmc::AdvanceEvent::DDMCLeak)
                        {
                            ++owner_.ddmcLeakCount_;
                            ++owner_.ddmcResidentLeakCount_;
                            if(result.remotePendingFlux)
                                ++owner_.ddmcRemoteResidentLeakCount_;
                        }
                        else if(result.event == ddmc::AdvanceEvent::IMCLeak)
                        {
                            ++owner_.ddmcLeakCount_;
                            ++owner_.ddmcTransportLeakCount_;
                        }
                        else if(result.event == ddmc::AdvanceEvent::Upscatter)
                        {
                            ++owner_.ddmcUpscatterCount_;
                        }
                        return result.step;
                    }
                }
                if(sharedDDMC)
                {
                    bool const cellFleckZero =
                        owner_.postProcessForceFleckZero_ ||
                        (cellIndex < owner_.postProcessFleckZeroMask_.size() &&
                         owner_.postProcessFleckZeroMask_[cellIndex] != 0);
                    if(cellFleckZero &&
                       !owner_.parameters_.withCompton &&
                       !particle.radiationState.isDDMC() &&
                       tryFleckZeroSubsetRandomWalkStep(particle, functionality))
                    {
                        return functionality;
                    }
                    wave::TransportResult imcResult = transport::AdvanceIMC(particle, owner_.waveTransport_->GetHostTransportViews());
                    const ddmc::InterfaceResult interface = wave::ApplyDDMCInterface(particle, cold, imcResult, owner_.waveTransport_->GetHostTransportViews());
                    particle.radiationState.pendingFlux = cold.pendingFlux;
                    if(interface.taken and interface.event == ddmc::InterfaceEvent::Admitted and interface.extraSplitCount > 0)
                    {
                        const cell_index_t targetCellIndex = imcResult.step.nextCellIndex;
                        const std::size_t targetCell = static_cast<std::size_t>(targetCellIndex);
                        cell_id_t targetID = std::numeric_limits<cell_id_t>::max();
                        if(targetCell < owner_.ddmcPointCellID_.size())
                        {
                            targetID = static_cast<cell_id_t>(
                                owner_.ddmcPointCellID_[targetCell]);
                        }
                        const PointT targetCenter = owner_.componentGrid().GetMeshPoint(targetCell);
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
                        if(owner_.ddmcEngine_->tryDDMCStep(particle, functionality))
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
                else if(!sharedDDMCEvent && owner_.ddmcEngine_->tryDDMCStep(particle, functionality))
                {
                    owner_.notePostProcessStochasticEvent(particle);
                    return functionality;
                }
            }

            {
                bool const cellFleckZero =
                    owner_.postProcessForceFleckZero_ ||
                    (cellIndex < owner_.postProcessFleckZeroMask_.size() &&
                     owner_.postProcessFleckZeroMask_[cellIndex] != 0);
                if(cellFleckZero &&
                   !owner_.parameters_.withCompton &&
                   !particle.radiationState.isDDMC() &&
                   tryFleckZeroSubsetRandomWalkStep(particle, functionality))
                {
                    return functionality;
                }
            }

            if(owner_.waveTransport_->GreyKernelEligible())
            {
                wave::TransportResult result = transport::AdvanceIMC(particle, owner_.waveTransport_->GetHostTransportViews());
                if(result.error != wave::TransportError::None)
                {
                    StormError eo("RadiationIMC GPU-compatible grey transport failed");
                    eo.addEntry("Cell index", particle.cellIndex);
                    eo.addEntry("Transport error", static_cast<int>(result.error));
                    throw eo;
                }
                return result.step;
            }
            if(owner_.waveTransport_->WaveIMCEligible())
            {
                const SpectralOpacityPolicy opacityPolicy{&owner_};
                const transport::TransportResult result = transport::AdvanceIMC(particle, owner_.waveTransport_->GetHostTransportViews(), opacityPolicy);
                if(result.error != transport::TransportError::None)
                {
                    StormError eo("RadiationIMC shared full transport failed");
                    eo.addEntry("Cell index", particle.cellIndex);
                    eo.addEntry("Transport error", static_cast<int>(result.error));
                    throw eo;
                }
                return result.step;
            }

            auto [faceIntersect, timeIntersect, nextCellIndex] = owner_.componentIntersectionDetails(particle);

            double shiftedFrequency = particle.frequency * dopplerShift;
            bool const thinnedCompton = owner_.parameters_.withCompton and
                owner_.parameters_.withMultigroupOpacity and owner_.comptonProcess_->thinnedEvents();
            if(thinnedCompton)
            {
                // Plan 1b: a comoving frequency outside the grid re-enters next to
                // the near edge, photons kept, before opacity, hazard and tallies.
                owner_.comptonProcess_->reenterComptonGrid(cellIndex, particle, dopplerShift);
                shiftedFrequency = particle.frequency * dopplerShift;
            }
            double absorptionOpacity;
            std::size_t group = std::numeric_limits<std::size_t>::max();
            if(owner_.parameters_.withMultigroupOpacity)
            {
                owner_.lifecycleProcess_->clampFrequencyToBounds(shiftedFrequency);
                group = owner_.opacity_->findGroup(shiftedFrequency, owner_.energyBoundaries_);
                absorptionOpacity = owner_.parameters_.withCompton
                    ? owner_.comptonData_[cellIndex].absorptionOpacity[group]
                    : owner_.opacity_->CalcAbsorptionOpacity(cell, shiftedFrequency);
            }
            else
            {
                absorptionOpacity = owner_.planckOpacities_[cellIndex];
            }
            double elasticScatteringOpacity = owner_.parameters_.withCompton
                ? 0.0
                : (owner_.parameters_.withMultigroupOpacity
                    ? owner_.opacity_->CalcScatteringOpacity(cell, shiftedFrequency)
                    : owner_.scatteringOpacities_[cellIndex]);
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
            double const transportFleck = (owner_.parameters_.withCompton and group < NumGroups)? owner_.comptonData_[cellIndex].fleck : owner_.transportFleckFor(cellIndex, group);
            double effectiveAbsorptionOpacity = (1.0 - transportFleck) * absorptionOpacity;
            double comptonOpacity = 0.0;
            if(owner_.parameters_.withCompton && group < NumGroups)
            {
                comptonOpacity = owner_.comptonData_[cellIndex].comptonOutRate[group] +
                    owner_.comptonData_[cellIndex].comptonInGroupRate[group];
            }
            double eventOpacity = elasticScatteringOpacity + effectiveAbsorptionOpacity + comptonOpacity;
            double scatteringLength = (eventOpacity > 0.0) ? 1.0 / eventOpacity : std::numeric_limits<double>::infinity();
            double _log1p = -std::log1p(owner_.lifecycleProcess_->randomUnitOpen(particle) - 1.0);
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
            if(owner_.observer_)
            {
                observerCrossing = owner_.observer_->nextOutwardCrossing(particle.location, particle.velocity, particle.timeLeft);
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
            // flow on IMC (and random-walk) steps too, whether or not DDMC is
            // enabled, so neither DDMC nor IMC can exceed the dynamical-time cap.
            if(cellIndex < owner_.postProcessCompressionClockRate_.size())
            {
                owner_.advanceCompressionClock(
                    particle, owner_.postProcessCompressionClockRate_[cellIndex], dt);
            }
            double weightEvolutionOpacity = absorptionOpacity * transportFleck;
            double tmp2 = weightEvolutionOpacity * owner_.lightSpeed();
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
            if(not owner_.parameters_.noHydroFeedback and not owner_.parameters_.postProcess.enabled)
            {
                // Tally the lab-frame energy the packet actually loses; the
                // comoving deposit e(1 - beta.n) falls out of the momentum
                // work term in applyMaterialExchange.
                owner_.lifecycleProcess_->tallyMaterialEnergy(cellIndex, -expFactor1 * particle.weight);
                if constexpr(radiation_imc_detail::has_member_momentum<ExtensivesT>::value)
                {
                    if(owner_.parameters_.withHydro and not owner_.parameters_.diffusionPressureGradient)
                    {
                        owner_.lifecycleProcess_->tallyMomentum(
                            cellIndex, -expFactor1 * particle.weight *
                            particle.velocity * owner_.inverseLightSpeedSquared());
                    }
                }
            }
            owner_.lifecycleProcess_->tallyRadiationEnergy(cellIndex, integratedForTally);
            if((owner_.parameters_.withEgTimeAvg or owner_.parameters_.withCompton) and owner_.parameters_.withMultigroupOpacity)
            {
                if(owner_.parameters_.withCompton)
                {
                    // Comoving group and energy, as the Compton correction expects.
                    if(group < NumGroups)
                    {
                        owner_.lifecycleProcess_->tallyGroupRadiationEnergy(cellIndex, group, integratedForTally * dopplerShift);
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
                            owner_.comptonProcess_->tallyThinnedHazard(
                                cellIndex, group, integratedForTally * dopplerShift * dopplerShift,
                                integratedSquared * dopplerShift * dopplerShift * dopplerShift);
                        }
                    }
                }
                else
                {
                    std::size_t const g = useComovingTransportFrame
                        ? group
                        : owner_.opacity_->findGroup(particle.frequency, owner_.energyBoundaries_);
                    double const tallyWeight = useComovingTransportFrame
                        ? (integratedForTally * dopplerShift)
                        : integratedForTally;
                    if(g < NumGroups)
                    {
                        owner_.lifecycleProcess_->tallyGroupRadiationEnergy(cellIndex, g, tallyWeight);
                    }
                }
            }
            double const weightBeforeContinuousDecay = particle.weight;
            particle.weight *= 1.0 + expFactor1;
            if(owner_.parameters_.postProcess.enabled and owner_.observer_)
            {
                owner_.observer_->addAbsorbedEnergy(weightBeforeContinuousDecay - particle.weight);
            }

            MCParticle const labParticleBeforeCompton = particle;

            if(std::abs(particle.weight) < particle.initialWeight * owner_.parameters_.weightCutoffFraction)
            {
                if(owner_.observer_ and owner_.parameters_.postProcess.enabled)
                {
                    owner_.observer_->addCutoffEnergy(particle.weight);
                }
                functionality.change = ParticleStatus::REMOVE;
                if(not owner_.parameters_.noHydroFeedback and not owner_.parameters_.postProcess.enabled)
                {
                    owner_.lifecycleProcess_->tallyMaterialEnergy(cellIndex, particle.weight);
                    if constexpr(radiation_imc_detail::has_member_momentum<ExtensivesT>::value)
                    {
                        if(owner_.parameters_.withHydro and not owner_.parameters_.diffusionPressureGradient)
                        {
                            owner_.lifecycleProcess_->tallyMomentum(
                                cellIndex, particle.weight * particle.velocity *
                                owner_.inverseLightSpeedSquared());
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
                owner_.observerProcess_->recordObserverCrossing(particle, observerCrossing.point);
                PointT const direction = normalize(particle.velocity);
                double const nudgeDistance = std::max(
                    4.0 * fastabs(owner_.componentGrid().GetMeshPoint(cellIndex) - observerCrossing.point),
                    fastabs(owner_.componentGrid().GetMeshPoint(nextCellIndex) - observerCrossing.point));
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
                if(owner_.componentGrid().IsPointOutsideBox(nextCellIndex))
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
                if(owner_.observerProcess_->handlePostProcessExternalSourceBoundary(particle, cellIndex, faceIntersect, functionality))
                {
                    return functionality;
                }
                if(not particle.radiationState.isDDMC() and owner_.ddmcEngine_->tryIMCToDDMCInterface(particle, functionality, particlesToAdd, cellIndex, nextCellIndex, faceIntersect))
                {
                    return functionality;
                }
                if(particle.radiationState.bypassCellID != std::numeric_limits<std::size_t>::max())
                {
                    std::size_t const exchangedCellID = (cellIndex < owner_.ddmcPointCellID_.size())? owner_.ddmcPointCellID_[cellIndex] : std::numeric_limits<std::size_t>::max();
                    std::size_t const currentCellID = (exchangedCellID == std::numeric_limits<std::size_t>::max())? cellIndex : exchangedCellID;
                    if(currentCellID == particle.radiationState.bypassCellID)
                    {
                        particle.radiationState.bypassCellID = std::numeric_limits<std::size_t>::max();
                    }
                }
                functionality.change = ParticleStatus::CELL_MOVE;
                functionality.nextCellIndex = nextCellIndex;
                functionality.boundaryCrossing = owner_.componentGrid().IsPointOutsideBox(nextCellIndex);
            }
            else if(min.first == SCATTERING)
            {
                PointT oldVelocity = particle.velocity;
                double const weightBeforeScatter = particle.weight;
                std::size_t const provenanceGroupBefore = owner_.postProcessProvenanceEnabled()
                    ? owner_.postProcessLabGroup(particle.frequency) : 0;
                double D_lab_to_co = dopplerShift;
                double eventRandom = owner_.lifecycleProcess_->randomUnitOpen(particle) * eventOpacity;
                bool isEffectiveScatter = false;
                bool isComptonScatter = false;
                bool comptonTransformedToLab = false;
        #ifdef MONTECARLO_POLARIZATION
                MCParticle polarizationMaterialParticle = particle;
                if(owner_.polarizationEnabled())
                {
                    polarization::initializeIfNeeded<PointT>(polarizationMaterialParticle);
                    if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
                    {
                        if(useComovingTransportFrame)
                        {
                            radiation_imc_detail::lorentzTransformToComoving<PointT>(
                                polarizationMaterialParticle, cell,
                                owner_.lightSpeed());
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
                    if(owner_.polarizationEnabled())
                    {
                        auto u01 = [&]()
                        {
                            return owner_.lifecycleProcess_->randomUnitOpen(particle);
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
                    particle.velocity = owner_.lifecycleProcess_->sampleScatterVelocity(cell, particle);
                    }
                }
                else if((eventRandom -= elasticScatteringOpacity) < effectiveAbsorptionOpacity)
                {
                    particle.velocity = owner_.lifecycleProcess_->sampleScatterVelocity(cell, particle);
                    isEffectiveScatter = true;
                }
                else
                {
                    if(!owner_.parameters_.withCompton || group >= NumGroups)
                    {
                        StormError eo("RadiationIMC selected a Compton event without Compton data");
                        eo.addEntry("Cell index", cellIndex);
                        eo.addEntry("Group", group);
                        throw eo;
                    }
                    // eventRandom is now in [effectiveAbsorptionOpacity, eventOpacity):
                    // group-changing events first, then in-group (direction-only) ones.
                    bool const inGroupCompton = eventRandom - effectiveAbsorptionOpacity >=
                        owner_.comptonData_[cellIndex].comptonOutRate[group];
                    MCParticle comptonParticle = particle;
                    double const labWeightBeforeCompton = comptonParticle.weight;
        #ifdef MONTECARLO_POLARIZATION
                    if(owner_.polarizationEnabled())
                    {
                        polarization::initializeIfNeeded<PointT>(comptonParticle);
                    }
        #endif
                    if(useComovingTransportFrame)
                    {
                        if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
                        {
                            radiation_imc_detail::lorentzTransformToComoving<PointT>(
                                comptonParticle, cell, owner_.lightSpeed());
                            if(!thinnedCompton)
                            {
                                owner_.lifecycleProcess_->clampFrequencyToBounds(comptonParticle.frequency);
                            }
        #ifdef MONTECARLO_POLARIZATION
                            if(owner_.polarizationEnabled())
                            {
                                comptonParticle.polarizationBasis = polarization::projectBasisToDirection(
                                    comptonParticle.polarizationBasis, comptonParticle.velocity);
                            }
        #endif
                        }
                    }
                    PointT const comptonOldVelocity = comptonParticle.velocity;
                    double const comptonOldWeight = comptonParticle.weight;
                    // Mean/Exact: the comoving deposit it returns is not tallied,
                    // the material receives the lab-frame weight change below.
                    // Thinned: it returns the ledger mismatch x of the event.
                    double const comptonEventResult = owner_.comptonProcess_->applyComptonScatterEvent(
                            cellIndex,
                            cell,
                            group,
                            comptonParticle,
                            comptonOldVelocity,
                            comptonOldWeight,
                            inGroupCompton);
                    double const comptonWorkCo = comptonParticle.weight - comptonOldWeight;
                    if(useComovingTransportFrame)
                    {
                        if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
                        {
                            radiation_imc_detail::lorentzTransformToLab<PointT>(
                                comptonParticle, cell, owner_.lightSpeed());
                            if(!thinnedCompton)
                            {
                                owner_.lifecycleProcess_->clampFrequencyToBounds(comptonParticle.frequency);
                            }
        #ifdef MONTECARLO_POLARIZATION
                            if(owner_.polarizationEnabled())
                            {
                                comptonParticle.polarizationBasis = polarization::projectBasisToDirection(
                                    comptonParticle.polarizationBasis, comptonParticle.velocity);
                            }
        #endif
                        }
                    }
                    if(owner_.parameters_.postProcess.enabled && owner_.observer_)
                    {
                        if(comptonWorkCo != 0.0)
                        {
                            owner_.observer_->addComptonWork(comptonWorkCo);
                        }
                        double const dopplerWork =
                            (comptonParticle.weight - labWeightBeforeCompton) - comptonWorkCo;
                        if(dopplerWork != 0.0)
                        {
                            owner_.observer_->addDopplerWork(dopplerWork);
                        }
                    }
                    Base::replaceWithEditedCopy(particle, comptonParticle);
                    // Thinned (plan 2a): the gas gets the expected exchange, i.e. the
                    // actual lab change plus the mismatch x booked as a comoving
                    // isotropic deposit (gamma x, gamma x v/c^2); the ledger keeps x.
                    double ledgerLabEnergy = 0.0;
                    PointT ledgerLabMomentum{};
                    if(thinnedCompton && !inGroupCompton &&
                       !owner_.parameters_.noHydroFeedback &&
                       !owner_.parameters_.postProcess.enabled)
                    {
                        owner_.comptonLedger_[cellIndex] += comptonEventResult;
                        double ledgerGamma = 1.0;
                        PointT ledgerVelocity{};
                        if(useComovingTransportFrame)
                        {
                            if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
                            {
                                ledgerVelocity = cell.velocity;
                                ledgerGamma = 1.0 / std::sqrt(1.0 - ScalarProd(ledgerVelocity, ledgerVelocity) *
                                    owner_.inverseLightSpeedSquared());
                            }
                        }
                        ledgerLabEnergy = ledgerGamma * comptonEventResult;
                        ledgerLabMomentum = ledgerVelocity * (ledgerLabEnergy * owner_.inverseLightSpeedSquared());
                    }
                    if(!owner_.parameters_.noHydroFeedback &&
                       !owner_.parameters_.postProcess.enabled)
                    {
                        owner_.lifecycleProcess_->tallyMaterialEnergy(
                            cellIndex,
                            labParticleBeforeCompton.weight - particle.weight + ledgerLabEnergy);
                        if constexpr(radiation_imc_detail::has_member_momentum<ExtensivesT>::value)
                        {
                            if(owner_.parameters_.withHydro &&
                               !owner_.parameters_.diffusionPressureGradient)
                            {
                                owner_.lifecycleProcess_->tallyMomentum(
                                    cellIndex,
                                    (labParticleBeforeCompton.weight *
                                         labParticleBeforeCompton.velocity -
                                     particle.weight * particle.velocity) *
                                        owner_.inverseLightSpeedSquared() + ledgerLabMomentum);
                            }
                        }
                    }
                    isComptonScatter = true;
                    comptonTransformedToLab = useComovingTransportFrame;
                }
                if(owner_.parameters_.withMultigroupOpacity)
                {
                    if(!isComptonScatter)
                    {
                        particle.frequency *= dopplerShift;
                        if(!thinnedCompton)
                        {
                            owner_.lifecycleProcess_->clampFrequencyToBounds(particle.frequency);
                        }
                    }
                    if(isEffectiveScatter)
                    {
                        if(owner_.parameters_.withCompton)
                        {
                            std::size_t const targetGroup = owner_.comptonProcess_->sampleComptonCdf(owner_.comptonData_[cellIndex].baseSourceCdf, owner_.lifecycleProcess_->randomUnitOpen(particle));
                            particle.frequency = owner_.comptonProcess_->frequencyForComptonGroup(targetGroup);
                        }
                        else
                        {
                            double reemitRandom = owner_.lifecycleProcess_->randomUnitOpen(particle);
                            particle.frequency = owner_.opacity_->GetThermalEnergy(
                                cell, reemitRandom, owner_.energyBoundaries_);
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
                            particle, cell, owner_.lightSpeed());
                        if(owner_.parameters_.withMultigroupOpacity && !thinnedCompton)
                        {
                            owner_.lifecycleProcess_->clampFrequencyToBounds(particle.frequency);
                        }
        #ifdef MONTECARLO_POLARIZATION
                        if(owner_.polarizationEnabled())
                        {
                            particle.polarizationBasis = polarization::projectBasisToDirection(
                                particle.polarizationBasis, particle.velocity);
                        }
        #endif
                        if(owner_.parameters_.postProcess.enabled && owner_.observer_)
                        {
                            double const dopplerWork = particle.weight - weightBefore;
                            if(dopplerWork != 0.0)
                            {
                                owner_.observer_->addDopplerWork(dopplerWork);
                            }
                        }
                        if(not owner_.parameters_.noHydroFeedback and not owner_.parameters_.postProcess.enabled)
                        {
                            // Elastic in the comoving frame, so the lab weight
                            // change is pure v.dp work; tally it with the
                            // momentum so the material gains no internal energy.
                            owner_.lifecycleProcess_->tallyMaterialEnergy(cellIndex, weightBefore - particle.weight);
                        }
                        if constexpr(radiation_imc_detail::has_member_momentum<ExtensivesT>::value)
                        {
                            if(not owner_.parameters_.diffusionPressureGradient and not owner_.parameters_.noHydroFeedback)
                            {
                                owner_.lifecycleProcess_->tallyMomentum(
                                    cellIndex,
                                    (weightBefore * oldVelocity -
                                     particle.weight * particle.velocity) *
                                        owner_.inverseLightSpeedSquared());
                            }
                        }
                    }
                }
                if constexpr(radiation_imc_detail::has_member_momentum<ExtensivesT>::value)
                {
                    if(owner_.parameters_.withHydro &&
                       owner_.parameters_.staticScatterers &&
                       !owner_.parameters_.diffusionPressureGradient &&
                       !owner_.parameters_.noHydroFeedback &&
                       !isComptonScatter)
                    {
                        owner_.lifecycleProcess_->tallyMomentum(
                            cellIndex,
                            (weightBeforeScatter * oldVelocity -
                             particle.weight * particle.velocity) *
                                owner_.inverseLightSpeedSquared());
                    }
                }
        #ifdef MONTECARLO_POLARIZATION
                if(owner_.polarizationEnabled())
                {
                    if(isEffectiveScatter)
                    {
                        polarization::resetUnpolarized<PointT>(particle);
                    }
                    polarization::initializeIfNeeded<PointT>(particle);
                    particle.polarizationBasis = polarization::projectBasisToDirection(particle.polarizationBasis, particle.velocity);
                    polarization::clampLinearPolarization(particle.stokesQ, particle.stokesU);
                }
        #endif
                if(owner_.postProcessProvenanceEnabled())
                {
                    owner_.notePostProcessStochasticEvent(particle);
                    if(!isComptonScatter)
                    {
                        owner_.notePostProcessGroupChannel(particle, provenanceGroupBefore,
                            isEffectiveScatter ? provenance::kChannelThermal : provenance::kChannelElastic);
                    }
                }
                functionality.change = ParticleStatus::NO_CELL_MOVE;
            }
            else if(min.first == TIMELEFT)
            {
                if(owner_.observer_)
                {
                    owner_.observer_->addTimedOutEnergy(particle.weight);
                }
                functionality.change = ParticleStatus::DONE;
            }

            return functionality;
    }

    void addCensusEnergyToExtensive(std::size_t cellIndex, double energy)
    {
            radiation_imc_detail::addRadiationEnergyIfPresent(owner_.extensives_[cellIndex], energy);
    }

    void addCensusGroupEnergyToExtensive(std::size_t cellIndex, std::size_t group, double energy)
    {
            if constexpr(radiation_imc_detail::has_member_group_energy_mutable<ExtensivesT>::value)
            {
                if(group < NumGroups)
                {
                    owner_.extensives_[cellIndex].Eg[group] += energy;
                }
            }
            else
            {
                (void) cellIndex;
                (void) group;
                (void) energy;
            }
    }

    void postStep(const std::vector<MCParticle> &particles, double fullDt)
    {
        this->postStepImpl(particles, fullDt, false);
    }

    void postStepWithDeviceCensus(const std::vector<MCParticle> &hostParticles, double fullDt)
    {
        this->postStepImpl(hostParticles, fullDt, true);
    }

    void postStepImpl(const std::vector<MCParticle> &particles, double fullDt, bool includeDeviceCensus)
    {
        const std::size_t Ncells = owner_.componentGrid().GetPointNo();
        owner_.waveTransport_->addTallies(
            owner_.pendingMaterialEnergy_,
            owner_.pendingRadiationEnergy_,
            owner_.pendingGroupRadiationEnergy_,
            owner_.pendingMomentum_,
            owner_.ddmcFluxRhsIntegrated_,
            owner_.rwStepCount_,
            owner_.ddmcStepCount_,
            owner_.ddmcLeakCount_,
            owner_.ddmcResidentLeakCount_,
            owner_.ddmcTransportLeakCount_,
            owner_.ddmcRemoteResidentLeakCount_,
            owner_.ddmcCensusCount_);
        owner_.waveTransport_->addDDMCDiagnostics();
        owner_.lifecycleProcess_->applyTransportTallies();
        double const tallyDt = owner_.parameters_.postProcess.enabled? owner_.parameters_.postProcess.transportTime : fullDt;
        for(std::size_t i = 0; i < Ncells; ++i)
        {
            owner_.Erad_time_avg_[i] /= (tallyDt * owner_.componentGrid().GetVolume(i));
            if((owner_.parameters_.withEgTimeAvg ||
                owner_.parameters_.withCompton) &&
                owner_.parameters_.withMultigroupOpacity)
            {
                double norm = tallyDt * owner_.componentGrid().GetVolume(i);
                for(std::size_t g = 0; g < NumGroups; ++g)
                {
                    owner_.Eg_time_avg_[i][g] /= norm;
                }
            }
        }

        // Post-processing is a diagnostic transport pass.  It must not feed
        // packet absorption, Compton residuals, or hydro synchronization back
        // into the snapshot that supplied the source.
        if(owner_.parameters_.postProcess.enabled)
        {
            return;
        }

        if(not owner_.parameters_.noHydroFeedback)
        {
            if(owner_.parameters_.diffusionPressureGradient and owner_.parameters_.withHydro)
            {
                if constexpr(radiation_imc_detail::has_member_momentum<ExtensivesT>::value)
                {
    #ifdef STORM_WITH_MPI
                    STORM::MPI_exchange_data(owner_.componentGrid(), owner_.Erad_time_avg_, true);
    #endif
                }
            }

            if(owner_.parameters_.withDDMC)
            {
                owner_.ddmcEngine_->applyDDMCMomentumFeedback(fullDt);
            }

            for(std::size_t i = 0; i < Ncells; ++i)
            {
                owner_.lifecycleProcess_->throwIfNegativeInternalEnergy(i, "postStep");
                if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value && radiation_imc_detail::has_member_momentum<ExtensivesT>::value)
                {
                    if(owner_.parameters_.withHydro)
                    {
                        if(owner_.parameters_.diffusionPressureGradient)
                        {
                            PointT const radiationEnergyGradient =
                                radiation_pressure_gradient_detail::
                                    reconstructRadiationEnergyGradient<PointT>(
                                        owner_.componentGrid(), owner_.Erad_time_avg_, i);
                            owner_.extensives_[i].momentum +=
                                radiationEnergyGradient *
                                (-fullDt * owner_.componentGrid().GetVolume(i) / 3.0);
                        }
                    }
                }
                owner_.lifecycleProcess_->synchronizeMaterialCell(i);
            }
        }

        for(std::size_t i = 0; i < Ncells; ++i)
        {
            radiation_imc_detail::clearRadiationEnergyIfPresent(owner_.extensives_[i]);
            radiation_imc_detail::clearGroupEnergyIfPresent(owner_.extensives_[i]);
        }
        if(includeDeviceCensus)
        {
            std::vector<double> censusRadiationEnergy;
            std::vector<double> censusGroupRadiationEnergy;
            if(not owner_.waveTransport_->copyCensusTallies(censusRadiationEnergy, censusGroupRadiationEnergy))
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
                if(owner_.parameters_.withMultigroupOpacity and censusGroupRadiationEnergy.size() == Ncells * NumGroups)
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
            if(owner_.parameters_.withMultigroupOpacity)
            {
                if(owner_.parameters_.withCompton)
                {
                    // The Compton correction works with comoving group energies.
                    double const dopplerShift = owner_.comptonProcess_->comptonComovingDoppler(particle);
                    std::size_t const g = owner_.comptonProcess_->comptonComovingGroup(particle, dopplerShift);
                    this->addCensusGroupEnergyToExtensive(particle.cellIndex, g, particle.weight * dopplerShift);
                }
                else
                {
                    std::size_t g = owner_.opacity_->findGroup(particle.frequency, owner_.energyBoundaries_);
                    this->addCensusGroupEnergyToExtensive(particle.cellIndex, g, particle.weight);
                }
            }
        }

        if(owner_.parameters_.withCompton)
        {
            // Thinned mode: settle the energy ledgers photon-neutrally first (plan 2c).
            owner_.comptonProcess_->settleThinnedLedgers(particles);
            owner_.comptonProcess_->applyComptonEndOfStepCorrection(fullDt);
            std::vector<MCParticle> &mutableParticles = const_cast<std::vector<MCParticle> &>(particles);
            owner_.comptonProcess_->reconcileComptonParticles(mutableParticles);
            owner_.comptonProcess_->endThinnedStep(fullDt);
            if(not owner_.parameters_.noHydroFeedback)
            {
                for(std::size_t i = 0; i < Ncells; ++i)
                {
                    owner_.lifecycleProcess_->synchronizeMaterialCell(i);
                }
            }
        }

        for(std::size_t i = 0; i < Ncells; ++i)
        {
            const double mass = owner_.extensives_[i].mass;
            const double radiationPerMass = (mass > 0.0)? radiation_imc_detail::radiationEnergyIfPresent(owner_.extensives_[i]) / mass : 0.0;
            radiation_imc_detail::setCellRadiationEnergyIfPresent(owner_.cells_[i], radiationPerMass);
            if constexpr(radiation_imc_detail::has_member_group_energy_mutable<CellT>::value)
            {
                for(std::size_t g = 0; g < NumGroups; ++g)
                {
                    double groupVal = (mass > 0.0 && radiation_imc_detail::has_member_group_energy_mutable<ExtensivesT>::value)
                        ? owner_.traits_.extensiveGroupEnergy(owner_.extensives_[i], g) / mass
                        : 0.0;
                    radiation_imc_detail::setCellGroupEnergyIfPresent(owner_.cells_[i], g, groupVal);
                }
            }
        }
    }

    std::string getAccelerationDebugInfo(std::size_t cellIndex, double frequency) const
    {
        if(cellIndex >= owner_.ddmcCellData_.size())
        {
            return std::string();
        }
        DDMCCellData const &data = owner_.ddmcCellData_[cellIndex];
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
            << " ddmc_resident_leaks=" << owner_.ddmcResidentLeakCount_
            << " ddmc_transport_leaks=" << owner_.ddmcTransportLeakCount_
            << " ddmc_remote_resident_leaks=" << owner_.ddmcRemoteResidentLeakCount_
            << " ddmc_mpi_face_flux_reductions=" << owner_.ddmcMPIFaceFluxReductionCount_
            << " ddmc_leak_invalid_geometry=" << owner_.ddmcLeakInvalidGeometryCount_
            << " ddmc_leak_reciprocity_max=" << owner_.ddmcLeakReciprocityResidualMax_
            << " ddmc_interface_incident=" << owner_.ddmcInterfaceIncidentCount_
            << " ddmc_interface_admitted=" << owner_.ddmcInterfaceAdmittedCount_
            << " ddmc_interface_reflected=" << owner_.ddmcInterfaceReflectedCount_
            << " ddmc_interface_gu_applied=" << owner_.ddmcInterfaceGuAppliedCount_
            << " ddmc_interface_gu_fallback=" << owner_.ddmcInterfaceGuFallbackCount_
            << " ddmc_interface_bypass=" << owner_.ddmcInterfaceBypassCount_
            << " ddmc_interface_split_packets=" << owner_.ddmcInterfaceSplitPacketCount_
            << " ddmc_interface_min_mu=" << owner_.ddmcInterfaceMinimumMu_
            << " ddmc_interface_max_gu=" << owner_.ddmcMovingInterfaceMaxFactor_
            << " ddmc_interface_flux_tallies=" << owner_.ddmcInterfaceFluxTallyCount_
            << " ddmc_leak_reciprocity_checks=" << owner_.ddmcLeakReciprocityCheckCount_;
        return out.str();
    }

private:
    // Cell-local Fleck=0 subset-group sphere random walk for multigroup cells
    // with non-monotonic opacities (e.g. optically thin optical bands disabling
    // prefix-only DDMC while EUV bound-free bands have tau_cell >> 1). Active
    // ONLY during postprocess Fleck=0 temperature relaxation.
    bool tryFleckZeroSubsetRandomWalkStep(MCParticle &particle, Functionality &functionality)
    {
        std::size_t const cellIndex = particle.cellIndex;
        bool const cellFleckZero =
            owner_.postProcessForceFleckZero_ ||
            (cellIndex < owner_.postProcessFleckZeroMask_.size() &&
             owner_.postProcessFleckZeroMask_[cellIndex] != 0);
        if(!cellFleckZero ||
           particle.radiationState.isDDMC() ||
           !owner_.parameters_.withMultigroupOpacity ||
           owner_.parameters_.withCompton ||
           !owner_.randomWalk_ ||
           !owner_.opacity_ ||
           !(particle.timeLeft > 0.0))
        {
            return false;
        }
        if(cellIndex >= owner_.cells_.size() ||
           cellIndex >= owner_.factorFleck_.size() ||
           owner_.factorFleck_[cellIndex] > 0.0)
        {
            return false;
        }
        CellT const &cell = owner_.cells_[cellIndex];
        if(!(cell.temperature > 0.0) || !std::isfinite(cell.temperature))
        {
            return false;
        }
        double const c = owner_.lightSpeed();
        if(!(c > 0.0) || !std::isfinite(c))
        {
            return false;
        }
        double Ro = owner_.randomWalkProcess_->computeMinDistanceToFaces(cellIndex, particle.location);
        if(owner_.observer_)
        {
            double const obsDist = owner_.observer_->minDistanceToSurface(particle.location);
            if(std::isfinite(obsDist))
            {
                Ro = std::min(Ro, obsDist);
            }
        }
        if(!(Ro > 0.0) || !std::isfinite(Ro))
        {
            return false;
        }

        bool const useComoving =
            ((owner_.parameters_.withHydro && !owner_.parameters_.MMC &&
              !owner_.parameters_.staticScatterers) ||
             (owner_.parameters_.postProcess.enabled &&
              owner_.parameters_.postProcess.useCellVelocities &&
              !owner_.compressionClockExpired(particle)));

        PointT cellVel{};
        double vMag = 0.0;
        double gamma = 1.0;
        double dopplerShift = 1.0;
        if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
        {
            if(useComoving)
            {
                cellVel = cell.velocity;
                double const v2 = ScalarProd(cellVel, cellVel);
                if(v2 >= 1.0e-30)
                {
                    double const invC2 = 1.0 / (c * c);
                    double const gammaArg = 1.0 - v2 * invC2;
                    if(!(gammaArg > 0.0) || !std::isfinite(gammaArg))
                    {
                        return false;
                    }
                    gamma = 1.0 / std::sqrt(gammaArg);
                    vMag = std::sqrt(v2);
                    dopplerShift = radiation_imc_detail::computeDopplerShift<PointT>(
                        particle, cell, c);
                    if(!(dopplerShift > 0.0) || !std::isfinite(dopplerShift))
                    {
                        return false;
                    }
                }
            }
        }

        double coFreq = particle.frequency * dopplerShift;
        owner_.lifecycleProcess_->clampFrequencyToBounds(coFreq);

        // Split inscribed sphere between diffusive step (rDiff) and fluid
        // advection (vMag * dtLab <= 0.5 * roSafe) so oldLoc + move stays
        // strictly inside the Voronoi cell and clear of any observer surface.
        double const roSafe = 0.995 * Ro;
        double const rDiff = (vMag > 0.0) ? (0.5 * roSafe) : roSafe;
        double const tAdvLab = (vMag > 0.0)
            ? (0.5 * roSafe / vMag)
            : std::numeric_limits<double>::infinity();

        std::size_t const g0 = owner_.opacity_->findGroup(coFreq, owner_.energyBoundaries_);
        if(g0 >= NumGroups)
        {
            return false;
        }
        GroupArray const energyCenters = owner_.opacity_->getEnergyCenters(owner_.energyBoundaries_);
        double const sigA0 = owner_.opacity_->CalcAbsorptionOpacity(cell, energyCenters[g0]);
        double const sigS0 = owner_.opacity_->CalcScatteringOpacity(cell, energyCenters[g0]);
        double const sigT0 = sigA0 + sigS0;
        static constexpr double kMinSphereTau = 5.0;
        if(!std::isfinite(sigA0) || !std::isfinite(sigS0) ||
           sigA0 < 0.0 || sigS0 < 0.0 ||
           !(sigT0 > 0.0) || sigT0 * rDiff < kMinSphereTau)
        {
            return false;
        }

        double const kT = units::k_boltz * cell.temperature;
        std::array<double, NumGroups> sigA{};
        std::array<double, NumGroups> sigT{};
        std::array<double, NumGroups> Bg{};
        std::array<bool, NumGroups> inTrapped{};
        double S_all = 0.0;
        for(std::size_t g = 0; g < NumGroups; ++g)
        {
            double const sa = (g == g0)
                ? sigA0 : owner_.opacity_->CalcAbsorptionOpacity(cell, energyCenters[g]);
            double const ss = (g == g0)
                ? sigS0 : owner_.opacity_->CalcScatteringOpacity(cell, energyCenters[g]);
            double const st = sa + ss;
            if(!std::isfinite(sa) || !std::isfinite(ss) || sa < 0.0 || ss < 0.0)
            {
                return false;
            }
            sigA[g] = sa;
            sigT[g] = st;
            double const b = ddmc::PlanckBandMass(owner_.energyBoundaries_, kT, g, g + 1);
            Bg[g] = (b > 0.0 && std::isfinite(b)) ? b : 0.0;
            S_all += sa * Bg[g];
            inTrapped[g] = (sa * rDiff >= kMinSphereTau);
        }

        bool useBranchA = false;
        double B_T = 0.0;
        double S_T = 0.0;
        double invSigT_T = 0.0;
        double S_esc = 0.0;
        double D_phys = 0.0;
        double exitRate = 0.0;

        if(inTrapped[g0])
        {
            for(std::size_t g = 0; g < NumGroups; ++g)
            {
                if(inTrapped[g])
                {
                    if(Bg[g] > 0.0 && sigT[g] > 0.0)
                    {
                        B_T += Bg[g];
                        S_T += sigA[g] * Bg[g];
                        invSigT_T += Bg[g] / sigT[g];
                    }
                }
                else
                {
                    S_esc += sigA[g] * Bg[g];
                }
            }
            double const S_total = S_T + S_esc;
            if(B_T > 0.0 && S_T > 0.0 && invSigT_T > 0.0)
            {
                useBranchA = true;
                double const sigmaA_bar = S_T / B_T;
                D_phys = (c / 3.0) * (invSigT_T / B_T);
                exitRate = (S_esc > 0.0 && S_total > 0.0)
                    ? (c * sigmaA_bar * (S_esc / S_total))
                    : 0.0;
            }
        }
        if(!useBranchA)
        {
            D_phys = c / (3.0 * sigT0);
            exitRate = (sigA0 > 0.0 && S_all > 0.0) ? (c * sigA0) : 0.0;
        }
        if(!(D_phys > 0.0) || !std::isfinite(D_phys))
        {
            return false;
        }

        double const tauLeak = SampleRandomWalkLeakTime(
            owner_.randomWalk_->Tables(), owner_.lifecycleProcess_->randomUnitOpen(particle));
        double const tLeakCo = tauLeak * rDiff * rDiff / D_phys;
        double const tExitCo = (exitRate > 0.0)
            ? (-std::log(owner_.lifecycleProcess_->randomUnitOpen(particle)) / exitRate)
            : std::numeric_limits<double>::infinity();
        double const tAdvCo = std::isfinite(tAdvLab)
            ? (tAdvLab / gamma)
            : std::numeric_limits<double>::infinity();
        double const tCensusCo = particle.timeLeft / gamma;

        enum { EV_LEAK, EV_EXIT, EV_ADV, EV_CENSUS };
        int ev = EV_LEAK;
        double dtCo = tLeakCo;
        if(tExitCo < dtCo) { ev = EV_EXIT; dtCo = tExitCo; }
        if(tAdvCo < dtCo) { ev = EV_ADV; dtCo = tAdvCo; }
        if(tCensusCo <= dtCo) { ev = EV_CENSUS; dtCo = tCensusCo; }

        double const dtLab = (ev == EV_CENSUS)
            ? particle.timeLeft
            : std::min(particle.timeLeft, gamma * dtCo);
        if(!(dtLab > 0.0) || !std::isfinite(dtLab))
        {
            return false;
        }

        double const labWeightBeforeRW = particle.weight;
        double const wCo = particle.weight * dopplerShift;
        double const integratedEnergy = (gamma * wCo) * dtLab;
        owner_.lifecycleProcess_->tallyRadiationEnergy(cellIndex, integratedEnergy);
        if(owner_.parameters_.withEgTimeAvg)
        {
            if(useBranchA)
            {
                for(std::size_t g = 0; g < NumGroups; ++g)
                {
                    if(inTrapped[g] && Bg[g] > 0.0)
                    {
                        owner_.lifecycleProcess_->tallyGroupRadiationEnergy(
                            cellIndex, g, integratedEnergy * (Bg[g] / B_T));
                    }
                }
            }
            else
            {
                owner_.lifecycleProcess_->tallyGroupRadiationEnergy(cellIndex, g0, integratedEnergy);
            }
        }

        PointT const posDir = owner_.lifecycleProcess_->sampleRandomVelocity(cell, particle) * (1.0 / c);
        double const disp = (ev == EV_LEAK)
            ? rDiff
            : (rDiff * SampleRandomWalkRadius(
                  owner_.randomWalk_->Tables(), D_phys * dtCo / (rDiff * rDiff),
                  owner_.lifecycleProcess_->randomUnitOpen(particle)));
        PointT const oldLoc = particle.location;
        PointT move = posDir * std::min(disp, rDiff);
        if(vMag > 0.0)
        {
            move = move + cellVel * dtLab;
        }
        PointT const cellCenter = owner_.componentGrid().GetMeshPoint(cellIndex);
        static constexpr double kNudge = 1.0e-6;
        std::size_t const faceBegin = owner_.componentGridData().cellFaceOffsets[cellIndex];
        std::size_t const faceEnd = owner_.componentGridData().cellFaceOffsets[cellIndex + 1];
        double scale = 1.0;
        bool contained = false;
        for(int attempt = 0; attempt < 256; ++attempt)
        {
            PointT candidate = oldLoc + move * scale;
            candidate = candidate * (1.0 - kNudge) + cellCenter * kNudge;
            contained = true;
            for(std::size_t fi = faceBegin; fi < faceEnd; ++fi)
            {
                double const d = ScalarProd(
                    candidate - owner_.componentGridData().pointsOnFaces[fi],
                    owner_.componentGridData().normals[fi]);
                if(!(d > 0.0))
                {
                    contained = false;
                    break;
                }
            }
            if(contained)
            {
                particle.location = candidate;
                break;
            }
            scale *= 0.9;
        }
        if(!contained)
        {
            particle.location = oldLoc;
        }

        auto sampleGroup = [&](auto &&weightFn, double totalWeight, std::size_t fallbackGroup) -> std::size_t
        {
            if(!(totalWeight > 0.0) || !std::isfinite(totalWeight))
            {
                return fallbackGroup;
            }
            double const target = owner_.lifecycleProcess_->randomUnitOpen(particle) * totalWeight;
            double acc = 0.0;
            std::size_t lastValid = fallbackGroup;
            for(std::size_t g = 0; g < NumGroups; ++g)
            {
                double const w = weightFn(g);
                if(w > 0.0)
                {
                    lastValid = g;
                    acc += w;
                    if(acc >= target)
                    {
                        return g;
                    }
                }
            }
            return lastValid;
        };

        auto sampleFreqStrictlyInGroup = [&](std::size_t g) -> double
        {
            double f = ddmc::SampleFrequencyInGroup(
                owner_.energyBoundaries_.data(), NumGroups, g,
                owner_.lifecycleProcess_->randomUnitOpen(particle));
            double const hi = std::nextafter(owner_.energyBoundaries_[g + 1], owner_.energyBoundaries_[g]);
            if(f > hi)
            {
                f = hi;
            }
            return f;
        };

        double newCoFreq = coFreq;
        if(useBranchA)
        {
            std::size_t newG = g0;
            if(ev == EV_EXIT && S_esc > 0.0)
            {
                newG = sampleGroup(
                    [&](std::size_t g) { return (!inTrapped[g]) ? (sigA[g] * Bg[g]) : 0.0; },
                    S_esc, g0);
            }
            else if(ev == EV_LEAK)
            {
                newG = sampleGroup(
                    [&](std::size_t g) { return (inTrapped[g] && sigT[g] > 0.0) ? (Bg[g] / sigT[g]) : 0.0; },
                    invSigT_T, g0);
            }
            else
            {
                newG = sampleGroup(
                    [&](std::size_t g) { return inTrapped[g] ? Bg[g] : 0.0; },
                    B_T, g0);
            }
            newCoFreq = sampleFreqStrictlyInGroup(newG);
        }
        else if(ev == EV_EXIT && S_all > 0.0)
        {
            std::size_t const newG = sampleGroup(
                [&](std::size_t g) { return sigA[g] * Bg[g]; },
                S_all, g0);
            newCoFreq = sampleFreqStrictlyInGroup(newG);
        }
        owner_.lifecycleProcess_->clampFrequencyToBounds(newCoFreq);

        particle.frequency = newCoFreq;
        particle.weight = wCo;
        particle.velocity = owner_.lifecycleProcess_->sampleRandomVelocity(cell, particle);
        if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
        {
            if(useComoving && vMag > 0.0)
            {
                radiation_imc_detail::lorentzTransformToLab<PointT>(particle, cell, c);
                owner_.lifecycleProcess_->clampFrequencyToBounds(particle.frequency);
                if(owner_.parameters_.postProcess.enabled && owner_.observer_)
                {
                    double const dopplerWork = particle.weight - labWeightBeforeRW;
                    if(dopplerWork != 0.0)
                    {
                        owner_.observer_->addDopplerWork(dopplerWork);
                    }
                }
            }
        }

        particle.timeLeft = (ev == EV_CENSUS) ? 0.0 : std::max(0.0, particle.timeLeft - dtLab);
        if(cellIndex < owner_.postProcessCompressionClockRate_.size())
        {
            owner_.advanceCompressionClock(
                particle, owner_.postProcessCompressionClockRate_[cellIndex], dtLab);
        }
        ++owner_.rwStepCount_;
        owner_.notePostProcessStochasticEvent(particle);
        if(ev == EV_CENSUS)
        {
            if(owner_.parameters_.postProcess.enabled && owner_.observer_)
            {
                owner_.observer_->addTimedOutEnergy(particle.weight);
            }
            functionality.change = ParticleStatus::DONE;
        }
        else
        {
            functionality.change = ParticleStatus::NO_CELL_MOVE;
        }
        return true;
    }

};

} // namespace STORM::radiation_imc_detail

#endif // STORM_RADIATION_IMCTRANSPORT_PROCESS_HPP
