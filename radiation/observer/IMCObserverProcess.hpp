#ifndef STORM_RADIATION_IMCOBSERVER_PROCESS_HPP
#define STORM_RADIATION_IMCOBSERVER_PROCESS_HPP

#include <atomic>

#include "../imc/IMCComponentBase.hpp"
#include "../../particle/PacketProvenance.hpp"
#include "PlanckFrequencySampler.hpp"
#ifdef STORM_WITH_MPI
#include <mpi_utils/mpi_collectives.hpp>
#endif

namespace STORM::radiation_imc_detail {

template<typename Owner>
class IMCObserverProcess final : public IMCComponentBase<Owner>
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
    explicit IMCObserverProcess(Owner &owner) : Base(owner)
    {}

    void setPostProcessExternalSources(std::vector<PostProcessExternalSource> sources)
    {
        if(!owner_.parameters_.postProcess.enabled)
        {
            throw StormError("External sources require RadiationIMC post-process mode");
        }
        if(owner_.parameters_.withRandomWalk)
        {
            throw StormError("External source surfaces require random-walk acceleration to be disabled");
        }

        std::size_t const localCellCount = owner_.componentGrid().GetPointNo();
        if(owner_.cells_.size() < localCellCount)
        {
            throw StormError("External source installation has fewer cells than local tessellation points");
        }

        std::size_t const invalidCellID = std::numeric_limits<std::size_t>::max();
        std::size_t const pointCount = std::max(owner_.componentGrid().GetTotalPointNumber(), owner_.componentGrid().getMeshPoints().size());
        std::vector<std::size_t> pointCellIDs(pointCount, invalidCellID);
        for(std::size_t cellIndex = 0; cellIndex < localCellCount; ++cellIndex)
        {
            pointCellIDs[cellIndex] = radiation_imc_detail::ddmcStableCellID(owner_.componentGrid(), cellIndex, owner_.cells_[cellIndex]);
        }
    #ifdef STORM_WITH_MPI
        STORM::MPI_exchange_data(owner_.componentGrid(), pointCellIDs, true);
    #endif

        std::unordered_map<std::size_t, std::size_t> localCellIndexByID;
        localCellIndexByID.reserve(localCellCount);
        for(std::size_t cellIndex = 0; cellIndex < localCellCount; ++cellIndex)
        {
            std::size_t const cellID = pointCellIDs[cellIndex];
            if(cellID == invalidCellID or not localCellIndexByID.emplace(cellID, cellIndex).second)
            {
                throw StormError("External source installation requires unique stable cell IDs");
            }
        }

        std::unordered_map<std::size_t, std::size_t> faceIndex;
        faceIndex.reserve(sources.size());
        std::vector<std::size_t> localSourceCellIndices(sources.size(), invalidCellID);
        std::unordered_set<std::size_t> localInteriorIDSet;
        localInteriorIDSet.reserve(sources.size());
        for(std::size_t sourceIndex = 0; sourceIndex < sources.size(); sourceIndex++)
        {
            PostProcessExternalSource &source = sources[sourceIndex];
            if(source.faceIndex == invalidCellID ||
                source.cellID == invalidCellID ||
                source.interiorCellID == invalidCellID ||
                source.cellID == source.interiorCellID ||
                !(source.luminosity >= 0.0) ||
                !std::isfinite(source.luminosity) ||
                !(source.spectrumTemperature >= 0.0) ||
                !std::isfinite(source.spectrumTemperature) ||
                !std::isfinite(source.location[0]) ||
                !std::isfinite(source.location[1]) ||
                !std::isfinite(source.location[2]))
            {
                throw StormError("External source face has invalid data");
            }
            double const normalMagnitude = fastabs(source.outwardNormal);
            if(not (normalMagnitude > 0.0) or not std::isfinite(normalMagnitude))
            {
                throw StormError("External source face has an invalid normal");
            }
            source.outwardNormal = source.outwardNormal / normalMagnitude;

            auto const cellIt = localCellIndexByID.find(source.cellID);
            if(cellIt == localCellIndexByID.end())
            {
                throw StormError("External source references a non-local transport cell");
            }
            std::size_t const cellIndex = cellIt->second;
            localSourceCellIndices[sourceIndex] = cellIndex;
            auto const &cellFaces = owner_.componentGrid().GetCellFaces(cellIndex);
            if(std::find(cellFaces.begin(), cellFaces.end(), source.faceIndex) == cellFaces.end())
            {
                throw StormError(
                    "External source face is not attached to its transport cell");
            }
            std::pair<std::size_t, std::size_t> const neighbors = owner_.componentGrid().GetFaceNeighbors(source.faceIndex);
            if(neighbors.first != cellIndex and neighbors.second != cellIndex)
            {
                throw StormError("External source face does not contain its transport cell");
            }
            std::size_t const interiorCellIndex = (neighbors.first == cellIndex)? neighbors.second : neighbors.first;
            if(owner_.componentGrid().IsPointOutsideBox(interiorCellIndex) or interiorCellIndex >= pointCellIDs.size() or
                pointCellIDs[interiorCellIndex] != source.interiorCellID)
            {
                throw StormError("External source interior-cell ID does not match the opposite face neighbor");
            }
            if(not faceIndex.emplace(source.faceIndex, sourceIndex).second)
            {
                throw StormError("Duplicate external source face");
            }
            localInteriorIDSet.insert(source.interiorCellID);
        }

        // Face spectra: either every emitting face carries its luminosity per
        // group, summing to its luminosity, or none does (Planck faces).
        std::size_t emittingFaces = 0;
        std::size_t facesWithGroups = 0;
        for(PostProcessExternalSource const &source : sources)
        {
            double groupTotal = 0.0;
            for(double const value : source.groupLuminosity)
            {
                if(!(value >= 0.0) || !std::isfinite(value))
                {
                    throw StormError("External source face has an invalid group luminosity");
                }
                groupTotal += value;
            }
            if(source.luminosity > 0.0)
            {
                ++emittingFaces;
            }
            if(groupTotal > 0.0)
            {
                ++facesWithGroups;
                if(std::abs(groupTotal - source.luminosity) > 1.0e-10 * std::max(groupTotal, source.luminosity))
                {
                    throw StormError("External source face group luminosities do not sum to its luminosity");
                }
            }
        }
        unsigned long long globalEmittingFaces = static_cast<unsigned long long>(emittingFaces);
        unsigned long long globalFacesWithGroups = static_cast<unsigned long long>(facesWithGroups);
    #ifdef STORM_WITH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &globalEmittingFaces, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &globalFacesWithGroups, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    #endif
        if(globalFacesWithGroups > 0 && globalFacesWithGroups != globalEmittingFaces)
        {
            throw StormError("Either every emitting external-source face carries group luminosities or none does");
        }
        if(globalFacesWithGroups > 0 && !owner_.parameters_.withMultigroupOpacity)
        {
            throw StormError("External-source group luminosities require multigroup opacity");
        }

        std::unordered_set<std::size_t> globalInteriorIDs = localInteriorIDSet;
    #ifdef STORM_WITH_MPI
        if(owner_.parameters_.withDDMC)
        {
            std::vector<std::uint64_t> localInteriorIDs;
            localInteriorIDs.reserve(localInteriorIDSet.size());
            for(std::size_t id : localInteriorIDSet)
            {
                localInteriorIDs.push_back(static_cast<std::uint64_t>(id));
            }
            std::vector<std::uint64_t> allInteriorIDs = MPI_All_cast(localInteriorIDs, MPI_COMM_WORLD);
            globalInteriorIDs.clear();
            globalInteriorIDs.reserve(allInteriorIDs.size());
            for(std::uint64_t id : allInteriorIDs)
            {
                globalInteriorIDs.insert(static_cast<std::size_t>(id));
            }
        }
    #endif

        owner_.postProcessExternalSources_ = std::move(sources);
        owner_.postProcessExternalSourceLocalCellIndices_ = std::move(localSourceCellIndices);
        owner_.postProcessExternalSourceFaceIndex_ = std::move(faceIndex);
        owner_.postProcessExternalSourceInteriorCellIDs_ = std::move(globalInteriorIDs);
        owner_.postProcessExternalSourceMode_ = true;
        owner_.postProcessExternalSourceGroupSpectra_ = globalFacesWithGroups > 0;
    }

    void clearPostProcessExternalSources()
    {
        owner_.postProcessExternalSources_.clear();
        owner_.postProcessExternalSourceLocalCellIndices_.clear();
        owner_.postProcessExternalSourceFaceIndex_.clear();
        owner_.postProcessExternalSourceInteriorCellIDs_.clear();
        owner_.postProcessExternalSourceMode_ = false;
        owner_.postProcessExternalSourceGroupSpectra_ = false;
    }

    PointT samplePostProcessExternalSourceDirection(const PointT &outwardNormal, MCParticle &particle)
    {
        PointT normal = outwardNormal;
        double const normalMagnitude = fastabs(normal);
        if(not (normalMagnitude > 0.0) or not std::isfinite(normalMagnitude))
        {
            throw StormError("External source face has an invalid normal");
        }
        normal = normal / normalMagnitude;
        PointT helper = (std::abs(normal.z) < 0.9)? PointT(0.0, 0.0, 1.0) : PointT(0.0, 1.0, 0.0);
        PointT tangent1 = helper - ScalarProd(helper, normal) * normal;
        double const tangentMagnitude = fastabs(tangent1);
        if(not (tangentMagnitude > 0.0) or not std::isfinite(tangentMagnitude))
        {
            throw StormError("External source face cannot construct a tangent basis");
        }
        tangent1 = tangent1 / tangentMagnitude;
        PointT tangent2 = CrossProduct(normal, tangent1);
        tangent2 = tangent2 / std::max(fastabs(tangent2), std::numeric_limits<double>::min());
        double const mu = std::sqrt(owner_.lifecycleProcess_->randomUnitOpen(particle));
        double const sinTheta = std::sqrt(std::max(0.0, 1.0 - mu * mu));
        double const phi = 2.0 * 3.14159265358979323846 * owner_.lifecycleProcess_->randomUnitOpen(particle);
        return mu * normal + sinTheta * (std::cos(phi) * tangent1 + std::sin(phi) * tangent2);
    }

    // Temperature of the Planck spectrum of a source face's packets:
    // prefers the face's frozen snapshot spectrumTemperature when positive,
    // then the cell-level map (setPostProcessExternalSourceSpectrumTemperatures),
    // then the cell gas temperature.
    double postProcessExternalSourceSpectrumTemperature(
        const CellT &cell,
        const PostProcessExternalSource *source = nullptr) const
    {
        if(source != nullptr && source->spectrumTemperature > 0.0 &&
           std::isfinite(source->spectrumTemperature))
        {
            return source->spectrumTemperature;
        }
        auto const &temperatures = owner_.postProcessExternalSourceSpectrumTemperature_;
        if(temperatures.empty())
        {
            return cell.temperature;
        }
        auto const it = temperatures.find(radiation_imc_detail::cellID(cell));
        if(it == temperatures.end())
        {
            throw StormError("External source spectrum temperature is missing for a source cell");
        }
        return it->second;
    }

    typename Owner::GroupArray buildPostProcessExternalSourcePlanckPdf(
        const CellT &cell,
        const PostProcessExternalSource *source = nullptr) const
    {
        double const kT = units::k_boltz * postProcessExternalSourceSpectrumTemperature(cell, source);
        if(not (kT > 0.0) or not std::isfinite(kT))
        {
            throw StormError("External source Planck spectrum requires positive finite temperature");
        }
        return planck_sampling::computeGroupPlanckPdf<NumGroups>(owner_.energyBoundaries_, kT);
    }

    double samplePostProcessExternalSourcePlanckFrequencyInGroupFromUnit(
        const CellT &cell,
        const PostProcessExternalSource *source,
        std::size_t group,
        double u) const
    {
        group = std::min(group, NumGroups - 1);
        double const left = owner_.energyBoundaries_[group];
        double const right = owner_.energyBoundaries_[group + 1];
        double const kT = units::k_boltz * postProcessExternalSourceSpectrumTemperature(cell, source);
        if(not (kT > 0.0) or not std::isfinite(kT))
        {
            throw StormError("External source Planck spectrum requires positive finite temperature");
        }
        bool valid = false;
        double const x = planck_sampling::sampleDimensionlessPlanckInRange(left / kT, right / kT, u, valid);
        if(not valid)
        {
            return 0.5 * (left + right);
        }
        double frequency = kT * x;
        owner_.lifecycleProcess_->clampFrequencyToBounds(frequency);
        return frequency;
    }

    double samplePostProcessExternalSourcePlanckFrequencyInGroup(const CellT &cell, std::size_t group)
    {
        return this->samplePostProcessExternalSourcePlanckFrequencyInGroupFromUnit(
            cell, nullptr, group, owner_.lifecycleProcess_->randomUnitOpen());
    }

    double samplePostProcessExternalSourcePlanckFrequencyInGroup(
        const CellT &cell,
        const PostProcessExternalSource &source,
        std::size_t group,
        MCParticle &particle)
    {
        return this->samplePostProcessExternalSourcePlanckFrequencyInGroupFromUnit(
            cell, &source, group, owner_.lifecycleProcess_->randomUnitOpen(particle));
    }

    double samplePostProcessExternalSourcePlanckFrequencyFromUnit(
        const CellT &cell,
        const PostProcessExternalSource *source,
        double u) const
    {
        double const kT = units::k_boltz * postProcessExternalSourceSpectrumTemperature(cell, source);
        if(not (kT > 0.0) or not std::isfinite(kT))
        {
            throw StormError("External source Planck spectrum requires positive finite temperature");
        }
        double const left = owner_.energyBoundaries_[0];
        double const right = owner_.energyBoundaries_[NumGroups];
        bool valid = false;
        double const x = planck_sampling::sampleDimensionlessPlanckInRange(left / kT, right / kT, u, valid);
        if(valid)
        {
            double frequency = kT * x;
            owner_.lifecycleProcess_->clampFrequencyToBounds(frequency);
            return frequency;
        }
        // Extreme-temperature fallback where planck_integral underflows across
        // the entire frequency grid: pick the midpoint of the peak group.
        double const peakEnergy = 2.8214393721220789 * kT;
        std::size_t fallbackGroup = 0;
        while(fallbackGroup + 1 < NumGroups and peakEnergy >= owner_.energyBoundaries_[fallbackGroup + 1])
        {
            ++fallbackGroup;
        }
        double frequency = 0.5 * (owner_.energyBoundaries_[fallbackGroup] + owner_.energyBoundaries_[fallbackGroup + 1]);
        owner_.lifecycleProcess_->clampFrequencyToBounds(frequency);
        return frequency;
    }

    double samplePostProcessExternalSourcePlanckFrequency(const CellT &cell)
    {
        return this->samplePostProcessExternalSourcePlanckFrequencyFromUnit(
            cell, nullptr, owner_.lifecycleProcess_->randomUnitOpen());
    }

    double samplePostProcessExternalSourcePlanckFrequency(
        const CellT &cell,
        const PostProcessExternalSource &source,
        MCParticle &particle)
    {
        return this->samplePostProcessExternalSourcePlanckFrequencyFromUnit(
            cell, &source, owner_.lifecycleProcess_->randomUnitOpen(particle));
    }

    // Reflective CER re-emission spectrum: honors normalized source.groupLuminosity
    // PDF when HydroMultigroup face spectra are active, otherwise Planck at the
    // face's frozen spectrumTemperature (with fallback to cell temperature map).
    double samplePostProcessExternalSourceReflectionFrequency(
        const CellT &cell,
        const PostProcessExternalSource &source,
        MCParticle &particle)
    {
        if(owner_.postProcessExternalSourceGroupSpectra_)
        {
            double groupTotal = 0.0;
            std::size_t lastPositive = NumGroups;
            for(std::size_t g = 0; g < NumGroups; ++g)
            {
                if(source.groupLuminosity[g] > 0.0 && std::isfinite(source.groupLuminosity[g]))
                {
                    groupTotal += source.groupLuminosity[g];
                    lastPositive = g;
                }
            }
            if(groupTotal > 0.0 && lastPositive < NumGroups)
            {
                double const target = owner_.lifecycleProcess_->randomUnitOpen(particle) * groupTotal;
                double cumulative = 0.0;
                std::size_t selectedGroup = lastPositive;
                for(std::size_t g = 0; g < NumGroups; ++g)
                {
                    if(!(source.groupLuminosity[g] > 0.0))
                    {
                        continue;
                    }
                    cumulative += source.groupLuminosity[g];
                    if(target <= cumulative)
                    {
                        selectedGroup = g;
                        break;
                    }
                }
                return this->samplePostProcessExternalSourcePlanckFrequencyInGroup(
                    cell, source, selectedGroup, particle);
            }
        }
        return this->samplePostProcessExternalSourcePlanckFrequency(cell, source, particle);
    }

    // Thread-safe host accumulation of Marshak inward core-sink energy;
    // flushed outside parallel transport loops via flushPendingCoreSinkEnergy().
    void addPendingCoreSinkEnergy(double energy)
    {
        if(!(energy != 0.0) || !std::isfinite(energy))
        {
            return;
        }
        double expected = pendingCoreSinkEnergy_.load(std::memory_order_relaxed);
        while(!pendingCoreSinkEnergy_.compare_exchange_weak(
            expected, expected + energy,
            std::memory_order_acq_rel, std::memory_order_relaxed))
        {}
    }

    void addPendingDopplerWork(double work)
    {
        if(work == 0.0 || !std::isfinite(work))
        {
            return;
        }
        double expected = pendingDopplerWork_.load(std::memory_order_relaxed);
        while(!pendingDopplerWork_.compare_exchange_weak(
            expected, expected + work,
            std::memory_order_acq_rel, std::memory_order_relaxed))
        {}
    }

    void flushPendingCoreSinkEnergy()
    {
        double const energy = pendingCoreSinkEnergy_.exchange(0.0, std::memory_order_acq_rel);
        double const dopplerWork = pendingDopplerWork_.exchange(0.0, std::memory_order_acq_rel);
        if(owner_.observer_)
        {
            if(energy != 0.0)
            {
                owner_.observer_->addCoreSinkEnergy(energy);
            }
            if(dopplerWork != 0.0)
            {
                owner_.observer_->addDopplerWork(dopplerWork);
            }
        }
    }

    typename Owner::MCParticle generatePostProcessExternalSourceParticle(std::size_t cellIndex, const CellT &cell, const PostProcessExternalSource &source)
    {
        MCParticle particle;
        owner_.lifecycleProcess_->initializeParticleRNG(particle);
        particle.id = std::numeric_limits<std::size_t>::max();
        particle.cellIndex = cellIndex;
        particle.velocity = owner_.lightSpeed() *
            this->samplePostProcessExternalSourceDirection(
                source.outwardNormal, particle);
        static constexpr double nudge = 1.0e-8;
        particle.location = (1.0 - nudge) * source.location + nudge * owner_.componentGrid().GetMeshPoint(cellIndex);
        if(!owner_.componentGrid().IsPointInCell(particle.location, cellIndex))
        {
            throw StormError("External source face location did not nudge into its transport cell");
        }
        if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
        {
            // Marshak (absorbInward) emits half-range in the stationary lab
            // frame across the Eulerian CER face; NetReflective / LegacyClipped
            // emit in the comoving frame and boost to the lab frame.
            if(!owner_.postProcessExternalSourceAbsorbInward_ &&
               ((owner_.parameters_.withHydro and !owner_.parameters_.MMC and
                 !owner_.parameters_.staticScatterers) or
                (owner_.parameters_.postProcess.enabled and
                 owner_.parameters_.postProcess.useCellVelocities)))
            {
                radiation_imc_detail::lorentzTransformToLab<PointT>(
                    particle, cell, owner_.lightSpeed());
            }
        }
        return particle;
    }

    bool handlePostProcessExternalSourceBoundary(MCParticle &particle, std::size_t cellIndex, std::size_t faceIndex, Functionality &functionality)
    {
        if(not owner_.postProcessExternalSourceMode_ or cellIndex >= owner_.cells_.size())
        {
            return false;
        }
        auto const faceIt = owner_.postProcessExternalSourceFaceIndex_.find(faceIndex);
        if(faceIt == owner_.postProcessExternalSourceFaceIndex_.end())
        {
            return false;
        }
        PostProcessExternalSource const &source = owner_.postProcessExternalSources_[faceIt->second];
        if(radiation_imc_detail::cellID(owner_.cells_[cellIndex]) != source.cellID)
        {
            return false;
        }

        PointT normal = source.outwardNormal / std::max(fastabs(source.outwardNormal), std::numeric_limits<double>::min());
        double const normalVelocity = ScalarProd(particle.velocity, normal);
        double const directionTolerance = 1.0e-12 * std::max(fastabs(particle.velocity), 1.0);
        if(normalVelocity > directionTolerance)
        {
            throw StormError("Packet reached the external-source face while moving away from the interior");
        }

        if(owner_.postProcessExternalSourceAbsorbInward_)
        {
            this->addPendingCoreSinkEnergy(particle.weight);
            particle.radiationState.clearDDMC();
            functionality.change = ParticleStatus::REMOVE;
            return true;
        }

        std::size_t const provenanceGroupBefore = owner_.postProcessProvenanceEnabled()
            ? owner_.postProcessLabGroup(particle.frequency) : 0;
        std::uint64_t const rngKeyBefore = particle.rngKey;
        std::uint64_t const rngCounterBefore = particle.rngCounter;
        MCParticle materialParticle = particle;
        bool useFaceComovingFrame = false;
        if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
        {
            useFaceComovingFrame =
                (owner_.parameters_.withHydro and !owner_.parameters_.MMC and
                 !owner_.parameters_.staticScatterers) or
                (owner_.parameters_.postProcess.enabled and
                 owner_.parameters_.postProcess.useCellVelocities and
                 !owner_.compressionClockExpired(particle));
            if(useFaceComovingFrame)
            {
                radiation_imc_detail::lorentzTransformToComoving<PointT>(
                    materialParticle, owner_.cells_[cellIndex],
                    owner_.lightSpeed());
            }
        }
        // Draw from materialParticle: it replaces particle below, so draws
        // taken from particle would be rolled back and reused by the next step
        // (its scattering depth would equal -ln(mu^2) of this direction).
        materialParticle.velocity = owner_.lightSpeed() *
            this->samplePostProcessExternalSourceDirection(normal, materialParticle);
        if(owner_.parameters_.withMultigroupOpacity)
        {
            materialParticle.frequency = this->samplePostProcessExternalSourceReflectionFrequency(
                owner_.cells_[cellIndex], source, materialParticle);
        }
    #ifdef MONTECARLO_POLARIZATION
        if(owner_.polarizationEnabled())
        {
            materialParticle.stokesQ = 0.0;
            materialParticle.stokesU = 0.0;
            materialParticle.polarizationInitialized = false;
        }
    #endif
        if constexpr(radiation_imc_detail::has_member_velocity<CellT>::value)
        {
            if(useFaceComovingFrame)
            {
                radiation_imc_detail::lorentzTransformToLab<PointT>(
                    materialParticle, owner_.cells_[cellIndex],
                    owner_.lightSpeed());
                owner_.lifecycleProcess_->clampFrequencyToBounds(materialParticle.frequency);
                if(owner_.parameters_.postProcess.enabled && owner_.observer_)
                {
                    double const work = materialParticle.weight - particle.weight;
                    if(work != 0.0)
                    {
                        this->addPendingDopplerWork(work);
                    }
                }
            }
        }
        static constexpr double nudge = 1.0e-8;
        materialParticle.location = (1.0 - nudge) * source.location + nudge * owner_.componentGrid().GetMeshPoint(cellIndex);
        // Re-emission keeps the packet's emission weight as the cutoff
        // reference; it does not change within the time step.
        materialParticle.radiationState.clearDDMC();
        Base::replaceWithEditedCopy(particle, materialParticle);
        // The direction's two draws must stay consumed by the packet that
        // continues; otherwise its next step reuses them (scattering depth
        // -ln(mu^2), event draw phi / 2 pi). Also catches draws taken from a
        // discarded temporary, which the guard above cannot see.
        if(particle.rngKey == rngKeyBefore && particle.rngCounter < rngCounterBefore + 2)
        {
            StormError eo("Face re-emission did not consume its direction draws from the continuing packet");
            eo.addEntry("Counter before", rngCounterBefore);
            eo.addEntry("Counter after", particle.rngCounter);
            eo.addEntry("Particle", particle);
            throw eo;
        }
        if(owner_.postProcessProvenanceEnabled())
        {
            owner_.notePostProcessStochasticEvent(particle);
            owner_.notePostProcessGroupChannel(particle, provenanceGroupBefore, provenance::kChannelFace);
        }
        functionality.change = ParticleStatus::NO_CELL_MOVE;
        return true;
    }

    void recordObserverCrossing(const MCParticle &particle, const PointT &crossingPoint)
    {
        if(not owner_.observer_)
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
        if(owner_.polarizationEnabled())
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
        owner_.observer_->recordCrossing(record);
    }

    void onBoundaryResult(const MCParticle &particle, ParticleStatus status, bool escaped)
    {
        if(escaped and status == ParticleStatus::REMOVE and owner_.observer_)
        {
            owner_.observer_->addBoxEscapeEnergy(particle.weight);
        }
    }

private:
    std::atomic<double> pendingCoreSinkEnergy_{0.0};
    std::atomic<double> pendingDopplerWork_{0.0};
};

} // namespace STORM::radiation_imc_detail

#endif // STORM_RADIATION_IMCOBSERVER_PROCESS_HPP
