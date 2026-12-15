#ifndef STORM_RADIATION_IMC_HPP
#define STORM_RADIATION_IMC_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <type_traits>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef STORM_WITH_MPI
    #include <mpi.h>
    #include "../utils/MpiExchangeGrid.hpp"
#endif

#include <boost/math/special_functions/pow.hpp>

#include <units/units.hpp>
#include "StormError.hpp"
#include "boundary/BoundaryCondition.hpp"
#include "elementary/PointOps.hpp"
#include "particle/Particle.hpp"
#include "particle/PacketProvenance.hpp"
#include "radiation/transport/PostProcessWeightSplit.hpp"
#include "particle/StepResult.hpp"
#include "../utils/RandomInCell.hpp"
#include "physics/MonteCarloPhysics.hpp"
#include "radiation/RadiationIMCParameters.hpp"
#include "radiation/RadiationPressureGradient.hpp"
#include "radiation/RadiationIMCTraits.hpp"
#include "radiation/RadiationOpacityModel.hpp"
#include "radiation/Compton.hpp"
#include "radiation/compton/CMMCComptonBackend.hpp"
#include "radiation/compton/ComptonTableBackend.hpp"
#include "radiation/compton/MACEComptonBackend.hpp"
#include "radiation/Observer.hpp"
#include "radiation/Polarization.hpp"
#include "radiation/RandomWalk.hpp"
#include "radiation/ddmc/DDMCGeometry.hpp"
#include "radiation/ddmc/DDMCSampling.hpp"
#include "radiation/ddmc/DDMCTypes.hpp"
#include "radiation/ddmc/DDMCWollaegerInterface.hpp"
#include "radiation/imc/IMCConcepts.hpp"
#include "radiation/imc/IMCMaterialAccess.hpp"
#include "radiation/imc/IMCComponentBase.hpp"
#include "radiation/imc/IMCState.hpp"
#include <planck_integral/planck_integral.hpp>
#include "../utils/LinearInterpolation.hpp"
#include "../utils/CounterRNG.hpp"
#include "radiation/source/SourceCore.hpp"
#include "../mesh_movement/MeshMovement.hpp"
#include "../wave/GreyIMCKernel.hpp"

    #include "../wave/GreyIMCData.hpp"
    #include "../wave/WaveSources.hpp"

namespace STORM {

namespace radiation_imc_detail {
template<typename Owner> class IMCLifecycleProcess;
template<typename Owner> class IMCTransportProcess;
template<typename Owner> class IMCSourceProcess;
template<typename Owner> class IMCRandomWalkProcess;
template<typename Owner> class DDMCEngine;
template<typename Owner> class ComptonProcess;
template<typename Owner> class IMCObserverProcess;
template<typename Owner> class IMCWaveTransport;
}

template<typename PointT, typename GridT>
struct CellCenterPositionSampler
{
    using Decomposition = CellVolumeDecomposition;

    void BuildDecomposition(const GridT &grid, std::size_t cellIndex, Decomposition &out) const
    {
        (void) grid;
        (void) cellIndex;
        out.clear();
    }

    PointT Sample(const GridT &grid, std::size_t cellIndex, const Decomposition &decomp, std::mt19937_64 &rng, std::uniform_real_distribution<double> &dist) const
    {
        (void) decomp;
        (void) rng;
        (void) dist;
        return grid.GetMeshPoint(cellIndex);
    }

    PointT operator()(const GridT &grid, std::size_t cellIndex, std::mt19937_64 &rng, std::uniform_real_distribution<double> &dist) const
    {
        (void) rng;
        (void) dist;
        return grid.GetMeshPoint(cellIndex);
    }

    PointT Sample(const GridT &grid, std::size_t cellIndex, const Decomposition &decomp, std::uint64_t rngKey, std::uint64_t &rngCounter) const
    {
        (void) decomp;
        (void) rngKey;
        (void) rngCounter;
        return grid.GetMeshPoint(cellIndex);
    }
};

template<typename PointT,
         typename GridT,
         typename CellT,
         typename ExtensivesT,
         typename EOST,
         std::size_t NumGroups,
         typename OpacityT = RadiationOpacityModel<PointT, GridT, CellT, NumGroups>,
         typename TraitsT = DirectRadiationIMCTraits<PointT, CellT, ExtensivesT, NumGroups>,
         typename PositionSamplerT = RandomInCellPositionSampler<PointT, GridT>>
class RadiationIMC final : public MonteCarloPhysics<PointT, GridT>,
                           private radiation_imc_detail::IMCState<
                               RadiationIMCParameters<NumGroups>,
                               TraitsT,
                               PositionSamplerT,
                               typename radiation_imc_detail::sampler_decomposition<PositionSamplerT>::type,
                               STORM::ComptonCellData<NumGroups>,
                               ComptonTableBackend<NumGroups>,
                               RadiationObserver<PointT>,
                               RandomWalk,
                               PGRWCellData,
                               ddmc::CellData<PointT>,
                               PointT,
                               NumGroups>
{
public:
    using PointType = PointT;
    using GridType = GridT;
    using CellType = CellT;
    using ExtensivesType = ExtensivesT;
    using EOSType = EOST;
    using OpacityType = OpacityT;
    using TraitsType = TraitsT;
    using PositionSamplerType = PositionSamplerT;
    static constexpr std::size_t kNumGroups = NumGroups;
    static_assert(NumGroups > 0, "RadiationIMC requires at least one frequency group");
    static_assert(radiation_imc_detail::has_opacity_calc_planck<OpacityT, CellT>::value, "OpacityT must provide CalcPlanckOpacity(const CellT &)");
    static_assert(radiation_imc_detail::has_opacity_calc_absorption<OpacityT, CellT>::value, "OpacityT must provide CalcAbsorptionOpacity(const CellT &, double)");
    static_assert(radiation_imc_detail::has_opacity_calc_scattering<OpacityT, CellT>::value, "OpacityT must provide CalcScatteringOpacity(const CellT &)");
    static_assert(radiation_imc_detail::has_opacity_calc_scattering_frequency<OpacityT, CellT>::value, "OpacityT must provide CalcScatteringOpacity(const CellT &, double)");
    static_assert(radiation_imc_detail::has_opacity_random_velocity<OpacityT, PointT, CellT>::value, "OpacityT must provide getRandomVelocity(const CellT &, double, double)");
    static_assert(radiation_imc_detail::has_opacity_scatter_velocity<OpacityT, PointT, CellT>::value, "OpacityT must provide getNewScatterVelocity(const CellT &, const PointT &, double, double, double)");
    static_assert(radiation_imc_detail::has_opacity_find_group<OpacityT, NumGroups>::value, "OpacityT must provide findGroup(double, const GroupBoundaries &)");
    static_assert(radiation_imc_detail::has_opacity_thermal_energy<OpacityT, CellT, NumGroups>::value, "OpacityT must provide GetThermalEnergy(const CellT &, double, const GroupBoundaries &)");
    static_assert(radiation_imc_detail::has_opacity_sample_thermal_in_group<OpacityT, CellT, NumGroups>::value, "OpacityT must provide SampleThermalEnergyInGroup(const CellT &, size_t, double, const GroupBoundaries &)");
    static_assert(radiation_imc_detail::has_opacity_thermal_group_pdf<OpacityT, CellT, NumGroups>::value, "OpacityT must provide GetThermalGroupPdf(const CellT &, const GroupBoundaries &)");
    static_assert(radiation_imc_detail::has_opacity_cumulative_opacity<OpacityT, CellT, NumGroups>::value, "OpacityT must provide GetCumulativeOpacity(const CellT &, const GroupBoundaries &)");
    static_assert(radiation_imc_detail::has_opacity_energy_centers<OpacityT, NumGroups>::value, "OpacityT must provide getEnergyCenters(const GroupBoundaries &)");
    static_assert(radiation_imc_detail::has_opacity_reseed<OpacityT>::value, "OpacityT must provide reseed(uint64_t)");

    using Base = MonteCarloPhysics<PointT, GridT>;
    using MCParticle = Particle<PointT>;
    using Functionality = StepResult;
    using BoundaryCond = BoundaryCondition<PointT, GridT>;
    using Parameters = RadiationIMCParameters<NumGroups>;
    using OpacityModel = OpacityT;
    using Traits = TraitsT;
    using PositionSampler = PositionSamplerT;
    using PositionDecomposition = typename radiation_imc_detail::sampler_decomposition<PositionSamplerT>::type;
    static constexpr bool kSamplerHasDecomposition = radiation_imc_detail::sampler_decomposition<PositionSamplerT>::supported;
    using GroupArray = std::array<double, NumGroups>;
    using GroupBoundaries = std::array<double, NumGroups + 1>;
    using GroupCdf = std::array<double, NumGroups + 1>;
    using GroupMatrix = std::array<GroupArray, NumGroups>;
    using GroupCdfMatrix = std::array<GroupCdf, NumGroups>;
    using State = radiation_imc_detail::IMCState<
        RadiationIMCParameters<NumGroups>,
        TraitsT,
        PositionSamplerT,
        PositionDecomposition,
        STORM::ComptonCellData<NumGroups>,
        ComptonTableBackend<NumGroups>,
        RadiationObserver<PointT>,
        RandomWalk,
        PGRWCellData,
        ddmc::CellData<PointT>,
        PointT,
        NumGroups>;

    struct SourceAllocationSummary
    {
        bool adaptiveEnabled = false;
        std::size_t totalPhotons = 0;
        std::size_t sourceCells = 0;
        std::size_t boostedCells = 0;
        std::size_t learnedCells = 0;
        std::size_t learnedBoostedCells = 0;
        std::size_t learnedPhotons = 0;
        std::size_t learnedExtraPhotons = 0;
        std::size_t minPhotons = 0;
        std::size_t maxPhotons = 0;
        std::size_t learnedMinPhotons = 0;
        std::size_t learnedMaxPhotons = 0;
        double adaptiveScoreSum = 0.0;
        double adaptiveScoreP05 = 0.0;
        double adaptiveScoreP50 = 0.0;
        double adaptiveScoreP95 = 0.0;
        double adaptiveScoreMax = 0.0;
        double adaptiveScoreSpanLow = 0.0;
        double adaptiveScoreSpanHigh = 0.0;
        std::size_t learnedPhotonsAtLeast1000 = 0;
        std::size_t learnedPhotonsAtLeast2000 = 0;
        // Allocated cells raised to ceil(E / learned max weight) packets, and
        // the packets that added (setPostProcessLearnedMaxWeight).
        std::size_t weightCappedCells = 0;
        std::size_t weightCapExtraPhotons = 0;
    };

    struct GroupSamplingDiagnostics
    {
        std::size_t totalSampled = 0;
        std::size_t cellsWithGroupScores = 0;
        double weightCorrectionMin = 1.0;
        double weightCorrectionMax = 1.0;
        double weightCorrectionSum = 0.0;
        std::size_t weightCorrectionCount = 0;
        std::size_t weightCorrectionCapped = 0;
        std::size_t weightCorrectionFallback = 0;
        std::size_t invalidPdfFallback = 0;
        std::size_t invalidPdfFallbackPackets = 0;
        double sampledEnergy = 0.0;
        double cappedEnergy = 0.0;
        double cappedEnergyFraction = 0.0;
        bool estimatorPotentiallyBiased = false;
        // Every completed post-process source birth of the generation, by
        // lab-frame birth group, for the four kinds indexed by birthKind():
        // volume or face packet, group drawn from the physical or from a
        // learned pdf. Energy is the birth weight.
        static constexpr std::size_t kBirthKinds = 4;
        static constexpr std::size_t birthKind(bool face, bool learned)
        {
            return (face ? 2u : 0u) + (learned ? 1u : 0u);
        }
        std::array<std::array<std::size_t, NumGroups>, kBirthKinds> birthCount{};
        std::array<std::array<double, NumGroups>, kBirthKinds> birthEnergy{};
        // Completed-birth weight histogram and maximum by birth class
        // (birthKind + 4 x exploration-fallback cell): bin 0 below 1e30 erg,
        // bins 1..22 one decade each from 1e30 to 1e52, bin 23 above.
        static constexpr std::size_t kBirthClasses = 8;
        static constexpr std::size_t kBirthWeightBins = 24;
        static std::size_t birthWeightBin(double weight)
        {
            if(!(weight >= 1.0e30))
            {
                return 0;
            }
            double const decade = std::floor(std::log10(weight)) - 30.0;
            return decade >= 22.0 ? kBirthWeightBins - 1 : 1 + static_cast<std::size_t>(decade);
        }
        std::array<std::array<std::size_t, kBirthWeightBins>, kBirthClasses> birthWeightHistogram{};
        std::array<double, kBirthClasses> birthWeightMax{};
    };

    enum class ComptonCorrectionFailure : unsigned char
    {
        None = 0,
        DirectLinearSolveFailed,
        DirectNegativeMass,
        DirectMaterialCap,
        DirectProjectedResidual,
        AdaptiveLinearSolveFailed,
        AdaptiveMaximumSubsteps,
        AdaptiveMaximumRejectedTrials,
        AdaptiveFractionBelowMinimum,
        AdaptiveNoProgress,
        NonFiniteState,
        InvalidEnergyBudget,
        EnergyClosureFailure
    };

    using ComptonCellData = STORM::ComptonCellData<NumGroups>;
    using Observer = RadiationObserver<PointT>;

    using DDMCFaceLeak = ddmc::FaceLeak<PointT>;
    using DDMCCellData = ddmc::CellData<PointT>;
    using DDMCDiagnosticEventKind = radiation_imc_detail::DDMCDiagnosticEventKind;
    using DDMCDiagnosticEventKey = radiation_imc_detail::DDMCDiagnosticEventKey;
    using DDMCDiagnosticEventAccumulator = radiation_imc_detail::DDMCDiagnosticEventAccumulator;
    static constexpr std::size_t DDMC_DIAGNOSTIC_GREY_GROUP = radiation_imc_detail::DDMC_DIAGNOSTIC_GREY_GROUP;

    struct PostProcessExternalSource
    {
        std::size_t faceIndex = std::numeric_limits<std::size_t>::max();
        std::size_t cellID = std::numeric_limits<std::size_t>::max();
        std::size_t interiorCellID = std::numeric_limits<std::size_t>::max();
        PointT location{};
        PointT outwardNormal{};
        double luminosity = 0.0;
        // Luminosity of the face per group (erg/s). All zero: the face emits
        // a Planck spectrum at its spectrum temperature. Otherwise the groups
        // sum to `luminosity`; either every emitting face carries them or
        // none does (setPostProcessExternalSources).
        GroupArray groupLuminosity{};
        // Per-face frozen snapshot radiation temperature (K). <= 0 falls back
        // to the cell-level spectrum temperature map or cell gas temperature.
        double spectrumTemperature = 0.0;
    };

    RadiationIMC(const GridT &grid,
                 const std::shared_ptr<BoundaryCond> &boundary,
                 std::vector<CellT> &cells,
                 std::vector<ExtensivesT> &extensives,
                 std::shared_ptr<EOST> eos,
                 std::shared_ptr<OpacityModel> opacity,
                 Parameters parameters,
                 TraitsT traits = TraitsT(),
                 PositionSamplerT positionSampler = PositionSamplerT(),
                 std::uint64_t seed = 42) :
        Base(grid, boundary),
        State(std::move(parameters), std::move(traits), std::move(positionSampler), seed),
        cells_(cells),
        extensives_(extensives),
        eos_(std::move(eos)),
        opacity_(std::move(opacity))
    {
        if(this->parameters_.withDDMC)
        {
            this->parameters_.withRandomWalk = false;
        }
        lifecycleProcess_ = std::make_unique<radiation_imc_detail::IMCLifecycleProcess<RadiationIMC>>(*this);
        transportProcess_ = std::make_unique<radiation_imc_detail::IMCTransportProcess<RadiationIMC>>(*this);
        sourceProcess_ = std::make_unique<radiation_imc_detail::IMCSourceProcess<RadiationIMC>>(*this);
        randomWalkProcess_ = std::make_unique<radiation_imc_detail::IMCRandomWalkProcess<RadiationIMC>>(*this);
        ddmcEngine_ = std::make_unique<radiation_imc_detail::DDMCEngine<RadiationIMC>>(*this);
        comptonProcess_ = std::make_unique<radiation_imc_detail::ComptonProcess<RadiationIMC>>(*this);
        observerProcess_ = std::make_unique<radiation_imc_detail::IMCObserverProcess<RadiationIMC>>(*this);
        waveTransport_ = std::make_unique<radiation_imc_detail::IMCWaveTransport<RadiationIMC>>(*this);

        if(this->parameters_.newPhotonsPerCell == 0)
        {
            throw StormError("RadiationIMC requires newPhotonsPerCell > 0");
        }
        if(!(this->parameters_.lightSpeed > 0.0) ||
           !std::isfinite(this->parameters_.lightSpeed))
        {
            StormError eo("RadiationIMC requires a finite, positive light speed");
            eo.addEntry("lightSpeed", this->parameters_.lightSpeed);
            throw eo;
        }
        if(!this->eos_)
        {
            throw StormError("RadiationIMC requires a non-null EOS");
        }
        if(!this->opacity_)
        {
            throw StormError("RadiationIMC requires a non-null opacity model");
        }

        this->lifecycleProcess_->validateGridSizedState();
        this->lifecycleProcess_->rejectUnsupportedParameters();

        if(this->parameters_.energyBoundariesProvided)
        {
            this->energyBoundaries_ = this->parameters_.energyBoundaries;
        }
        else if(!this->cells_.empty())
        {
            this->energyBoundaries_ = this->traits_.energyBoundaries(this->cells_.front());
        }
        else
        {
            for(std::size_t g = 0; g < NumGroups + 1; ++g)
            {
                this->energyBoundaries_[g] = static_cast<double>(g);
            }
        }
        this->lifecycleProcess_->validateEnergyBoundaries();

        if(this->parameters_.withRandomWalk)
        {
            this->randomWalk_ = std::make_unique<RandomWalk>();
        }

#ifdef STORM_WITH_MPI
        int rank = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        this->rng_.seed(seed + static_cast<std::uint64_t>(rank) * 104729ULL);
        this->particleRngSeed_ = seed + static_cast<std::uint64_t>(rank) * 104729ULL;
#else
        this->particleRngSeed_ = seed;
#endif
        this->opacity_->reseed(seed + 1ULL);

        const std::size_t Ncells = this->grid.GetPointNo();
        this->lifecycleProcess_->resetTransportTallies(Ncells);
        this->Erad_time_avg_.assign(Ncells, 0.0);
    }

    // MonteCarloPhysics interface; the work is done by the processes below.
    std::vector<MCParticle> preStep(double fullDt) override
    {
        return this->lifecycleProcess_->preStep(fullDt);
    }

    // Generation batching (MonteCarloPhysics::setGenerationBatchSink): the
    // post-process per-packet source loop hands over batches of whole cells.
    void setGenerationBatchSink(typename Base::GenerationBatchSink sink, std::size_t maxPerRank) override
    {
        this->generationBatchSink_ = std::move(sink);
        this->generationBatchMaxPerRank_ = this->generationBatchSink_ ? maxPerRank : 0;
    }

    void updateGridData(void) override
    {
        if(this->waveTransport_)
            this->waveTransport_->InvalidateHostTransportViews();
        Base::updateGridData();
        auto &data = this->gridData;
        const std::size_t Ncells = this->grid.GetPointNo();
        const std::size_t buildGeneration = this->grid.GetBuildGeneration();
        if(this->sourceGridBuildGeneration_ == buildGeneration && data.tetOffsets.size() == Ncells + 1)
            return;

        // Source tetrahedra depend only on geometry, just like the face data
        // cached by the base class. Rebuild after mesh movement or redistribution.
        const auto &verts = this->grid.GetFacePoints();
        data.vertices.assign(verts.begin(), verts.end());
        data.tetOffsets.assign(Ncells + 1, 0);
        data.tetCumVolumes.clear();
        data.tetTris.clear();
        RandomInCellPositionSampler<PointT, GridT> sampler;
        CellVolumeDecomposition decomp;
        for(std::size_t i = 0; i < Ncells; ++i)
        {
            sampler.BuildDecomposition(this->grid, i, decomp);
            for(std::size_t tet = 0; tet < decomp.tris.size(); ++tet)
            {
                data.tetCumVolumes.push_back(decomp.cumVolumes[tet]);
                data.tetTris.push_back(
                    static_cast<std::uint32_t>(decomp.tris[tet][0]));
                data.tetTris.push_back(
                    static_cast<std::uint32_t>(decomp.tris[tet][1]));
                data.tetTris.push_back(
                    static_cast<std::uint32_t>(decomp.tris[tet][2]));
            }
            data.tetOffsets[i + 1] = data.tetCumVolumes.size();
        }
        this->sourceGridBuildGeneration_ = buildGeneration;
    }

    Functionality step(MCParticle &particle, std::vector<MCParticle> &particlesToAdd) override
    {
        return this->transportProcess_->step(particle, particlesToAdd);
    }

    void postStep(const std::vector<MCParticle> &particles, double fullDt) override
    {
        this->transportProcess_->postStep(particles, fullDt);
    }

    void onBoundaryResult(const MCParticle &particle, ParticleStatus status, bool escaped) override
    {
        this->observerProcess_->onBoundaryResult(particle, status, escaped);
    }

    bool requiresHostParticleAdjustment() const override
    {
        return this->parameters_.withCompton ||
               this->parameters_.MMC ||
               this->lightSpeed() != units::clight;
    }

    const std::vector<double> &getFactorFleck() const
    {
        return this->factorFleck_;
    }
    const std::vector<double> &getPlanckOpacities() const
    {
        return this->planckOpacities_;
    }
    const std::vector<double> &getScatteringOpacities() const
    {
        return this->scatteringOpacities_;
    }
    const std::vector<ComptonCellData> &getComptonData() const
    {
        return this->comptonData_;
    }
    // Per-step counters of the Thinned Compton event mode (rank-local).
    const compton_thinned::Diagnostics &getComptonThinnedDiagnostics() const
    {
        return this->comptonThinnedDiagnostics_;
    }
    const GroupArray &getComptonGroupCenters() const
    {
        return this->comptonGroupCenters_;
    }
    const GroupArray &getComptonGroupWidths() const
    {
        return this->comptonGroupWidths_;
    }
    const std::vector<double> &getEradTimeAvg() const
    {
        return this->Erad_time_avg_;
    }
    std::vector<double> &getEradTimeAvg()
    {
        return this->Erad_time_avg_;
    }
    const std::vector<GroupArray> &getEgTimeAvg() const
    {
        return this->Eg_time_avg_;
    }
    std::vector<GroupArray> &getEgTimeAvg()
    {
        return this->Eg_time_avg_;
    }
    // Wave hooks the manager detects (HasWaveTransport, HasWaveCensusPostStep,
    // HasWaveSourceGeneration) and calls on the physics.
    bool UsesWaveTransport() const
    {
        return this->waveTransport_->UsesWaveTransport();
    }
    wave::GreyIMCViews<wave::WaveVec3> GetWaveTransportViews() const
    {
        return this->waveTransport_->GetWaveTransportViews();
    }
    bool SupportsWaveCensusPostStep() const
    {
        return this->waveTransport_->SupportsWaveCensusTallies();
    }
    void postStepWithDeviceCensus(const std::vector<MCParticle> &hostParticles, double fullDt)
    {
        this->transportProcess_->postStepWithDeviceCensus(hostParticles, fullDt);
    }
    bool SupportsWaveSourceGeneration() const
    {
        return this->waveTransport_->SupportsWaveSourceGeneration();
    }
    std::vector<MCParticle> preStepWave(wave::WaveSourceContext &context)
    {
        return this->lifecycleProcess_->preStepWave(context);
    }
    const GroupBoundaries &getEnergyBoundaries() const
    {
        return this->energyBoundaries_;
    }
    const Parameters &getParameters() const
    {
        return this->parameters_;
    }
    const SourceAllocationSummary &getLastSourceAllocationSummary() const
    {
        return this->lastSourceAllocationSummary_;
    }
    const std::vector<std::size_t> &getLastSourcePhotonsPerCell() const
    {
        return this->lastSourcePhotonsPerCell_;
    }
    GroupSamplingDiagnostics getLastGroupSamplingDiagnostics() const
    {
        return this->lastGroupSamplingDiagnostics_;
    }
    void setObserver(std::shared_ptr<Observer> observer)
    {
        this->waveTransport_->InvalidateHostTransportViews();
        this->observer_ = std::move(observer);
        if(this->observer_)
        {
            this->observer_->setPolarizationEnabled(this->polarizationEnabled());
        }
    }
    const std::shared_ptr<Observer> &getObserver() const
    {
        return this->observer_;
    }

    void reseedRNG(std::uint64_t seed)
    {
        std::uint64_t rankOffset = 0;
#ifdef STORM_WITH_MPI
        int rank = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        rankOffset = static_cast<std::uint64_t>(rank) * 104729ULL;
#endif
        this->rng_.seed(seed + rankOffset);
        this->particleRngSeed_ = seed + rankOffset;
        this->sourceRngStreamCounter_ = 0;
        this->sourceEmissionCall_ = 0;
        this->opacity_->reseed(seed + 1ULL);
        ReseedRandomInCell(seed + 2ULL);
    }

    std::size_t getRandomWalkStepCount() const override
    {
        return this->rwStepCount_;
    }
    std::size_t getDDMCStepCount() const override
    {
        return this->ddmcStepCount_;
    }
    std::size_t getDDMCLeakCount() const override
    {
        return this->ddmcLeakCount_;
    }
    std::size_t getDDMCCensusCount() const override
    {
        return this->ddmcCensusCount_;
    }
    std::size_t getDDMCUpscatterCount() const override
    {
        return this->ddmcUpscatterCount_;
    }
    std::size_t getDDMCFallbackCount() const override
    {
        return this->ddmcFallbackCount_;
    }
    std::string getAccelerationDebugInfo(std::size_t cellIndex, double frequency) const override
    {
        return this->transportProcess_->getAccelerationDebugInfo(cellIndex, frequency);
    }
    std::size_t getDDMCMovingInterfaceBypassCount(void) const
    {
        return this->ddmcMovingInterfaceBypassCount_;
    }
    inline double getDDMCMovingInterfaceMaxFactor(void) const
    {
        return this->ddmcMovingInterfaceMaxFactor_;
    }
    // Advection of DDMC radiation with the gas (this rank, this step).
    inline std::size_t getDDMCAdvectiveLeakCount(void) const
    {
        return this->ddmcAdvectiveLeakCount_;
    }
    inline std::size_t getDDMCAdvectionDominatedCellCount(void) const
    {
        return this->ddmcAdvectionDominatedCellCount_;
    }
    inline double getDDMCMaxCellAdvectionPeclet(void) const
    {
        return this->ddmcMaxCellAdvectionPeclet_;
    }
    inline std::array<std::size_t, 6> const& getDDMCAdvectionPecletHistogram(void) const
    {
        return this->ddmcAdvectionPecletHistogram_;
    }
    inline double getDDMCLeakReciprocityResidualMax(void) const
    {
        return this->ddmcLeakReciprocityResidualMax_;
    }
    inline std::size_t getDDMCLeakReciprocityCheckCount(void) const
    {
        return this->ddmcLeakReciprocityCheckCount_;
    }
    inline const std::vector<DDMCCellData> &getDDMCCellData(void) const
    {
        return this->ddmcCellData_;
    }
    inline const std::vector<PointT> &getDDMCFluxRhsIntegrated(void) const
    {
        return this->ddmcFluxRhsIntegrated_;
    }
    inline std::size_t getDDMCMomentumFeedbackCount(void) const
    {
        return this->ddmcMomentumFeedbackCount_;
    }
    inline std::size_t getDDMCMomentumMatrixFallbackCount(void) const
    {
        return this->ddmcMomentumMatrixFallbackCount_;
    }

    // Post-process volume emission: every local cell with mask[i] != 0 emits
    // kappa_P a c T^4 V per unit time at its (fixed) temperature, in addition
    // to any face sources it owns. subsampleFraction < 1 includes each masked
    // cell with that probability per generation (seeded by `seed`) and scales
    // the included cells' energy by 1/fraction, so the expectation is exact.
    // groupOutsideBits[i] has bit g set when cell i lies outside energy group
    // g's thermalization surface. A cell emits only in the groups whose bit is
    // set: emission in the other groups cannot escape and is not sampled.
    void setPostProcessVolumeEmission(std::vector<std::uint8_t> mask,
                                      std::vector<std::uint16_t> groupOutsideBits,
                                      double subsampleFraction, std::uint64_t seed)
    {
        if(mask.size() != this->grid.GetPointNo())
        {
            StormError eo("setPostProcessVolumeEmission: mask size does not match the local cell count");
            eo.addEntry("Mask size", mask.size());
            eo.addEntry("Local cells", this->grid.GetPointNo());
            throw eo;
        }
        if(groupOutsideBits.size() != this->grid.GetPointNo())
        {
            StormError eo("setPostProcessVolumeEmission: group bit size does not match the local cell count");
            eo.addEntry("Bits size", groupOutsideBits.size());
            eo.addEntry("Local cells", this->grid.GetPointNo());
            throw eo;
        }
        if(NumGroups > 16)
        {
            throw StormError("setPostProcessVolumeEmission: more than 16 groups are not supported by the bit mask");
        }
        this->postProcessGroupOutsideBits_ = std::move(groupOutsideBits);
        this->postProcessGroupFleck_ = true;
        if(!(subsampleFraction > 0.0) || subsampleFraction > 1.0 || !std::isfinite(subsampleFraction))
        {
            StormError eo("setPostProcessVolumeEmission: subsample fraction must be in (0, 1]");
            eo.addEntry("Fraction", subsampleFraction);
            throw eo;
        }
        this->postProcessVolumeEmissionMask_ = std::move(mask);
        this->postProcessVolumeEmissionScale_.clear();
        this->postProcessVolumeEmissionSubsample_ = subsampleFraction;
        this->postProcessVolumeEmissionSeed_ = seed;
        this->postProcessVolumeEmission_ = true;
    }
    // Fleck factor seen by a packet of `group` in `cellIndex`.
    // In volume-emission mode the Fleck factor is 1 for every group (real
    // absorption everywhere); the per-group surface bits only gate emission.
    inline double transportFleckFor(std::size_t cellIndex, std::size_t group) const
    {
        (void)group;
        return this->factorFleck_[cellIndex];
    }
    void setPostProcessVolumeEmissionSubsample(double subsampleFraction, std::uint64_t seed)
    {
        if(!(subsampleFraction > 0.0) || subsampleFraction > 1.0 || !std::isfinite(subsampleFraction))
        {
            StormError eo("setPostProcessVolumeEmissionSubsample: fraction must be in (0, 1]");
            eo.addEntry("Fraction", subsampleFraction);
            throw eo;
        }
        this->postProcessVolumeEmissionSubsample_ = subsampleFraction;
        this->postProcessVolumeEmissionSeed_ = seed;
    }
    // Per local cell factor on the volume emission energy (positive, finite;
    // empty = 1). setPostProcessVolumeEmission clears it, so set it after
    // every call to that.
    void setPostProcessVolumeEmissionScale(std::vector<double> scale)
    {
        if(!scale.empty() && scale.size() != this->grid.GetPointNo())
        {
            StormError eo("setPostProcessVolumeEmissionScale: size does not match the local cell count");
            eo.addEntry("Scale size", scale.size());
            eo.addEntry("Local cells", this->grid.GetPointNo());
            throw eo;
        }
        for(std::size_t i = 0; i < scale.size(); ++i)
        {
            if(!(scale[i] > 0.0) || !std::isfinite(scale[i]))
            {
                StormError eo("setPostProcessVolumeEmissionScale: scale must be positive and finite");
                eo.addEntry("Cell", i);
                eo.addEntry("Scale", scale[i]);
                throw eo;
            }
        }
        this->postProcessVolumeEmissionScale_ = std::move(scale);
    }
    void clearPostProcessVolumeEmission()
    {
        this->postProcessVolumeEmissionMask_.clear();
        this->postProcessVolumeEmissionScale_.clear();
        this->postProcessVolumeEmissionSubsample_ = 1.0;
        this->postProcessVolumeEmission_ = false;
        this->postProcessGroupOutsideBits_.clear();
        this->postProcessGroupFleck_ = false;
    }
    inline void setPostProcessVolumeEmissionExactBase(bool exact)
    {
        this->postProcessVolumeEmissionExactBase_ = exact;
    }
    inline void setPostProcessExplorationMaxWeight(double maxWeight)
    {
        this->postProcessExplorationMaxWeight_ = (std::isfinite(maxWeight) && maxWeight > 0.0) ? maxWeight : 0.0;
    }
    // The same bound for cells the allocation did give packets: each gets at
    // least ceil(E / maxWeight), at most max(1e7 / emitting cells, 1e4) (the
    // same limit as the exploration split). 0 = no bound.
    inline void setPostProcessLearnedMaxWeight(double maxWeight)
    {
        this->postProcessLearnedMaxWeight_ = (std::isfinite(maxWeight) && maxWeight > 0.0) ? maxWeight : 0.0;
    }
    // Post-process weight window (importance splitting). A packet that starts
    // a step in local cell c with |weight| > maxWeight / importance[c]
    // becomes n = ceil(|weight| importance[c] / maxWeight) equal packets (at
    // most maxCopies per split, and with cumulative lineage splitFactor at
    // most min(2^24, maxSplitFactor)), each with its own random stream; the
    // total weight is unchanged. importance is indexed by local cell with
    // values in [0, 1]; maxWeight <= 0 or an empty vector disables splitting.
    // At most copyBudget copies are made on this rank until the next call;
    // a split that does not fit is reduced or refused (counted). Resets the
    // split counters.
    inline void setPostProcessWeightSplit(double maxWeight, std::vector<double> importance, std::size_t maxCopies,
                                          std::size_t copyBudget,
                                          double maxSplitFactor = postprocess_split::kMaxSplitFactor)
    {
        if(!(maxSplitFactor >= 1.0) || !std::isfinite(maxSplitFactor))
        {
            StormError eo("Weight-window maxSplitFactor must be finite and >= 1");
            eo.addEntry("Max split factor", maxSplitFactor);
            throw eo;
        }
        this->postProcessSplitMaxWeight_ = (std::isfinite(maxWeight) && maxWeight > 0.0) ? maxWeight : 0.0;
        this->postProcessSplitImportance_ = std::move(importance);
        this->postProcessSplitMaxCopies_ = std::max<std::size_t>(1, maxCopies);
        this->postProcessSplitCopyBudget_ = copyBudget;
        this->postProcessSplitMaxFactor_ = std::floor(std::min(postprocess_split::kMaxSplitFactor, maxSplitFactor));
        this->postProcessSplitCounters_ = postprocess_split::ScalarCounters{};
        // A plain scalar window: no per-group windows, no provenance (a
        // reused object cannot carry MG settings into another pass).
        this->postProcessGroupWindow_ = PostProcessGroupWindow{};
        this->postProcessGroupSplitCounters_ = PostProcessGroupSplitCounters{};
    }
    // Per-group weight window and packet provenance on top of the scalar
    // window of setPostProcessWeightSplit (call this after it, every
    // generation). With `active`, a packet in lab-frame group g that starts
    // an IMC step in local cell c splits when |w| > maxWeight[g] / I_eff(c),
    // I_eff = max(importance[c], importanceFloor) for the cells that have an
    // importance entry; the scalar maxWeight is then unused. With
    // `provenance`, the two shadow candidate windows only set packet
    // provenance bits (PacketProvenance.hpp); they never split.
    using PostProcessGroupWindow = postprocess_split::GroupWindow<NumGroups>;
    using PostProcessGroupSplitCounters = postprocess_split::GroupCounters<NumGroups>;
    inline void setPostProcessGroupWindow(PostProcessGroupWindow window)
    {
        if(!this->parameters_.withMultigroupOpacity)
        {
            throw StormError("The per-group weight window and packet provenance need multigroup transport");
        }
        this->postProcessGroupWindow_ = postprocess_split::finalize(window, this->postProcessSplitMaxWeight_);
    }
    inline PostProcessGroupSplitCounters const &getPostProcessGroupSplitCounters(void) const
    {
        return this->postProcessGroupSplitCounters_;
    }
    inline bool postProcessProvenanceEnabled(void) const { return this->postProcessGroupWindow_.provenance; }
    // Lab-frame group of a frequency, the observer's convention
    // ([b_g, b_g+1), clamped to the first and last group).
    inline std::size_t postProcessLabGroup(double frequency) const
    {
        return this->opacity_->findGroup(frequency, this->energyBoundaries_);
    }
    // Provenance hooks (no-ops unless provenance is on).
    inline void notePostProcessStochasticEvent(MCParticle &particle) const
    {
        if(this->postProcessGroupWindow_.provenance)
        {
            provenance::markStochastic(particle.provenance1);
        }
    }
    inline void notePostProcessGroupChannel(MCParticle &particle, std::size_t groupBefore, std::uint8_t channel) const
    {
        if(this->postProcessGroupWindow_.provenance &&
           this->postProcessLabGroup(particle.frequency) != groupBefore)
        {
            particle.provenance1 = static_cast<std::uint8_t>(particle.provenance1 | channel);
        }
    }
    // Representation history: call where a packet becomes a DDMC resident
    // or takes a pending DDMC flux (before the state can be cleared).
    inline void notePostProcessRepresentation(MCParticle &particle) const
    {
        if(this->postProcessGroupWindow_.provenance)
        {
            if(particle.radiationState.isDDMC())
            {
                particle.provenance0 = static_cast<std::uint8_t>(particle.provenance0 | provenance::kEverDDMC);
            }
            if(particle.radiationState.hasPendingFlux())
            {
                particle.provenance0 = static_cast<std::uint8_t>(particle.provenance0 | provenance::kEverPendingFlux);
            }
        }
    }
    inline void notePostProcessDDMCRedistribution(MCParticle &particle) const
    {
        if(this->postProcessGroupWindow_.provenance)
        {
            particle.provenance1 = static_cast<std::uint8_t>(particle.provenance1 | provenance::kChannelDDMC);
        }
    }
    // Post-process face sources: temperature of the Planck spectrum given to a
    // packet emitted at, or re-emitted by, a source face, keyed by the ID of
    // the source (outer) cell. Empty = the cell's gas temperature. When set,
    // every source cell must have a positive finite entry.
    inline void setPostProcessExternalSourceSpectrumTemperatures(
        std::unordered_map<std::size_t, double> temperatures)
    {
        for(auto const &entry : temperatures)
        {
            if(!(entry.second > 0.0) || !std::isfinite(entry.second))
            {
                throw StormError("External source spectrum temperature must be positive and finite");
            }
        }
        this->postProcessExternalSourceSpectrumTemperature_ = std::move(temperatures);
    }
    // DDMC comoving-frame compression since the last preStep (see
    // DDMCDiagnostics): band-top conversions and their energy, steps in which
    // a packet's compression clock ran out, and the work gained and lost.
    inline std::size_t getDDMCCompressionCutoffCount(void) const { return this->ddmcCompressionCutoffCount_; }
    inline double getDDMCCompressionCutoffEnergy(void) const { return this->ddmcCompressionCutoffEnergy_; }
    inline std::size_t getDDMCCompressionLimitedStepCount(void) const { return this->ddmcCompressionLimitedStepCount_; }
    inline std::size_t getDDMCCompressionMovingStepCount(void) const { return this->ddmcCompressionMovingStepCount_; }
    inline double getDDMCCompressionWorkGain(void) const { return this->ddmcCompressionWorkGain_; }
    inline double getDDMCCompressionWorkLoss(void) const { return this->ddmcCompressionWorkLoss_; }
    inline std::size_t getPostProcessImcClockExpiredSteps(void) const { return this->postProcessImcClockExpiredSteps_; }
    // True once a post-process packet has exhausted its frozen-flow
    // dynamical-time budget (postProcess.compressionMaxDynamicalTimes):
    // moving-gas Lorentz boosts on IMC scatters, source-face re-emissions and
    // DDMC-interface reflections stop compounding its weight and frequency.
    inline bool compressionClockExpired(MCParticle const &particle) const
    {
        double const maxClock = this->parameters_.postProcess.compressionMaxDynamicalTimes;
        return this->parameters_.postProcess.enabled &&
               std::isfinite(maxClock) &&
               !(particle.compressionClock < maxClock);
    }
    // Compression time a packet may still receive in a cell whose clock
    // advances at `rate` (postProcess.compressionMaxDynamicalTimes); infinite
    // without a limit.
    inline double compressionAllowance(MCParticle const &particle, double rate) const
    {
        double const maxClock = this->parameters_.postProcess.compressionMaxDynamicalTimes;
        if(!this->parameters_.postProcess.enabled || !std::isfinite(maxClock))
        {
            return std::numeric_limits<double>::infinity();
        }
        double const remaining = maxClock - particle.compressionClock;
        if(!(remaining > 0.0))
        {
            return 0.0;
        }
        return (rate > 0.0) ? remaining / rate : std::numeric_limits<double>::infinity();
    }
    // Advances a packet's compression clock by rate dt (post-process only).
    inline void advanceCompressionClock(MCParticle &particle, double rate, double dt) const
    {
        if(!this->parameters_.postProcess.enabled || !(rate > 0.0) || !(dt > 0.0))
        {
            return;
        }
        particle.compressionClock = std::min(particle.compressionClock + rate * dt, 1.0e300);
    }
    inline std::size_t getPostProcessSplitEvents(void) const { return this->postProcessSplitCounters_.events; }
    inline std::size_t getPostProcessSplitCopies(void) const { return this->postProcessSplitCounters_.copies; }
    inline std::size_t getPostProcessSplitCapped(void) const { return this->postProcessSplitCounters_.capped; }
    inline std::size_t getPostProcessSplitFactorLimited(void) const { return this->postProcessSplitCounters_.factorLimited; }
    inline std::size_t getPostProcessSplitRefused(void) const { return this->postProcessSplitCounters_.refused; }
    // Steps since setPostProcessWeightSplit that a packet heavier than the
    // smallest window (maxWeight, importance 1) took without a split
    // opportunity: as a DDMC resident or with a pending DDMC flux, or in a
    // cell with no importance (step counts, not packets).
    inline std::size_t getPostProcessSplitSkippedResidentSteps(void) const { return this->postProcessSplitCounters_.skippedResident; }
    inline std::size_t getPostProcessSplitSkippedNoImportanceSteps(void) const { return this->postProcessSplitCounters_.skippedNoImportance; }
    inline bool hasPostProcessVolumeEmission(void) const
    {
        return this->postProcessVolumeEmission_;
    }
    inline void setPostProcessForceFleckZero(bool enable)
    {
        this->postProcessForceFleckZero_ = enable;
        if(enable && !this->randomWalk_)
        {
            this->randomWalk_ = std::make_unique<RandomWalk>();
        }
    }
    inline bool hasPostProcessForceFleckZero(void) const
    {
        return this->postProcessForceFleckZero_;
    }
    inline void setWithEgTimeAvg(bool enable)
    {
        this->parameters_.withEgTimeAvg = enable;
    }
    inline void setPostProcessTransportTime(double transportTime)
    {
        this->parameters_.postProcess.transportTime = transportTime;
    }
    inline void setPostProcessPolarizationEnabled(bool enable)
    {
        this->parameters_.postProcess.polarization.enabled = enable;
        if(this->observer_)
        {
            this->observer_->setPolarizationEnabled(this->polarizationEnabled());
        }
    }
    inline void setDDMCMinCellOpticalDepth(double tau)
    {
        this->parameters_.ddmcMinCellOpticalDepth = tau;
    }
    inline void setDDMCExternalSourceMinFaceOpticalDepth(double tau)
    {
        this->parameters_.ddmcExternalSourceMinFaceOpticalDepth = tau;
    }
    inline void setPostProcessExternalSourceAbsorbInward(bool enable)
    {
        this->postProcessExternalSourceAbsorbInward_ = enable;
    }
    inline bool hasPostProcessExternalSourceAbsorbInward(void) const
    {
        return this->postProcessExternalSourceAbsorbInward_;
    }
    inline void setPostProcessFleckZeroMask(std::vector<std::uint8_t> mask)
    {
        this->postProcessFleckZeroMask_ = std::move(mask);
        if(!this->postProcessFleckZeroMask_.empty() && !this->randomWalk_)
        {
            this->randomWalk_ = std::make_unique<RandomWalk>();
        }
    }
    inline std::vector<std::uint8_t> const &getPostProcessFleckZeroMask(void) const
    {
        return this->postProcessFleckZeroMask_;
    }
    inline void setPostProcessEffectiveElectronTemperatures(std::vector<double> temperatures)
    {
        this->postProcessEffectiveElectronTemperatures_ = std::move(temperatures);
    }
    inline std::vector<double> const &getPostProcessEffectiveElectronTemperatures(void) const
    {
        return this->postProcessEffectiveElectronTemperatures_;
    }
    inline void setPostProcessComptonGroupEnergies(std::vector<GroupArray> groupEnergies)
    {
        this->postProcessComptonGroupEnergies_ = std::move(groupEnergies);
    }
    inline std::vector<GroupArray> const &getPostProcessComptonGroupEnergies(void) const
    {
        return this->postProcessComptonGroupEnergies_;
    }
    inline void setPostProcessStratifiedBudget(double faceFraction, std::size_t totalPackets)
    {
        this->postProcessStratifiedFaceFraction_ = faceFraction;
        this->postProcessStratifiedTotalPackets_ = totalPackets;
    }
    // Volume-emission bookkeeping from the last generateParticles call.
    inline double getLastVolumeEmissionEnergy(void) const { return this->lastVolumeEmissionEnergy_; }
    inline std::size_t getLastVolumeEmissionCells(void) const { return this->lastVolumeEmissionCells_; }
    inline std::size_t getLastVolumeEmissionSelectedCells(void) const { return this->lastVolumeEmissionSelectedCells_; }
    inline bool hasPostProcessExternalSources(void) const
    {
        return this->postProcessExternalSourceMode_;
    }

    enum class Event
    {
        Face,
        Scatter,
        Census
    };

    struct ComptonProjectionResult
    {
        GroupArray endpoint{};
        double targetTotal = 0.0;
        double inputTotal = 0.0;
        double negativeMass = 0.0;
        double worstNegative = 0.0;
        std::size_t worstNegativeGroup = NumGroups;
        double maximumRelativeChange = 0.0;
        bool usedProjection = false;
        bool usedCapRepair = false;
        bool success = false;
    };

    struct ComptonCorrectionResult
    {
        GroupArray endpoint{};
        GroupArray delta{};
        double radiationTotal = 0.0;
        double materialEnergyBefore = 0.0;
        double materialEnergyAfter = 0.0;
        double budgetBefore = 0.0;
        double energyClosureResidual = 0.0;
        bool usedProjection = false;
        bool usedCapRepair = false;
        bool success = false;
        ComptonCorrectionFailure failure = ComptonCorrectionFailure::None;
        // Diagnostics of the direct (one-shot) solve, and the damping factor of the
        // complete residual correction that was accepted (1 = undamped).
        double directWorstNegative = 0.0;
        double directNegativeMass = 0.0;
        double directResidual = 0.0;
        double directTotal = 0.0;
        double correctionScale = 1.0;
        // The unprojected direct solution (when the solve was finite), which the withdrawal limiter can use, and
        // whether the adaptive substeps were entered.
        bool directSolved = false;
        GroupArray directDelta{};
        bool usedAdaptive = false;
    };

private:
    std::size_t sourceGridBuildGeneration_ = std::numeric_limits<std::size_t>::max();

    double lightSpeed() const
    {
        return this->parameters_.lightSpeed;
    }
    double inverseLightSpeedSquared() const
    {
        const double speed = this->lightSpeed();
        return 1.0 / (speed * speed);
    }
    double inverseLightSpeed() const
    {
        return 1.0 / this->lightSpeed();
    }
    void normalizeParticleSpeed(MCParticle &particle) const
    {
        const double speed = std::sqrt(
            ScalarProd(particle.velocity, particle.velocity));
        if(not (speed > 0.0) or not std::isfinite(speed))
        {
            throw StormError("RadiationIMC received an invalid particle speed");
        }
        particle.velocity *= this->lightSpeed() / speed;
    }
    inline bool polarizationEnabled(void) const
    {
        return this->parameters_.withPolarization or this->parameters_.postProcess.polarization.enabled;
    }

    std::vector<CellT> &cells_;
    std::vector<ExtensivesT> &extensives_;
    std::shared_ptr<EOST> eos_;
    std::shared_ptr<OpacityModel> opacity_;
    std::vector<std::size_t> lastSourcePhotonsPerCell_;
    source::Plan lastSourcePlan_;
    SourceAllocationSummary lastSourceAllocationSummary_;
    GroupSamplingDiagnostics lastGroupSamplingDiagnostics_;
    bool postProcessExternalSourceMode_ = false;
    // The installed faces carry per-group luminosities (groupLuminosity).
    bool postProcessExternalSourceGroupSpectra_ = false;
    std::vector<PostProcessExternalSource> postProcessExternalSources_;
    bool postProcessVolumeEmission_ = false;
    bool postProcessForceFleckZero_ = false;
    bool postProcessExternalSourceAbsorbInward_ = false;
    std::vector<std::uint8_t> postProcessFleckZeroMask_;
    std::vector<double> postProcessEffectiveElectronTemperatures_;
    std::vector<GroupArray> postProcessComptonGroupEnergies_;
    double postProcessStratifiedFaceFraction_ = 0.0;
    std::size_t postProcessStratifiedTotalPackets_ = 0;
    // Burn-in (base) allocation gives every emitting cell exactly
    // newPhotonsPerCell packets instead of an energy-proportional count.
    bool postProcessVolumeEmissionExactBase_ = false;
    // Exploration packets (cells the allocation left at zero) are split so
    // that no packet carries more than this energy; 0 = one packet per cell.
    double postProcessExplorationMaxWeight_ = 0.0;
    // Allocated (learned) cells are raised to packets of at most this energy;
    // 0 = no bound. Without it a cell the allocation gives few packets but
    // that emits far more than the escaping luminosity sends rare packets that
    // carry a large fraction of a generation's escaping energy.
    double postProcessLearnedMaxWeight_ = 0.0;
    // Weight window (setPostProcessWeightSplit) and its counters since the
    // last call.
    double postProcessSplitMaxWeight_ = 0.0;
    std::vector<double> postProcessSplitImportance_;
    std::size_t postProcessSplitMaxCopies_ = 1;
    postprocess_split::ScalarCounters postProcessSplitCounters_{};
    std::size_t postProcessSplitCopyBudget_ = 0;
    double postProcessSplitMaxFactor_ = postprocess_split::kMaxSplitFactor;
    PostProcessGroupWindow postProcessGroupWindow_{};
    PostProcessGroupSplitCounters postProcessGroupSplitCounters_{};
    // Local cells whose packets this generation are the exploration fallback
    // (birth provenance only).
    std::vector<std::uint8_t> postProcessExplorationCell_;
    std::unordered_map<std::size_t, double> postProcessExternalSourceSpectrumTemperature_;
    std::vector<std::uint8_t> postProcessVolumeEmissionMask_;
    std::vector<double> postProcessVolumeEmissionScale_;
    // Generation batching: the manager's sink and the per-rank batch size
    // (setGenerationBatchSink); sourceBatchFlush_ is set by preStep while the
    // source loop runs and hands one finished batch to the sink.
    typename Base::GenerationBatchSink generationBatchSink_;
    std::size_t generationBatchMaxPerRank_ = 0;
    std::function<void(std::vector<MCParticle> &)> sourceBatchFlush_;
    bool postProcessGroupFleck_ = false;
    std::vector<std::uint16_t> postProcessGroupOutsideBits_;
    double postProcessVolumeEmissionSubsample_ = 1.0;
    std::uint64_t postProcessVolumeEmissionSeed_ = 0;
    double lastVolumeEmissionEnergy_ = 0.0;
    std::size_t lastVolumeEmissionCells_ = 0;
    std::size_t lastVolumeEmissionSelectedCells_ = 0;
    std::vector<std::size_t> postProcessExternalSourceLocalCellIndices_;
    std::vector<double> postProcessCompressionClockRate_;
    std::size_t postProcessImcClockExpiredSteps_ = 0;
    std::unordered_map<std::size_t, std::size_t> postProcessExternalSourceFaceIndex_;
    std::unordered_set<std::size_t> postProcessExternalSourceInteriorCellIDs_;

    const GridT &componentGrid() const
    {
        return this->grid;
    }
    const std::shared_ptr<BoundaryCond> &componentBoundary() const
    {
        return this->boundary;
    }
    const auto &componentGridData() const
    {
        return this->gridData;
    }
    auto &componentGridData()
    {
        return this->gridData;
    }
    auto componentIntersectionDetails(MCParticle &particle)
    {
        return this->getIntersectionDetails(particle);
    }

    template<typename> friend class radiation_imc_detail::IMCLifecycleProcess;
    template<typename> friend class radiation_imc_detail::IMCTransportProcess;
    template<typename> friend class radiation_imc_detail::IMCSourceProcess;
    template<typename> friend class radiation_imc_detail::IMCRandomWalkProcess;
    template<typename> friend class radiation_imc_detail::DDMCEngine;
    template<typename> friend class radiation_imc_detail::ComptonProcess;
    template<typename> friend class radiation_imc_detail::IMCObserverProcess;
    template<typename> friend class radiation_imc_detail::IMCWaveTransport;

public:
    // The processes that implement RadiationIMC, used directly by each other and by callers.
    std::unique_ptr<radiation_imc_detail::IMCLifecycleProcess<RadiationIMC>> lifecycleProcess_;
    std::unique_ptr<radiation_imc_detail::IMCTransportProcess<RadiationIMC>> transportProcess_;
    std::unique_ptr<radiation_imc_detail::IMCSourceProcess<RadiationIMC>> sourceProcess_;
    std::unique_ptr<radiation_imc_detail::IMCRandomWalkProcess<RadiationIMC>> randomWalkProcess_;
    std::unique_ptr<radiation_imc_detail::DDMCEngine<RadiationIMC>> ddmcEngine_;
    std::unique_ptr<radiation_imc_detail::ComptonProcess<RadiationIMC>> comptonProcess_;
    std::unique_ptr<radiation_imc_detail::IMCObserverProcess<RadiationIMC>> observerProcess_;
    std::unique_ptr<radiation_imc_detail::IMCWaveTransport<RadiationIMC>> waveTransport_;
};

} // namespace STORM

#include "radiation/imc/IMCLifecycleProcess.hpp"
#include "radiation/transport/IMCTransportProcess.hpp"
#include "radiation/source/IMCSourceProcess.hpp"
#include "radiation/random_walk/IMCRandomWalkProcess.hpp"
#include "radiation/ddmc/DDMCEngine.hpp"
#include "radiation/compton/ComptonProcess.hpp"
#include "radiation/observer/IMCObserverProcess.hpp"
#include "radiation/wave/IMCWaveTransport.hpp"

#endif // STORM_RADIATION_IMC_HPP
