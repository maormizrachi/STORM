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
#include "particle/StepResult.hpp"
#include "../utils/RandomInCell.hpp"
#include "physics/MonteCarloPhysics.hpp"
#include "radiation/RadiationIMCParameters.hpp"
#include "radiation/RadiationPressureGradient.hpp"
#include "radiation/RadiationIMCTraits.hpp"
#include "radiation/RadiationOpacityModel.hpp"
#include "radiation/Compton.hpp"
#include "radiation/compton/CMMCComptonBackend.hpp"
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
                               CMMCComptonBackend<NumGroups>,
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
        CMMCComptonBackend<NumGroups>,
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
    void clearPostProcessVolumeEmission()
    {
        this->postProcessVolumeEmissionMask_.clear();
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
    inline bool hasPostProcessVolumeEmission(void) const
    {
        return this->postProcessVolumeEmission_;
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
    std::vector<PostProcessExternalSource> postProcessExternalSources_;
    bool postProcessVolumeEmission_ = false;
    // Burn-in (base) allocation gives every emitting cell exactly
    // newPhotonsPerCell packets instead of an energy-proportional count.
    bool postProcessVolumeEmissionExactBase_ = false;
    // Exploration packets (cells the allocation left at zero) are split so
    // that no packet carries more than this energy; 0 = one packet per cell.
    double postProcessExplorationMaxWeight_ = 0.0;
    std::vector<std::uint8_t> postProcessVolumeEmissionMask_;
    bool postProcessGroupFleck_ = false;
    std::vector<std::uint16_t> postProcessGroupOutsideBits_;
    double postProcessVolumeEmissionSubsample_ = 1.0;
    std::uint64_t postProcessVolumeEmissionSeed_ = 0;
    double lastVolumeEmissionEnergy_ = 0.0;
    std::size_t lastVolumeEmissionCells_ = 0;
    std::size_t lastVolumeEmissionSelectedCells_ = 0;
    std::vector<std::size_t> postProcessExternalSourceLocalCellIndices_;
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
