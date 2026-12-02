#ifndef STORM_RADIATION_IMC_HPP
#define STORM_RADIATION_IMC_HPP

// Define STORM_IMC_DIFF only for the host differential harness.  Production
// CPU and GPU transport must execute the shared kernel.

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
#include "../gpu/GreyIMCKernel.hpp"

#ifdef STORM_WITH_GPU
    #include "../gpu/GreyIMCData.hpp"
    #include "../gpu/KokkosRuntime.hpp"
    #include "../gpu/DeviceSourceContext.hpp"
#endif

namespace STORM {

namespace radiation_imc_detail {
template<typename Owner> class IMCLifecycleProcess;
template<typename Owner> class IMCTransportProcess;
template<typename Owner> class IMCSourceProcess;
template<typename Owner> class IMCRandomWalkProcess;
template<typename Owner> class DDMCEngine;
template<typename Owner> class ComptonProcess;
template<typename Owner> class IMCObserverProcess;
template<typename Owner> class IMCDeviceExecutor;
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
                 std::uint64_t seed = 42);

    std::vector<MCParticle> preStep(double fullDt) override;
    // Generation batching (MonteCarloPhysics::setGenerationBatchSink): the
    // post-process per-packet source loop hands over batches of whole cells.
    void setGenerationBatchSink(typename Base::GenerationBatchSink sink, std::size_t maxPerRank) override
    {
        this->generationBatchSink_ = std::move(sink);
        this->generationBatchMaxPerRank_ = this->generationBatchSink_ ? maxPerRank : 0;
    }
    void updateGridData(void) override;
    Functionality step(MCParticle &particle, std::vector<MCParticle> &particlesToAdd) override;
    Functionality stepImpl(MCParticle &particle, std::vector<MCParticle> &particlesToAdd);
    void postStep(const std::vector<MCParticle> &particles, double fullDt) override;
    void onBoundaryResult(const MCParticle &particle, ParticleStatus status, bool escaped) override;

    MCParticle generateSingleParticle(std::size_t cellIndex, const CellT &cell);
    /// `decomposition` may be null, in which case the sampler rebuilds it internally.
    MCParticle generateSingleParticle(std::size_t cellIndex, const CellT &cell, const PositionDecomposition *decomposition);
    std::vector<MCParticle> generateInitialParticles(std::size_t particlesPerCell);
    void adjustExistingParticles(std::vector<MCParticle> &particles, double fullDt);
    bool requiresHostParticleAdjustment() const override;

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
#ifdef STORM_WITH_GPU
    bool UsesDeviceTransport() const;
    gpu::GreyIMCViews<gpu::DeviceVec3> GetDeviceTransportViews() const;
    bool SupportsDeviceCensusPostStep() const;
    void postStepWithDeviceCensus(
        const std::vector<MCParticle> &hostParticles,
        double fullDt);
    bool SupportsDeviceSourceGeneration() const;
    std::vector<MCParticle> preStepOnDevice(gpu::DeviceSourceContext &context);
#endif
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
        this->deviceExecutor_->InvalidateHostTransportViews();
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
    std::string getAccelerationDebugInfo(std::size_t cellIndex, double frequency) const override;
    std::string getDDMCFaceDiagnosticsTSV(double xMin, double xMax) const;
    std::string getDDMCInterfaceEventDiagnosticsTSV(double xMin, double xMax) const;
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

    void setPostProcessExternalSources(std::vector<PostProcessExternalSource> sources);
    void clearPostProcessExternalSources();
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
                                      double subsampleFraction, std::uint64_t seed);
    // Fleck factor seen by a packet of `group` in `cellIndex`.
    // In volume-emission mode the Fleck factor is 1 for every group (real
    // absorption everywhere); the per-group surface bits only gate emission.
    inline double transportFleckFor(std::size_t cellIndex, std::size_t group) const
    {
        (void)group;
        return this->factorFleck_[cellIndex];
    }
    void setPostProcessVolumeEmissionSubsample(double subsampleFraction, std::uint64_t seed);
    // Per local cell factor on the volume emission energy (positive, finite;
    // empty = 1). setPostProcessVolumeEmission clears it, so set it after
    // every call to that.
    void setPostProcessVolumeEmissionScale(std::vector<double> scale);
    void clearPostProcessVolumeEmission();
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
    // most maxCopies), each with its own random stream; the total weight is
    // unchanged. importance is indexed by local cell with values in [0, 1];
    // maxWeight <= 0 or an empty vector disables splitting.
    // At most copyBudget copies are made on this rank until the next call;
    // a split that does not fit is reduced or refused (counted). Resets the
    // split counters.
    inline void setPostProcessWeightSplit(double maxWeight, std::vector<double> importance, std::size_t maxCopies,
                                          std::size_t copyBudget)
    {
        this->postProcessSplitMaxWeight_ = (std::isfinite(maxWeight) && maxWeight > 0.0) ? maxWeight : 0.0;
        this->postProcessSplitImportance_ = std::move(importance);
        this->postProcessSplitMaxCopies_ = std::max<std::size_t>(1, maxCopies);
        this->postProcessSplitCopyBudget_ = copyBudget;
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
        this->postProcessProvenancePathChecked_ = false;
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
    // Volume-emission bookkeeping from the last generateParticles call.
    inline double getLastVolumeEmissionEnergy(void) const { return this->lastVolumeEmissionEnergy_; }
    inline std::size_t getLastVolumeEmissionCells(void) const { return this->lastVolumeEmissionCells_; }
    inline std::size_t getLastVolumeEmissionSelectedCells(void) const { return this->lastVolumeEmissionSelectedCells_; }
    inline bool hasPostProcessExternalSources(void) const
    {
        return this->postProcessExternalSourceMode_;
    }

    void setNewPhotonsPerCell(std::size_t n);
    void setAdaptiveSourceCellScores(std::unordered_map<std::size_t, double> scores,
                                     double strength,
                                     double maxFactor,
                                     double learnedReserveFrac,
                                     double learnedMinFactor,
                                     double observerBudgetMultiplier,
                                     std::size_t learnedMinPhotons = 0,
                                     std::size_t learnedMaxPhotons = 0,
                                     double scorePower = 1.0,
                                     double globalScoreSum = std::numeric_limits<double>::quiet_NaN());
    void clearAdaptiveSourceCellScores();
    void setAdaptiveSourceCellGroupScores(std::unordered_map<std::size_t, GroupArray> scores,
                                          double strength,
                                          double pdfFloor,
                                          double maxBias,
                                          double maxWeightCorrection);
    void clearAdaptiveSourceCellGroupScores();
    void setSourceEmissionControl(bool useLearnedScores,
                                  bool includeUniformBase,
                                  std::size_t baseMultiplier,
                                  std::size_t learnedBoostFactor = 20,
                                  std::size_t learnedExtraBudget = 0);
    void clearSourceEmissionControl();

public:
    enum class Event
    {
        Face,
        Scatter,
        Census
    };

    bool GreyKernelEligible() const;
    bool SharedRandomWalkKernelEligible() const;
    bool SharedDDMCKernelEligible() const;
    bool SharedDDMCEventKernelEligible() const;
    // Non-owning view, valid for transport after preStep and until the next
    // preStep. Do not retain it across changes to geometry or material data.
    const gpu::GreyIMCViews<PointT> &GetHostTransportViews();

    // Set while the differential harness replays a step through the legacy
    // event code so both paths can be compared on identical input.
    bool imcDiffForceLegacy_ = false;
    std::size_t imcDiffReports_ = 0;

    bool SharedFullIMCKernelEligible() const;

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

    std::vector<MCParticle> generateParticles(double fullDt);
    void validateGridSizedState() const;
    void validateEnergyBoundaries() const;
    void rejectUnsupportedParameters() const;
    void rejectUnsupportedParameter(const std::string &name) const;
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
    void precomputeComptonData(double sourceDt);
    void initializeComptonMatrixGenerator();
    std::vector<double> buildComptonTemperatures() const;
    GroupCdf buildSafeComptonCdf(const GroupArray &weights) const;
    void buildComptonMatricesForCell(const CellT &cell, std::size_t cellIndex, ComptonOccupationMode occupationMode, ComptonCellData &data);
    double computeLteTemperature(const CellT &cell, std::size_t cellIndex) const;
    void recomputeComptonContractions(ComptonCellData &data) const;
    void buildComptonSources(double sourceDt, ComptonCellData &data) const;
    void buildComptonEventData(ComptonCellData &data) const;
    void computeComptonRiskForCell(double fullDt, ComptonCellData &data) const;
    void buildComptonSourcePlan(source::Plan &plan) const;
    void applyComptonEndOfStepCorrection(double fullDt);
    void reconcileComptonParticles(std::vector<MCParticle> &particles);
    void splitComptonRiskyParticles(std::vector<MCParticle> &particles, double fullDt);
    std::size_t sampleComptonCdf(const GroupCdf &cdf, double random) const;
    double sumComptonGroups(const GroupArray &values);
    double minComptonGroup(const GroupArray &values);
    double maxAbsComptonGroup(const GroupArray &values);
    double normComptonGroups(const GroupArray &values);
    double compensatedSumComptonGroups(const GroupArray &values);
    const char *comptonCorrectionFailureName(ComptonCorrectionFailure failure);
    bool solveComptonGroupSystem(GroupMatrix matrix, GroupArray rhs, GroupArray &solution);
    GroupArray multiplyComptonMatrix(const GroupMatrix &matrix, const GroupArray &values);
    double relativeComptonResidual(const GroupMatrix &matrix, const GroupArray &solution, const GroupArray &rhs, double scale);
    ComptonProjectionResult projectNonnegativeConservative(
        const GroupArray &candidate,
        double targetTotal,
        double energyScale,
        double perGroupNegativeTolerance,
        double totalNegativeTolerance);
    ComptonCorrectionResult solveComptonCorrection(
        std::size_t cellIndex,
        double fullDt,
        const ComptonCellData &data,
        const GroupArray &rawGroupEnergy,
        const GroupArray &timeAvgGroupEnergy,
        double budgetBefore,
        double materialFloor,
        double preStepRadiation) const;
    double frequencyForComptonGroup(std::size_t group) const;
    void setPacketFromComovingState(MCParticle &particle, const CellT &cell, double comovingFrequency, double comovingWeight) const;
    double comptonComovingDoppler(const MCParticle &particle) const;
    std::size_t comptonComovingGroup(const MCParticle &particle, double dopplerShift) const;
    double applyComptonScatterEvent(std::size_t cellIndex, CellT &cell, std::size_t sourceGroup, MCParticle &particle, const PointT &oldVelocity, double oldWeight, bool inGroup);
    std::size_t sampleComptonTarget(const ComptonCellData &data, std::size_t sourceGroup, MCParticle &particle);
    void addComptonMaterialExchange(std::size_t cellIndex, double energy);
    void recordObserverCrossing(const MCParticle &particle, const PointT &crossingPoint);
    void setInitialWeightFromWeight(MCParticle &particle) const;
    void initializeParticleRNG(MCParticle &particle);
    double randomUnitOpen();
    double randomUnitOpen(MCParticle &particle);
    PointT sampleRandomVelocity(const CellT &cell, MCParticle &particle);
    PointT sampleScatterVelocity(const CellT &cell, MCParticle &particle);
    double density(std::size_t cellIndex) const;
    double specificInternalEnergy(std::size_t cellIndex) const;
    double totalRadiationEnergy(std::size_t cellIndex) const;
    void depositMaterialEnergy(std::size_t cellIndex, double energy);
    void resetTransportTallies(std::size_t cellCount);
    void tallyMaterialEnergy(std::size_t cellIndex, double energy);
    void tallyMomentum(std::size_t cellIndex, const PointT &momentum);
    void applyMaterialExchange(std::size_t cellIndex, double energy, const PointT &momentum);
    void tallyRadiationEnergy(std::size_t cellIndex, double integratedEnergy);
    void tallyGroupRadiationEnergy(std::size_t cellIndex, std::size_t group, double integratedEnergy);
    void applyTransportTallies();
    void synchronizeMaterialCell(std::size_t cellIndex);
    void throwIfNegativeInternalEnergy(std::size_t cellIndex, const std::string &where);

    void precomputeRandomWalkData();
    bool tryRandomWalkStep(MCParticle &particle, Functionality &functionality);
    double computeMinDistanceToFaces(std::size_t cellIndex, const PointT &location) const;
    double computeCellSurfaceArea(std::size_t cellIndex) const;

    void precomputeDDMCData();
    bool tryDDMCStep(MCParticle &particle, Functionality &functionality);
    void addDDMCFluxContribution(std::size_t cellIndex, const PointT &contribution);
    void applyDDMCMomentumFeedback(double fullDt);
    bool tryIMCToDDMCInterface(MCParticle &particle, Functionality &functionality, std::vector<MCParticle> &particlesToAdd, std::size_t sourceCellIndex, std::size_t targetCellIndex, std::size_t faceIndex);

public:
    using DDMCDiagnosticEventKind = radiation_imc_detail::DDMCDiagnosticEventKind;
    using DDMCDiagnosticEventKey = radiation_imc_detail::DDMCDiagnosticEventKey;
    using DDMCDiagnosticEventAccumulator = radiation_imc_detail::DDMCDiagnosticEventAccumulator;
    static constexpr std::size_t DDMC_DIAGNOSTIC_GREY_GROUP = radiation_imc_detail::DDMC_DIAGNOSTIC_GREY_GROUP;

private:

    void recordDDMCDiagnosticEvent(DDMCDiagnosticEventKind kind,
                                   std::size_t sourceCellIndex,
                                   std::size_t targetCellIndex,
                                   std::size_t faceIndex,
                                   std::size_t group,
                                   double energy,
                                   std::size_t sourceGroupCutoff,
                                   std::size_t targetGroupCutoff,
                                   double mu,
                                   double admissionProbability);

    void clampFrequencyToBounds(double &frequency) const;
    PointT samplePostProcessExternalSourceDirection(const PointT &outwardNormal, MCParticle &particle);
    GroupArray buildPostProcessExternalSourcePlanckPdf(const CellT &cell) const;
    double samplePostProcessExternalSourcePlanckFrequencyInGroup(const CellT &cell, std::size_t group);
    double samplePostProcessExternalSourcePlanckFrequency(const CellT &cell);
    MCParticle generatePostProcessExternalSourceParticle(std::size_t cellIndex, const CellT &cell, const PostProcessExternalSource &source);
    bool handlePostProcessExternalSourceBoundary(MCParticle &particle, std::size_t cellIndex, std::size_t faceIndex, Functionality &functionality);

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
    PostProcessGroupWindow postProcessGroupWindow_{};
    PostProcessGroupSplitCounters postProcessGroupSplitCounters_{};
    bool postProcessProvenancePathChecked_ = false;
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
    template<typename> friend class radiation_imc_detail::IMCDeviceExecutor;

    std::unique_ptr<radiation_imc_detail::IMCLifecycleProcess<RadiationIMC>> lifecycleProcess_;
    std::unique_ptr<radiation_imc_detail::IMCTransportProcess<RadiationIMC>> transportProcess_;
    std::unique_ptr<radiation_imc_detail::IMCSourceProcess<RadiationIMC>> sourceProcess_;
    std::unique_ptr<radiation_imc_detail::IMCRandomWalkProcess<RadiationIMC>> randomWalkProcess_;
    std::unique_ptr<radiation_imc_detail::DDMCEngine<RadiationIMC>> ddmcEngine_;
    std::unique_ptr<radiation_imc_detail::ComptonProcess<RadiationIMC>> comptonProcess_;
    std::unique_ptr<radiation_imc_detail::IMCObserverProcess<RadiationIMC>> observerProcess_;
    std::unique_ptr<radiation_imc_detail::IMCDeviceExecutor<RadiationIMC>> deviceExecutor_;
};

} // namespace STORM

#include "radiation/imc/IMCLifecycleProcess.hpp"
#include "radiation/transport/IMCTransportProcess.hpp"
#include "radiation/source/IMCSourceProcess.hpp"
#include "radiation/random_walk/IMCRandomWalkProcess.hpp"
#include "radiation/ddmc/DDMCEngine.hpp"
#include "radiation/compton/ComptonProcess.hpp"
#include "radiation/observer/IMCObserverProcess.hpp"
#include "radiation/gpu/IMCDeviceExecutor.hpp"
#include "RadiationIMCFacade.hpp"

#endif // STORM_RADIATION_IMC_HPP
