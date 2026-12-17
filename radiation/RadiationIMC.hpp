#ifndef STORM_RADIATION_IMC_HPP
#define STORM_RADIATION_IMC_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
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
    #include <mpi_utils/mpi_collectives.hpp>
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
#include "radiation/transport/RadiationPressureGradient.hpp"
#include "radiation/RadiationIMCTraits.hpp"
#include "radiation/RadiationOpacityModel.hpp"
#include "radiation/compton/ComptonCellData.hpp"
#include "radiation/compton/CMMCComptonBackend.hpp"
#include "radiation/compton/ComptonTableBackend.hpp"
#include "radiation/compton/MACEComptonBackend.hpp"
#include "radiation/observer/Observer.hpp"
#include "radiation/Polarization.hpp"
#include "radiation/random_walk/RandomWalk.hpp"
#include "radiation/ddmc/DDMCGeometry.hpp"
#include "radiation/ddmc/DDMCSampling.hpp"
#include "radiation/ddmc/DDMCTypes.hpp"
#include "radiation/ddmc/DDMCWollaegerInterface.hpp"
#include "radiation/imc/IMCMaterialAccess.hpp"
#include "radiation/compton/ComptonPairThrottle.hpp"
#include "radiation/compton/ComptonThinned.hpp"
#include "radiation/ddmc/DDMCDiagnostics.hpp"
#include "radiation/DirectionSampling.hpp"
#include "manager/MonteCarloConfig.hpp"
#include <planck_integral/planck_integral.hpp>
#include "../utils/LinearInterpolation.hpp"
#include "../utils/CounterRNG.hpp"
#include "radiation/source/SourceCore.hpp"
#include "../mesh_movement/MeshMovement.hpp"
#include "../wave/GreyIMCKernel.hpp"

    #include "../wave/GreyIMCData.hpp"
    #include "../wave/WaveSources.hpp"

namespace STORM {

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
class RadiationIMC final : public MonteCarloPhysics<PointT, GridT>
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
        parameters_(std::move(parameters)),
        traits_(std::move(traits)),
        positionSampler_(std::move(positionSampler)),
        rng_(seed),
        dist_(0.0, 1.0),
        cells_(cells),
        extensives_(extensives),
        eos_(std::move(eos)),
        opacity_(std::move(opacity))
    {
        if(this->parameters_.withDDMC)
        {
            this->parameters_.withRandomWalk = false;
        }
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

        this->validateGridSizedState();
        this->rejectUnsupportedParameters();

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
        this->validateEnergyBoundaries();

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
        this->resetTransportTallies(Ncells);
        this->Erad_time_avg_.assign(Ncells, 0.0);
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
        this->InvalidateHostTransportViews();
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
        this->InvalidateHostTransportViews();
        this->observer_ = std::move(observer);
        if(this->observer_)
        {
            this->observer_->setPolarizationEnabled(this->polarizationEnabled());
        }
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
        return this->ddmcDiagnostics_.stepCount;
    }
    std::size_t getDDMCLeakCount() const override
    {
        return this->ddmcDiagnostics_.leakCount;
    }
    std::size_t getDDMCCensusCount() const override
    {
        return this->ddmcDiagnostics_.censusCount;
    }
    std::size_t getDDMCUpscatterCount() const override
    {
        return this->ddmcDiagnostics_.upscatterCount;
    }
    std::size_t getDDMCFallbackCount() const override
    {
        return this->ddmcDiagnostics_.fallbackCount;
    }
    //! \brief This rank's DDMC counters: of the last step, and of the transport data since the mesh was last built
    const radiation_imc_detail::DDMCDiagnostics &getDDMCDiagnostics() const
    {
        return this->ddmcDiagnostics_;
    }
    inline const std::vector<DDMCCellData> &getDDMCCellData(void) const
    {
        return this->ddmcCellData_;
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
    }
    inline PostProcessGroupSplitCounters const &getPostProcessGroupSplitCounters(void) const
    {
        return this->postProcessGroupSplitCounters_;
    }
    // Splits since setPostProcessWeightSplit; skippedResident and skippedNoImportance count the steps a packet heavier
    // than the smallest window (maxWeight, importance 1) took without a split opportunity: as a DDMC resident or with
    // a pending DDMC flux, or in a cell with no importance
    const postprocess_split::ScalarCounters &getPostProcessSplitCounters() const
    {
        return this->postProcessSplitCounters_;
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
    //! \brief The rank the particles created here are keyed by (queried once: it cannot change)
    std::uint64_t CreationRank()
    {
        if(!creationRankCached_)
        {
#ifdef STORM_WITH_MPI
            int rank = 0;
            MPI_Comm_rank(MPI_COMM_WORLD, &rank);
            creationRank_ = static_cast<std::uint64_t>(rank);
#endif
            creationRankCached_ = true;
        }
        return creationRank_;
    }

    // The method's state (the member functions in the files included below share it)
    Parameters parameters_;
    TraitsT traits_;
    PositionSamplerT positionSampler_;

    std::shared_ptr<Observer> observer_;
    bool preStepInitialized_ = false;

    // Random streams, and reusable sampler scratch storage
    std::mt19937_64 rng_;
    std::uniform_real_distribution<double> dist_;
    std::uint64_t particleRngSeed_ = 42;
    std::uint64_t sourceRngStreamCounter_ = 0;
    // Source plans built so far; every rank builds one per emission.
    std::uint64_t sourceEmissionCall_ = 0;
    std::uint64_t creationRank_ = 0;
    bool creationRankCached_ = false;
    PositionDecomposition scratchDecomposition_;

    // Per-cell opacity snapshots and the transport tallies of a step
    std::array<double, NumGroups + 1> energyBoundaries_{};
    std::vector<double> factorFleck_;
    std::vector<double> planckOpacities_;
    std::vector<double> scatteringOpacities_;
    std::vector<double> Erad_time_avg_;
    std::vector<GroupArray> Eg_time_avg_;
    // Lab-frame energy and momentum the radiation field handed to the
    // material this step.  The internal-energy share is derived from both in
    // applyMaterialExchange(); nothing tallies internal energy directly.
    std::vector<double> pendingMaterialEnergy_;
    std::vector<PointT> pendingMomentum_;
    std::vector<PointT> transportCellVelocities_;
    std::vector<double> spectralAbsorptionScale_;
    std::vector<double> groupAbsorptionOpacities_;
    std::vector<double> thermalKT_;
    std::vector<double> thermalEmissionCdf_;
    std::vector<double> pendingRadiationEnergy_;
    std::vector<double> pendingGroupRadiationEnergy_;

    // Adaptive source allocation and learned group-emission controls
    std::unordered_map<std::size_t, double> adaptiveSourceScores_;
    bool adaptiveSourceScoresEnabled_ = false;
    double adaptiveSourceStrength_ = 0.0;
    double adaptiveSourceMaxFactor_ = 1.0;
    double adaptiveSourceLearnedReserveFrac_ = 0.0;
    double adaptiveSourceLearnedMinFactor_ = 1.0;
    double adaptiveSourceObserverBudgetMultiplier_ = 1.0;
    std::size_t adaptiveSourceLearnedMinPhotons_ = 0;
    std::size_t adaptiveSourceLearnedMaxPhotons_ = 0;
    double adaptiveSourceScorePower_ = 1.0;
    // Sum of score^power over the learned cells of every rank when
    // adaptiveSourceScores_ holds only this rank's cells; NaN: sum the map.
    double adaptiveSourceGlobalScoreSum_ = std::numeric_limits<double>::quiet_NaN();
    std::unordered_map<std::size_t, GroupArray> adaptiveSourceCellGroupScores_;
    bool adaptiveSourceCellGroupScoresEnabled_ = false;
    double adaptiveGroupStrength_ = 0.0;
    double adaptiveGroupPdfFloor_ = 0.0;
    double adaptiveGroupMaxBias_ = 1.0;
    double adaptiveGroupMaxWeightCorrection_ = 1.0;
    bool sourceEmissionControlEnabled_ = false;
    bool sourceEmissionUseLearnedScores_ = false;
    bool sourceEmissionIncludeUniformBase_ = true;
    std::size_t sourceEmissionBaseMultiplier_ = 1;
    std::size_t sourceEmissionLearnedBoostFactor_ = 20;
    std::size_t sourceEmissionLearnedExtraBudget_ = 0;

    // The Compton correction: its cache and group metadata
    std::vector<ComptonCellData> comptonData_;
    GroupArray comptonGroupCenters_{};
    GroupArray comptonGroupWidths_{};
    std::unique_ptr<ComptonTableBackend<NumGroups>> comptonMatrixGen_;
    bool comptonGroupsInitialized_ = false;
    bool comptonDataReusableInPreStep_ = false;
    double comptonRiskPrecomputeDt_ = -1.0;

    // Thinned event mode (ComptonThinned.hpp, plan v10).
    compton_thinned::Grid comptonThinnedGrid_{};
    bool comptonThinnedGridChecked_ = false;
    // Set by the census preparation (adjustExistingParticles) and consumed by
    // the next preStep, so a step without preparation fails loudly.
    bool comptonCensusPrepared_ = false;
    // Comoving energy the packets of a cell carry beyond the expected
    // exchange, accumulated over the step's events and settled in postStep.
    std::vector<double> comptonLedger_;
    // Hazard-weighted path-length tallies of this step per cell and group:
    // integral of D w_c dt (the drive) and of D w_c^2 dt (the noise predictor).
    std::vector<GroupArray> comptonHazardEnergy_;
    std::vector<GroupArray> comptonHazardWeightSquared_;
    // Previous step's hazard-weighted sum of w_c^2 per unit time (erg^2).
    std::vector<GroupArray> comptonPreviousWeightSquared_;
    // Settlement results per cell, used by the correction and the closure:
    // actual census photons before settlement, end-of-step h = N/E per group,
    // the comoving energy the gas paid (-X or 0), and the gas change of the
    // correction.
    std::vector<double> comptonRawPhotons_;
    std::vector<GroupArray> comptonEndH_;
    std::vector<double> comptonGasSettlement_;
    std::vector<double> comptonCorrectionGasChange_;
    compton_thinned::Diagnostics comptonThinnedDiagnostics_{};

    // The random walk accelerator
    std::unique_ptr<RandomWalk> randomWalk_;
    std::vector<std::uint8_t> rwCellEligible_;
    std::vector<double> rwCellTotalOpacity_;
    std::vector<PGRWCellData> rwCellData_;
    std::size_t rwStepCount_ = 0;

    // The DDMC accelerator: its counters, geometry and point metadata
    radiation_imc_detail::DDMCDiagnostics ddmcDiagnostics_;
    std::vector<DDMCCellData> ddmcCellData_;
    std::vector<int> ddmcPointEligible_;
    std::vector<double> ddmcPointDiffusionCoefficient_;
    std::vector<double> ddmcPointSigmaDiffusion_;
    std::vector<double> ddmcPointSingleScatterAlbedo_;
    std::vector<double> ddmcPointSigmaParticleGate_;
    std::vector<std::size_t> ddmcPointGroupCutoff_;
    std::vector<PointT> ddmcPointVelocity_;
    std::vector<std::size_t> ddmcPointCellID_;
    std::vector<PointT> ddmcFluxRhsIntegrated_;

#ifdef STORM_IMC_DIFF
    // The differential harness (stepCompared, IMCTransport.hpp): while set, events take the host-only transport instead
    // of the shared one; the counts are the events compared and those that differed
    bool imcDiffForceLegacy_ = false;
    std::size_t imcDiffEvents_ = 0;
    std::size_t imcDiffMismatches_ = 0;
    std::size_t imcDiffReflections_ = 0;
#endif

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

    // The wave transport: its data on the device, and the views of the host transport
    ddmc::HostSnapshot<PointT> ddmcSnapshot_;
    wave::GreyIMCViews<PointT> hostTransportViews_;
    bool hostTransportViewsValid_ = false;
    bool ddmcThermalSamplingEligible_ = true;
    bool slabTransport_ = false;
    double slabBounds_[4] = {};
    std::unique_ptr<wave::GreyIMCData<PointT>> waveData_;
    bool waveTransportEnabled_ = false;
    std::size_t waveGridBuildGeneration_ = std::numeric_limits<std::size_t>::max();

public:
    // Types the member functions below use

    // Host-side opacity policy for the IMC event kernel (AdvanceIMC): the opacity model's own functions, for the
    // opacity laws the device snapshot does not support
    struct SpectralOpacityPolicy
    {
        RadiationIMC *imc = nullptr;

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
            CellT &cell = this->imc->cells_[cellIndex];
            double frequency = transportFrequency;
            this->imc->clampFrequencyToBounds(frequency);
            result.group = this->imc->opacity_->findGroup(
                frequency, this->imc->energyBoundaries_);
            result.absorption = this->imc->opacity_->CalcAbsorptionOpacity(
                cell, frequency);
            result.scattering = this->imc->opacity_->CalcScatteringOpacity(
                cell, frequency);
            result.fleck = this->imc->transportFleckFor(cellIndex, result.group);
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
            CellT &cell = this->imc->cells_[cellIndex];
            particle.velocity =
                this->imc->sampleScatterVelocity(cell, particle);
            particle.frequency *= dopplerShift;
            this->imc->clampFrequencyToBounds(particle.frequency);
            if(effectiveScatter)
            {
                const double reemitRandom =
                    this->imc->randomUnitOpen(particle);
                particle.frequency = this->imc->opacity_->GetThermalEnergy(
                    cell, reemitRandom, this->imc->energyBoundaries_);
            }
#endif
        }

        template<typename ParticleU, typename ViewsU>
        VOLT_INLINE_FUNCTION
        void TallyGroupRadiation(
            const ParticleU &particle,
            const ViewsU &,
            const std::size_t cellIndex,
            const transport::IMCOpacityState &,
            const double integratedEnergy) const
        {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
            (void) cellIndex;
            (void) particle;
            (void) integratedEnergy;
#else
            const std::size_t group = this->imc->opacity_->findGroup(particle.frequency, this->imc->energyBoundaries_);
            if(this->imc->parameters_.withEgTimeAvg &&
               group < NumGroups)
            {
                VOLT::AtomicAdd(&(this->imc->pendingGroupRadiationEnergy_[
                        cellIndex * NumGroups + group]), integratedEnergy);
            }
#endif
        }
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

    struct ComptonWithdrawalLimit
    {
        double unappliedFraction = 0.0;
        std::size_t worstGroup = NumGroups;
        double worstDemandRatio = 0.0;
    };

public:
    // The step's lifecycle: preparation, random draws, tallies and the material exchange (imc/IMCLifecycle.hpp)
    double randomUnitOpen();
    void validateGridSizedState() const;
    void validateEnergyBoundaries() const;
    void rejectUnsupportedParameter(const std::string &name) const;
    void rejectUnsupportedParameters() const;
    double randomUnitOpen(MCParticle &particle);
    void initializeParticleRNG(MCParticle &particle);
    void initializeParticleRNG(MCParticle &particle, std::uint64_t creationRank, std::uint64_t stream) const;
    PointT sampleRandomVelocity(const CellT &cell, MCParticle &particle);
    PointT sampleScatterVelocity(const CellT &cell, MCParticle &particle);
    void resetTransportTallies(std::size_t cellCount);
    void tallyMaterialEnergy(std::size_t cellIndex, double energy);
    void tallyMomentum(std::size_t cellIndex, const PointT &momentum);
    void applyMaterialExchange(std::size_t cellIndex, double energy, const PointT &momentum);
    void tallyRadiationEnergy(std::size_t cellIndex, double integratedEnergy);
    void tallyGroupRadiationEnergy(std::size_t cellIndex, std::size_t group, double integratedEnergy);
    void applyTransportTallies();
    void setInitialWeightFromWeight(MCParticle &particle) const;
    double density(std::size_t cellIndex) const;
    double specificInternalEnergy(std::size_t cellIndex) const;
    double totalRadiationEnergy(std::size_t cellIndex) const;
    void throwIfNegativeInternalEnergy(std::size_t cellIndex, const std::string &where);
    void depositMaterialEnergy(std::size_t cellIndex, double energy);
    void synchronizeMaterialCell(std::size_t cellIndex);
    void clampFrequencyToBounds(double &frequency) const;
    void setNewPhotonsPerCell(std::size_t n);
    void setAdaptiveSourceCellScores(
        std::unordered_map<std::size_t, double> scores, double strength, double maxFactor,
        double learnedReserveFrac, double learnedMinFactor,
        double observerBudgetMultiplier, std::size_t learnedMinPhotons = 0,
        std::size_t learnedMaxPhotons = 0, double scorePower = 1.0,
        double globalScoreSum = std::numeric_limits<double>::quiet_NaN());
    void clearAdaptiveSourceCellScores();
    void setAdaptiveSourceCellGroupScores(std::unordered_map<std::size_t, GroupArray> scores, double strength, double pdfFloor, double maxBias, double maxWeightCorrection);
    void clearAdaptiveSourceCellGroupScores();
    void setSourceEmissionControl(bool useLearnedScores, bool includeUniformBase, std::size_t baseMultiplier, std::size_t learnedBoostFactor = 20, std::size_t learnedExtraBudget = 0);
    void clearSourceEmissionControl();
    double preparePreStepTables(double fullDt);
    void appendBoundaryParticles(std::vector<MCParticle> &newParticles, double fullDt, double transportDt);
    void recordEmittedEnergy(const std::vector<MCParticle> &newParticles, double extraEnergy);
    std::vector<MCParticle> preStep(double fullDt) override;
    std::vector<MCParticle> preStepWave(wave::WaveSourceContext<PointT> &context);
    bool emitSurfaceSource(wave::WaveSourceContext<PointT> &context, const double transportDt, double &energy);

private:
    // The host transport step, the observer and the post-step tallies (transport/IMCTransport.hpp)
public:
    Functionality step(MCParticle &particle, std::vector<MCParticle> &particlesToAdd) override;
#ifdef STORM_IMC_DIFF
    Functionality stepCompared(MCParticle &particle, std::vector<MCParticle> &particlesToAdd);
#endif
    void applyPostProcessWeightSplit(MCParticle &particle, std::vector<MCParticle> &particlesToAdd);
    bool sharedTransport() const;
    Functionality stepImpl(MCParticle &particle, std::vector<MCParticle> &particlesToAdd);
    void addCensusEnergyToExtensive(std::size_t cellIndex, double energy);
    void addCensusGroupEnergyToExtensive(std::size_t cellIndex, std::size_t group, double energy);
    void postStep(const std::vector<MCParticle> &particles, double fullDt) override;
    void postStepWithDeviceCensus(const std::vector<MCParticle> &hostParticles, double fullDt);
    void postStepImpl(const std::vector<MCParticle> &particles, double fullDt, bool includeDeviceCensus);
    std::string getAccelerationDebugInfo(std::size_t cellIndex, double frequency) const override;
public:
    void recordObserverCrossing(const MCParticle &particle, const PointT &crossingPoint);
    void onBoundaryResult(const MCParticle &particle, ParticleStatus status, bool escaped) override;

public:
    // Source particles (source/IMCSources.hpp)
    source::SampleViews<PointT> hostSampleViews() const;
    void assignPlanRngKeys(source::Plan &plan);
    void debitPlanEmission(source::Plan &plan, const std::vector<double> &entryFourMomentum);
    void emitPlanToHost(source::Plan &plan, std::vector<MCParticle> &newParticles, double fullDt);
    void emitPlanToDevice(wave::WaveSourceContext<PointT> &context, source::Plan &plan);
    MCParticle generateSingleParticle(std::size_t cellIndex, const CellT &cell);
    std::vector<MCParticle> generateParticles(double fullDt);
    std::vector<MCParticle> generateParticles(double fullDt, bool materializeHost);
    MCParticle generateSingleParticle(std::size_t cellIndex, const CellT &cell, const PositionDecomposition *decomposition);
    std::vector<MCParticle> generateInitialParticles(std::size_t particlesPerCell);
    void splitComptonRiskyParticles(std::vector<MCParticle> &particles, double fullDt);
    void adjustExistingParticles(std::vector<MCParticle> &particles, double fullDt);

public:
    // The random walk accelerator (random_walk/IMCRandomWalk.hpp)
    double computeMinDistanceToFaces(std::size_t cellIndex, const PointT &location) const;
    double computeCellSurfaceArea(std::size_t cellIndex) const;
    void precomputeRandomWalkData();
    bool tryRandomWalkStep(MCParticle &particle, Functionality &functionality);

public:
    // The DDMC accelerator (ddmc/IMCDDMC.hpp)
    bool comovingFrameActive() const;
    bool advectionActive() const;
    double faceNormalVelocity(std::size_t cellIndex, std::size_t nextCellIndex, const PointT &normal) const;
    double computeDDMCFaceDiffusionCoefficient(const CellT &cell, double faceTemperature, std::size_t groupCutoff) const;
    void precomputeDDMCData();
    void addDDMCFluxContribution(std::size_t cellIndex, const PointT &contribution);
    void applyDDMCMomentumFeedback(double fullDt);
    bool tryDDMCStep(MCParticle &particle, Functionality &functionality);
    void recordDDMCDiagnosticEvent(
        DDMCDiagnosticEventKind kind,
        std::size_t sourceCellIndex,
        std::size_t targetCellIndex,
        std::size_t faceIndex,
        std::size_t group,
        double energy,
        std::size_t sourceGroupCutoff,
        std::size_t targetGroupCutoff,
        double mu,
        double admissionProbability);
    bool tryIMCToDDMCInterface(
        MCParticle &particle,
        Functionality &functionality,
        std::vector<MCParticle> &particlesToAdd,
        std::size_t sourceCellIndex,
        std::size_t targetCellIndex,
        std::size_t faceIndex);
    bool keepDDMCThermalBoundaryParticle(MCParticle &particle);
    std::string getDDMCFaceDiagnosticsTSV(double xMin, double xMax) const;
    std::string getDDMCInterfaceEventDiagnosticsTSV(double xMin, double xMax) const;

public:
    // Compton scattering (compton/IMCCompton.hpp)
private:
public:
    static std::size_t lowGroupDiagnosticGroups();
    bool thinnedEvents() const;
    bool exactEvents() const;
    void checkThinnedGrid();
    void precomputeComptonData(double sourceDt);
    void initializeComptonMatrixGenerator();
    std::vector<double> buildComptonTemperatures() const;
    GroupCdf buildSafeComptonCdf(const GroupArray &weights) const;
    void buildComptonMatricesForCell(
        const CellT &cell,
        std::size_t cellIndex,
        ComptonOccupationMode occupationMode,
        ComptonCellData &data);
    double computeLteTemperature(const CellT &cell, std::size_t cellIndex) const;
    void recomputeComptonContractions(ComptonCellData &data) const;
    void buildComptonSources(double sourceDt, ComptonCellData &data) const;
    void buildComptonEventData(ComptonCellData &data) const;
    void computeComptonRiskForCell(double fullDt, ComptonCellData &data) const;
    std::size_t sampleComptonTarget(const ComptonCellData &data, std::size_t sourceGroup, MCParticle &particle);
    void addComptonMaterialExchange(std::size_t cellIndex, double energy);
    std::array<std::size_t, NumGroups> allocateComptonSourcePackets(const ComptonCellData &data) const;
    void buildComptonSourcePlan(source::Plan &plan) const;
    std::size_t sampleComptonCdf(const GroupCdf &cdf, double random) const;
    double frequencyForComptonGroup(std::size_t group) const;
    double sumComptonGroups(const GroupArray &values) const;
    double compensatedSumComptonGroups(const GroupArray &values) const;
    const char *comptonCorrectionFailureName(ComptonCorrectionFailure failure) const;
    double minComptonGroup(const GroupArray &values) const;
    double maxAbsComptonGroup(const GroupArray &values) const;
    double normComptonGroups(const GroupArray &values) const;
    GroupArray multiplyComptonMatrix(const GroupMatrix &matrix, const GroupArray &values) const;
    double relativeComptonResidual(
        const GroupMatrix &matrix,
        const GroupArray &solution,
        const GroupArray &rhs,
        double scale) const;
    ComptonProjectionResult
    projectNonnegativeConservative(
        const GroupArray &candidate,
        double targetTotal,
        double energyScale,
        double perGroupNegativeTolerance,
        double totalNegativeTolerance) const;
    bool solveComptonGroupSystem(GroupMatrix matrix, GroupArray rhs, GroupArray &solution) const;
    double comptonComovingDoppler(const MCParticle &particle) const;
    std::size_t comptonComovingGroup(const MCParticle &particle, double dopplerShift) const;
    void setPacketFromComovingState(
        MCParticle &particle,
        const CellT &cell,
        double comovingFrequency,
        double comovingWeight) const;
    double applyComptonScatterEvent(
        std::size_t cellIndex,
        CellT &cell,
        std::size_t sourceGroup,
        MCParticle &particle,
        const PointT &oldVelocity,
        double oldWeight,
        bool inGroup);
    ComptonCorrectionResult
    solveComptonCorrection(
        std::size_t cellIndex,
        double fullDt,
        const ComptonCellData &data,
        const GroupArray &rawGroupEnergy,
        const GroupArray &timeAvgGroupEnergy,
        double budgetBefore,
        double materialFloor,
        double preStepRadiation,
        const GroupArray *bcorrOverride = nullptr,
        double correctionScale = 1.0,
        bool directOnly = false) const;
    ComptonCorrectionResult
    limitComptonCorrectionWithdrawals(std::size_t cellIndex, const GroupArray &rawGroupEnergy, const GroupArray &delta,
                                      double budgetBefore, double materialFloor, ComptonWithdrawalLimit &limit) const;
    void reportCorrectionTiers() const;
    bool comptonMovingFrame() const;
    std::pair<PointT, double> comptonTransportFrame(std::size_t cellIndex) const;
    void reenterComptonGrid(std::size_t cellIndex, MCParticle &particle, double dopplerShift);
    void tallyThinnedHazard(std::size_t cellIndex, std::size_t group, double energyIntegral, double squaredIntegral);
    void beginThinnedStep(std::size_t cellCount, bool reusedPreparation);
    void accumulateComptonCensus(const std::vector<MCParticle> &particles, std::vector<GroupArray> &energy,
                                 std::vector<GroupArray> *photons, std::vector<GroupArray> *weightSquared) const;
    GroupArray comptonPhotonsPerEnergy(const GroupArray &energy, const GroupArray &photons) const;
    void prepareThinnedCensus(const std::vector<MCParticle> &particles, double fullDt);
    void settleThinnedLedgers(const std::vector<MCParticle> &particles);
    void limitThinnedContraction(ComptonCellData &data, double sourceDt) const;
    GroupArray thinnedAverageBcorr(const ComptonCellData &data, const GroupArray &averageDensity, double fullDt) const;
    void endThinnedStep(double fullDt);
    void projectThinnedPhotons(std::size_t cellIndex, const ComptonCellData &data, const GroupArray &rawGroupEnergy,
                               ComptonCorrectionResult &result);
    void reconcileThinnedParticles(std::vector<MCParticle> &particles);
    void applyComptonEndOfStepCorrection(double fullDt);
    void reconcileComptonParticles(std::vector<MCParticle> &particles);

public:
    // The post-process external sources (faces that emit) (source/IMCExternalSources.hpp)
    void setPostProcessExternalSources(std::vector<PostProcessExternalSource> sources);
    void clearPostProcessExternalSources();
    PointT samplePostProcessExternalSourceDirection(const PointT &outwardNormal, MCParticle &particle);
    double postProcessExternalSourceSpectrumTemperature(const CellT &cell) const;
    GroupArray buildPostProcessExternalSourcePlanckPdf(const CellT &cell) const;
    double samplePostProcessExternalSourcePlanckFrequencyInGroup(const CellT &cell, std::size_t group);
    double samplePostProcessExternalSourcePlanckFrequency(const CellT &cell);
    MCParticle generatePostProcessExternalSourceParticle(std::size_t cellIndex, const CellT &cell, const PostProcessExternalSource &source);
    bool handlePostProcessExternalSourceBoundary(MCParticle &particle, std::size_t cellIndex, std::size_t faceIndex, Functionality &functionality);

public:
    // The bridge to the wave transport: eligibility, uploads and views (wave/IMCWave.hpp)
    void InvalidateHostTransportViews();
    void prepareStep();
    bool SupportsWaveCensusPostStep() const;
    bool copyCensusTallies(std::vector<double> &radiationEnergy, std::vector<double> &groupRadiationEnergy);
    void addTallies();
    bool UsesWaveTransport() const;
    wave::GreyIMCData<PointT> *WaveData();
    bool SupportsWaveSourceGeneration() const;
    wave::GreyIMCViews<PointT> GetWaveTransportViews() const;
    bool GreyKernelEligible() const;
    bool WaveRandomWalkEligible() const;
    const wave::GreyIMCViews<PointT> &GetHostTransportViews();
private:
    wave::GreyIMCViews<PointT> BuildHostTransportViews();
public:
    bool WaveIMCEligible() const;
    bool WaveDDMCEligible() const;
    bool WaveDDMCEventEligible() const;
private:
    void PrepareSlabTransport();
    template<typename P>
    void SetSlabView(wave::FlatGridView<P> &grid) const;
    bool PortableSpectralEligible() const;
    bool ThermalSamplingSnapshotEligible() const;
};

} // namespace STORM

// The member functions of RadiationIMC are defined, by part of the method, in the files included below; these name
// the class template and the class in them
#define STORM_RADIATION_IMC_TEMPLATE template<typename PointT, typename GridT, typename CellT, typename ExtensivesT, \
    typename EOST, std::size_t NumGroups, typename OpacityT, typename TraitsT, typename PositionSamplerT>
#define STORM_RADIATION_IMC RadiationIMC<PointT, GridT, CellT, ExtensivesT, EOST, NumGroups, OpacityT, TraitsT, \
    PositionSamplerT>

#include "radiation/imc/IMCLifecycle.hpp"
#include "radiation/transport/IMCTransport.hpp"
#include "radiation/source/IMCSources.hpp"
#include "radiation/random_walk/IMCRandomWalk.hpp"
#include "radiation/ddmc/IMCDDMC.hpp"
#include "radiation/compton/IMCCompton.hpp"
#include "radiation/source/IMCExternalSources.hpp"
#include "radiation/wave/IMCWave.hpp"

#endif // STORM_RADIATION_IMC_HPP
