#ifndef STORM_RADIATION_IMC_STATE_HPP
#define STORM_RADIATION_IMC_STATE_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>
#ifdef STORM_WITH_MPI
#include <mpi.h>
#endif

#include "../compton/ComptonThinned.hpp"
#include "../ddmc/DDMCDiagnostics.hpp"

namespace STORM::radiation_imc_detail {

/// The state RadiationIMC's processes share: passive storage, without transport logic or a reference back to
/// RadiationIMC
template<typename ParametersT,
         typename TraitsT,
         typename PositionSamplerT,
         typename PositionDecompositionT,
         typename ComptonCellDataT,
         typename ComptonBackendT,
         typename ObserverT,
         typename RandomWalkT,
         typename PGRWCellDataT,
         typename DDMCCellDataT,
         typename PointT,
         std::size_t NumGroups>
struct IMCState
{
    using GroupArray = std::array<double, NumGroups>;

    IMCState(ParametersT parameters,
             TraitsT traits,
             PositionSamplerT positionSampler,
             std::uint64_t seed) :
        parameters_(std::move(parameters)),
        traits_(std::move(traits)),
        positionSampler_(std::move(positionSampler)),
        rng_(seed),
        dist_(0.0, 1.0)
    {
    }

    ParametersT parameters_;
    TraitsT traits_;
    PositionSamplerT positionSampler_;

    std::shared_ptr<ObserverT> observer_;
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
    PositionDecompositionT scratchDecomposition_;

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
    std::vector<ComptonCellDataT> comptonData_;
    GroupArray comptonGroupCenters_{};
    GroupArray comptonGroupWidths_{};
    std::unique_ptr<ComptonBackendT> comptonMatrixGen_;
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
    std::unique_ptr<RandomWalkT> randomWalk_;
    std::vector<std::uint8_t> rwCellEligible_;
    std::vector<double> rwCellTotalOpacity_;
    std::vector<PGRWCellDataT> rwCellData_;
    std::size_t rwStepCount_ = 0;

    // The DDMC accelerator: its counters, geometry and point metadata
    DDMCDiagnostics ddmcDiagnostics_;
    std::vector<DDMCCellDataT> ddmcCellData_;
    std::vector<int> ddmcPointEligible_;
    std::vector<double> ddmcPointDiffusionCoefficient_;
    std::vector<double> ddmcPointSigmaDiffusion_;
    std::vector<double> ddmcPointSingleScatterAlbedo_;
    std::vector<double> ddmcPointSigmaParticleGate_;
    std::vector<std::size_t> ddmcPointGroupCutoff_;
    std::vector<PointT> ddmcPointVelocity_;
    std::vector<std::size_t> ddmcPointCellID_;
    std::vector<PointT> ddmcFluxRhsIntegrated_;
};

} // namespace STORM::radiation_imc_detail

#endif // STORM_RADIATION_IMC_STATE_HPP
