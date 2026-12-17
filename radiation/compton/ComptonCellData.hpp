#ifndef STORM_COMPTON_CELL_DATA_HPP
#define STORM_COMPTON_CELL_DATA_HPP

#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <functional>
#include <stdexcept>
#include <utility>
#include "ComptonThinned.hpp"

namespace STORM {

template<std::size_t NumGroups>
struct ComptonCellData
{
    using GroupArray = std::array<double, NumGroups>;
    using GroupMatrix = std::array<GroupArray, NumGroups>;
    using GroupCdf = std::array<double, NumGroups + 1>;
    using GroupCdfMatrix = std::array<GroupCdf, NumGroups>;

    bool active = false;
    double planckOpacity = 0.0;
    double volume = 0.0;
    double temperature = 0.0;
    double Um = 0.0;
    double beta = 0.0;
    double cv = 0.0;
    double fleck = 1.0;
    double Upsilon = 0.0;
    double Gamma = 0.0;
    double betaCdtF = 0.0;
    bool useNZero = false;
    bool usePlanckInduced = false;
    GroupArray absorptionOpacity{};
    GroupArray planckFraction{};
    GroupArray baseSourceFraction{};
    GroupCdf planckCdf{};
    GroupCdf baseSourceCdf{};
    GroupArray oldRadiationEnergy{};
    GroupArray occupation{};
    GroupArray D{};
    GroupArray M{};
    GroupArray rowS{};
    GroupArray Lambda{};
    GroupArray Bbase{};
    GroupArray Bcorr{};
    GroupArray Btotal{};
    GroupArray Bpos{};
    GroupArray Bres{};
    GroupArray baseEffectiveOpacity{};
    GroupMatrix rates{};
    GroupMatrix derivative{};
    GroupMatrix tau{};
    GroupMatrix dtau_dUm{};
    GroupMatrix S{};
    GroupMatrix dSdUm{};
    GroupMatrix segmentKernel{};
    GroupMatrix residualKernel{};
    GroupMatrix Ktotal{};
    GroupMatrix implicitKernel{};
    GroupMatrix implicitEventRateMatrix{};
    GroupArray outRate{};
    GroupCdfMatrix targetCdf{};
    GroupCdfMatrix implicitEventCdf{};
    GroupArray groupCenters{};
    GroupArray groupWidths{};
    GroupArray meanEnergyRatio{};
    GroupArray modifiedFleck{};
    GroupArray residualSource{};
    GroupArray comptonOutRate{};
    // Rate of Compton scatterings that leave the packet in its group.  They
    // change only its direction; their energy change is neglected (except in
    // the last group, where the residual carries it).
    GroupArray comptonInGroupRate{};
    GroupArray comptonMu{};
    GroupArray comptonMh{};
    GroupArray implicitEventRate{};
    GroupArray implicitDiagonalCorrection{};
    GroupArray riskScore{};
    std::array<std::size_t, NumGroups> riskTargetPackets{};
    // Thinned event mode.  thinnedV2[s] = sum_t p_t (r_t - 1)^2 of the source
    // group; the census moments come from the census preparation (comoving
    // energy, photons sum w/nu, and sum w^2 per group); the reservoir plan is
    // fixed before transport.
    GroupArray thinnedV2{};
    // Jump probability per sampled out-of-group event (f, or f q / q_MC with
    // the throttle) and c dt of the step the data were built for.
    GroupArray thinnedJumpProbability{};
    double sourceCdt = 0.0;
    GroupArray censusEnergy{};
    GroupArray censusPhotons{};
    GroupArray censusWeightSquared{};
    GroupArray plannedWeightSquared{};
    bool censusPrepared = false;
    bool plannedGas = false;
    compton_thinned::Stencil plannedStencil{};
    double predictedSigma = 0.0;
    // Plan 3c limiter: D' - D of the pre-step contraction (sums to zero), and
    // whether it acted or was infeasible (then D is left unlimited).
    GroupArray thinnedLimiterDelta{};
    bool limiterActive = false;
    bool limiterInfeasible = false;
};

} // namespace STORM

#endif // STORM_COMPTON_CELL_DATA_HPP
