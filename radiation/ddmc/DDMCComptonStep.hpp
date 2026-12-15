#ifndef STORM_RADIATION_DDMC_COMPTON_STEP_HPP
#define STORM_RADIATION_DDMC_COMPTON_STEP_HPP

#include <array>
#include <cstddef>

namespace STORM::ddmc {

// Result of an implicit coupled-absorption + Compton M-matrix substep solve
// over a DDMC resident dwell time dt on the low-frequency band [0, groupCutoff).
struct ComptonBandStepResult
{
    double survival = 1.0;
    std::size_t targetGroup = 0;
    bool valid = false;
};

// Phase-0 interface stub for Component 4 (Worker 4 implements the stack-allocated
// G x G implicit M-matrix solve (I - h (Q_band^T - c f diag(sigma_a))) p^{s+1} = p^s).
template<std::size_t NumGroups>
inline ComptonBandStepResult SolveCoupledComptonAbsorptionBand(
    std::size_t sourceGroup,
    std::size_t groupCutoff,
    double dt,
    double speedOfLight,
    double fleckFactor,
    std::array<double, NumGroups> const &sigmaAbs,
    std::array<std::array<double, NumGroups>, NumGroups> const &qBand,
    double uSample)
{
    (void) groupCutoff;
    (void) dt;
    (void) speedOfLight;
    (void) fleckFactor;
    (void) sigmaAbs;
    (void) qBand;
    (void) uSample;
    ComptonBandStepResult res;
    res.survival = 1.0;
    res.targetGroup = sourceGroup;
    res.valid = false;
    return res;
}

} // namespace STORM::ddmc

#endif // STORM_RADIATION_DDMC_COMPTON_STEP_HPP
