#ifndef STORM_RADIATION_DDMC_COMPTON_STEP_HPP
#define STORM_RADIATION_DDMC_COMPTON_STEP_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

namespace STORM::ddmc {

// Result of an implicit coupled-absorption + Compton M-matrix substep solve
// over a DDMC resident dwell time dt on the low-frequency band [0, groupCutoff).
struct ComptonBandStepResult
{
    double survival = 1.0;
    std::size_t targetGroup = 0;
    bool valid = false;
};

// Full discrete probability distribution and substep time-averaged occupancy
// returned by SolveCoupledComptonAbsorptionDistribution on [0, groupCutoff).
template<std::size_t NumGroups>
struct ComptonBandStepDistribution
{
    std::array<double, NumGroups> prob{};
    std::array<double, NumGroups> timeAvgProb{};
    double survival = 1.0;
    std::size_t substeps = 0;
    bool valid = false;
};

// Stack-allocated G x G implicit M-matrix evolution of coupled in-band Compton
// scattering and group-wise absorption over dwell time dt on [0, groupCutoff):
//
//   [I - h (Q_band^T - c * f * diag(sigma_a))] p^{(s+1)} = p^{(s)},  p^{(0)} = e_{g0}
//
// where Q_{g -> g'} = qBand[g][g'] >= 0 (g != g') is the in-band transition
// rate [s^-1] conditioned on no out-of-band Compton exit during dt, diagonal
// Q_{g,g} = -sum_{g' != g, g' < groupCutoff} Q_{g -> g'}, and m = 2^k substeps
// with k = min(6, max(0, ceil(log2(dt * max_{g < groupCutoff}(|Q_{gg}| + c*f*sigma_{a,g})))))
// and h = dt / m.
//
// Because A = I - h (Q_band^T - c * f * diag(sigma_a)) is a strictly
// column-diagonally-dominant M-matrix (positive diagonal >= 1, non-positive
// off-diagonals, column sums = 1 + h * c * f * sigma_{a,g} >= 1), A is always
// nonsingular, A^{-1} >= 0 entrywise, p_g^{(m)} >= 0, survival S = sum p_g^{(m)}
// lies in [0, 1], and any detailed-balance Planck/Bose-Einstein photon-number
// distribution in Q_band is an exact fixed point for arbitrary h and m.
template<std::size_t NumGroups>
inline ComptonBandStepDistribution<NumGroups> SolveCoupledComptonAbsorptionDistribution(
    std::size_t sourceGroup,
    std::size_t groupCutoff,
    double dt,
    double speedOfLight,
    double fleckFactor,
    std::array<double, NumGroups> const &sigmaAbs,
    std::array<std::array<double, NumGroups>, NumGroups> const &qBand)
{
    ComptonBandStepDistribution<NumGroups> res{};
    if(groupCutoff == 0 || groupCutoff > NumGroups || sourceGroup >= groupCutoff ||
       !std::isfinite(dt) || dt < 0.0 ||
       !std::isfinite(speedOfLight) || !(speedOfLight > 0.0) ||
       !std::isfinite(fleckFactor) || fleckFactor < 0.0)
    {
        return res;
    }

    if(dt == 0.0)
    {
        res.prob[sourceGroup] = 1.0;
        res.timeAvgProb[sourceGroup] = 1.0;
        res.survival = 1.0;
        res.substeps = 0;
        res.valid = true;
        return res;
    }

    std::size_t const M = groupCutoff;
    std::array<double, NumGroups> outRate{};
    std::array<double, NumGroups> absRate{};
    double maxRate = 0.0;
    for(std::size_t g = 0; g < M; ++g)
    {
        double const sa = sigmaAbs[g];
        if(!std::isfinite(sa) || sa < 0.0)
        {
            return res;
        }
        absRate[g] = speedOfLight * fleckFactor * sa;
        double sumOut = 0.0;
        for(std::size_t gp = 0; gp < M; ++gp)
        {
            if(gp == g)
            {
                continue;
            }
            double const q = qBand[g][gp];
            if(!std::isfinite(q))
            {
                return res;
            }
            if(q > 0.0)
            {
                sumOut += q;
            }
        }
        outRate[g] = sumOut;
        maxRate = std::max(maxRate, outRate[g] + absRate[g]);
    }

    if(M == 1)
    {
        double const x = dt * absRate[0];
        double const s = (x < 745.0) ? std::exp(-x) : 0.0;
        double const avg = (x > 1.0e-8)
            ? (-std::expm1(-x) / x)
            : (1.0 - 0.5 * x + (x * x) / 6.0);
        res.prob[0] = std::clamp(s, 0.0, 1.0);
        res.timeAvgProb[0] = std::clamp(avg, 0.0, 1.0);
        res.survival = res.prob[0];
        res.substeps = 1;
        res.valid = true;
        return res;
    }

    if(!(maxRate > 0.0))
    {
        res.prob[sourceGroup] = 1.0;
        res.timeAvgProb[sourceGroup] = 1.0;
        res.survival = 1.0;
        res.substeps = 1;
        res.valid = true;
        return res;
    }

    double const stiffness = dt * maxRate;
    // Target h * maxRate <= 1/16 (within the m <= 2^6 = 64 substep cap) so
    // first-order Backward-Euler truncation error stays <= ~3% across order-1
    // transition probabilities without adding any extra LU factorizations.
    double const targetSteps = 16.0 * stiffness;
    int k = 0;
    if(targetSteps > 1.0)
    {
        double const log2Val = std::ceil(std::log2(targetSteps));
        if(!std::isfinite(log2Val))
        {
            k = 6;
        }
        else
        {
            k = std::min(6, std::max(0, static_cast<int>(log2Val)));
        }
    }
    std::size_t const m = std::size_t{1} << k;
    double const h = dt / static_cast<double>(m);

    // Build A = I - h * (Q_band^T - c * f * diag(sigma_a)) on stack arrays using
    // the subtraction-free Grassmann-Taksar-Heyman (GTH) M-matrix LU factorization:
    //   A[r][c] = -w[r][c] <= 0             (r != c),  w[r][c] = h * Q_{c -> r} >= 0
    //   A[c][c] = d[c] + sum_{r != c} w[r][c],         d[c]    = 1 + h * c * f * sigma_{a,c} >= 1.
    // Every pivot, Schur complement update, and forward/backward solve step adds
    // strictly non-negative terms — zero subtractive cancellation even at extreme
    // stiffness (h * maxRate >> 1e8) or huge equilibrium dynamic range!
    std::array<std::array<double, NumGroups>, NumGroups> w{};
    std::array<double, NumGroups> d{};
    std::array<double, NumGroups> diagU{};
    for(std::size_t c = 0; c < M; ++c)
    {
        d[c] = 1.0 + h * absRate[c];
        if(!std::isfinite(d[c]) || !(d[c] > 0.0))
        {
            return res;
        }
        for(std::size_t r = 0; r < M; ++r)
        {
            if(r == c)
            {
                w[r][c] = 0.0;
            }
            else
            {
                double const qcr = (qBand[c][r] > 0.0) ? qBand[c][r] : 0.0;
                w[r][c] = h * qcr;
                if(!std::isfinite(w[r][c]))
                {
                    return res;
                }
            }
        }
    }

    for(std::size_t col = 0; col < M; ++col)
    {
        double pivot = d[col];
        for(std::size_t row = col + 1; row < M; ++row)
        {
            pivot += w[row][col];
        }
        if(!(pivot > 0.0) || !std::isfinite(pivot))
        {
            return res;
        }
        diagU[col] = pivot;
        double const invPivot = 1.0 / pivot;
        double const excessRatio = d[col] * invPivot;
        for(std::size_t row = col + 1; row < M; ++row)
        {
            w[row][col] *= invPivot; // stores non-negative -L[row][col]
            if(!std::isfinite(w[row][col]))
            {
                return res;
            }
        }
        for(std::size_t j = col + 1; j < M; ++j)
        {
            double const uColJ = w[col][j]; // stores non-negative -U[col][j]
            if(!(uColJ > 0.0))
            {
                continue;
            }
            d[j] += uColJ * excessRatio;
            if(!std::isfinite(d[j]))
            {
                return res;
            }
            for(std::size_t row = col + 1; row < M; ++row)
            {
                if(row == j)
                {
                    continue;
                }
                w[row][j] += w[row][col] * uColJ;
                if(!std::isfinite(w[row][j]))
                {
                    return res;
                }
            }
        }
    }

    std::array<double, NumGroups> p{};
    std::array<double, NumGroups> pNext{};
    std::array<double, NumGroups> y{};
    std::array<double, NumGroups> avgAccum{};
    p[sourceGroup] = 1.0;

    for(std::size_t step = 0; step < m; ++step)
    {
        // Forward substitution: L y = p, where L[r][r] = 1 and L[r][c] = -w[r][c] <= 0.
        for(std::size_t r = 0; r < M; ++r)
        {
            double sum = p[r];
            for(std::size_t c = 0; c < r; ++c)
            {
                sum += w[r][c] * y[c];
            }
            if(!std::isfinite(sum))
            {
                return res;
            }
            y[r] = sum;
        }
        // Backward substitution: U pNext = y, where U[r][r] = diagU[r] > 0 and U[r][c] = -w[r][c] <= 0.
        for(std::size_t rev = 0; rev < M; ++rev)
        {
            std::size_t const r = M - 1 - rev;
            double sum = y[r];
            for(std::size_t c = r + 1; c < M; ++c)
            {
                sum += w[r][c] * pNext[c];
            }
            double const val = sum / diagU[r];
            if(!std::isfinite(val))
            {
                return res;
            }
            pNext[r] = (val > 0.0) ? val : 0.0;
        }
        for(std::size_t g = 0; g < M; ++g)
        {
            // Backward-Euler accumulation satisfies the exact discrete absorption
            // conservation identity 1 - S == dt * sum_g (c * f * sigmaAbs[g] * timeAvgProb[g])
            // for all h, m, Q, sigmaAbs (including stiff h * absRate >> 1) and
            // preserves sum_g timeAvgProb[g] == 1 at f == 0.
            avgAccum[g] += pNext[g];
            p[g] = pNext[g];
        }
    }

    double survival = 0.0;
    double const invM = 1.0 / static_cast<double>(m);
    for(std::size_t g = 0; g < M; ++g)
    {
        res.prob[g] = p[g];
        res.timeAvgProb[g] = avgAccum[g] * invM;
        survival += p[g];
    }
    if(!std::isfinite(survival))
    {
        return res;
    }
    if(survival > 1.0)
    {
        double const invS = 1.0 / survival;
        for(std::size_t g = 0; g < M; ++g)
        {
            res.prob[g] *= invS;
        }
        survival = 1.0;
    }
    res.survival = std::max(0.0, survival);
    res.substeps = m;
    res.valid = true;
    return res;
}

template<std::size_t NumGroups>
inline std::size_t SampleTargetGroupFromBandDistribution(
    std::array<double, NumGroups> const &prob,
    double survival,
    std::size_t groupCutoff,
    std::size_t fallbackGroup,
    double uSample)
{
    if(groupCutoff == 0 || groupCutoff > NumGroups || !(survival > 0.0) || !std::isfinite(survival))
    {
        return fallbackGroup;
    }
    double const u = std::isfinite(uSample)
        ? std::clamp(uSample, 0.0, std::nextafter(1.0, 0.0))
        : 0.5;
    double const target = u * survival;
    double acc = 0.0;
    std::size_t lastPositive = fallbackGroup;
    for(std::size_t g = 0; g < groupCutoff; ++g)
    {
        if(prob[g] > 0.0)
        {
            lastPositive = g;
            acc += prob[g];
            if(acc >= target)
            {
                return g;
            }
        }
    }
    return lastPositive;
}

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
    ComptonBandStepResult res{};
    res.targetGroup = sourceGroup;
    auto const dist = SolveCoupledComptonAbsorptionDistribution<NumGroups>(
        sourceGroup, groupCutoff, dt, speedOfLight, fleckFactor, sigmaAbs, qBand);
    if(!dist.valid)
    {
        return res;
    }
    res.survival = dist.survival;
    res.targetGroup = SampleTargetGroupFromBandDistribution<NumGroups>(
        dist.prob, dist.survival, groupCutoff, sourceGroup, uSample);
    res.valid = true;
    return res;
}

} // namespace STORM::ddmc

#endif // STORM_RADIATION_DDMC_COMPTON_STEP_HPP
