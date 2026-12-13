#ifndef STORM_RANDOM_WALK_HPP
#define STORM_RANDOM_WALK_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "VOLT/Macros.hpp"
#include "VOLT/Math.hpp"

namespace STORM {

struct PGRWCellData
{
    std::size_t groupCutoff = 0;
    double sigmaA_bar = 0.0;
    double sigmaT_bar = 0.0;
    double D = 0.0;
    double gamma = 1.0;
};

// The RandomWalk tables, as pointers usable on host and device
struct RandomWalkTableView
{
    const double *tau = nullptr;
    const double *survival = nullptr;
    const double *radius = nullptr;
    std::size_t tableSize = 0;
    std::size_t radiusTableSize = 0;
    double tauMin = 0.0;
    double tauMax = 0.0;
};

// Diffusion time (in units of R^2/D) to leave a sphere of radius R, for the uniform draw xi
VOLT_INLINE_FUNCTION
double SampleRandomWalkLeakTime(const RandomWalkTableView &tables, const double xi)
{
    const double target = 1.0 - xi;
    if(target >= tables.survival[0])
    {
        return tables.tau[0];
    }
    if(target <= tables.survival[tables.tableSize - 1])
    {
        return tables.tau[tables.tableSize - 1];
    }

    std::size_t lower = 1;
    std::size_t upper = tables.tableSize - 1;
    while(lower < upper)
    {
        const std::size_t middle = lower + (upper - lower) / 2;
        if(tables.survival[middle] > target)
        {
            lower = middle + 1;
        }
        else
        {
            upper = middle;
        }
    }

    const std::size_t index = lower;
    const double survival0 = tables.survival[index - 1];
    const double survival1 = tables.survival[index];
    const double tau0 = tables.tau[index - 1];
    const double tau1 = tables.tau[index];
    const double fraction = (survival0 - target) / (survival0 - survival1);
    return VOLT::Exp(VOLT::Log(tau0) + fraction * (VOLT::Log(tau1) - VOLT::Log(tau0)));
}

// Radius (in units of R) after diffusion time tau (in units of R^2/D), given the walk stayed inside the sphere, for the
// uniform draw xi
VOLT_INLINE_FUNCTION
double SampleRandomWalkRadius(const RandomWalkTableView &tables, const double tau, const double xi)
{
    const double clampedTau = (tau < tables.tauMin)? tables.tauMin : ((tau > tables.tauMax)? tables.tauMax : tau);
    const double logMin = VOLT::Log(tables.tauMin);
    const double logMax = VOLT::Log(tables.tauMax);
    const double tauPosition = (VOLT::Log(clampedTau) - logMin) / (logMax - logMin) * static_cast<double>(tables.tableSize - 1);
    std::size_t tauIndex = static_cast<std::size_t>(tauPosition);
    if(tauIndex > tables.tableSize - 2)
    {
        tauIndex = tables.tableSize - 2;
    }
    const double tauFraction = tauPosition - static_cast<double>(tauIndex);

    const double clampedXi = xi < 0.0 ? 0.0 : (xi > 1.0 ? 1.0 : xi);
    const double xiPosition = clampedXi * static_cast<double>(tables.radiusTableSize - 1);
    std::size_t xiIndex = static_cast<std::size_t>(xiPosition);
    if(xiIndex > tables.radiusTableSize - 2)
    {
        xiIndex = tables.radiusTableSize - 2;
    }
    const double xiFraction = xiPosition - static_cast<double>(xiIndex);

    const double radius00 = tables.radius[tauIndex * tables.radiusTableSize + xiIndex];
    const double radius01 = tables.radius[tauIndex * tables.radiusTableSize + xiIndex + 1];
    const double radius10 = tables.radius[(tauIndex + 1) * tables.radiusTableSize + xiIndex];
    const double radius11 = tables.radius[(tauIndex + 1) * tables.radiusTableSize + xiIndex + 1];
    const double radius0 = radius00 + xiFraction * (radius01 - radius00);
    const double radius1 = radius10 + xiFraction * (radius11 - radius10);
    const double radius = radius0 + tauFraction * (radius1 - radius0);
    return radius < 0.0 ? 0.0 : (radius > 1.0 ? 1.0 : radius);
}

class RandomWalk
{
public:
    RandomWalk()
    {
        tauTable_.resize(tableSize_);
        survivalTable_.resize(tableSize_);

        double logMin = std::log(tauMin_);
        double logMax = std::log(tauMax_);
        for(std::size_t i = 0; i < tableSize_; ++i)
        {
            double frac = static_cast<double>(i) / static_cast<double>(tableSize_ - 1);
            double tau = std::exp(logMin + frac * (logMax - logMin));
            tauTable_[i] = tau;
            survivalTable_[i] = computeSurvival(tau);
        }

        static constexpr std::size_t xGridSize = 512;
        radiusTable_.resize(tableSize_ * radiusTableSize_);

        for(std::size_t i = 0; i < tableSize_; ++i)
        {
            double tau = tauTable_[i];
            std::vector<double> gGrid(xGridSize);
            for(std::size_t k = 0; k < xGridSize; ++k)
            {
                double x = static_cast<double>(k) / static_cast<double>(xGridSize - 1);
                gGrid[k] = computeRadialCDF(x, tau);
            }

            for(std::size_t j = 0; j < radiusTableSize_; ++j)
            {
                double xi = static_cast<double>(j) / static_cast<double>(radiusTableSize_ - 1);
                if(xi <= gGrid[0])
                {
                    radiusTable_[i * radiusTableSize_ + j] = 0.0;
                }
                else if(xi >= gGrid[xGridSize - 1])
                {
                    radiusTable_[i * radiusTableSize_ + j] = 1.0;
                }
                else
                {
                    auto it = std::lower_bound(gGrid.begin(), gGrid.end(), xi);
                    std::size_t idx = static_cast<std::size_t>(it - gGrid.begin());
                    if(idx == 0)
                    {
                        idx = 1;
                    }
                    double g0 = gGrid[idx - 1];
                    double g1 = gGrid[idx];
                    double x0 = static_cast<double>(idx - 1) / static_cast<double>(xGridSize - 1);
                    double x1 = static_cast<double>(idx) / static_cast<double>(xGridSize - 1);
                    double f = (g1 > g0) ? (xi - g0) / (g1 - g0) : 0.5;
                    radiusTable_[i * radiusTableSize_ + j] = x0 + f * (x1 - x0);
                }
            }
        }
    }

    RandomWalkTableView Tables() const
    {
        RandomWalkTableView tables;
        tables.tau = this->tauTable_.data();
        tables.survival = this->survivalTable_.data();
        tables.radius = this->radiusTable_.data();
        tables.tableSize = this->tauTable_.size();
        tables.radiusTableSize = radiusTableSize_;
        tables.tauMin = tauMin_;
        tables.tauMax = tauMax_;
        return tables;
    }

    const std::vector<double> &GetTauTable() const
    {
        return this->tauTable_;
    }

    const std::vector<double> &GetSurvivalTable() const
    {
        return this->survivalTable_;
    }

    const std::vector<double> &GetRadiusTable() const
    {
        return this->radiusTable_;
    }

    static constexpr double GetMinimumTau()
    {
        return tauMin_;
    }

    static constexpr double GetMaximumTau()
    {
        return tauMax_;
    }

    static constexpr std::size_t GetRadiusTableSize()
    {
        return radiusTableSize_;
    }

    double computeSurvival(double tau) const
    {
        if(tau <= 0.0)
        {
            return 1.0;
        }
        if(tau < 1e-4)
        {
            return 1.0;
        }
        return survivalEigen(tau);
    }

    double computeRadialCDF(double x, double tau) const
    {
        if(tau <= 0.0)
        {
            return (x > 0.0) ? 1.0 : 0.0;
        }
        if(x <= 0.0)
        {
            return 0.0;
        }
        if(x >= 1.0)
        {
            return 1.0;
        }
        return (tau < tauFreeSpace_) ? radialCdfFreeSpace(x, tau) : radialCdfEigen(x, tau);
    }

private:
    static constexpr double PI_ = 3.14159265358979323846;
    static constexpr int eigenTerms_ = 500;
    static constexpr double tauFreeSpace_ = 0.01;
    static constexpr double tauMin_ = 1e-8;
    static constexpr double tauMax_ = 64.0;
    static constexpr std::size_t tableSize_ = 1024;
    static constexpr std::size_t radiusTableSize_ = 256;

    double survivalEigen(double tau) const
    {
        double sum = 0.0;
        for(int n = 1; n <= eigenTerms_; ++n)
        {
            double arg = -static_cast<double>(n * n) * PI_ * PI_ * tau;
            if(arg < -700.0)
            {
                break;
            }
            double term = std::exp(arg);
            sum += (n % 2 == 1) ? term : -term;
        }
        return std::clamp(2.0 * sum, 0.0, 1.0);
    }

    static double radialCdfFreeSpace(double x, double tau)
    {
        if(x <= 0.0)
        {
            return 0.0;
        }
        if(x >= 1.0)
        {
            return 1.0;
        }
        double a = x / (2.0 * std::sqrt(tau));
        return std::clamp(std::erf(a) - 2.0 * a * std::exp(-a * a) / std::sqrt(PI_), 0.0, 1.0);
    }

    double radialCdfEigen(double x, double tau) const
    {
        if(x <= 0.0)
        {
            return 0.0;
        }
        if(x >= 1.0)
        {
            return 1.0;
        }
        double S = computeSurvival(tau);
        if(S < 1e-30)
        {
            return 1.0;
        }
        double sum = 0.0;
        for(int n = 1; n <= eigenTerms_; ++n)
        {
            double arg = -static_cast<double>(n * n) * PI_ * PI_ * tau;
            if(arg < -700.0)
            {
                break;
            }
            double npi = static_cast<double>(n) * PI_;
            double npx = npi * x;
            double term = std::exp(arg) * (std::sin(npx) / npi - x * std::cos(npx));
            sum += term;
        }
        return std::clamp(2.0 * sum / S, 0.0, 1.0);
    }

    std::vector<double> tauTable_;
    std::vector<double> survivalTable_;
    std::vector<double> radiusTable_;
};

} // namespace STORM

#endif // STORM_RANDOM_WALK_HPP
