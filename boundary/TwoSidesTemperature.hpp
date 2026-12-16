#ifndef STORM_TWO_SIDES_TEMPERATURE_HPP
#define STORM_TWO_SIDES_TEMPERATURE_HPP

#include <boost/math/special_functions/pow.hpp>
#include <random>
#include <cmath>
#include <vector>
#include "BoundaryCondition.hpp"
#include <units/units.hpp>
#include <planck_integral/planck_integral.hpp>
#include "utils/LinearInterpolation.hpp"
#include "utils/RandomOnFace.hpp"
#include "StormError.hpp"
#include "elementary/PointOps.hpp"

namespace STORM {

using namespace STORM::fallback;

template<typename T, typename Grid>
class TwoSidesTemperature : public BoundaryCondition<T, Grid>
{
public:
    TwoSidesTemperature(const Grid &grid, double temperatureLeft, double temperatureRight, size_t Npercell, const std::vector<double> &energyBoundaries = {});

    ParticleStatus apply(Particle<T> &particle) override;

    std::vector<Particle<T>> generateNewBoundaryParticles(double fullDt) override;

    DDMCBoundaryFaceBehavior getDDMCBoundaryFaceBehavior(
        size_t faceIdx,
        size_t insideCellIndex,
        size_t outsidePointIndex) const override
    {
        T nOut;
        if(!this->getDDMCOrientedOutwardNormal(
                faceIdx, insideCellIndex, outsidePointIndex, nOut))
            return DDMCBoundaryFaceBehavior::Unsupported;

        // Both x sides are thermal source / removal boundaries.
        if(std::abs(nOut.x) > 0.99)
            return DDMCBoundaryFaceBehavior::Unsupported;

        return DDMCBoundaryFaceBehavior::ReflectingRigid;
    }

    // Where the transport runs, as apply() does: packets leave through the x faces, the other faces reflect
    DeviceBoundaryFaceBehavior getDeviceBoundaryFaceBehavior(
        size_t faceIdx,
        size_t insideCellIndex,
        size_t outsidePointIndex) const override
    {
        T nOut;
        if(!this->getDDMCOrientedOutwardNormal(faceIdx, insideCellIndex, outsidePointIndex, nOut))
            return DeviceBoundaryFaceBehavior::HostOnly;
        return (std::abs(nOut.x) > 0.99) ? DeviceBoundaryFaceBehavior::Absorbing
                                         : DeviceBoundaryFaceBehavior::ReflectingRigid;
    }

    bool describeSurfaceSource(double fullDt, SurfaceSource<T> &source) override;

private:
    double temperatureLeft;
    double temperatureRight;
    size_t Npercell;
    std::vector<double> energyBoundaries;
    std::vector<double> cumulativePlanckFunctionLeft;
    std::vector<double> cumulativePlanckFunctionRight;
    bool multigroup;
    std::mt19937_64 rng_;
    bool rngSeeded_ = false;
};

template<typename T, typename Grid>
TwoSidesTemperature<T, Grid>::TwoSidesTemperature(const Grid &grid, double temperatureLeft, double temperatureRight, size_t Npercell, const std::vector<double> &energyBoundaries):
    BoundaryCondition<T, Grid>(grid), temperatureLeft(temperatureLeft), temperatureRight(temperatureRight), Npercell(Npercell), energyBoundaries(energyBoundaries), multigroup(!energyBoundaries.empty())
{
    if(this->multigroup)
    {
        size_t Ngroups = this->energyBoundaries.size() - 1;
        double const kTLeft = units::k_boltz * temperatureLeft;
        double const kTRight = units::k_boltz * temperatureRight;
        this->cumulativePlanckFunctionLeft.resize(Ngroups + 1);
        this->cumulativePlanckFunctionRight.resize(Ngroups + 1);
        this->cumulativePlanckFunctionLeft[0] = 0.0;
        this->cumulativePlanckFunctionRight[0] = 0.0;
        for(size_t g = 1; g <= Ngroups; g++)
        {
            double const aLeft = this->energyBoundaries[g - 1] / kTLeft;
            double const bLeft = this->energyBoundaries[g] / kTLeft;
            double const aRight = this->energyBoundaries[g - 1] / kTRight;
            double const bRight = this->energyBoundaries[g] / kTRight;
            this->cumulativePlanckFunctionLeft[g] = planck_integral::planck_integral(aLeft, bLeft);
            this->cumulativePlanckFunctionLeft[g] += this->cumulativePlanckFunctionLeft[g - 1];
            this->cumulativePlanckFunctionRight[g] = planck_integral::planck_integral(aRight, bRight);
            this->cumulativePlanckFunctionRight[g] += this->cumulativePlanckFunctionRight[g - 1];
        }
        if(std::abs(this->cumulativePlanckFunctionLeft.back() - 1.0) > 1e-8)
        {
            STORMError eo("Cumulative Planck function left does not sum to 1");
            eo.addEntry("Sum", this->cumulativePlanckFunctionLeft.back());
            throw eo;
        }
        if(std::abs(this->cumulativePlanckFunctionRight.back() - 1.0) > 1e-8)
        {
            STORMError eo("Cumulative Planck function right does not sum to 1");
            eo.addEntry("Sum", this->cumulativePlanckFunctionRight.back());
            throw eo;
        }
    }
}

template<typename T, typename Grid>
ParticleStatus TwoSidesTemperature<T, Grid>::apply(Particle<T> &particle)
{
    size_t reflectsHad = 0;
    const std::vector<typename Grid::Face_T> &faces = this->grid.GetBoxFaces();
    for(const typename Grid::Face_T &face : faces)
    {
        T normal;
        double faceScale = 0.0;
        if(this->getInwardBoxFaceNormalIfClose(face, particle.location, normal, faceScale))
        {
            if(std::abs(normal.x) > 0.99)
            {
                return ParticleStatus::REMOVE;
            }
            if(this->reflectParticleOnBoxFace(particle, face))
                reflectsHad++;
        }
    }
    if(reflectsHad > 0)
    {
        return ParticleStatus::REFLECT;
    }

    STORMError eo("Particle is not on any boundary");
    eo.addEntry("Particle", particle);
    throw eo;
}

// Every x box face emits Npercell packets of sigma T^4 A dt / N each (the temperature of its side), cosine-weighted
// into the domain. A surface source has one spectrum, so a multigroup run with two temperatures emits on the host.
template<typename T, typename Grid>
bool TwoSidesTemperature<T, Grid>::describeSurfaceSource(double fullDt, SurfaceSource<T> &source)
{
    if(this->multigroup and this->temperatureLeft != this->temperatureRight)
        return false;
    double const T4_L = boost::math::pow<4>(this->temperatureLeft);
    double const T4_R = boost::math::pow<4>(this->temperatureRight);
    size_t N = this->grid.GetPointNo();
    for(size_t i = 0; i < N; i++)
    {
        const T &point = this->grid.GetMeshPoint(i);
        for(const size_t &faceIdx : this->grid.GetCellFaces(i))
        {
            const std::pair<size_t, size_t> &neighbors = this->grid.GetFaceNeighbors(faceIdx);
            size_t neighborIdx = (neighbors.first == i) ? neighbors.second : neighbors.first;
            if(neighborIdx >= N and this->grid.IsPointOutsideBox(neighborIdx))
            {
                T normal = normalize(this->grid.GetMeshPoint(neighborIdx) - point);
                if(std::abs(normal.x) > 0.99)
                {
                    const bool isLeft = normal.x < 0;
                    double energyToProduce = units::sigma_sb * (isLeft ? T4_L : T4_R) * this->grid.GetArea(faceIdx) * fullDt / this->Npercell;
                    this->addSurfaceSourceFace(source, faceIdx, i, T(isLeft ? 1.0 : -1.0, 0.0, 0.0), this->Npercell,
                                               energyToProduce, 0.0);
                }
            }
        }
    }
    source.frequency = 0.0;
    if(this->multigroup)
    {
        source.spectrumCdf = this->cumulativePlanckFunctionLeft;
        source.spectrumFrequency = this->energyBoundaries;
    }
    return true;
}

template<typename T, typename Grid>
std::vector<Particle<T>> TwoSidesTemperature<T, Grid>::generateNewBoundaryParticles(double fullDt)
{
    // Per-instance state: two sources (or two ranks) must not share one
    // temperature or one stream.
    double const T4_L = boost::math::pow<4>(this->temperatureLeft);
    double const T4_R = boost::math::pow<4>(this->temperatureRight);
    std::uniform_real_distribution<double> unif(0, 1);
    if(!this->rngSeeded_)
    {
        this->rng_.seed(BoundarySourceSeed(0x54574F5349444553ULL));
        this->rngSeeded_ = true;
    }
    std::mt19937_64 &re = this->rng_;

    std::vector<Particle<T>> newParticles;
    size_t N = this->grid.GetPointNo();
    for(size_t i = 0; i < N; i++)
    {
        const T &point = this->grid.GetMeshPoint(i);
        for(const size_t &faceIdx : this->grid.GetCellFaces(i))
        {
            const std::pair<size_t, size_t> &neighbors = this->grid.GetFaceNeighbors(faceIdx);
            size_t neighborIdx = (neighbors.first == i) ? neighbors.second : neighbors.first;
            if(neighborIdx >= N and this->grid.IsPointOutsideBox(neighborIdx))
            {
                T normal = normalize(this->grid.GetMeshPoint(neighborIdx) - point);
                if(std::abs(normal.x) > 0.99)
                {
                    double energyToProduce;
                    bool isLeft = false;
                    if(normal.x > 0)
                    {
                        isLeft = false;
                        energyToProduce = units::sigma_sb * T4_R * this->grid.GetArea(faceIdx) * fullDt / this->Npercell;
                    }
                    else
                    {
                        isLeft = true;
                        energyToProduce = units::sigma_sb * T4_L * this->grid.GetArea(faceIdx) * fullDt / this->Npercell;
                    }
                    for(size_t j = 0; j < this->Npercell; j++)
                    {
                        newParticles.emplace_back();
                        Particle<T> &newParticle = newParticles.back();
                        newParticle.location = RandomPointOnFace<T, Grid>(this->grid, faceIdx);
                        double mu = std::sqrt(unif(re));
                        newParticle.velocity.x = (normal.x > 0) ? -mu : mu;
                        double _1mmu = std::sqrt(1 - mu * mu);
                        double theta = 2 * M_PI * unif(re);
                        newParticle.steps = 0;
                        newParticle.velocity.y = _1mmu * std::cos(theta);
                        newParticle.velocity.z = _1mmu * std::sin(theta);
                        newParticle.velocity *= units::clight;
                        newParticle.frequency = 0;
                        if(this->multigroup)
                        {
                            newParticle.frequency = LinearInterpolation((isLeft) ? this->cumulativePlanckFunctionLeft : this->cumulativePlanckFunctionRight, this->energyBoundaries, unif(re));
                        }
                        newParticle.weight = energyToProduce;
                        newParticle.initialWeight = newParticle.weight;
                        newParticle.timeLeft = fullDt * unif(re);
                        newParticle.cellIndex = i;
                        if(this->grid.IsPointOutsideBox(newParticle.location))
                        {
                            T original = newParticle.location;
                            T direction = point - original;
                            double t = 1e-8;
                            while(this->grid.IsPointOutsideBox(newParticle.location) && t < 1.0)
                            {
                                newParticle.location = original + t * direction;
                                t *= 2;
                            }
                            newParticle.location = newParticle.location + 1e-8 * (point - newParticle.location);
                        }
                    }
                }
            }
        }
    }
    return newParticles;
}

} // namespace STORM

#endif // STORM_TWO_SIDES_TEMPERATURE_HPP
