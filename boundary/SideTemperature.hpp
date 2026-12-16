#ifndef STORM_SIDE_TEMPERATURE_HPP
#define STORM_SIDE_TEMPERATURE_HPP

#include <boost/math/special_functions/pow.hpp>
#include <random>
#include <cmath>
#include <vector>
#include <array>
#include "BoundaryCondition.hpp"
#include <units/units.hpp>
#include <planck_integral/planck_integral.hpp>
#include "../utils/LinearInterpolation.hpp"
#include "../utils/RandomOnFace.hpp"
#include "../StormError.hpp"
#include "../elementary/PointOps.hpp"

namespace STORM {

using namespace STORM::fallback;

template<typename T, typename Grid>
class SideTemperature : public BoundaryCondition<T, Grid>
{
public:
    SideTemperature(const Grid &grid, double temperature, size_t Npercell, const std::vector<double> &energyBoundaries = {});

    ParticleStatus apply(Particle<T> &particle) override;

    std::vector<Particle<T>> generateNewBoundaryParticles(double fullDt) override;

    bool describeSurfaceSource(double fullDt, SurfaceSource<T> &source) override;

    DDMCBoundaryFaceBehavior getDDMCBoundaryFaceBehavior(
        size_t faceIdx,
        size_t insideCellIndex,
        size_t outsidePointIndex) const override
    {
        T nOut;
        if(!this->getDDMCOrientedOutwardNormal(
                faceIdx, insideCellIndex, outsidePointIndex, nOut))
            return DDMCBoundaryFaceBehavior::Unsupported;

        // Left x boundary: thermal source / removal face.
        if(nOut.x < -0.99)
            return DDMCBoundaryFaceBehavior::Unsupported;

        return DDMCBoundaryFaceBehavior::ReflectingRigid;
    }

    // Where the transport runs, as apply() does: packets leave through the source (-x) faces, the other faces reflect
    DeviceBoundaryFaceBehavior getDeviceBoundaryFaceBehavior(
        size_t faceIdx,
        size_t insideCellIndex,
        size_t outsidePointIndex) const override
    {
        T nOut;
        if(!this->getDDMCOrientedOutwardNormal(faceIdx, insideCellIndex, outsidePointIndex, nOut))
            return DeviceBoundaryFaceBehavior::HostOnly;
        return (nOut.x < -0.99) ? DeviceBoundaryFaceBehavior::Absorbing : DeviceBoundaryFaceBehavior::ReflectingRigid;
    }

    void SetTemperature(double temp)
    {
        temperature = temp;
        if(multigroup)
        {
            buildPlanckCdf();
        }
    }

private:
    // Fills cumulativePlanckFunction at the current temperature, normalized to
    // one, and returns the unnormalized total (one when the groups span the
    // spectrum).
    double buildPlanckCdf();

    double temperature;
    size_t Npercell;
    std::vector<double> energyBoundaries;
    std::vector<double> cumulativePlanckFunction;
    bool multigroup;
    std::uint64_t hostEmissions_ = 0;
};

template<typename T, typename Grid>
SideTemperature<T, Grid>::SideTemperature(const Grid &grid, double temperature, size_t Npercell, const std::vector<double> &energyBoundaries):
    BoundaryCondition<T, Grid>(grid), temperature(temperature), Npercell(Npercell), energyBoundaries(energyBoundaries), multigroup(!energyBoundaries.empty())
{
    if(this->multigroup)
    {
        double const sum = this->buildPlanckCdf();
        if(std::abs(sum - 1.0) > 1e-8)
        {
            STORMError eo("Cumulative Planck function does not sum to 1");
            eo.addEntry("Sum", sum);
            throw eo;
        }
    }
}

template<typename T, typename Grid>
double SideTemperature<T, Grid>::buildPlanckCdf()
{
    size_t const Ngroups = this->energyBoundaries.size() - 1;
    double const kT = units::k_boltz * this->temperature;
    this->cumulativePlanckFunction.assign(Ngroups + 1, 0.0);
    for(size_t g = 1; g <= Ngroups; g++)
    {
        double const a = this->energyBoundaries[g - 1] / kT;
        double const b = this->energyBoundaries[g] / kT;
        this->cumulativePlanckFunction[g] = this->cumulativePlanckFunction[g - 1] + planck_integral::planck_integral(a, b);
    }
    double const total = this->cumulativePlanckFunction.back();
    if(total > 0.0)
    {
        for(double &value : this->cumulativePlanckFunction)
        {
            value /= total;
        }
    }
    return total;
}

template<typename T, typename Grid>
ParticleStatus SideTemperature<T, Grid>::apply(Particle<T> &particle)
{
    const auto &[ll, ur] = this->grid.GetBoxCoordinates();
    ParticleStatus status = ParticleStatus::DONE;
    const std::vector<typename Grid::Face_T> &faces = this->grid.GetBoxFaces();
    for(const typename Grid::Face_T &face : faces)
    {
        T normal;
        double faceScale = 0.0;
        if(this->getInwardBoxFaceNormalIfClose(face, particle.location, normal, faceScale))
        {
            if(std::abs(normal.x) > 0.99)
            {
                if(std::abs(particle.location.x - ll.x) < std::abs(ur.x - particle.location.x))
                {
                    return ParticleStatus::REMOVE;
                }
            }
            if(this->reflectParticleOnBoxFace(particle, face))
                status = ParticleStatus::REFLECT;
        }
    }
    if(status == ParticleStatus::REFLECT)
        return status;

    std::cerr << "Particle " << particle << " is not on any boundary" << std::endl;
    exit(1);
}

// Every -x box face emits Npercell packets of sigma T^4 A dt / N each, cosine-weighted along +x, with Planck
// frequencies when multigroup
template<typename T, typename Grid>
bool SideTemperature<T, Grid>::describeSurfaceSource(double fullDt, SurfaceSource<T> &source)
{
    double const T4 = boost::math::pow<4>(this->temperature);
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
                if(normal.x < -0.99)
                {
                    double energyToProduce = units::sigma_sb * T4 * this->grid.GetArea(faceIdx) * fullDt / this->Npercell;
                    this->addSurfaceSourceFace(source, faceIdx, i, T(1.0, 0.0, 0.0), this->Npercell, energyToProduce, 0.0);
                }
            }
        }
    }
    source.frequency = 0.0;
    if(this->multigroup)
    {
        source.spectrumCdf = this->cumulativePlanckFunction;
        source.spectrumFrequency = this->energyBoundaries;
    }
    return true;
}

template<typename T, typename Grid>
std::vector<Particle<T>> SideTemperature<T, Grid>::generateNewBoundaryParticles(double fullDt)
{
    // Per-instance stream: the temperature may change between steps (SetTemperature) and two sources must not share one
    SurfaceSource<T> source;
    this->describeSurfaceSource(fullDt, source);
    return GenerateSurfacePackets(source, fullDt, CounterRNG::makeKey(BoundarySourceSeed(0x5349444554454D50ULL),
                                                                      0, this->hostEmissions_++), units::clight);
}

} // namespace STORM

#endif // STORM_SIDE_TEMPERATURE_HPP
