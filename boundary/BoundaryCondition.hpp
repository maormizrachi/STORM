#ifndef STORM_BOUNDARY_CONDITION_HPP
#define STORM_BOUNDARY_CONDITION_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include "../particle/Particle.hpp"
#include "../particle/ParticleStatus.hpp"
#include "../elementary/PointOps.hpp"
#include "SurfaceSource.hpp"
#ifdef STORM_WITH_MPI
#include <mpi.h>
#endif

namespace STORM {

using namespace STORM::fallback;

// Seed for a boundary source's private generator: distinct per MPI rank (so
// ranks do not draw identical sequences) and per source type (salt).  Call it
// lazily, after MPI_Init.
inline std::uint64_t BoundarySourceSeed(std::uint64_t salt)
{
    int rank = 0;
#ifdef STORM_WITH_MPI
    int initialized = 0;
    MPI_Initialized(&initialized);
    if(initialized)
    {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    }
#endif
    std::uint64_t z = salt + 0x9E3779B97F4A7C15ULL * (static_cast<std::uint64_t>(rank) + 1);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// DDMCBoundaryFaceBehavior describes how DDMC should treat an outside-box
// face adjacent to a candidate DDMC cell.
//
// Unsupported:
//   DDMC does not know how to model this boundary face. The cell must be
//   excluded from DDMC acceleration.
//
// ReflectingRigid:
//   The face is a rigid reflecting wall. In DDMC this is a zero-normal-current
//   boundary. No leakage event should be added through this face, but the cell
//   should not be excluded solely because of this face.
//
// ThermalSource:
//   The face supplies incident thermal packets and absorbs packets leaving the
//   domain. DDMC may apply the reciprocal asymptotic boundary condition.
enum class DDMCBoundaryFaceBehavior {
    Unsupported,
    ReflectingRigid,
    ThermalSource
};

// A boundary may opt a face into a simple device-side action. HostOnly is the
// correctness-preserving default: arbitrary boundary implementations may
// inspect or mutate application state and therefore must receive a host
// Particle. ReflectingRigid opts into the device kernel's specular reflection
// and established two-stage affine nudge toward the current cell centre.
// Absorbing removes the packet where the loops run (it leaves the domain), adding
// its weight to the face's escape bin (getDeviceEscapeBin); the boundary gets each
// step's bins (addDeviceEscapes), the observer their sum, as box escape energy.
enum class DeviceBoundaryFaceBehavior : std::uint8_t {
    HostOnly,
    ReflectingRigid,
    Absorbing
};

//! \brief The escape bins of absorbing faces: a boundary sorts what leaves it into at most this many
constexpr std::size_t DeviceEscapeBinCount = 8;
//! \brief Copies of each escape bin that the transport adds into, each packet to one of them by its random stream, so
//! that the many packets leaving at once do not all add to one address (summed when the step's escapes are read)
constexpr std::size_t DeviceEscapeTallySpread = 256;

template<typename T, typename Grid>
class BoundaryCondition
{
public:
    BoundaryCondition(const Grid &grid);

    virtual ~BoundaryCondition() = default;

    virtual ParticleStatus apply(Particle<T> &particle) = 0;

    // A REMOVE result can mean absorption/thermalization as well as escape;
    // concrete boundaries identify the latter explicitly.
    virtual bool isEscape(ParticleStatus status) const
    {
        (void) status;
        return false;
    }

    virtual std::vector<Particle<T>> generateNewBoundaryParticles(double fullDt) = 0;

    /*! \brief The step's thermal surface source as data, for the transport to emit where it runs; false (the default)
        when the boundary emits through generateNewBoundaryParticles only */
    virtual bool describeSurfaceSource(double fullDt, SurfaceSource<T> &source)
    {
        (void)fullDt;
        (void)source;
        return false;
    }

    virtual DeviceBoundaryFaceBehavior getDeviceBoundaryFaceBehavior(
        size_t faceIdx,
        size_t insideCellIndex,
        size_t outsidePointIndex) const
    {
        (void)faceIdx;
        (void)insideCellIndex;
        (void)outsidePointIndex;
        return DeviceBoundaryFaceBehavior::HostOnly;
    }

    //! \brief The escape bin (below DeviceEscapeBinCount) of an Absorbing face
    virtual std::uint8_t getDeviceEscapeBin(size_t faceIdx, size_t insideCellIndex, size_t outsidePointIndex) const
    {
        (void)faceIdx;
        (void)insideCellIndex;
        (void)outsidePointIndex;
        return 0;
    }

    //! \brief The weight that left through the Absorbing faces in a step, by escape bin
    virtual void addDeviceEscapes(const std::vector<double> &binWeights)
    {
        (void)binWeights;
    }

    virtual DDMCBoundaryFaceBehavior getDDMCBoundaryFaceBehavior(
        size_t faceIdx,
        size_t insideCellIndex,
        size_t outsidePointIndex) const
    {
        (void)faceIdx;
        (void)insideCellIndex;
        (void)outsidePointIndex;
        return DDMCBoundaryFaceBehavior::Unsupported;
    }

protected:
    //! \brief Adds the grid face faceIdx of cell `cell` to a surface source, with its vertices
    void addSurfaceSourceFace(SurfaceSource<T> &source, std::size_t faceIdx, std::size_t cell, const T &inward,
                              std::size_t photons, double weight, double nudge) const
    {
        typename SurfaceSource<T>::Face face;
        face.cell = cell;
        face.firstVertex = source.vertices.size();
        for(const auto vertex : this->grid.GetPointsInFace(faceIdx))
            source.vertices.push_back(this->grid.GetFacePoints()[vertex]);
        face.vertexCount = source.vertices.size() - face.firstVertex;
        face.inward = inward;
        face.nudgePoint = this->grid.GetMeshPoint(cell);
        face.nudge = nudge;
        face.photons = photons;
        face.weight = weight;
        source.faces.push_back(face);
    }

    const Grid &grid;

    bool getInwardBoxFaceNormalIfClose(
        const typename Grid::Face_T &face,
        const T &location,
        T &normal,
        double &faceScale) const
    {
        const T &onFace = face.vertices[0];
        T u = face.vertices[1] - face.vertices[0];
        T v = face.vertices[2] - face.vertices[0];
        normal = CrossProduct(u, v);
        faceScale = std::min(abs(u), abs(v));

        double const normalNorm = abs(normal);
        if(!(normalNorm > 0.0) || !std::isfinite(normalNorm) ||
            !(faceScale > 0.0) || !std::isfinite(faceScale))
            return false;

        double const planeDistance = ScalarProd(normal, location - onFace);
        if(std::fabs(planeDistance) >= EPSILON * faceScale * faceScale * faceScale)
            return false;

        normal *= 1.0 / normalNorm;

        const auto &[boxLL, boxUR] = this->grid.GetBoxCoordinates();
        T const boxCenter = 0.5 * (boxLL + boxUR);
        if(ScalarProd(normal, boxCenter - onFace) < 0.0)
            normal *= -1.0;

        return true;
    }

    bool reflectParticleOnBoxFace(
        Particle<T> &particle,
        const typename Grid::Face_T &face) const
    {
        T normal;
        double faceScale = 0.0;
        if(!getInwardBoxFaceNormalIfClose(face, particle.location, normal, faceScale))
            return false;

        const T &onFace = face.vertices[0];
        double const signedDistance = ScalarProd(particle.location - onFace, normal);
        particle.location -= signedDistance * normal;

        constexpr double nudge = 1e-6;
        particle.location += nudge * faceScale * normal;

        double const vn = ScalarProd(particle.velocity, normal);
        if(vn < 0.0)
            particle.velocity -= 2.0 * vn * normal;

        return true;
    }

    bool getDDMCOrientedOutwardNormal(
        size_t /*faceIdx*/,
        size_t insideCellIndex,
        size_t outsidePointIndex,
        T &nOut) const
    {
        nOut = this->grid.GetMeshPoint(outsidePointIndex) -
               this->grid.GetMeshPoint(insideCellIndex);

        double const nNorm = abs(nOut);
        if(!(nNorm > 0.0) || !std::isfinite(nNorm))
            return false;

        nOut *= 1.0 / nNorm;
        return true;
    }
};

template<typename T, typename Grid>
BoundaryCondition<T, Grid>::BoundaryCondition(const Grid &grid)
    : grid(grid)
{}

} // namespace STORM

#endif // STORM_BOUNDARY_CONDITION_HPP
