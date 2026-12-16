#ifndef STORM_SURFACE_SOURCE_HPP
#define STORM_SURFACE_SOURCE_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

#include "VOLT/Macros.hpp"
#include "VOLT/Math.hpp"
#include "../particle/Particle.hpp"
#include "../utils/CounterRNG.hpp"

namespace STORM
{

/*! \brief A boundary's thermal surface source for one step, as data (BoundaryCondition::describeSurfaceSource), so
    that one sampler emits it wherever the transport runs. Each face emits `photons` packets of `weight` each, at
    points uniform on the face (a convex polygon: vertices[firstVertex, firstVertex + vertexCount)), moved a fraction
    `nudge` toward nudgePoint, into `cell`, in directions cosine-weighted around `inward` (a unit vector), born
    uniformly over the time given. Their frequencies are drawn from the spectrum (spectrumCdf ascending from 0 to 1,
    linear between its frequencies), or are `frequency` without one. */
template<typename T>
struct SurfaceSource
{
    struct Face
    {
        std::size_t cell = 0;
        std::size_t firstVertex = 0;
        std::size_t vertexCount = 0;
        T inward{};
        T nudgePoint{};
        double nudge = 0.0;
        std::size_t photons = 0;
        double weight = 0.0;
    };
    std::vector<Face> faces;
    std::vector<T> vertices;
    std::vector<double> spectrumCdf, spectrumFrequency;
    double frequency = 0.0;

    std::size_t photons() const
    {
        std::size_t total = 0;
        for(const Face &face : this->faces)
            total += face.photons;
        return total;
    }

    double energy() const
    {
        double total = 0.0;
        for(const Face &face : this->faces)
            total += static_cast<double>(face.photons) * face.weight;
        return total;
    }
};

/*! \brief A packet of a surface source face, from the random stream (key, counter), which it advances: its location,
    direction (a unit vector), frequency and birth (a fraction of the step). The same on the host and on a GPU. */
template<typename T, typename FaceT>
VOLT_INLINE_FUNCTION void SampleSurfacePacket(const FaceT &face, const T *vertices, const double *spectrumCdf,
                                              const double *spectrumFrequency, const std::size_t spectrumSize,
                                              const double frequency, const std::uint64_t key, std::uint64_t &counter,
                                              T &location, T &direction, double &packetFrequency, double &birth)
{
    // A point uniform on the face: a triangle of its fan by area, then a point uniform in it
    const T &origin = vertices[face.firstVertex];
    const auto triangleArea = [&](std::size_t k) {
        const T &a = vertices[face.firstVertex + k];
        const T &b = vertices[face.firstVertex + k + 1];
        const double ux = a.x - origin.x, uy = a.y - origin.y, uz = a.z - origin.z;
        const double vx = b.x - origin.x, vy = b.y - origin.y, vz = b.z - origin.z;
        const double cx = uy * vz - uz * vy, cy = uz * vx - ux * vz, cz = ux * vy - uy * vx;
        return VOLT::Sqrt(cx * cx + cy * cy + cz * cz);
    };
    double totalArea = 0.0;
    for(std::size_t k = 1; k + 1 < face.vertexCount; ++k)
        totalArea += triangleArea(k);
    double target = CounterRNG::unitOpen(key, counter++) * totalArea;
    std::size_t triangle = 1;
    for(; triangle + 2 < face.vertexCount; ++triangle)
    {
        const double area = triangleArea(triangle);
        if(target <= area)
            break;
        target -= area;
    }
    double r1 = CounterRNG::unitOpen(key, counter++);
    double r2 = CounterRNG::unitOpen(key, counter++);
    if(r1 + r2 > 1.0)
    {
        r1 = 1.0 - r1;
        r2 = 1.0 - r2;
    }
    const T &b = vertices[face.firstVertex + triangle];
    const T &c = vertices[face.firstVertex + triangle + 1];
    location.x = (1.0 - r1 - r2) * origin.x + r1 * b.x + r2 * c.x;
    location.y = (1.0 - r1 - r2) * origin.y + r1 * b.y + r2 * c.y;
    location.z = (1.0 - r1 - r2) * origin.z + r1 * b.z + r2 * c.z;
    location.x = location.x * (1.0 - face.nudge) + face.nudge * face.nudgePoint.x;
    location.y = location.y * (1.0 - face.nudge) + face.nudge * face.nudgePoint.y;
    location.z = location.z * (1.0 - face.nudge) + face.nudge * face.nudgePoint.z;

    // Cosine-weighted around the inward normal n, in a frame (n, t1, t2)
    const T &n = face.inward;
    const bool alongX = VOLT::Abs(n.x) < 0.9;
    const double ax = alongX ? 1.0 : 0.0, ay = alongX ? 0.0 : 1.0;
    double t1x = n.y * 0.0 - n.z * ay, t1y = n.z * ax - n.x * 0.0, t1z = n.x * ay - n.y * ax; // n x a
    const double t1Length = VOLT::Sqrt(t1x * t1x + t1y * t1y + t1z * t1z);
    t1x /= t1Length;
    t1y /= t1Length;
    t1z /= t1Length;
    const double t2x = n.y * t1z - n.z * t1y, t2y = n.z * t1x - n.x * t1z, t2z = n.x * t1y - n.y * t1x;
    const double mu = VOLT::Sqrt(CounterRNG::unitOpen(key, counter++));
    const double transverse = VOLT::Sqrt(1.0 - mu * mu);
    const double angle = 2.0 * 3.14159265358979323846 * CounterRNG::unitOpen(key, counter++);
    const double cosine = VOLT::Cos(angle), sine = VOLT::Sin(angle);
    direction.x = mu * n.x + transverse * (cosine * t1x + sine * t2x);
    direction.y = mu * n.y + transverse * (cosine * t1y + sine * t2y);
    direction.z = mu * n.z + transverse * (cosine * t1z + sine * t2z);

    packetFrequency = frequency;
    if(spectrumSize > 1)
    {
        const double u = CounterRNG::unitOpen(key, counter++);
        std::size_t k = 0;
        while(k + 2 < spectrumSize and spectrumCdf[k + 1] <= u)
            ++k;
        const double width = spectrumCdf[k + 1] - spectrumCdf[k];
        const double fraction = width > 0.0 ? (u - spectrumCdf[k]) / width : 0.0;
        packetFrequency = spectrumFrequency[k] + fraction * (spectrumFrequency[k + 1] - spectrumFrequency[k]);
    }
    birth = CounterRNG::unitOpen(key, counter++);
}

/*! \brief The packets of a surface source on the host (for a transport on the host), drawn by the sampler the
    transport's own emission uses; each from the stream (key, its index), and left without a stream of its own (the
    caller gives it one), at the speed `speed` */
template<typename T>
std::vector<Particle<T>> GenerateSurfacePackets(const SurfaceSource<T> &source, const double fullDt,
                                                const std::uint64_t key, const double speed)
{
    std::vector<Particle<T>> particles;
    particles.reserve(source.photons());
    std::uint64_t index = 0;
    for(const typename SurfaceSource<T>::Face &face : source.faces)
    {
        for(std::size_t j = 0; j < face.photons; ++j)
        {
            Particle<T> &particle = particles.emplace_back();
            std::uint64_t counter = 0;
            const std::uint64_t packetKey = CounterRNG::makeKey(key, 0, index++);
            double birth = 0.0;
            T direction{};
            SampleSurfacePacket(face, source.vertices.data(), source.spectrumCdf.data(), source.spectrumFrequency.data(),
                                source.spectrumCdf.size(), source.frequency, packetKey, counter, particle.location,
                                direction, particle.frequency, birth);
            particle.velocity = direction * speed;
            particle.weight = face.weight;
            particle.initialWeight = face.weight;
            particle.timeLeft = fullDt * birth;
            particle.cellIndex = face.cell;
        }
    }
    return particles;
}

} // namespace STORM

#endif // STORM_SURFACE_SOURCE_HPP
