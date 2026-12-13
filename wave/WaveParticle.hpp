#ifndef STORM_WAVE_DEVICE_PARTICLE_HPP
#define STORM_WAVE_DEVICE_PARTICLE_HPP

#include <cstdint>
#include <limits>
#include <type_traits>

#include "VOLT/Macros.hpp"
#include "../particle/Particle.hpp"

namespace STORM
{
namespace wave
{


struct WaveVec3
{
    using coord_type = double;

    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    VOLT_INLINE_FUNCTION
    WaveVec3() = default;

    VOLT_INLINE_FUNCTION
    WaveVec3(double x_, double y_, double z_) : x(x_), y(y_), z(z_)
    {}
};

struct WaveParticle
{
    WaveVec3 location{};
    WaveVec3 velocity{};
    cell_index_t cellIndex = 0;
    dt_t timeLeft = 0.0;
    double weight = 0.0;
    double initialWeight = 0.0;
    double frequency = 0.0;
    std::uint64_t rngKey = 0;
    std::uint64_t rngCounter = 0;
    particle_step_t steps = 0;
    std::uint8_t radiationFlags = 0;
};

// State that IMC transport does not inspect every event. Keep it in a parallel
// array so the hot kernel only loads and writes WaveParticle.
struct WaveParticleCold
{
    particle_id_t id = 0;
    rank_t rank = 0;
    cell_id_t cellID = 0;
    cell_id_t sourceCellID = 0;
    WaveVec3 pendingFlux{};
    cell_id_t bypassCellID = std::numeric_limits<cell_id_t>::max();
    // Weight-window split product and post-process compression clock
    // (ParticleTransportData); the P2P wire carries the packet in this form.
    double compressionClock = 0.0;
    float splitFactor = 1.0f;
#ifdef MONTECARLO_POLARIZATION
    double pendingMeanScatterings = 0.0;
    double stokesQ = 0.0;
    double stokesU = 0.0;
    WaveVec3 polarizationBasis{};
    std::uint8_t polarizationInitialized = 0;
#endif
    // Post-process packet provenance (particle/PacketProvenance.hpp); fills
    // the tail padding, so the wire size is unchanged.
    std::uint8_t birthGroup = 255;
    std::uint8_t provenance0 = 0;
    std::uint8_t provenance1 = 0;
};

// Whole-struct assignment lowers to a 32-byte memcpy covering pendingFlux and
// its neighbouring field. In IMC-only kernels nothing reads those members, so
// SROA cannot split the slice and leaves it in memory; the backend then
// promotes it to LDS and caps occupancy. Copying member by member keeps the
// whole struct in registers.
VOLT_INLINE_FUNCTION
void AssignCold(WaveParticleCold &destination, const WaveParticleCold &source)
{
    destination.id = source.id;
    destination.rank = source.rank;
    destination.cellID = source.cellID;
    destination.sourceCellID = source.sourceCellID;
    destination.pendingFlux.x = source.pendingFlux.x;
    destination.pendingFlux.y = source.pendingFlux.y;
    destination.pendingFlux.z = source.pendingFlux.z;
    destination.bypassCellID = source.bypassCellID;
    destination.compressionClock = source.compressionClock;
    destination.splitFactor = source.splitFactor;
#ifdef MONTECARLO_POLARIZATION
    destination.pendingMeanScatterings = source.pendingMeanScatterings;
    destination.stokesQ = source.stokesQ;
    destination.stokesU = source.stokesU;
    destination.polarizationBasis.x = source.polarizationBasis.x;
    destination.polarizationBasis.y = source.polarizationBasis.y;
    destination.polarizationBasis.z = source.polarizationBasis.z;
    destination.polarizationInitialized = source.polarizationInitialized;
#endif
    destination.birthGroup = source.birthGroup;
    destination.provenance0 = source.provenance0;
    destination.provenance1 = source.provenance1;
}

namespace detail
{
// Mirrors WaveParticleCold. Adding a member there without adding it here (and
// to AssignCold) changes the size and trips the assertion below.
struct WaveParticleColdLayout
{
    particle_id_t id;
    rank_t rank;
    cell_id_t cellID;
    cell_id_t sourceCellID;
    WaveVec3 pendingFlux;
    cell_id_t bypassCellID;
    double compressionClock;
    float splitFactor;
#ifdef MONTECARLO_POLARIZATION
    double pendingMeanScatterings;
    double stokesQ;
    double stokesU;
    WaveVec3 polarizationBasis;
    std::uint8_t polarizationInitialized;
#endif
    std::uint8_t birthGroup;
    std::uint8_t provenance0;
    std::uint8_t provenance1;
};
} // namespace detail

static_assert(sizeof(WaveParticleCold) == sizeof(detail::WaveParticleColdLayout),
              "WaveParticleCold gained a member; add it to AssignCold and to "
              "detail::WaveParticleColdLayout");

static_assert(std::is_trivially_copyable<WaveVec3>::value, "WaveVec3 must be trivially copyable");
static_assert(std::is_trivially_copyable<WaveParticle>::value, "WaveParticle must be trivially copyable");
static_assert(std::is_trivially_copyable<WaveParticleCold>::value, "WaveParticleCold must be trivially copyable");

template<typename PointT>
void PackParticle(const ParticleTransportData<PointT> &source, WaveParticle &particle, WaveParticleCold &cold)
{
    particle.location = WaveVec3(source.location.x, source.location.y, source.location.z);
    particle.velocity = WaveVec3(source.velocity.x, source.velocity.y, source.velocity.z);
    particle.cellIndex = source.cellIndex;
    particle.timeLeft = source.timeLeft;
    particle.weight = source.weight;
    particle.initialWeight = source.initialWeight;
    particle.frequency = source.frequency;
    particle.rngKey = source.rngKey;
    particle.rngCounter = source.rngCounter;
    particle.steps = source.steps;
    particle.radiationFlags = source.radiationState.flags;

    cold.id = source.id;
    cold.cellID = source.cellID;
    cold.sourceCellID = source.sourceCellID;
    cold.pendingFlux = WaveVec3(source.radiationState.pendingFlux.x, source.radiationState.pendingFlux.y, source.radiationState.pendingFlux.z);
    cold.bypassCellID = source.radiationState.bypassCellID;
    cold.compressionClock = source.compressionClock;
    cold.splitFactor = source.splitFactor;
#ifdef MONTECARLO_POLARIZATION
    cold.pendingMeanScatterings = source.radiationState.pendingMeanScatterings;
    cold.stokesQ = source.stokesQ;
    cold.stokesU = source.stokesU;
    cold.polarizationBasis = WaveVec3(source.polarizationBasis.x, source.polarizationBasis.y, source.polarizationBasis.z);
    cold.polarizationInitialized = source.polarizationInitialized;
#endif
    cold.birthGroup = source.birthGroup;
    cold.provenance0 = source.provenance0;
    cold.provenance1 = source.provenance1;
}

template<typename PointT>
void UnpackParticle(const WaveParticle &particle, const WaveParticleCold &cold, ParticleTransportData<PointT> &destination)
{
    destination.id = cold.id;
    destination.cellID = cold.cellID;
    destination.sourceCellID = cold.sourceCellID;
    destination.location = PointT(particle.location.x, particle.location.y, particle.location.z);
    destination.velocity = PointT(particle.velocity.x, particle.velocity.y, particle.velocity.z);
    destination.cellIndex = particle.cellIndex;
    destination.timeLeft = particle.timeLeft;
    destination.frequency = particle.frequency;
    destination.weight = particle.weight;
    destination.initialWeight = particle.initialWeight;
    destination.rngKey = particle.rngKey;
    destination.rngCounter = particle.rngCounter;
    destination.radiationState.flags = particle.radiationFlags;
    destination.radiationState.pendingFlux = PointT(cold.pendingFlux.x, cold.pendingFlux.y, cold.pendingFlux.z);
    destination.radiationState.bypassCellID = cold.bypassCellID;
    destination.compressionClock = cold.compressionClock;
    destination.splitFactor = cold.splitFactor;
#ifdef MONTECARLO_POLARIZATION
    destination.radiationState.pendingMeanScatterings = cold.pendingMeanScatterings;
    destination.stokesQ = cold.stokesQ;
    destination.stokesU = cold.stokesU;
    destination.polarizationBasis = PointT(cold.polarizationBasis.x, cold.polarizationBasis.y, cold.polarizationBasis.z);
    destination.polarizationInitialized = cold.polarizationInitialized;
#endif
    destination.steps = particle.steps;
    destination.birthGroup = cold.birthGroup;
    destination.provenance0 = cold.provenance0;
    destination.provenance1 = cold.provenance1;
}

template<typename PointT>
void PackParticle(
    const Particle<PointT> &source,
    WaveParticle &particle,
    WaveParticleCold &cold)
{
    PackParticle(
        static_cast<const ParticleTransportData<PointT> &>(source),
        particle, cold);
#ifdef STORM_WITH_MPI
    cold.rank = source.rank;
#endif
}

template<typename PointT>
void UnpackParticle(
    const WaveParticle &particle,
    const WaveParticleCold &cold,
    Particle<PointT> &destination)
{
    UnpackParticle(
        particle, cold,
        static_cast<ParticleTransportData<PointT> &>(destination));
#ifdef STORM_WITH_MPI
    destination.rank = cold.rank;
#endif
}

} // namespace wave
} // namespace STORM

#endif // STORM_WAVE_DEVICE_PARTICLE_HPP
