#ifndef STORM_PARTICLE_HPP
#define STORM_PARTICLE_HPP

#include <sstream>
#include <vector>
#include <limits>
#include <type_traits>
#include "VOLT/Macros.hpp"
#ifdef STORM_WITH_MPI
    #include <mpi.h>
    #include <functional>
    #include <mpi_utils/mpi_commands.hpp>
    #include <mpi_utils/serialize/Serializer.hpp>
#endif // STORM_WITH_MPI
#include "../StormError.hpp"
#include "ParticleStatus.hpp"
#include "../elementary/PointOps.hpp"
#include "RadiationTransportState.hpp"
#include "../types.hpp"

#define EPSILON 1e-12

namespace STORM {

using namespace STORM::fallback;

using dt_t = double;

#ifdef STORM_WITH_TRACING_HISTORY

template<typename T>
struct ParticleHistory
{
    cell_index_t cellIndex = 0;
    std::int32_t rank = -1;
    std::int32_t operation = 0;
    particle_step_t step = 0;
    std::uint8_t reflected = 0;
    T location = T();
    T velocity = T();
    T preReflectLocation = T();
    T preReflectVelocity = T();
};
#endif // STORM_WITH_TRACING_HISTORY

/*! \brief A Monte Carlo packet: one flat struct. It is trivially copyable, so ranks exchange it, and STORM copies it
    (between host and GPU memory too), as raw bytes. */
template<typename T>
struct Particle
{
    static_assert(std::is_trivially_copyable_v<T>, "a particle's point type must be a plain struct (trivially copyable)");

    // ---- Identity and physics ----
    particle_id_t id = std::numeric_limits<particle_id_t>::max();
    cell_id_t cellID = std::numeric_limits<cell_id_t>::max();
    cell_id_t sourceCellID = std::numeric_limits<cell_id_t>::max();
    T location = T(std::numeric_limits<typename T::coord_type>::max());
    T velocity = T(std::numeric_limits<typename T::coord_type>::max());
    cell_index_t cellIndex = std::numeric_limits<cell_index_t>::max();
    dt_t timeLeft = std::numeric_limits<dt_t>::max();
    double frequency = std::numeric_limits<double>::max();
    double weight = 0.0;
    double initialWeight = 0.0;
    std::uint64_t rngKey = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t rngCounter = 0;
    RadiationTransportState<T> radiationState{};
#ifdef MONTECARLO_POLARIZATION
    double stokesQ = 0.0;
    double stokesU = 0.0;
    T polarizationBasis = T();
    std::uint8_t polarizationInitialized = 0;
#endif
    particle_step_t steps = 0;
    // Post-process packet provenance (particle/PacketProvenance.hpp): birth
    // group and two history bytes, diagnostic only. They sit in the padding
    // before splitFactor and do not change sizeof.
    std::uint8_t birthGroup = 255;
    std::uint8_t provenance0 = 0;
    std::uint8_t provenance1 = 0;
    // Product of the weight-window splits this packet descends from (1 when
    // never split). Observers multiply weight^2 by it for the adaptive
    // statistics, so the allocation sees the variance of the unsplit packet.
    float splitFactor = 1.0f;
    // Post-process compression clock: the local dynamical times this packet
    // has spent in the frozen flow, the sum of rate dt over its DDMC and IMC
    // steps with rate = max(|div v|, |v| / max(r, cell size)). DDMC stops the
    // comoving-frame compression and expansion shift once it reaches the
    // configured limit.
    // A double fills the padding after splitFactor, so it costs no memory
    // over a float and keeps tiny per-step increments.
    double compressionClock = 0.0;

    // ---- Routing between ranks ----
#ifdef STORM_WITH_MPI
    rank_t rank = -1;
#ifdef STORM_DEBUG
    cell_index_t cellIndexInPrevRank = std::numeric_limits<cell_index_t>::max();
    T previousLocation = T(std::numeric_limits<double>::max());
    cell_index_t particleTHInLastRank = std::numeric_limits<cell_index_t>::max();
    cell_index_t particleIndexInLastRank = std::numeric_limits<cell_index_t>::max();
    std::uint8_t checkedHere = 1;
    cell_index_t ghostIndex = std::numeric_limits<cell_index_t>::max();
    T newCellValue = T(std::numeric_limits<double>::max());
    rank_t nextRank = std::numeric_limits<rank_t>::max();
    rank_t sentByRank = std::numeric_limits<rank_t>::max();
    std::uint8_t removedFromRank = 0;
    particle_step_t lastSeen = 0;
    rank_t lastSeenRank = std::numeric_limits<rank_t>::max();
    rank_t lastSeenRankBuf = std::numeric_limits<rank_t>::max();
    cell_index_t lastSeenIndex = std::numeric_limits<cell_index_t>::max();
#endif
#endif
    std::uint8_t sent = 0;

    // ---- Debug history ----
    #ifdef STORM_WITH_TRACING_HISTORY
        ParticleHistory<T> tracingHistory[STORM_WITH_TRACING_HISTORY] = {};
        std::uint64_t tracingHistoryIndex = 0;
        std::uint64_t tracingHistoryCount = 0;

        inline void recordHistory(size_t cell, int rnk, int op)
        {
            ParticleHistory<T> &entry = this->tracingHistory[this->tracingHistoryIndex];
            entry.cellIndex = cell;
            entry.rank = rnk;
            entry.operation = op;
            entry.step = this->steps;
            entry.reflected = false;
            entry.location = this->location;
            entry.velocity = this->velocity;
            this->tracingHistoryIndex = (this->tracingHistoryIndex + 1) % STORM_WITH_TRACING_HISTORY;
            if(this->tracingHistoryCount < STORM_WITH_TRACING_HISTORY)
            {
                this->tracingHistoryCount++;
            }
        }

        inline void markLastHistoryReflected(const T &locBeforeReflect, const T &velBeforeReflect)
        {
            if(this->tracingHistoryCount == 0)
            {
                return;
            }
            size_t lastIdx = (this->tracingHistoryIndex + STORM_WITH_TRACING_HISTORY - 1) % STORM_WITH_TRACING_HISTORY;
            this->tracingHistory[lastIdx].reflected = true;
            this->tracingHistory[lastIdx].preReflectLocation = locBeforeReflect;
            this->tracingHistory[lastIdx].preReflectVelocity = velBeforeReflect;
        }

        inline void addTracingHistoryToError(StormError &eo) const
        {
            eo.addEntry("Tracing History Count", this->tracingHistoryCount);
            for(size_t h = 0; h < this->tracingHistoryCount; h++)
            {
                size_t idx = (this->tracingHistoryIndex - this->tracingHistoryCount + h + STORM_WITH_TRACING_HISTORY) % STORM_WITH_TRACING_HISTORY;
                const ParticleHistory<T> &hist = this->tracingHistory[idx];
                std::string prefix = "History[" + std::to_string(h) + "] ";
                eo.addEntry(prefix + "Cell", hist.cellIndex);
                eo.addEntry(prefix + "Rank", hist.rank);
                eo.addEntry(prefix + "Op", ParticleStatusToString(hist.operation));
                eo.addEntry(prefix + "Step", hist.step);
            }
        }
    #endif // STORM_WITH_TRACING_HISTORY

    VOLT_INLINE_FUNCTION
    explicit Particle(particle_id_t id_ = std::numeric_limits<particle_id_t>::max(), const T &location_ = T(std::numeric_limits<double>::max()), const T &velocity_ = T(std::numeric_limits<double>::max()), dt_t timeLeft_ = dt_t(std::numeric_limits<double>::max())):
        id(id_), location(location_), velocity(velocity_), timeLeft(timeLeft_)
    {}

    friend inline std::ostream &operator<<(std::ostream &stream, const Particle &particle)
    {
        #ifdef STORM_WITH_MPI
                stream << "Particle(ID " << particle.id << " of rank " << particle.rank << ", location " << particle.location << " in cell " << particle.cellIndex << ", velocity " << particle.velocity << ", time " << particle.timeLeft << ", steps " << particle.steps;
        #else // STORM_WITH_MPI
                stream << "Particle(ID " << particle.id << ", location " << particle.location << " in cell " << particle.cellIndex << ", velocity " << particle.velocity << ", time " << particle.timeLeft << ", steps " << particle.steps;
        #endif // STORM_WITH_MPI
#ifdef MONTECARLO_POLARIZATION
                stream << ", q " << particle.stokesQ
                       << ", u " << particle.stokesU
                       << ", polInit " << particle.polarizationInitialized;
#endif
                if(particle.radiationState.isDDMC())
                {
                    stream << ", ddmc resident=" << particle.radiationState.isResident()
                           << " comoving=" << particle.radiationState.isComoving();
                    if(particle.radiationState.hasPendingFlux())
                    {
                        stream << " pendingFlux=" << particle.radiationState.pendingFlux;
                    }
                }
                if(particle.radiationState.bypassCellID !=
                   std::numeric_limits<size_t>::max())
                {
                    stream << ", ddmcBypassCellID="
                           << particle.radiationState.bypassCellID;
                }
                return stream << ")";
    }

    inline bool operator==(const Particle &other) const
    {
        #ifdef STORM_WITH_MPI
            return this->id == other.id and this->rank == other.rank;
        #else
            return this->id == other.id;
        #endif
    }

};

template<typename T>
Particle<T> cloneParticleWithNewIdentity(const Particle<T> &source)
{
    Particle<T> clone = source;
    clone.id = std::numeric_limits<particle_id_t>::max();
    #ifdef STORM_WITH_MPI
        clone.rank = std::numeric_limits<rank_t>::max();
    #endif
    clone.rngKey = std::numeric_limits<std::uint64_t>::max();
    clone.rngCounter = 0;
    return clone;
}


} // namespace STORM

#endif // STORM_PARTICLE_HPP
