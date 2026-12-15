#ifndef STORM_WAVE_WAVE_COMB_HPP
#define STORM_WAVE_WAVE_COMB_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

#ifdef STORM_WITH_MPI
#include <mpi.h>
#endif

#include "../population/CombCore.hpp"
#include "../types.hpp"
#include "WaveTransport.hpp"

namespace STORM
{
namespace wave
{

//! \brief What Comb population control needs to act on the wave transport's census pool
struct WavePopulationContext
{
    WaveTransport *transport = nullptr;
    std::size_t cellCount = 0;
    std::uint64_t activationEpoch = 0;
    rank_t rank = 0;
#ifdef STORM_WITH_MPI
    MPI_Comm communicator = MPI_COMM_NULL;
#else
    int communicator = 0;
#endif
    comb::Parameters parameters{};
};

/*! \brief Combs the census pool where it is: each cell's packets are shuffled with the cell's seed (on the host).
    Every rank must call it (it reduces over the communicator). */
void ActivateCombOnWaveCensus(WavePopulationContext &context);

} // namespace wave
} // namespace STORM

#endif // STORM_WAVE_WAVE_COMB_HPP
