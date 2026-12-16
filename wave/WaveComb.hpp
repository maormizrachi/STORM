#ifndef STORM_WAVE_WAVE_COMB_HPP
#define STORM_WAVE_WAVE_COMB_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

#ifdef STORM_WITH_MPI
#include <mpi.h>
#else
using MPI_Comm = int;
#endif

#include "../population/CombCore.hpp"
#include "../types.hpp"
#include "WaveTransport.hpp"

namespace STORM
{
namespace wave
{

//! \brief What Comb population control needs to act on the wave transport's census pool
template<typename PointT>
struct WavePopulationContext
{
    WaveTransport<PointT> *transport = nullptr;
    std::size_t cellCount = 0;
    std::uint64_t activationEpoch = 0;
    rank_t rank = 0;
    MPI_Comm communicator = 0;
    comb::Parameters parameters{};
};

/*! \brief Combs the census pool where it is: each cell's packets are shuffled with the cell's seed (on the host).
    Every rank must call it (it reduces over the communicator). */
template<typename PointT>
void ActivateCombOnWaveCensus(WavePopulationContext<PointT> &context);

} // namespace wave
} // namespace STORM

#endif // STORM_WAVE_WAVE_COMB_HPP
