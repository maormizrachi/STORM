#ifndef STORM_RADIATION_IMC_RNG_HPP
#define STORM_RADIATION_IMC_RNG_HPP

#include <cstdint>
#include <random>
#ifdef STORM_WITH_MPI
#include <mpi.h>
#endif

namespace STORM::radiation_imc_detail {

/// Random streams and reusable sampler scratch storage for IMC phases.
template<typename PositionDecompositionT>
struct IMCRNG
{
    explicit IMCRNG(std::uint64_t seed) : rng_(seed), dist_(0.0, 1.0)
    {}

    std::mt19937_64 rng_;
    std::uniform_real_distribution<double> dist_;
    std::uint64_t particleRngSeed_ = 42;
    std::uint64_t sourceRngStreamCounter_ = 0;
    // Source plans built so far; every rank builds one per emission.
    std::uint64_t sourceEmissionCall_ = 0;
    std::uint64_t creationRank_ = 0;
    bool creationRankCached_ = false;
    PositionDecompositionT scratchDecomposition_;

    //! \brief The rank the particles created here are keyed by (queried once: it cannot change)
    std::uint64_t CreationRank()
    {
        if(!creationRankCached_)
        {
#ifdef STORM_WITH_MPI
            int rank = 0;
            MPI_Comm_rank(MPI_COMM_WORLD, &rank);
            creationRank_ = static_cast<std::uint64_t>(rank);
#endif
            creationRankCached_ = true;
        }
        return creationRank_;
    }
};

} // namespace STORM::radiation_imc_detail

#endif // STORM_RADIATION_IMC_RNG_HPP
