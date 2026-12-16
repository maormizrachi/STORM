#ifndef STORM_WAVE_WAVE_SOURCES_HPP
#define STORM_WAVE_WAVE_SOURCES_HPP

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include "../boundary/SurfaceSource.hpp"
#include "../radiation/source/SourceCore.hpp"
#include "../types.hpp"
#include "GreyIMCData.hpp"
#include "WaveTransport.hpp"

namespace STORM
{
namespace wave
{

//! \brief A step's source plan, and where its packets go: straight into the wave transport's active pool
template<typename PointT>
struct WaveSourceContext
{
    WaveTransport<PointT> *transport = nullptr;
    GreyIMCData<PointT> *waveData = nullptr;
    const source::Plan *plan = nullptr;
    std::uint64_t particleRngSeed = 0;
    std::uint64_t creationRank = 0;
    std::int32_t rank = 0;
    particle_id_t firstParticleId = 0;
    dt_t fullDt = 0.0;
    double speedOfLight = 0.0;
    double invClight2 = 0.0;
    std::uint8_t sampleFrequency = 0;
    std::uint8_t applyLabFrame = 0;
    std::size_t emittedCount = 0;
    // Per plan entry (energy, px, py, pz) carried by the emitted packets in the lab frame, the amount the material
    // must lose
    std::vector<double> emittedFourMomentum;
};

template<typename PhysicsT, typename PointT, typename = void>
struct HasWaveSourceGeneration : std::false_type
{};

template<typename PhysicsT, typename PointT>
struct HasWaveSourceGeneration<PhysicsT, PointT, std::void_t<
    decltype(std::declval<const PhysicsT &>().SupportsWaveSourceGeneration()),
    decltype(std::declval<PhysicsT &>().preStepWave(std::declval<WaveSourceContext<PointT> &>()))>>
    : std::true_type
{};

/*! \brief Emits the plan's packets into the transport's active pool, where storm.transport runs, and sums each plan
    entry's four-momentum */
template<typename PointT>
void EmitWaveSources(WaveSourceContext<PointT> &context);

//! \brief How a surface source's packets start: ids from firstParticleId, streams (seed, creationRank, firstStream + their
//! index), their speed, and the time they are born over
struct SurfaceEmission
{
    std::int32_t rank = 0;
    particle_id_t firstParticleId = 0;
    std::uint64_t seed = 0;
    std::uint64_t creationRank = 0;
    std::uint64_t firstStream = 0;
    double timeSpan = 0.0;
    double speed = 0.0;
};

//! \brief Emits a surface source's packets into the transport's active pool, where storm.transport runs; returns their count
template<typename PointT>
std::size_t EmitSurfaceSource(WaveTransport<PointT> &transport, const SurfaceSource<PointT> &source,
                              const SurfaceEmission &emission);

} // namespace wave
} // namespace STORM

#endif // STORM_WAVE_WAVE_SOURCES_HPP
