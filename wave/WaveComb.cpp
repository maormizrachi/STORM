#include "WaveComb.hpp"

#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "VOLT/VOLT.hpp"

#include STORM_POINT_HEADER

#include "../utils/CounterRNG.hpp"

namespace STORM
{
namespace wave
{
namespace
{
// Writes a cell's comb survivors from its first output slot on
template<typename PointT>
struct WaveCombEmitter
{
    const Particle<PointT> *censusPackets = nullptr;
    Particle<PointT> *outputPackets = nullptr;
    std::size_t *outputIndex = nullptr;
    std::uint64_t binRngKey = 0;

    VOLT_INLINE_FUNCTION
    void operator()(const std::size_t sourceIndex, const double weight, const double initialWeight,
                    const std::size_t cellIndex, const bool resetIdentity) const
    {
        Particle<PointT> particle = this->censusPackets[sourceIndex];
        particle.weight = weight;
        particle.initialWeight = initialWeight;
        particle.cellIndex = static_cast<cell_index_t>(cellIndex);
        particle.timeLeft = 0.0;
        particle.steps = 0;
        if(resetIdentity)
        {
            comb::RekeyClone(particle, this->binRngKey, *this->outputIndex);
            particle.id = std::numeric_limits<particle_id_t>::max();
#ifdef STORM_WITH_MPI
            particle.rank = std::numeric_limits<rank_t>::max();
#endif
        }
        this->outputPackets[(*this->outputIndex)++] = particle;
    }
};

/*! Sums each cell's weight and applies the seeded Fisher-Yates shuffle to its packets, on the host's threads: on the
    device a cell gets one thread, which is slow for the busiest cells. */
void ShuffleCells(const std::size_t cellCount, const VOLT::vector<std::size_t> &offsets,
                  VOLT::vector<std::size_t> &binnedIndices, const VOLT::vector<double> &binnedWeights,
                  const VOLT::vector<std::uint64_t> &binKeys, VOLT::vector<double> &cellWeights)
{
    VOLT::HostParallelFor("storm.transport.comb", cellCount, [&](std::size_t cell) {
        const std::size_t begin = offsets[cell];
        const std::size_t count = offsets[cell + 1] - begin;
        double weight = 0.0;
        for(std::size_t i = begin; i < begin + count; ++i)
            weight += binnedWeights[i];
        cellWeights[cell] = weight;
        comb::FisherYatesShuffle(binnedIndices.data() + begin, count, binKeys[cell]);
    }, true, VOLT::Sched::Dynamic);
}
} // namespace

template<typename PointT>
void ActivateCombOnWaveCensus(WavePopulationContext<PointT> &context)
{
    VOLT::Region region("storm/comb");
    if(context.transport == nullptr)
        throw std::logic_error("Wave population control context has no transport");
    WaveTransport<PointT> &transport = *context.transport;
    const std::size_t censusCount = transport.PendingCensusCount();

    // Ranks with an empty census must still reach the reductions below: no early exit
    const comb::Parameters &parameters = context.parameters;
    const std::size_t cellCount = context.cellCount;
    const std::uint64_t activationEpoch = context.activationEpoch;

    VOLT::Stage stage("storm.transport");
    const VOLT::Span<const Particle<PointT>> census = stage.Read(transport.PendingCensusPackets());

    // Each cell's packets (counting is order-free), and where the cell's packets go: the counts become offsets, the
    // last element the total
    VOLT::vector<std::size_t> cellOffsets(cellCount + 1, 0);
    {
        const VOLT::Span<std::size_t> counts = stage.Write(cellOffsets);
        stage.For(censusCount, VOLT_LAMBDA(std::size_t i) {
            const std::size_t cell = static_cast<std::size_t>(census[i].cellIndex);
            if(cell < cellCount and census[i].weight > 0.0)
                VOLT::AtomicAdd(&counts[cell], std::size_t(1));
        });
    }
    const std::size_t binned = stage.ExclusiveScan(cellOffsets);
    VOLT::vector<std::size_t> binnedIndices(binned, VOLT::uninitialized);
    VOLT::vector<double> binnedWeights(binned, VOLT::uninitialized);
    {
        VOLT::vector<std::size_t> cursor(cellCount, VOLT::uninitialized);
        const VOLT::Span<const std::size_t> offsets = stage.Read(cellOffsets);
        const VOLT::Span<std::size_t> next = stage.Write(cursor);
        stage.For(cellCount, VOLT_LAMBDA(std::size_t cell) { next[cell] = offsets[cell]; });
        const VOLT::Span<std::size_t> indices = stage.Write(binnedIndices);
        const VOLT::Span<double> weights = stage.Write(binnedWeights);
        stage.For(censusCount, VOLT_LAMBDA(std::size_t i) {
            const std::size_t cell = static_cast<std::size_t>(census[i].cellIndex);
            const double weight = census[i].weight;
            if(cell >= cellCount or weight <= 0.0)
                return;
            const std::size_t writeIndex = VOLT::AtomicFetchAdd(&next[cell], std::size_t(1));
            indices[writeIndex] = i;
            weights[writeIndex] = weight;
        });
    }

    // The cells' order, weights and comb parameters, on the host
    VOLT::vector<std::uint64_t> binKeys(cellCount, VOLT::uninitialized);
    VOLT::vector<double> cellWeights(cellCount, VOLT::uninitialized);
    for(std::size_t cell = 0; cell < cellCount; ++cell)
        binKeys[cell] = comb::MakeBinRngKey(activationEpoch, context.rank, cell);
    ShuffleCells(cellCount, cellOffsets, binnedIndices, binnedWeights, binKeys, cellWeights);
    double localTotalWeight = 0.0;
    for(const double weight : std::as_const(cellWeights))
        localTotalWeight += weight;

    std::size_t globalCellCount = cellCount;
    double globalTotalWeight = localTotalWeight;
#ifdef STORM_WITH_MPI
    int mpiInitialized = 0;
    MPI_Initialized(&mpiInitialized);
    if(mpiInitialized && context.communicator != MPI_COMM_NULL)
    {
        MPI_Allreduce(MPI_IN_PLACE, &globalCellCount, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, context.communicator);
        MPI_Allreduce(MPI_IN_PLACE, &globalTotalWeight, 1, MPI_DOUBLE, MPI_SUM, context.communicator);
    }
#endif
    if(globalTotalWeight <= 0.0)
    {
        transport.ClearPendingCensus();
        return;
    }

    const std::size_t globalBudget = comb::GlobalBudget(globalCellCount, parameters);
    VOLT::vector<std::size_t> targets(cellCount, VOLT::uninitialized);
    VOLT::vector<double> combOffsets(cellCount, VOLT::uninitialized);
    {
        const VOLT::vector<double> &weights = cellWeights;
        const VOLT::vector<std::uint64_t> &keys = binKeys;
        for(std::size_t cell = 0; cell < cellCount; ++cell)
        {
            targets[cell] = comb::TargetParticleCount(weights[cell], globalTotalWeight, globalBudget, parameters.Nmin,
                                                      parameters.Nfloor, parameters.Nmax);
            combOffsets[cell] = CounterRNG::unitOpen(keys[cell], 0);
        }
    }

    // Each cell's survivors: counted, then written from the cell's first output slot
    VOLT::vector<double> particleWeights(censusCount, VOLT::uninitialized);
    VOLT::vector<std::size_t> outputOffsets(cellCount + 1, 0);
    const VOLT::Span<const std::size_t> offsets = stage.Read(cellOffsets);
    const VOLT::Span<const std::size_t> indices = stage.Read(binnedIndices);
    const VOLT::Span<const double> weights = stage.Read(cellWeights);
    const VOLT::Span<const std::size_t> target = stage.Read(targets);
    const VOLT::Span<const double> combOffset = stage.Read(combOffsets);
    const VOLT::Span<const std::uint64_t> keys = stage.Read(binKeys);
    {
        const VOLT::Span<double> gathered = stage.Write(particleWeights);
        stage.For(censusCount, VOLT_LAMBDA(std::size_t i) { gathered[i] = census[i].weight; });
        const VOLT::Span<const double> packetWeights = gathered;
        const VOLT::Span<std::size_t> counts = stage.Write(outputOffsets);
        stage.For(cellCount, VOLT_LAMBDA(std::size_t cell) {
            counts[cell] = comb::CountBin(packetWeights.data(), indices.data() + offsets[cell],
                                          offsets[cell + 1] - offsets[cell], weights[cell], target[cell],
                                          combOffset[cell]);
        });
    }
    const std::size_t outputCount = stage.ExclusiveScan(outputOffsets);

    VOLT::vector<Particle<PointT>> outputPackets(outputCount, VOLT::uninitialized);
    {
        const VOLT::Span<const double> packetWeights = stage.Read(particleWeights);
        const VOLT::Span<const std::size_t> firstOutput = stage.Read(outputOffsets);
        Particle<PointT> *packetsOut = stage.Write(outputPackets).data();
        stage.For(cellCount, VOLT_LAMBDA(std::size_t cell) {
            std::size_t outputIndex = firstOutput[cell];
            const WaveCombEmitter<PointT> emitter{census.data(), packetsOut, &outputIndex, keys[cell]};
            comb::EmitBin(indices.data() + offsets[cell], packetWeights.data(), offsets[cell + 1] - offsets[cell],
                          weights[cell], target[cell], cell, combOffset[cell], emitter);
        });
    }
    stage.Fence();
    transport.ReplacePendingCensus(std::move(outputPackets), outputCount);
}

// The build's point type (see storm_add_wave_library)
template void ActivateCombOnWaveCensus(WavePopulationContext<STORM_POINT_TYPE> &);

} // namespace wave
} // namespace STORM
