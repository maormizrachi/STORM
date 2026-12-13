#ifndef STORM_MONTE_CARLO_CONFIG_HPP
#define STORM_MONTE_CARLO_CONFIG_HPP

#include <cstddef>
#include <algorithm>
#include <cmath>
#include <iostream>

namespace STORM {

constexpr double MONTECARLO_EPSILON = 1e-8;

enum class MonteCarloTransferDiagnosticsLevel
{
    Off,
    StepSummary,
    StepSummaryAndHistograms
};

struct MonteCarloConfig
{
private:
    static constexpr size_t shrinkBuffersCycleMin = 50;
    static constexpr size_t defaultSendBufferMinSize = 1024;
public:
    size_t initialBufferSize          = 5000;
    size_t shrinkBuffersCycle         = shrinkBuffersCycleMin;
    size_t sendBufferMinSize          = defaultSendBufferMinSize;
    size_t amountProgressMinCycles    = 16;
    size_t asyncReallocationProgressMinCycles = 16;
    size_t asyncReallocationSendPollMinCycles = 8;
    size_t asyncReallocationIncomingPollActiveCycles = 8;
    size_t asyncReallocationIncomingPollIdleCycles = 8;
    size_t asyncReallocationMaxIncomingRequestsPerPoll = 4;
    size_t activeRankScanChunk        = 64;
    // Bound one local compute slice so the host returns regularly to MPI/RMA
    // progress: the particles of a host batch, and the packets per host thread
    // of a wave transport's wave.
    size_t localTransportBatchSize    = 4096;
    // Generation batching: when positive, a physics that supports it
    // (setGenerationBatchSink) generates a step's particles in batches of
    // about this many per rank, each transported to completion before the
    // next is generated. 0 generates and transports everything at once.
    size_t maxGeneratedParticlesPerRank = 0;
    // Fixed allocations during transport; growth and shrinking happen only
    // after the previous step has completed on every rank.
    bool rdmaFixedStepQueues          = false;
    size_t rdmaFixedQueueMaxSize      = 65536;
    bool fairReceiveScheduling       = false;
    size_t localTransportEventBudget  = 65536;
    // Maximum residence time of a partial outgoing batch (0 disables).
    size_t sendBufferMaxAgeMicroseconds = 0;
    // Events per particle per device wave (on the host a packet runs until it
    // leaves the wave). A wavefront retires only when its slowest lane stops,
    // so a long cap makes thin lanes idle behind thick ones; 64 bounds that
    // tail and beat 4096 by ~1.7x on CrookedPipe.
    size_t waveMaxInnerSteps           = 64;
    // Pre-reserve the resident device pool once per step using this headroom
    // over the estimated peak active population on the rank. Mid-step
    // Kokkos::resize bursts are avoided when GPU memory is plentiful. 0 keeps
    // legacy incremental growth.
    double wavePoolHeadroomFactor = 1.25;
    // Optional floor on reserved device slots (0 = estimate only).
    size_t wavePoolMinCapacity = 0;
    // Pinned-host ingest staging capacity. 0 picks
    // max(262144, localTransportBatchSize).
    size_t waveIngestCapacity = 0;
    size_t transferDiagnosticsEveryNSteps = 1;
    double bufferReallocationFactor   = 1.5;
    size_t minimalBuffSize            = 50;
    double bufferShrinkFactor         = 0.5;
    double bufferShrinkNeighborFactor = 0.5;
    double shrinkPercent              = 0.25;
    bool retireStaleHandlers          = true;
    MonteCarloTransferDiagnosticsLevel transferDiagnosticsLevel = MonteCarloTransferDiagnosticsLevel::StepSummary;
};

} // namespace STORM

#endif // STORM_MONTE_CARLO_CONFIG_HPP
