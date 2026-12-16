#ifndef STORM_MONTE_CARLO_CONFIG_HPP
#define STORM_MONTE_CARLO_CONFIG_HPP

#include <cstddef>
#include <algorithm>
#include <cmath>
#include <iostream>

namespace STORM {

constexpr double MONTECARLO_EPSILON = 1e-8;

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
    // Bound one local compute slice so the host returns regularly to MPI/RMA
    // progress: the particles of a host batch, and the packets per host thread
    // of a wave transport's wave.
    size_t localTransportBatchSize    = 4096;
    // Generation batching: when positive, a physics that supports it
    // (setGenerationBatchSink) generates a step's particles in batches of
    // about this many per rank, each transported to completion before the
    // next is generated. 0 generates and transports everything at once.
    size_t maxGeneratedParticlesPerRank = 0;
    // RDMA engine over OFI: each rank's queues (the particles its peers send it) in GPU memory, so that RDMA writes
    // them GPU to GPU. On by default when STORM is built for GPUs; other backends keep them in host memory.
#ifdef EASYRMA_WITH_GPU
    bool rdmaDeviceQueues             = true;
#else
    bool rdmaDeviceQueues             = false;
#endif
    // Events per particle per device wave (on the host a packet runs until it
    // leaves the wave). A wavefront retires only when its slowest lane stops,
    // so a long cap makes thin lanes idle behind thick ones; 64 bounds that
    // tail and beat 4096 by ~1.7x on CrookedPipe.
    size_t waveMaxInnerSteps           = 64;
    // The resident pool of the wave transport is reserved once per step, with this headroom over the rank's estimated
    // peak, so that it does not grow during the step (0: it grows when needed)
    double wavePoolHeadroomFactor = 1.25;
    double bufferReallocationFactor   = 1.5;
    size_t minimalBuffSize            = 50;
    double bufferShrinkFactor         = 0.5;
    double bufferShrinkNeighborFactor = 0.5;
    double shrinkPercent              = 0.25;
};

} // namespace STORM

#endif // STORM_MONTE_CARLO_CONFIG_HPP
