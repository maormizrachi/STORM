#ifndef STORM_WAVE_WAVE_TRANSPORT_HPP
#define STORM_WAVE_WAVE_TRANSPORT_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include "VOLT/Host.hpp"
#include "GreyIMCKernel.hpp"

namespace STORM
{
namespace wave
{

//! \brief Whether a physics transports on the wave (UsesWaveTransport, GetWaveTransportViews)
template<typename PhysicsT, typename = void>
struct HasWaveTransport : std::false_type
{};

template<typename PhysicsT>
struct HasWaveTransport<PhysicsT, std::void_t<
    decltype(std::declval<const PhysicsT &>().UsesWaveTransport()),
    decltype(std::declval<const PhysicsT &>().GetWaveTransportViews())>>
    : std::true_type
{};

template<typename PhysicsT, typename = void>
struct HasWaveCensusPostStep : std::false_type
{};

template<typename PhysicsT>
struct HasWaveCensusPostStep<PhysicsT, std::void_t<
    decltype(std::declval<const PhysicsT &>().SupportsWaveCensusPostStep())>>
    : std::true_type
{};

//! \brief A packet that left the wave, and why
template<typename PointT>
struct CompletedTransport
{
    Particle<PointT> particle;
    TransportResult result;
};

/*! \brief Where a packet that steps into a ghost cell goes: the rank that owns the cell (an index into the routes'
    ranks), the cell's index there, and the ghost's mesh point, which the packet is nudged toward (as the host does) */
template<typename PointT>
struct GhostRoute
{
    static constexpr std::uint32_t none = ~std::uint32_t(0); // no route: the host decides (a boundary, a periodic image)
    std::uint32_t neighbor = none;
    cell_index_t cellIndex = 0;
    PointT meshPoint{};
};

//! \brief Where a rebalance moved a cell: the rank that owns it now and its index there
struct CellDestination
{
    rank_t rank = 0;
    cell_index_t cellIndex = 0;
};

//! \brief The packets the last wave routed to other ranks, grouped by destination: those for the routes' rank k are
//! [offsets[k], offsets[k + 1]) of the outbox
struct OutboundBatch
{
    std::vector<std::size_t> offsets;
    std::size_t assignedIDs = 0; // the ids given to packets without one, from the firstID given
};

//! \brief Completed packets on the host, borrowed until the next call to the wave transport
template<typename PointT>
using CompletedTransportSpan = VOLT::Span<const CompletedTransport<PointT>>;

//! \brief The census packets on the host, borrowed until the next call to the wave transport
template<typename PointT>
struct CensusSpan
{
    VOLT::Span<const Particle<PointT>> packets;
    std::size_t size() const { return this->packets.size(); }
    bool empty() const { return this->packets.size() == 0; }
};

template<typename PointT>
struct CompletedBatch
{
    CompletedTransportSpan<PointT> terminals;
    CompletedTransportSpan<PointT> fallbacks;
    CompletedTransportSpan<PointT> remotes;
    CensusSpan<PointT> census;
    double packSeconds = 0.0;
    double deviceSeconds = 0.0;
    double copyBackSeconds = 0.0;
    std::size_t launchCount = 0;
    std::size_t physicsSteps = 0;
    std::size_t launchedParticles = 0;
    std::size_t censusCount = 0;
    std::size_t censusSteps = 0;
    std::size_t removedCount = 0; // removed packets (absorbed, escaped, rouletted) are only counted, not copied back
    std::size_t removedSteps = 0;
    std::size_t escapedCount = 0; // of the removed: those that left the domain through an Absorbing face
    std::size_t createdParticles = 0;
};

/*! \brief A wave's counts, added to atomically by every packet; each on its own cache line, so that counts bumped
    together (census and censusSteps) do not contend */
struct WaveCounters
{
    alignas(64) std::size_t terminal = 0;
    alignas(64) std::size_t fallback = 0;
    alignas(64) std::size_t remote = 0;
    alignas(64) std::size_t survivor = 0;
    alignas(64) std::size_t census = 0;
    alignas(64) std::size_t physicsSteps = 0;
    alignas(64) std::size_t censusSteps = 0;
    alignas(64) std::size_t removed = 0;
    alignas(64) std::size_t removedSteps = 0;
    alignas(64) std::size_t escaped = 0;
    alignas(64) std::size_t routed = 0;
    alignas(64) std::size_t appended = 0;
    alignas(64) std::size_t overflow = 0;
};
static_assert(std::is_trivially_copyable<WaveCounters>::value, "WaveCounters must be safe for device-host copies");

struct WaveTransportMetrics
{
    std::size_t h2dBytes = 0;
    std::size_t d2hBytes = 0;
    std::size_t eliminatedHostCopyBytes = 0;
    std::size_t reallocationCount = 0;
    std::size_t synchronizationCount = 0;
    std::size_t terminalCount = 0;
    std::size_t fallbackCount = 0;
    std::size_t remoteCount = 0;
    std::size_t censusCopyCount = 0;
    std::size_t splitCreatedCount = 0;
    std::size_t maxIngestCount = 0;
    std::size_t maxActiveCount = 0;
};

/*! \brief Transports a resident pool of packets in waves, where the VOLT feature storm.transport runs (serially, on
    the host's threads or on the device). On the device a wave advances up to maximumWaveParticles packets by up to
    maximumInnerSteps events each; on the host a wave is a batch of hostWaveParticles packets per thread, each
    advanced until it leaves the wave, so that the host returns to MPI progress after every batch. Survivors stay in
    the pool; census packets wait in the census pool (for Comb); packets that end, fall back to the host or hop to
    another rank come back to the host after every wave. */
template<typename PointT>
class WaveTransport
{
public:
    WaveTransport(std::size_t maximumInnerSteps, std::size_t hostWaveParticles);

    void Reset();
    //! \brief Resets, and frees the pools and the wave buffers (the next step allocates them again)
    void Release();
    void ResetStepMetrics();
    //! \brief Adds each cell's transport events (counted on the host's threads) to the load balancer's weights
    void AddCellSteps(std::vector<std::size_t> &counts);
    //! \brief Lets host threads tally into private copies (FlushEnergyTallies adds them up)
    void EnablePrivateEnergyTallies() { this->privateEnergyTallies_ = true; }
    void FlushEnergyTallies();

    std::size_t ActiveCount() const { return this->activeCount_; }
    std::size_t PendingCensusCount() const { return this->pendingCensusCount_; }
    VOLT::vector<Particle<PointT>> &PendingCensusPackets() { return this->censusPackets_; }
    void ClearPendingCensus() { this->pendingCensusCount_ = 0; }
    //! \brief Replaces the census pool (Comb's survivors)
    void ReplacePendingCensus(VOLT::vector<Particle<PointT>> &&packets, std::size_t count);
    bool Busy() const { return this->activeCount_ > 0; }
    const WaveTransportMetrics &Metrics() const { return this->metrics_; }

    //! \brief Sizes the buffers to this step's estimate once per step (growing or releasing), so that ingests during transport do not grow them
    void ReservePoolCapacity(std::size_t activeCapacity, std::size_t hostIngestCapacity);
    //! \brief Makes the census pool the active pool of the next step, and the emptied active pool the census pool
    void PromotePendingCensus(dt_t fullDt);
    CompletedBatch<PointT> SnapshotPendingCensus();
    //! \brief Gives the census packets without an identity (split copies) consecutive ids from firstID
    std::size_t AssignPendingCensusIdentities(rank_t rank, particle_id_t firstID);
    void CopyPendingCensusCellCounts(std::size_t cellCount, std::vector<std::size_t> &counts);
    /*! \brief Moves the census pool through a rebalance: the packets of cell c (numbered as before it) go to
        destinations[c]. Those that stay here get their cell's new index; the others leave the census as active packets
        of a step of fullDt, routed to their cell's rank with its index there (GroupOutbound sends them). Call after
        SetGhostRoutes: their ranks join its ranks. */
    void RemapPendingCensus(const std::vector<CellDestination> &destinations, rank_t rank, dt_t fullDt);

    //! \brief Adds host particles to the active pool
    void Ingest(const std::vector<Particle<PointT>> &arrivals);
    //! \brief Adds the particles of an RDMA queue to the active pool, read where they are (GPU memory when the transport runs there);
    //! they are copied when it returns, so the queue may reuse their slots
    void IngestQueued(const Particle<PointT> *queued, std::size_t count);

    //! \brief Reserves `incoming` active slots that a loop fills (source emission); returns the first
    std::size_t AllocateActiveSlots(std::size_t incoming);
    VOLT::vector<Particle<PointT>> &ActivePackets() { return this->packets_; }

    //! \brief Advances one wave of the active packets; the packets that left it come back in the result
    CompletedBatch<PointT> AdvanceWave(const GreyIMCViews<PointT> &views);

    /*! \brief Routes the packets that step into ghost cells where the loops run: routes[g] is the route of the ghost
        cell cellCount + g, to ranks[routes[g].neighbor]. Without routes (the default) they come back to the host. */
    void SetGhostRoutes(const std::vector<GhostRoute<PointT>> &routes, std::vector<rank_t> ranks);
    const std::vector<rank_t> &RouteRanks() const { return this->routeRanks_; }
    //! \brief The packets the last wave routed to other ranks
    std::size_t RoutedCount() const { return this->routedCount_; }
    /*! \brief Writes the last wave's routed packets into outbox (memory of at least RoutedCount() packets where the
        loops run), grouped by destination; those without an id get rank and ids from firstID. They are written when
        it returns. */
    OutboundBatch GroupOutbound(rank_t rank, particle_id_t firstID, Particle<PointT> *outbox);
    CompletedBatch<PointT> FlushPendingCensus();

private:
    //! \brief The packets one wave launches at most
    std::size_t LaunchLimit() const;
    void ReserveForIngest(std::size_t incoming);
    void ReserveForWave(std::size_t launchCount);
    //! \brief Grows a buffer to at least `required`
    template<typename T>
    void GrowTo(VOLT::vector<T> &values, std::size_t required)
    {
        if(values.size() < required)
        {
            values.resize(required, VOLT::uninitialized);
            ++this->metrics_.reallocationCount;
        }
    }
    //! \brief Grows a buffer to at least `required`, with a quarter more: a growing population does not grow it each wave
    template<typename T>
    void EnsureCapacity(VOLT::vector<T> &values, std::size_t required)
    {
        if(values.size() < required)
            this->GrowTo(values, required + required / 4);
    }
    //! \brief Frees most of a buffer more than twice as large as `needed`; its first `needed` elements are kept
    template<typename T>
    static void ReleaseExcess(VOLT::vector<T> &values, std::size_t needed)
    {
        if(values.capacity() > 2 * needed)
        {
            values.resize(std::min(values.size(), needed), VOLT::uninitialized);
            values.shrink_to_fit();
        }
    }
    template<typename T>
    static void Free(VOLT::vector<T> &values)
    {
        values.clear();
        values.shrink_to_fit();
    }
    //! \brief For a buffer the next stage fills anew: keeps its size, and its elements become undefined (not uploaded)
    template<typename T>
    static void DiscardElements(VOLT::vector<T> &values)
    {
        const std::size_t size = values.size();
        values.clear();
        values.resize(size, VOLT::uninitialized);
    }
    CompletedTransportSpan<PointT> CopyToHost(VOLT::vector<CompletedTransport<PointT>> &transports, std::size_t count);
    void CopyCensusToHost(CompletedBatch<PointT> &completed, bool clear);

public:
    // The loops (public: nvcc needs to name the function around a device lambda)
    void LaunchTransport(const GreyIMCViews<PointT> &views, std::size_t launchCount);
    std::size_t CompactSurvivors(std::size_t launchCount);
    void HarvestWaveCensus(std::size_t censusOffset, std::size_t censusCount, std::size_t launchCount);
    void ExpandInterfaceSplits(std::size_t totalSurvivors, std::size_t primarySurvivors);
    void RefillPool(std::size_t launchCount, std::size_t totalSurvivors, std::size_t previousActiveCount);
    void ScatterOutbound(rank_t rank, particle_id_t firstID, Particle<PointT> *outbox);

private:
    static constexpr std::size_t maximumIngestChunk = std::size_t(1) << 20;
    // The packets one device wave launches at most, so that its event buffers stay a few GiB. The others wait in the
    // pool behind the wave's survivors.
    static constexpr std::size_t maximumWaveParticles = std::size_t(4) << 20;
    std::size_t maximumInnerSteps_;
    std::size_t hostWaveParticles_;
    bool privateEnergyTallies_ = false;
    std::size_t activeCount_ = 0;
    std::size_t pendingCensusCount_ = 0;
    // The active pool [0, activeCount_), and a launch's worth of room where a wave writes its survivors (and, from the
    // end, its census) before they go back to the pool or to the census pool
    VOLT::vector<Particle<PointT>> packets_, nextPackets_;
    // Per launched packet: 1 if it survives (then where it goes, after the scan), and its extra interface splits
    VOLT::vector<std::size_t> survivorOffsets_, survivorSplitCounts_, compactedSplitCounts_;
    // Packets that left the wave, copied back to the host
    VOLT::vector<CompletedTransport<PointT>> completedTransports_{VOLT::Memory::Pinned};
    VOLT::vector<CompletedTransport<PointT>> fallbackTransports_{VOLT::Memory::Pinned};
    VOLT::vector<CompletedTransport<PointT>> remoteTransports_{VOLT::Memory::Pinned};
    // The census pool [0, pendingCensusCount_), kept where the loops run until Comb or the end of the step. It trades
    // places with the active pool at the start of a step, so both use the same memory.
    VOLT::vector<Particle<PointT>> censusPackets_;
    VOLT::vector<std::size_t> scratch_;
    // Host arrivals, staged in pinned memory on their way to the pool
    VOLT::vector<Particle<PointT>> arrivals_{VOLT::Memory::Pinned};
    VOLT::vector<WaveCounters> counters_ = VOLT::vector<WaveCounters>(1, VOLT::Memory::Pinned);
    // Routing to other ranks: the ghosts' routes and their ranks; a wave's routed packets with their route's rank index,
    // and the count per rank (then where its packets start in the outbox)
    VOLT::vector<GhostRoute<PointT>> routes_;
    std::vector<rank_t> routeRanks_;
    VOLT::vector<Particle<PointT>> routed_;
    VOLT::vector<std::uint32_t> routedNeighbor_;
    VOLT::vector<std::size_t> routeOffsets_, routeCursors_, assignedIDs_;
    std::size_t routedCount_ = 0;
    // On the host's threads: per-thread energy tallies and event counts per cell (thread-major)
    std::vector<GreyIMCViews<PointT>> threadViews_;
    VOLT::vector<double> threadMaterial_;
    VOLT::vector<double> threadRadiation_;
    double *privateMaterialTarget_ = nullptr;
    double *privateRadiationTarget_ = nullptr;
    VOLT::vector<std::size_t> cellSteps_;
    std::size_t cellStepCells_ = 0;
    WaveTransportMetrics metrics_;
};

} // namespace wave
} // namespace STORM

#endif // STORM_WAVE_WAVE_TRANSPORT_HPP
