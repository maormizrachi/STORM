#include "WaveTransport.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>

#include "VOLT/VOLT.hpp"

#include STORM_POINT_HEADER

namespace STORM
{
namespace wave
{
namespace
{
double SecondsSince(const std::chrono::steady_clock::time_point start)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}
} // namespace

template<typename PointT>
WaveTransport<PointT>::WaveTransport(const std::size_t maximumInnerSteps, const std::size_t hostWaveParticles)
    : maximumInnerSteps_(std::max<std::size_t>(1, maximumInnerSteps)),
      hostWaveParticles_(std::max<std::size_t>(1, hostWaveParticles))
{}

template<typename PointT>
std::size_t WaveTransport<PointT>::LaunchLimit() const
{
    const VOLT::Stage stage("storm.transport");
    return stage.OnDevice() ? maximumWaveParticles : this->hostWaveParticles_ * static_cast<std::size_t>(stage.Threads());
}

template<typename PointT>
void WaveTransport<PointT>::Reset()
{
    this->ResetStepMetrics();
    this->activeCount_ = 0;
    this->pendingCensusCount_ = 0;
}

template<typename PointT>
void WaveTransport<PointT>::Release()
{
    this->Reset();
    Free(this->packets_);
    Free(this->nextPackets_);
    Free(this->censusPackets_);
    Free(this->survivorOffsets_);
    Free(this->survivorSplitCounts_);
    Free(this->compactedSplitCounts_);
    Free(this->completedTransports_);
    Free(this->fallbackTransports_);
    Free(this->remoteTransports_);
    Free(this->arrivals_);
    Free(this->routed_);
    Free(this->routedNeighbor_);
}

template<typename PointT>
void WaveTransport<PointT>::ResetStepMetrics()
{
    if(this->privateMaterialTarget_ or this->privateRadiationTarget_)
        throw std::runtime_error("Flush private energy tallies before resetting transport");
    this->metrics_ = {};
    if(not this->cellSteps_.empty())
        this->cellSteps_.assign(this->cellSteps_.size(), 0);
}

template<typename PointT>
void WaveTransport<PointT>::AddCellSteps(std::vector<std::size_t> &counts)
{
    if(this->cellStepCells_ == 0)
        return;
    const VOLT::vector<std::size_t> &steps = this->cellSteps_;
    const std::size_t rows = steps.size() / this->cellStepCells_;
    const std::size_t cells = std::min(counts.size(), this->cellStepCells_);
    for(std::size_t row = 0; row < rows; ++row)
        for(std::size_t cell = 0; cell < cells; ++cell)
            counts[cell] += steps[row * this->cellStepCells_ + cell];
}

template<typename PointT>
void WaveTransport<PointT>::FlushEnergyTallies()
{
    if(not this->privateMaterialTarget_ and not this->privateRadiationTarget_)
        return;
    VOLT::Stage stage("storm.transport");
    const std::size_t cells = this->threadViews_.empty() ? 0 : this->threadViews_.front().grid.cellCount;
    const std::size_t rows = this->threadViews_.size();
    const VOLT::Span<double> material = stage.Write(this->threadMaterial_);
    const VOLT::Span<double> radiation = stage.Write(this->threadRadiation_);
    double *materialTarget = this->privateMaterialTarget_;
    double *radiationTarget = this->privateRadiationTarget_;
    stage.For(cells, VOLT_LAMBDA(std::size_t cell) {
        double m = 0.0;
        double r = 0.0;
        for(std::size_t row = 0; row < rows; ++row)
        {
            m += material[row * cells + cell];
            r += radiation[row * cells + cell];
            material[row * cells + cell] = 0.0;
            radiation[row * cells + cell] = 0.0;
        }
        if(materialTarget)
            materialTarget[cell] += m;
        if(radiationTarget)
            radiationTarget[cell] += r;
    });
    this->privateMaterialTarget_ = nullptr;
    this->privateRadiationTarget_ = nullptr;
}

template<typename PointT>
void WaveTransport<PointT>::ReplacePendingCensus(VOLT::vector<Particle<PointT>> &&packets, const std::size_t count)
{
    this->censusPackets_ = std::move(packets);
    this->pendingCensusCount_ = count;
    this->metrics_.maxActiveCount = std::max(this->metrics_.maxActiveCount, count);
}

template<typename PointT>
void WaveTransport<PointT>::ReservePoolCapacity(const std::size_t activeCapacity, const std::size_t hostIngestCapacity)
{
    // A rank's load moves between steps: without the release, every rank would keep the largest load it ever had
    const std::size_t waveTarget = std::min(activeCapacity, this->LaunchLimit());
    const std::size_t activeTarget = std::max(activeCapacity, this->activeCount_);
    const std::size_t censusTarget = std::max(activeCapacity, this->pendingCensusCount_);
    ReleaseExcess(this->packets_, activeTarget);
    ReleaseExcess(this->censusPackets_, censusTarget);
    ReleaseExcess(this->nextPackets_, waveTarget);
    ReleaseExcess(this->survivorOffsets_, waveTarget);
    ReleaseExcess(this->survivorSplitCounts_, waveTarget);
    ReleaseExcess(this->compactedSplitCounts_, waveTarget);
    ReleaseExcess(this->completedTransports_, waveTarget);
    ReleaseExcess(this->fallbackTransports_, waveTarget);
    ReleaseExcess(this->remoteTransports_, waveTarget);
    this->arrivals_.reserve(hostIngestCapacity);
    // The census fills as the active pool empties. activeCapacity holds the headroom already: no quarter more.
    this->GrowTo(this->packets_, activeCapacity);
    this->GrowTo(this->censusPackets_, activeCapacity);
}

template<typename PointT>
void WaveTransport<PointT>::PromotePendingCensus(const dt_t fullDt)
{
    if(this->Busy())
        throw std::logic_error("Cannot promote census while device transport is active");
    const std::size_t count = this->pendingCensusCount_;
    if(count == 0)
        return;
    this->packets_.swap(this->censusPackets_);
    VOLT::Stage stage("storm.transport");
    const VOLT::Span<Particle<PointT>> packets = stage.Write(this->packets_);
    stage.For(count, VOLT_LAMBDA(std::size_t i) {
        Particle<PointT> &particle = packets[i];
        particle.timeLeft = fullDt;
        particle.initialWeight = particle.weight < 0.0 ? -particle.weight : particle.weight;
        particle.steps = 0;
    });
    this->activeCount_ = count;
    this->pendingCensusCount_ = 0;
    this->metrics_.maxActiveCount = std::max(this->metrics_.maxActiveCount, count);
}

template<typename PointT>
CompletedBatch<PointT> WaveTransport<PointT>::SnapshotPendingCensus()
{
    CompletedBatch<PointT> completed;
    this->CopyCensusToHost(completed, false);
    return completed;
}

template<typename PointT>
std::size_t WaveTransport<PointT>::AssignPendingCensusIdentities(const rank_t rank, const particle_id_t firstID)
{
    const std::size_t count = this->pendingCensusCount_;
    if(count == 0)
        return 0;
    constexpr particle_id_t noID = std::numeric_limits<particle_id_t>::max();
    VOLT::Stage stage("storm.transport");
    this->EnsureCapacity(this->scratch_, count);
    {
        const VOLT::Span<const Particle<PointT>> census = stage.Read(this->censusPackets_);
        const VOLT::Span<std::size_t> missing = stage.Write(this->scratch_);
        stage.For(count, VOLT_LAMBDA(std::size_t i) { missing[i] = census[i].id == noID ? 1 : 0; });
    }
    const std::size_t missingCount = stage.ExclusiveScan(this->scratch_, count);
    const VOLT::Span<Particle<PointT>> census = stage.Write(this->censusPackets_);
    const VOLT::Span<const std::size_t> offsets = stage.Read(this->scratch_);
    stage.For(count, VOLT_LAMBDA(std::size_t i) {
        if(census[i].id == noID)
        {
            census[i].id = firstID + offsets[i];
            census[i].rank = rank;
        }
    });
    return missingCount;
}

template<typename PointT>
void WaveTransport<PointT>::CopyPendingCensusCellCounts(const std::size_t cellCount, std::vector<std::size_t> &counts)
{
    counts.assign(cellCount, 0);
    if(cellCount == 0 or this->pendingCensusCount_ == 0)
        return;
    VOLT::Stage stage("storm.transport");
    this->scratch_.resize(std::max(this->scratch_.size(), cellCount), VOLT::uninitialized);
    stage.Fill(this->scratch_, std::size_t(0));
    const VOLT::Span<std::size_t> cellCounts = stage.Write(this->scratch_);
    const VOLT::Span<const Particle<PointT>> census = stage.Read(this->censusPackets_);
    stage.For(this->pendingCensusCount_, VOLT_LAMBDA(std::size_t i) {
        const std::size_t cell = static_cast<std::size_t>(census[i].cellIndex);
        if(cell < cellCount)
            VOLT::AtomicAdd(&cellCounts[cell], std::size_t(1));
    });
    const VOLT::vector<std::size_t> &hostCounts = this->scratch_;
    std::copy(hostCounts.begin(), hostCounts.begin() + cellCount, counts.begin());
}

template<typename PointT>
void WaveTransport<PointT>::RemapPendingCensus(const std::vector<CellDestination> &destinations, const rank_t rank,
                                               const dt_t fullDt)
{
    // Each cell's rank as an index into the route ranks (none: this rank), and its index there
    constexpr std::uint32_t stays = GhostRoute<PointT>::none;
    const std::size_t cells = destinations.size();
    VOLT::vector<std::uint32_t> neighborOf;
    VOLT::vector<cell_index_t> newIndexOf;
    neighborOf.resize(cells, VOLT::uninitialized);
    newIndexOf.resize(cells, VOLT::uninitialized);
    for(std::size_t c = 0; c < cells; ++c)
    {
        const CellDestination &destination = destinations[c];
        newIndexOf[c] = destination.cellIndex;
        if(destination.rank == rank)
        {
            neighborOf[c] = stays;
            continue;
        }
        auto it = std::find(this->routeRanks_.begin(), this->routeRanks_.end(), destination.rank);
        if(it == this->routeRanks_.end())
            it = this->routeRanks_.insert(this->routeRanks_.end(), destination.rank);
        neighborOf[c] = static_cast<std::uint32_t>(it - this->routeRanks_.begin());
    }
    this->routeOffsets_.resize(this->routeRanks_.size() + 1, VOLT::uninitialized);
    this->routeCursors_.resize(this->routeRanks_.size(), VOLT::uninitialized);
    this->assignedIDs_.resize(1, VOLT::uninitialized);
    this->routedCount_ = 0;
    const std::size_t count = this->pendingCensusCount_;
    if(count == 0)
        return;

    this->EnsureCapacity(this->routed_, count);
    this->EnsureCapacity(this->routedNeighbor_, count);
    this->EnsureCapacity(this->nextPackets_, count);
    this->scratch_.resize(std::max(this->scratch_.size(), count), VOLT::uninitialized);
    DiscardElements(this->routed_);
    DiscardElements(this->routedNeighbor_);
    DiscardElements(this->nextPackets_);
    VOLT::vector<std::size_t> leaving;
    leaving.resize(1, VOLT::uninitialized);
    VOLT::Stage stage("storm.transport");
    stage.Fill(this->routeOffsets_, std::size_t(0));
    stage.Fill(leaving, std::size_t(0));
    {
        const VOLT::Span<const std::uint32_t> neighbor = stage.Read(neighborOf);
        const VOLT::Span<const cell_index_t> newIndex = stage.Read(newIndexOf);
        const VOLT::Span<Particle<PointT>> census = stage.Write(this->censusPackets_);
        const VOLT::Span<std::size_t> staysFlags = stage.Write(this->scratch_);
        const VOLT::Span<Particle<PointT>> routed = stage.Write(this->routed_);
        const VOLT::Span<std::uint32_t> routedNeighbor = stage.Write(this->routedNeighbor_);
        std::size_t *routeCounts = stage.Write(this->routeOffsets_).data();
        std::size_t *leavingCount = stage.Write(leaving).data();
        stage.For(count, VOLT_LAMBDA(std::size_t i) {
            Particle<PointT> particle = census[i];
            const std::size_t cell = static_cast<std::size_t>(particle.cellIndex);
            if(cell >= cells or neighbor[cell] == stays)
            {
                if(cell < cells)
                    census[i].cellIndex = newIndex[cell];
                staysFlags[i] = 1;
                return;
            }
            staysFlags[i] = 0;
            // It starts its step on its cell's new rank, as PromotePendingCensus starts the census here
            particle.cellIndex = newIndex[cell];
            particle.timeLeft = fullDt;
            particle.initialWeight = particle.weight < 0.0 ? -particle.weight : particle.weight;
            particle.steps = 0;
            const std::size_t index = VOLT::AtomicFetchAdd(leavingCount, std::size_t(1));
            routed[index] = particle;
            routedNeighbor[index] = neighbor[cell];
            VOLT::AtomicAdd(&routeCounts[neighbor[cell]], std::size_t(1));
        });
    }
    // The packets that stay, compacted in their order
    const std::size_t kept = stage.ExclusiveScan(this->scratch_, count);
    {
        const VOLT::Span<const std::size_t> offsets = stage.Read(this->scratch_);
        const VOLT::Span<const Particle<PointT>> census = stage.Read(this->censusPackets_);
        const VOLT::Span<Particle<PointT>> compacted = stage.Write(this->nextPackets_);
        stage.For(count, VOLT_LAMBDA(std::size_t i) {
            const std::size_t output = offsets[i];
            if((i + 1 < count ? offsets[i + 1] : kept) != output)
                compacted[output] = census[i];
        });
    }
    this->censusPackets_.swap(this->nextPackets_);
    this->pendingCensusCount_ = kept;
    this->routedCount_ = count - kept;
    this->metrics_.remoteCount += this->routedCount_;
}

namespace
{
//! \brief Appends count particles to the pool's end: source[i] (a span or a pointer, readable where the stage runs)
template<typename PointT, typename Source>
void AppendToPool(VOLT::Stage &stage, VOLT::vector<Particle<PointT>> &pool, const std::size_t offset,
                  const std::size_t count, const Source source)
{
    const VOLT::Span<Particle<PointT>> packets = stage.Write(pool);
    stage.For(count, VOLT_LAMBDA(std::size_t i) { packets[offset + i] = source[i]; });
}
} // namespace

template<typename PointT>
void WaveTransport<PointT>::Ingest(const std::vector<Particle<PointT>> &arrivals)
{
    VOLT::Region region("storm/pack");
    // In chunks, so that the staged copy stays small however many packets arrive
    for(std::size_t first = 0; first < arrivals.size(); first += maximumIngestChunk)
    {
        const std::size_t incoming = std::min(maximumIngestChunk, arrivals.size() - first);
        this->arrivals_.resize(incoming, VOLT::uninitialized);
        std::copy_n(arrivals.data() + first, incoming, this->arrivals_.data());
        const std::size_t offset = this->activeCount_;
        this->ReserveForIngest(incoming);
        VOLT::Stage stage("storm.transport");
        AppendToPool(stage, this->packets_, offset, incoming, stage.Read(this->arrivals_));
        if(stage.OnDevice())
            this->metrics_.h2dBytes += incoming * sizeof(Particle<PointT>);
        this->activeCount_ = offset + incoming;
        this->metrics_.maxIngestCount = std::max(this->metrics_.maxIngestCount, incoming);
    }
    this->metrics_.maxActiveCount = std::max(this->metrics_.maxActiveCount, this->activeCount_);
}

template<typename PointT>
void WaveTransport<PointT>::IngestQueued(const Particle<PointT> *queued, const std::size_t count)
{
    if(count == 0)
        return;
    const std::size_t offset = this->activeCount_;
    this->ReserveForIngest(count);
    VOLT::Stage stage("storm.transport");
    AppendToPool(stage, this->packets_, offset, count, queued);
    // The copy must end before returning: the caller then gives the queue's slots back to their sender
    stage.Fence();
    this->activeCount_ = offset + count;
    this->metrics_.maxIngestCount = std::max(this->metrics_.maxIngestCount, count);
    this->metrics_.maxActiveCount = std::max(this->metrics_.maxActiveCount, this->activeCount_);
}

template<typename PointT>
std::size_t WaveTransport<PointT>::AllocateActiveSlots(const std::size_t incoming)
{
    const std::size_t offset = this->activeCount_;
    if(incoming == 0)
        return offset;
    this->ReserveForIngest(incoming);
    this->activeCount_ = offset + incoming;
    this->metrics_.maxActiveCount = std::max(this->metrics_.maxActiveCount, this->activeCount_);
    return offset;
}

template<typename PointT>
CompletedBatch<PointT> WaveTransport<PointT>::FlushPendingCensus()
{
    CompletedBatch<PointT> completed;
    this->CopyCensusToHost(completed, true);
    return completed;
}

template<typename PointT>
CompletedBatch<PointT> WaveTransport<PointT>::AdvanceWave(const GreyIMCViews<PointT> &views)
{
    VOLT::Region region("storm/transport/wave");
    CompletedBatch<PointT> completed;
    if(this->activeCount_ == 0)
        return completed;

    const std::size_t activeCount = this->activeCount_;
    const std::size_t launchCount = std::min(activeCount, this->LaunchLimit());
    const std::size_t censusOffset = this->pendingCensusCount_;
    this->ReserveForWave(launchCount);

    const std::chrono::steady_clock::time_point deviceStart = std::chrono::steady_clock::now();
    {
        VOLT::Region kernel("storm/transport/kernel");
        this->LaunchTransport(views, launchCount);
    }
    this->counters_.CopyToHostAsync(0, 1).Wait();
    const WaveCounters counters = std::as_const(this->counters_)[0];
    ++this->metrics_.synchronizationCount;
    if(counters.overflow != 0)
        throw std::runtime_error("Wave transport event buffers overflowed");
    if(counters.appended > std::numeric_limits<std::size_t>::max() - counters.survivor)
        throw std::overflow_error("WaveTransport split output overflow");

    if(this->CompactSurvivors(launchCount) != counters.survivor)
        throw std::logic_error("WaveTransport: the survivors compacted differ from the survivors counted");
    const std::size_t totalSurvivors = counters.survivor + counters.appended;
    {
        VOLT::Region harvest("storm/transport/harvest_census");
        this->HarvestWaveCensus(censusOffset, counters.census, launchCount);
    }
    if(counters.appended > 0)
        this->ExpandInterfaceSplits(totalSurvivors, counters.survivor);
    completed.deviceSeconds = SecondsSince(deviceStart);
    completed.launchCount = 1 + (counters.appended > 0 ? 1 : 0);
    completed.physicsSteps = counters.physicsSteps;
    completed.launchedParticles = launchCount;
    completed.censusCount = counters.census;
    completed.censusSteps = counters.censusSteps;
    completed.removedCount = counters.removed;
    completed.removedSteps = counters.removedSteps;
    completed.escapedCount = counters.escaped;
    this->routedCount_ = counters.routed;
    this->metrics_.remoteCount += counters.routed;
    completed.createdParticles = counters.appended;
    this->metrics_.splitCreatedCount += counters.appended;

    this->pendingCensusCount_ = censusOffset + counters.census;
    {
        VOLT::Region compact("storm/transport/compact");
        this->RefillPool(launchCount, totalSurvivors, activeCount);
        this->metrics_.maxActiveCount = std::max(this->metrics_.maxActiveCount, this->activeCount_);
    }

    VOLT::Region copyBack("storm/copy_back");
    const std::chrono::steady_clock::time_point copyBackStart = std::chrono::steady_clock::now();
    completed.terminals = this->CopyToHost(this->completedTransports_, counters.terminal);
    completed.fallbacks = this->CopyToHost(this->fallbackTransports_, counters.fallback);
    completed.remotes = this->CopyToHost(this->remoteTransports_, counters.remote);
    this->metrics_.terminalCount += counters.terminal;
    this->metrics_.fallbackCount += counters.fallback;
    this->metrics_.remoteCount += counters.remote;
    completed.copyBackSeconds += SecondsSince(copyBackStart);
    return completed;
}

template<typename PointT>
void WaveTransport<PointT>::LaunchTransport(const GreyIMCViews<PointT> &views, const std::size_t launchCount)
{
    VOLT::Stage stage("storm.transport");
    stage.Fill(this->counters_, WaveCounters{});
    // On the host's threads each thread tallies into its own rows (plain adds), and counts each cell's events for
    // the load balancer; on the device the tallies take atomics and events are not counted
    const std::size_t cells = views.grid.cellCount;
    const bool onHost = not stage.OnDevice() and cells != 0;
    const bool privateTallies = onHost and this->privateEnergyTallies_;
    const std::size_t rows = onHost ? static_cast<std::size_t>(stage.Threads()) : 0;
    if(onHost and (this->cellStepCells_ != cells or this->cellSteps_.size() < rows * cells))
    {
        this->cellSteps_.assign(rows * cells, 0);
        this->cellStepCells_ = cells;
    }
    if(privateTallies)
    {
        if(this->threadMaterial_.size() != rows * cells)
        {
            this->threadMaterial_.assign(rows * cells, 0.0);
            this->threadRadiation_.assign(rows * cells, 0.0);
        }
        double *material = stage.Write(this->threadMaterial_).data();
        double *radiation = stage.Write(this->threadRadiation_).data();
        this->threadViews_.assign(rows, views);
        for(std::size_t row = 0; row < rows; ++row)
        {
            GreyIMCViews<PointT> &threadView = this->threadViews_[row];
            threadView.privateEnergyTallies = true;
            if(views.pendingMaterialEnergy)
                threadView.pendingMaterialEnergy = material + row * cells;
            if(views.pendingRadiationEnergy)
                threadView.pendingRadiationEnergy = radiation + row * cells;
        }
        this->privateMaterialTarget_ = views.pendingMaterialEnergy;
        this->privateRadiationTarget_ = views.pendingRadiationEnergy;
    }
    const GreyIMCViews<PointT> *threadViews = privateTallies ? this->threadViews_.data() : nullptr;
    std::size_t *cellSteps = onHost ? stage.Write(this->cellSteps_).data() : nullptr;
    // A device wavefront retires with its slowest lane, so there each packet stops after a few events; a host thread
    // takes the next packet as soon as one leaves, so there each packet runs until it leaves the wave
    const std::size_t maximumInnerSteps =
        stage.OnDevice() ? this->maximumInnerSteps_ : std::numeric_limits<std::size_t>::max();
    // The wave writes these anew (the next pool from its end: the census)
    DiscardElements(this->nextPackets_);
    DiscardElements(this->survivorOffsets_);
    DiscardElements(this->survivorSplitCounts_);
    DiscardElements(this->completedTransports_);
    DiscardElements(this->fallbackTransports_);
    DiscardElements(this->remoteTransports_);
    const VOLT::Span<Particle<PointT>> packets = stage.Write(this->packets_);
    const VOLT::Span<Particle<PointT>> nextPackets = stage.Write(this->nextPackets_);
    const VOLT::Span<std::size_t> survivorFlags = stage.Write(this->survivorOffsets_);
    const VOLT::Span<std::size_t> survivorSplitCounts = stage.Write(this->survivorSplitCounts_);
    const VOLT::Span<CompletedTransport<PointT>> completedTransports = stage.Write(this->completedTransports_);
    const VOLT::Span<CompletedTransport<PointT>> fallbackTransports = stage.Write(this->fallbackTransports_);
    const VOLT::Span<CompletedTransport<PointT>> remoteTransports = stage.Write(this->remoteTransports_);
    WaveCounters *counters = stage.Write(this->counters_).data();
    // Routing: the routed packets, their route's rank index, and the count per rank
    const std::size_t routeCount = this->routes_.size();
    const GhostRoute<PointT> *routes = routeCount != 0 ? stage.Read(this->routes_).data() : nullptr;
    if(routeCount != 0)
        stage.Fill(this->routeOffsets_, std::size_t(0));
    DiscardElements(this->routed_);
    DiscardElements(this->routedNeighbor_);
    const VOLT::Span<Particle<PointT>> routed = stage.Write(this->routed_);
    const VOLT::Span<std::uint32_t> routedNeighbor = stage.Write(this->routedNeighbor_);
    std::size_t *routeCounts = routeCount != 0 ? stage.Write(this->routeOffsets_).data() : nullptr;

    stage.For(launchCount, VOLT_LAMBDA(std::size_t i) {
        const GreyIMCViews<PointT> &particleViews = threadViews != nullptr ? threadViews[VOLT::ThreadIndex()] : views;
        std::size_t *threadCellSteps = cellSteps != nullptr ? cellSteps + VOLT::ThreadIndex() * cells : nullptr;
        Particle<PointT> particle = packets[i];
        survivorFlags[i] = 0;
        TransportResult result;
        std::size_t pendingExtraSplits = 0;
        std::size_t taken = 0;
        for(std::size_t step = 0; step < maximumInnerSteps; ++step)
        {
            ++taken;
            ++particle.steps;
            if(threadCellSteps != nullptr and static_cast<std::size_t>(particle.cellIndex) < cells)
                ++threadCellSteps[particle.cellIndex];
            result = AdvanceOne(particle, particleViews);
            if(result.ddmcExtraSplits > 0)
                pendingExtraSplits = result.ddmcExtraSplits;
            if(not TryKeepPacketOnDevice(particle, result, particleViews) or pendingExtraSplits > 0)
                break;
        }
        VOLT::AtomicAdd(&counters->physicsSteps, taken);

        CompletedTransport<PointT> transport;
        if(result.error == TransportError::HostFallback)
        {
            transport.particle = particle;
            transport.result = result;
            const std::size_t index = VOLT::AtomicFetchAdd(&counters->fallback, std::size_t(1));
            if(index < fallbackTransports.size())
                fallbackTransports[index] = transport;
            else
                VOLT::AtomicAdd(&counters->overflow, std::size_t(1));
            return;
        }
        if(result.error == TransportError::None and result.step.change == ParticleStatus::NO_CELL_MOVE)
        {
            packets[i] = particle;
            survivorSplitCounts[i] = pendingExtraSplits;
            survivorFlags[i] = 1;
            VOLT::AtomicAdd(&counters->survivor, std::size_t(1));
            if(pendingExtraSplits != 0)
                VOLT::AtomicAdd(&counters->appended, pendingExtraSplits);
            return;
        }

        transport.particle = particle;
        transport.result = result;
        if(IsCensusTerminal(particle, result))
        {
            // The census fills the next pool from its end
            const std::size_t cellIndex = static_cast<std::size_t>(particle.cellIndex);
            if(particleViews.grid.cellIDs != nullptr and cellIndex < particleViews.grid.cellCount)
                particle.cellID = particleViews.grid.cellIDs[cellIndex];
            AccumulateCensusEnergy(particle, particleViews);
            const std::size_t index = VOLT::AtomicFetchAdd(&counters->census, std::size_t(1));
            VOLT::AtomicAdd(&counters->censusSteps, static_cast<std::size_t>(particle.steps));
            nextPackets[launchCount - 1 - index] = particle;
        }
        else if(result.error == TransportError::None and result.step.change == ParticleStatus::REMOVE)
        {
            VOLT::AtomicAdd(&counters->removed, std::size_t(1));
            VOLT::AtomicAdd(&counters->removedSteps, static_cast<std::size_t>(particle.steps));
            if(result.step.boundaryCrossing)
                VOLT::AtomicAdd(&counters->escaped, std::size_t(1));
        }
        else if(IsRankHopTerminal(particle, result, particleViews) and
                static_cast<std::size_t>(result.step.nextCellIndex) - cells < routeCount and
                routes[static_cast<std::size_t>(result.step.nextCellIndex) - cells].neighbor != GhostRoute<PointT>::none)
        {
            // Into another rank's cell: as the host does, nudged toward the ghost's mesh point, with the cell's index there
            const GhostRoute<PointT> &route = routes[static_cast<std::size_t>(result.step.nextCellIndex) - cells];
            constexpr double epsilon = 1.0e-8; // MONTECARLO_EPSILON
            particle.location.x = (1.0 - epsilon) * particle.location.x + epsilon * route.meshPoint.x;
            particle.location.y = (1.0 - epsilon) * particle.location.y + epsilon * route.meshPoint.y;
            particle.location.z = (1.0 - epsilon) * particle.location.z + epsilon * route.meshPoint.z;
            particle.cellIndex = route.cellIndex;
            const std::size_t index = VOLT::AtomicFetchAdd(&counters->routed, std::size_t(1));
            if(index < routed.size())
            {
                routed[index] = particle;
                routedNeighbor[index] = route.neighbor;
                VOLT::AtomicAdd(&routeCounts[route.neighbor], std::size_t(1));
            }
            else
                VOLT::AtomicAdd(&counters->overflow, std::size_t(1));
        }
        else if(IsRankHopTerminal(particle, result, particleViews))
        {
            const std::size_t index = VOLT::AtomicFetchAdd(&counters->remote, std::size_t(1));
            if(index < remoteTransports.size())
                remoteTransports[index] = transport;
            else
                VOLT::AtomicAdd(&counters->overflow, std::size_t(1));
        }
        else
        {
            const std::size_t index = VOLT::AtomicFetchAdd(&counters->terminal, std::size_t(1));
            if(index < completedTransports.size())
                completedTransports[index] = transport;
            else
                VOLT::AtomicAdd(&counters->overflow, std::size_t(1));
        }
    }, VOLT::Sched::Dynamic);
}

template<typename PointT>
std::size_t WaveTransport<PointT>::CompactSurvivors(const std::size_t launchCount)
{
    DiscardElements(this->compactedSplitCounts_); // written for the survivors
    VOLT::Stage stage("storm.transport");
    const std::size_t survivors = stage.ExclusiveScan(this->survivorOffsets_, launchCount);
    const VOLT::Span<const std::size_t> offsets = stage.Read(this->survivorOffsets_);
    const VOLT::Span<const Particle<PointT>> packets = stage.Read(this->packets_);
    const VOLT::Span<const std::size_t> splitCounts = stage.Read(this->survivorSplitCounts_);
    const VOLT::Span<Particle<PointT>> nextPackets = stage.Write(this->nextPackets_);
    const VOLT::Span<std::size_t> compactedSplitCounts = stage.Write(this->compactedSplitCounts_);
    stage.For(launchCount, VOLT_LAMBDA(std::size_t i) {
        const std::size_t output = offsets[i];
        if((i + 1 < launchCount ? offsets[i + 1] : survivors) == output)
            return;
        nextPackets[output] = packets[i];
        compactedSplitCounts[output] = splitCounts[i];
    });
    return survivors;
}

template<typename PointT>
void WaveTransport<PointT>::HarvestWaveCensus(const std::size_t censusOffset, const std::size_t censusCount,
                                      const std::size_t launchCount)
{
    if(censusCount == 0)
        return;
    this->EnsureCapacity(this->censusPackets_, censusOffset + censusCount);
    VOLT::Stage stage("storm.transport");
    const VOLT::Span<const Particle<PointT>> nextPackets = stage.Read(this->nextPackets_);
    const VOLT::Span<Particle<PointT>> censusPackets = stage.Write(this->censusPackets_);
    stage.For(censusCount, VOLT_LAMBDA(std::size_t i) {
        censusPackets[censusOffset + i] = nextPackets[launchCount - censusCount + i];
    });
}

template<typename PointT>
void WaveTransport<PointT>::ExpandInterfaceSplits(const std::size_t totalSurvivors, const std::size_t primarySurvivors)
{
    VOLT::Region region("storm/transport/splits");
    this->EnsureCapacity(this->nextPackets_, totalSurvivors);
    VOLT::Stage stage("storm.transport");
    stage.ExclusiveScan(this->compactedSplitCounts_, primarySurvivors);
    const VOLT::Span<const std::size_t> offsets = stage.Read(this->compactedSplitCounts_);
    const VOLT::Span<Particle<PointT>> packets = stage.Write(this->nextPackets_);
    const std::size_t appended = totalSurvivors - primarySurvivors;
    stage.For(primarySurvivors, VOLT_LAMBDA(std::size_t survivor) {
        const std::size_t first = offsets[survivor];
        const std::size_t copies = (survivor + 1 < primarySurvivors ? offsets[survivor + 1] : appended) - first;
        if(copies == 0)
            return;
        Particle<PointT> split = packets[survivor];
        split.id = std::numeric_limits<particle_id_t>::max(); // a copy: it gets its own identity later
        for(std::size_t copy = 0; copy < copies; ++copy)
            packets[primarySurvivors + first + copy] = split;
    });
}

template<typename PointT>
void WaveTransport<PointT>::RefillPool(const std::size_t launchCount, const std::size_t totalSurvivors,
                               const std::size_t previousActiveCount)
{
    // The wave emptied the pool's first launchCount slots. The survivors go back to the front, the pool's last packets
    // fill the gap behind them, and survivors that do not fit (interface splits) go to the end: the copies are as
    // large as the wave, not as the pool, which does not keep its order.
    const std::size_t leftover = previousActiveCount - launchCount;
    const std::size_t front = std::min(totalSurvivors, launchCount);
    const std::size_t moved = std::min(launchCount - front, leftover);
    const std::size_t end = previousActiveCount - moved;
    this->EnsureCapacity(this->packets_, end + totalSurvivors - front);
    VOLT::Stage stage("storm.transport");
    const VOLT::Span<const Particle<PointT>> survivors = stage.Read(this->nextPackets_);
    const VOLT::Span<Particle<PointT>> packets = stage.Write(this->packets_);
    // [front, front + moved) and [end, previousActiveCount) do not overlap: moved <= leftover and moved <= launchCount - front
    stage.For(moved, VOLT_LAMBDA(std::size_t i) {
        packets[front + i] = packets[end + i];
    });
    stage.For(totalSurvivors, VOLT_LAMBDA(std::size_t i) {
        const std::size_t slot = i < front ? i : end + (i - front);
        packets[slot] = survivors[i];
    });
    this->activeCount_ = totalSurvivors + leftover;
}

template<typename PointT>
void WaveTransport<PointT>::ReserveForIngest(const std::size_t incoming)
{
    // Only the active pool holds every packet; ReserveForWave sizes the per-wave buffers to a capped launch
    const std::size_t required = this->activeCount_ + incoming;
    this->EnsureCapacity(this->packets_, required);
}

template<typename PointT>
void WaveTransport<PointT>::ReserveForWave(const std::size_t launchCount)
{
    // Every launched packet may end in any one buffer
    this->EnsureCapacity(this->nextPackets_, launchCount);
    this->EnsureCapacity(this->survivorOffsets_, launchCount);
    this->EnsureCapacity(this->survivorSplitCounts_, launchCount);
    this->EnsureCapacity(this->compactedSplitCounts_, launchCount);
    this->EnsureCapacity(this->completedTransports_, launchCount);
    this->EnsureCapacity(this->fallbackTransports_, launchCount);
    this->EnsureCapacity(this->remoteTransports_, launchCount);
    if(not this->routes_.empty())
    {
        this->EnsureCapacity(this->routed_, launchCount);
        this->EnsureCapacity(this->routedNeighbor_, launchCount);
    }
}

template<typename PointT>
void WaveTransport<PointT>::SetGhostRoutes(const std::vector<GhostRoute<PointT>> &routes, std::vector<rank_t> ranks)
{
    this->routeRanks_ = std::move(ranks);
    this->routes_.resize(routes.size(), VOLT::uninitialized);
    std::copy(routes.begin(), routes.end(), this->routes_.data());
    // Per rank: its count, then where its packets start; the last element is the total
    this->routeOffsets_.resize(this->routeRanks_.size() + 1, VOLT::uninitialized);
    this->routeCursors_.resize(this->routeRanks_.size(), VOLT::uninitialized);
    this->assignedIDs_.resize(1, VOLT::uninitialized);
    this->routedCount_ = 0;
}

template<typename PointT>
OutboundBatch WaveTransport<PointT>::GroupOutbound(const rank_t rank, const particle_id_t firstID, Particle<PointT> *outbox)
{
    OutboundBatch outbound;
    if(this->routedCount_ == 0)
        return outbound;
    VOLT::Region region("storm/transport/route");
    const std::size_t ranks = this->routeRanks_.size();
    {
        VOLT::Stage stage("storm.transport");
        stage.ExclusiveScan(this->routeOffsets_, ranks + 1);
    }
    this->routeOffsets_.CopyToHostAsync(0, ranks + 1).Wait();
    const VOLT::vector<std::size_t> &offsets = this->routeOffsets_;
    outbound.offsets.assign(offsets.begin(), offsets.begin() + static_cast<std::ptrdiff_t>(ranks + 1));
    this->ScatterOutbound(rank, firstID, outbox);
    this->assignedIDs_.CopyToHostAsync(0, 1).Wait();
    outbound.assignedIDs = std::as_const(this->assignedIDs_)[0];
    this->routedCount_ = 0;
    return outbound;
}

template<typename PointT>
void WaveTransport<PointT>::ScatterOutbound([[maybe_unused]] const rank_t rank, const particle_id_t firstID,
                                    Particle<PointT> *outbox)
{
    constexpr particle_id_t noID = std::numeric_limits<particle_id_t>::max();
    const std::size_t count = this->routedCount_;
    const std::size_t ranks = this->routeRanks_.size();
    VOLT::Stage stage("storm.transport");
    stage.Fill(this->assignedIDs_, std::size_t(0));
    const VOLT::Span<const std::size_t> offsets = stage.Read(this->routeOffsets_);
    const VOLT::Span<std::size_t> cursors = stage.Write(this->routeCursors_);
    stage.For(ranks, VOLT_LAMBDA(std::size_t k) { cursors[k] = offsets[k]; });
    const VOLT::Span<const Particle<PointT>> routed = stage.Read(this->routed_);
    const VOLT::Span<const std::uint32_t> routedNeighbor = stage.Read(this->routedNeighbor_);
    std::size_t *assigned = stage.Write(this->assignedIDs_).data();
    stage.For(count, VOLT_LAMBDA(std::size_t i) {
        Particle<PointT> particle = routed[i];
        if(particle.id == noID) // a split copy: it gets its identity here, as the host gives one before sending
        {
            particle.id = firstID + static_cast<particle_id_t>(VOLT::AtomicFetchAdd(assigned, std::size_t(1)));
#ifdef STORM_WITH_MPI
            particle.rank = rank;
#endif
        }
        outbox[VOLT::AtomicFetchAdd(&cursors[routedNeighbor[i]], std::size_t(1))] = particle;
    });
    // The network reads the packets once this returns
    stage.Fence();
}

template<typename PointT>
CompletedTransportSpan<PointT> WaveTransport<PointT>::CopyToHost(VOLT::vector<CompletedTransport<PointT>> &transports, const std::size_t count)
{
    if(count == 0)
        return {};
    transports.CopyToHostAsync(0, count).Wait();
    const std::size_t bytes = count * sizeof(CompletedTransport<PointT>);
    this->metrics_.d2hBytes += bytes;
    this->metrics_.eliminatedHostCopyBytes += bytes;
    ++this->metrics_.synchronizationCount;
    return CompletedTransportSpan<PointT>(std::as_const(transports).data(), count);
}

template<typename PointT>
void WaveTransport<PointT>::CopyCensusToHost(CompletedBatch<PointT> &completed, const bool clear)
{
    const std::size_t count = this->pendingCensusCount_;
    if(count == 0)
        return;
    const std::chrono::steady_clock::time_point copyBackStart = std::chrono::steady_clock::now();
    this->censusPackets_.CopyToHostAsync(0, count).Wait();
    completed.census.packets = VOLT::Span<const Particle<PointT>>(std::as_const(this->censusPackets_).data(), count);
    this->metrics_.censusCopyCount += count;
    completed.copyBackSeconds += SecondsSince(copyBackStart);
    if(clear)
        this->pendingCensusCount_ = 0;
}

// The build's point type (see storm_add_wave_library)
template class WaveTransport<STORM_POINT_TYPE>;

} // namespace wave
} // namespace STORM
