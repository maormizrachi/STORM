#include "WaveTransport.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>

#include "VOLT/VOLT.hpp"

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

WaveTransport::WaveTransport(const std::size_t maximumInnerSteps, const std::size_t hostWaveParticles)
    : maximumInnerSteps_(std::max<std::size_t>(1, maximumInnerSteps)),
      hostWaveParticles_(std::max<std::size_t>(1, hostWaveParticles))
{}

std::size_t WaveTransport::LaunchLimit() const
{
    const VOLT::Stage stage("storm.transport");
    return stage.OnDevice() ? maximumWaveParticles : this->hostWaveParticles_ * static_cast<std::size_t>(stage.Threads());
}

void WaveTransport::Reset()
{
    this->ResetStepMetrics();
    this->activeCount_ = 0;
    this->pendingCensusCount_ = 0;
}

void WaveTransport::Release()
{
    this->Reset();
    Free(this->packets_);
    Free(this->coldPackets_);
    Free(this->nextPackets_);
    Free(this->nextColdPackets_);
    Free(this->censusPackets_);
    Free(this->censusCold_);
    Free(this->survivorOffsets_);
    Free(this->survivorSplitCounts_);
    Free(this->compactedSplitCounts_);
    Free(this->completedTransports_);
    Free(this->fallbackTransports_);
    Free(this->remoteTransports_);
    Free(this->arrivals_);
    Free(this->arrivalsCold_);
}

void WaveTransport::ResetStepMetrics()
{
    if(this->privateMaterialTarget_ or this->privateRadiationTarget_)
        throw std::runtime_error("Flush private energy tallies before resetting transport");
    this->metrics_ = {};
    if(not this->cellSteps_.empty())
        this->cellSteps_.assign(this->cellSteps_.size(), 0);
}

void WaveTransport::AddCellSteps(std::vector<std::size_t> &counts)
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

void WaveTransport::FlushEnergyTallies()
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

void WaveTransport::ReplacePendingCensus(VOLT::vector<WaveParticle> &&packets, VOLT::vector<WaveParticleCold> &&cold,
                                         const std::size_t count)
{
    this->censusPackets_ = std::move(packets);
    this->censusCold_ = std::move(cold);
    this->pendingCensusCount_ = count;
    this->metrics_.maxActiveCount = std::max(this->metrics_.maxActiveCount, count);
}

void WaveTransport::ReservePoolCapacity(const std::size_t activeCapacity, const std::size_t hostIngestCapacity)
{
    // A rank's load moves between steps: without the release, every rank would keep the largest load it ever had
    const std::size_t waveTarget = std::min(activeCapacity, this->LaunchLimit());
    const std::size_t activeTarget = std::max(activeCapacity, this->activeCount_);
    const std::size_t censusTarget = std::max(activeCapacity, this->pendingCensusCount_);
    ReleaseExcess(this->packets_, activeTarget);
    ReleaseExcess(this->coldPackets_, activeTarget);
    ReleaseExcess(this->censusPackets_, censusTarget);
    ReleaseExcess(this->censusCold_, censusTarget);
    ReleaseExcess(this->nextPackets_, waveTarget);
    ReleaseExcess(this->nextColdPackets_, waveTarget);
    ReleaseExcess(this->survivorOffsets_, waveTarget);
    ReleaseExcess(this->survivorSplitCounts_, waveTarget);
    ReleaseExcess(this->compactedSplitCounts_, waveTarget);
    ReleaseExcess(this->completedTransports_, waveTarget);
    ReleaseExcess(this->fallbackTransports_, waveTarget);
    ReleaseExcess(this->remoteTransports_, waveTarget);
    this->arrivals_.reserve(hostIngestCapacity);
    this->arrivalsCold_.reserve(hostIngestCapacity);
    // The census fills as the active pool empties. activeCapacity holds the headroom already: no quarter more.
    this->GrowTo(this->packets_, activeCapacity);
    this->GrowTo(this->coldPackets_, activeCapacity);
    this->GrowTo(this->censusPackets_, activeCapacity);
    this->GrowTo(this->censusCold_, activeCapacity);
}

void WaveTransport::PromotePendingCensus(const dt_t fullDt)
{
    if(this->Busy())
        throw std::logic_error("Cannot promote census while device transport is active");
    const std::size_t count = this->pendingCensusCount_;
    if(count == 0)
        return;
    this->packets_.swap(this->censusPackets_);
    this->coldPackets_.swap(this->censusCold_);
    VOLT::Stage stage("storm.transport");
    const VOLT::Span<WaveParticle> packets = stage.Write(this->packets_);
    stage.For(count, VOLT_LAMBDA(std::size_t i) {
        WaveParticle &particle = packets[i];
        particle.timeLeft = fullDt;
        particle.initialWeight = particle.weight < 0.0 ? -particle.weight : particle.weight;
        particle.steps = 0;
    });
    this->activeCount_ = count;
    this->pendingCensusCount_ = 0;
    this->metrics_.maxActiveCount = std::max(this->metrics_.maxActiveCount, count);
}

CompletedBatch WaveTransport::SnapshotPendingCensus()
{
    CompletedBatch completed;
    this->CopyCensusToHost(completed, false);
    return completed;
}

std::size_t WaveTransport::AssignPendingCensusIdentities(const rank_t rank, const particle_id_t firstID)
{
    const std::size_t count = this->pendingCensusCount_;
    if(count == 0)
        return 0;
    constexpr particle_id_t noID = std::numeric_limits<particle_id_t>::max();
    VOLT::Stage stage("storm.transport");
    this->EnsureCapacity(this->scratch_, count);
    {
        const VOLT::Span<const WaveParticleCold> cold = stage.Read(this->censusCold_);
        const VOLT::Span<std::size_t> missing = stage.Write(this->scratch_);
        stage.For(count, VOLT_LAMBDA(std::size_t i) { missing[i] = cold[i].id == noID ? 1 : 0; });
    }
    const std::size_t missingCount = stage.ExclusiveScan(this->scratch_, count);
    const VOLT::Span<WaveParticleCold> cold = stage.Write(this->censusCold_);
    const VOLT::Span<const std::size_t> offsets = stage.Read(this->scratch_);
    stage.For(count, VOLT_LAMBDA(std::size_t i) {
        if(cold[i].id == noID)
        {
            cold[i].id = firstID + offsets[i];
            cold[i].rank = rank;
        }
    });
    return missingCount;
}

void WaveTransport::CopyPendingCensusCellCounts(const std::size_t cellCount, std::vector<std::size_t> &counts)
{
    counts.assign(cellCount, 0);
    if(cellCount == 0 or this->pendingCensusCount_ == 0)
        return;
    VOLT::Stage stage("storm.transport");
    this->scratch_.resize(std::max(this->scratch_.size(), cellCount), VOLT::uninitialized);
    stage.Fill(this->scratch_, std::size_t(0));
    const VOLT::Span<std::size_t> cellCounts = stage.Write(this->scratch_);
    const VOLT::Span<const WaveParticle> census = stage.Read(this->censusPackets_);
    stage.For(this->pendingCensusCount_, VOLT_LAMBDA(std::size_t i) {
        const std::size_t cell = static_cast<std::size_t>(census[i].cellIndex);
        if(cell < cellCount)
            VOLT::AtomicAdd(&cellCounts[cell], std::size_t(1));
    });
    const VOLT::vector<std::size_t> &hostCounts = this->scratch_;
    std::copy(hostCounts.begin(), hostCounts.begin() + cellCount, counts.begin());
}

void WaveTransport::AppendArrivals()
{
    const std::size_t incoming = this->arrivals_.size();
    const std::size_t offset = this->activeCount_;
    this->ReserveForIngest(incoming);
    VOLT::Stage stage("storm.transport");
    const VOLT::Span<const WaveParticle> arrivals = stage.Read(this->arrivals_);
    const VOLT::Span<const WaveParticleCold> arrivalsCold = stage.Read(this->arrivalsCold_);
    const VOLT::Span<WaveParticle> packets = stage.Write(this->packets_);
    const VOLT::Span<WaveParticleCold> coldPackets = stage.Write(this->coldPackets_);
    stage.For(incoming, VOLT_LAMBDA(std::size_t i) {
        packets[offset + i] = arrivals[i];
        coldPackets[offset + i] = arrivalsCold[i];
    });
    if(stage.OnDevice())
        this->metrics_.h2dBytes += incoming * (sizeof(WaveParticle) + sizeof(WaveParticleCold));
    this->activeCount_ = offset + incoming;
    this->metrics_.maxIngestCount = std::max(this->metrics_.maxIngestCount, incoming);
    this->metrics_.maxActiveCount = std::max(this->metrics_.maxActiveCount, this->activeCount_);
}

std::size_t WaveTransport::AllocateActiveSlots(const std::size_t incoming)
{
    const std::size_t offset = this->activeCount_;
    if(incoming == 0)
        return offset;
    this->ReserveForIngest(incoming);
    this->activeCount_ = offset + incoming;
    this->metrics_.maxActiveCount = std::max(this->metrics_.maxActiveCount, this->activeCount_);
    return offset;
}

CompletedBatch WaveTransport::FlushPendingCensus()
{
    CompletedBatch completed;
    this->CopyCensusToHost(completed, true);
    return completed;
}

CompletedBatch WaveTransport::AdvanceWave(const GreyIMCViews<WaveVec3> &views)
{
    VOLT::Region region("storm/transport/wave");
    CompletedBatch completed;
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

void WaveTransport::LaunchTransport(const GreyIMCViews<WaveVec3> &views, const std::size_t launchCount)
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
            GreyIMCViews<WaveVec3> &threadView = this->threadViews_[row];
            threadView.privateEnergyTallies = true;
            if(views.pendingMaterialEnergy)
                threadView.pendingMaterialEnergy = material + row * cells;
            if(views.pendingRadiationEnergy)
                threadView.pendingRadiationEnergy = radiation + row * cells;
        }
        this->privateMaterialTarget_ = views.pendingMaterialEnergy;
        this->privateRadiationTarget_ = views.pendingRadiationEnergy;
    }
    const GreyIMCViews<WaveVec3> *threadViews = privateTallies ? this->threadViews_.data() : nullptr;
    std::size_t *cellSteps = onHost ? stage.Write(this->cellSteps_).data() : nullptr;
    // A device wavefront retires with its slowest lane, so there each packet stops after a few events; a host thread
    // takes the next packet as soon as one leaves, so there each packet runs until it leaves the wave
    const std::size_t maximumInnerSteps =
        stage.OnDevice() ? this->maximumInnerSteps_ : std::numeric_limits<std::size_t>::max();
    // The wave writes these anew (the next pool from its end: the census)
    DiscardElements(this->nextPackets_);
    DiscardElements(this->nextColdPackets_);
    DiscardElements(this->survivorOffsets_);
    DiscardElements(this->survivorSplitCounts_);
    DiscardElements(this->completedTransports_);
    DiscardElements(this->fallbackTransports_);
    DiscardElements(this->remoteTransports_);
    const VOLT::Span<WaveParticle> packets = stage.Write(this->packets_);
    const VOLT::Span<WaveParticleCold> coldPackets = stage.Write(this->coldPackets_);
    const VOLT::Span<WaveParticle> nextPackets = stage.Write(this->nextPackets_);
    const VOLT::Span<WaveParticleCold> nextColdPackets = stage.Write(this->nextColdPackets_);
    const VOLT::Span<std::size_t> survivorFlags = stage.Write(this->survivorOffsets_);
    const VOLT::Span<std::size_t> survivorSplitCounts = stage.Write(this->survivorSplitCounts_);
    const VOLT::Span<CompletedTransport> completedTransports = stage.Write(this->completedTransports_);
    const VOLT::Span<CompletedTransport> fallbackTransports = stage.Write(this->fallbackTransports_);
    const VOLT::Span<CompletedTransport> remoteTransports = stage.Write(this->remoteTransports_);
    WaveCounters *counters = stage.Write(this->counters_).data();

    stage.For(launchCount, VOLT_LAMBDA(std::size_t i) {
        const GreyIMCViews<WaveVec3> &particleViews = threadViews != nullptr ? threadViews[VOLT::ThreadIndex()] : views;
        std::size_t *threadCellSteps = cellSteps != nullptr ? cellSteps + VOLT::ThreadIndex() * cells : nullptr;
        WaveParticle particle = packets[i];
        WaveParticleCold cold;
        AssignCold(cold, coldPackets[i]);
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
            result = AdvanceOne(particle, cold, particleViews);
            if(result.ddmcExtraSplits > 0)
                pendingExtraSplits = result.ddmcExtraSplits;
            if(not TryKeepPacketOnDevice(particle, cold, result, particleViews) or pendingExtraSplits > 0)
                break;
        }
        VOLT::AtomicAdd(&counters->physicsSteps, taken);

        CompletedTransport transport;
        if(result.error == TransportError::HostFallback)
        {
            transport.particle = particle;
            AssignCold(transport.cold, cold);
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
            AssignCold(coldPackets[i], cold);
            survivorSplitCounts[i] = pendingExtraSplits;
            survivorFlags[i] = 1;
            VOLT::AtomicAdd(&counters->survivor, std::size_t(1));
            if(pendingExtraSplits != 0)
                VOLT::AtomicAdd(&counters->appended, pendingExtraSplits);
            return;
        }

        transport.particle = particle;
        AssignCold(transport.cold, cold);
        transport.result = result;
        if(IsCensusTerminal(particle, result))
        {
            // The census fills the next pool from its end
            const std::size_t cellIndex = static_cast<std::size_t>(particle.cellIndex);
            if(particleViews.grid.cellIDs != nullptr and cellIndex < particleViews.grid.cellCount)
                cold.cellID = particleViews.grid.cellIDs[cellIndex];
            AccumulateCensusEnergy(particle, particleViews);
            const std::size_t index = VOLT::AtomicFetchAdd(&counters->census, std::size_t(1));
            VOLT::AtomicAdd(&counters->censusSteps, static_cast<std::size_t>(particle.steps));
            nextPackets[launchCount - 1 - index] = particle;
            AssignCold(nextColdPackets[launchCount - 1 - index], cold);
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

std::size_t WaveTransport::CompactSurvivors(const std::size_t launchCount)
{
    DiscardElements(this->compactedSplitCounts_); // written for the survivors
    VOLT::Stage stage("storm.transport");
    const std::size_t survivors = stage.ExclusiveScan(this->survivorOffsets_, launchCount);
    const VOLT::Span<const std::size_t> offsets = stage.Read(this->survivorOffsets_);
    const VOLT::Span<const WaveParticle> packets = stage.Read(this->packets_);
    const VOLT::Span<const WaveParticleCold> coldPackets = stage.Read(this->coldPackets_);
    const VOLT::Span<const std::size_t> splitCounts = stage.Read(this->survivorSplitCounts_);
    const VOLT::Span<WaveParticle> nextPackets = stage.Write(this->nextPackets_);
    const VOLT::Span<WaveParticleCold> nextColdPackets = stage.Write(this->nextColdPackets_);
    const VOLT::Span<std::size_t> compactedSplitCounts = stage.Write(this->compactedSplitCounts_);
    stage.For(launchCount, VOLT_LAMBDA(std::size_t i) {
        const std::size_t output = offsets[i];
        if((i + 1 < launchCount ? offsets[i + 1] : survivors) == output)
            return;
        nextPackets[output] = packets[i];
        AssignCold(nextColdPackets[output], coldPackets[i]);
        compactedSplitCounts[output] = splitCounts[i];
    });
    return survivors;
}

void WaveTransport::HarvestWaveCensus(const std::size_t censusOffset, const std::size_t censusCount,
                                      const std::size_t launchCount)
{
    if(censusCount == 0)
        return;
    this->EnsureCapacity(this->censusPackets_, censusOffset + censusCount);
    this->EnsureCapacity(this->censusCold_, censusOffset + censusCount);
    VOLT::Stage stage("storm.transport");
    const VOLT::Span<const WaveParticle> nextPackets = stage.Read(this->nextPackets_);
    const VOLT::Span<const WaveParticleCold> nextCold = stage.Read(this->nextColdPackets_);
    const VOLT::Span<WaveParticle> censusPackets = stage.Write(this->censusPackets_);
    const VOLT::Span<WaveParticleCold> censusCold = stage.Write(this->censusCold_);
    stage.For(censusCount, VOLT_LAMBDA(std::size_t i) {
        const std::size_t source = launchCount - censusCount + i;
        censusPackets[censusOffset + i] = nextPackets[source];
        censusCold[censusOffset + i] = nextCold[source];
    });
}

void WaveTransport::ExpandInterfaceSplits(const std::size_t totalSurvivors, const std::size_t primarySurvivors)
{
    VOLT::Region region("storm/transport/splits");
    this->EnsureCapacity(this->nextPackets_, totalSurvivors);
    this->EnsureCapacity(this->nextColdPackets_, totalSurvivors);
    VOLT::Stage stage("storm.transport");
    stage.ExclusiveScan(this->compactedSplitCounts_, primarySurvivors);
    const VOLT::Span<const std::size_t> offsets = stage.Read(this->compactedSplitCounts_);
    const VOLT::Span<WaveParticle> packets = stage.Write(this->nextPackets_);
    const VOLT::Span<WaveParticleCold> coldPackets = stage.Write(this->nextColdPackets_);
    const std::size_t appended = totalSurvivors - primarySurvivors;
    stage.For(primarySurvivors, VOLT_LAMBDA(std::size_t survivor) {
        const std::size_t first = offsets[survivor];
        const std::size_t copies = (survivor + 1 < primarySurvivors ? offsets[survivor + 1] : appended) - first;
        if(copies == 0)
            return;
        const WaveParticle primary = packets[survivor];
        WaveParticleCold splitCold = coldPackets[survivor];
        splitCold.id = std::numeric_limits<particle_id_t>::max();
        for(std::size_t copy = 0; copy < copies; ++copy)
        {
            packets[primarySurvivors + first + copy] = primary;
            coldPackets[primarySurvivors + first + copy] = splitCold;
        }
    });
}

void WaveTransport::RefillPool(const std::size_t launchCount, const std::size_t totalSurvivors,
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
    this->EnsureCapacity(this->coldPackets_, end + totalSurvivors - front);
    VOLT::Stage stage("storm.transport");
    const VOLT::Span<const WaveParticle> survivors = stage.Read(this->nextPackets_);
    const VOLT::Span<const WaveParticleCold> survivorsCold = stage.Read(this->nextColdPackets_);
    const VOLT::Span<WaveParticle> packets = stage.Write(this->packets_);
    const VOLT::Span<WaveParticleCold> coldPackets = stage.Write(this->coldPackets_);
    // [front, front + moved) and [end, previousActiveCount) do not overlap: moved <= leftover and moved <= launchCount - front
    stage.For(moved, VOLT_LAMBDA(std::size_t i) {
        packets[front + i] = packets[end + i];
        coldPackets[front + i] = coldPackets[end + i];
    });
    stage.For(totalSurvivors, VOLT_LAMBDA(std::size_t i) {
        const std::size_t slot = i < front ? i : end + (i - front);
        packets[slot] = survivors[i];
        coldPackets[slot] = survivorsCold[i];
    });
    this->activeCount_ = totalSurvivors + leftover;
}

void WaveTransport::ReserveForIngest(const std::size_t incoming)
{
    // Only the active pool holds every packet; ReserveForWave sizes the per-wave buffers to a capped launch
    const std::size_t required = this->activeCount_ + incoming;
    this->EnsureCapacity(this->packets_, required);
    this->EnsureCapacity(this->coldPackets_, required);
}

void WaveTransport::ReserveForWave(const std::size_t launchCount)
{
    // Every launched packet may end in any one buffer
    this->EnsureCapacity(this->nextPackets_, launchCount);
    this->EnsureCapacity(this->nextColdPackets_, launchCount);
    this->EnsureCapacity(this->survivorOffsets_, launchCount);
    this->EnsureCapacity(this->survivorSplitCounts_, launchCount);
    this->EnsureCapacity(this->compactedSplitCounts_, launchCount);
    this->EnsureCapacity(this->completedTransports_, launchCount);
    this->EnsureCapacity(this->fallbackTransports_, launchCount);
    this->EnsureCapacity(this->remoteTransports_, launchCount);
}

CompletedTransportSpan WaveTransport::CopyToHost(VOLT::vector<CompletedTransport> &transports, const std::size_t count)
{
    if(count == 0)
        return {};
    transports.CopyToHostAsync(0, count).Wait();
    const std::size_t bytes = count * sizeof(CompletedTransport);
    this->metrics_.d2hBytes += bytes;
    this->metrics_.eliminatedHostCopyBytes += bytes;
    ++this->metrics_.synchronizationCount;
    return CompletedTransportSpan(std::as_const(transports).data(), count);
}

void WaveTransport::CopyCensusToHost(CompletedBatch &completed, const bool clear)
{
    const std::size_t count = this->pendingCensusCount_;
    if(count == 0)
        return;
    const std::chrono::steady_clock::time_point copyBackStart = std::chrono::steady_clock::now();
    const VOLT::Event packetsCopied = this->censusPackets_.CopyToHostAsync(0, count);
    this->censusCold_.CopyToHostAsync(0, count).Wait();
    packetsCopied.Wait();
    completed.census.packets = VOLT::Span<const WaveParticle>(std::as_const(this->censusPackets_).data(), count);
    completed.census.cold = VOLT::Span<const WaveParticleCold>(std::as_const(this->censusCold_).data(), count);
    this->metrics_.censusCopyCount += count;
    completed.copyBackSeconds += SecondsSince(copyBackStart);
    if(clear)
        this->pendingCensusCount_ = 0;
}

} // namespace wave
} // namespace STORM
