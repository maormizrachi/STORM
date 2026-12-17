#ifndef STORM_MONTE_CARLO_TRANSPORT_HPP
#define STORM_MONTE_CARLO_TRANSPORT_HPP

template<typename T, typename Grid, typename Physics>
MonteCarloManager<T, Grid, Physics>::MonteCarloManager(
    const Grid &grid, const std::shared_ptr<Physics> &physics,
    const std::shared_ptr<PopulationControl<T, Grid>> &populationControl,
    const std::shared_ptr<BoundaryCondition<T, Grid>> &boundaryCondition,
#ifdef STORM_WITH_MPI
    const MonteCarloConfig &config, std::unique_ptr<CommunicationEngine<T>> engine)
    : grid(grid), config(config), commWorld(engine->Communicator()),
      rankWorld(engine->Rank()), sizeWorld(engine->Size()), physics(physics),
#else
    const MonteCarloConfig &config)
    : grid(grid), config(config), rankWorld(0), sizeWorld(1), physics(physics),
#endif
      populationControl(populationControl), boundaryCondition(boundaryCondition),
      myIDCounter(0), currentStep(0),
      lastBuildGeneration(std::numeric_limits<size_t>::max()),
#ifdef STORM_WITH_MPI
      engine(std::move(engine)),
#else
      engine(std::make_unique<SerialCommunicationEngine<T>>()),
#endif
      detachedRankParticles(sizeWorld)
{
    cellsStepsCounters.assign(grid.GetPointNo(), 0);
    cellsParticleCounters.assign(grid.GetPointNo(), 0);
    beginningParticleCount.assign(grid.GetPointNo(), 0);
}

template<typename T, typename Grid, typename Physics>
void MonteCarloManager<T, Grid, Physics>::AddParticles(std::vector<MCParticle> &&particles)
{
    if(particles.empty())
    {
        return;
    }
    size_t const particlesNum = particles.size();
    size_t firstID = this->myIDCounter;
    this->myIDCounter += particles.size();

    for(size_t i = 0; i < particlesNum; ++i)
    {
        MCParticle &destination = particles[i];
#ifdef STORM_WITH_MPI
        destination.rank = this->rankWorld;
#endif
        destination.id = firstID + i;

#if defined(STORM_DEBUG) && defined(STORM_WITH_MPI)
        destination.checkedHere = true;
        destination.nextRank = std::numeric_limits<rank_t>::max();
        destination.removedFromRank = false;
        destination.sentByRank = std::numeric_limits<rank_t>::max();
        destination.lastSeen = 0;
        destination.lastSeenRank = std::numeric_limits<rank_t>::max();
        destination.lastSeenRankBuf = std::numeric_limits<rank_t>::max();
        destination.lastSeenIndex = std::numeric_limits<size_t>::max();
#endif // STORM_DEBUG

#ifdef STORM_DEBUG
        if(not this->grid.IsPointInCell(destination.location, destination.cellIndex))
        {
            const T &declaredCell = this->grid.GetMeshPoint(destination.cellIndex);
            size_t containingIdx = this->grid.GetContainingCell(destination.location);
            const T &containingCell = this->grid.GetMeshPoint(containingIdx);
            STORMError eo("MonteCarloManager<T, Grid>::AddParticles");
            eo.addEntry("rank", this->rankWorld);
            eo.addEntry("Particle", destination);
            eo.addEntry("Declared Cell Index", destination.cellIndex);
            eo.addEntry("Declared Cell", declaredCell);
            eo.addEntry("Declared Cell - Distance", abs(declaredCell - destination.location));
            eo.addEntry("Real Containing Cell Index", containingIdx);
            eo.addEntry("Real Containing Cell", containingCell);
            eo.addEntry("Real Cell - Distance", abs(containingCell - destination.location));
            throw eo;
        }
#endif // STORM_DEBUG
    }
    this->engine->AppendLocal(std::move(particles));
    this->localDecrementAmount -= static_cast<CompletionCounter>(particlesNum);
}

template<typename T, typename Grid, typename Physics>
void MonteCarloManager<T, Grid, Physics>::PutSelfParticles(std::vector<MCParticle> &&particles)
{
#if defined(STORM_DEBUG) && defined(STORM_WITH_MPI)
    boost::container::flat_set<std::pair<rank_t, size_t>> particlesSet;
    for(const MCParticle &particle : particles)
    {
        if(particle.id == std::numeric_limits<size_t>::max())
        {
            continue;
        }
        std::pair<rank_t, size_t> particleSetKey = {particle.rank, particle.id};
        if(particlesSet.find(particleSetKey) != particlesSet.end())
        {
            STORMError eo("Particle with the same ID is being added to the same rank twice");
            eo.addEntry("Particle", particle);
            eo.addEntry("Rank", this->rankWorld);
            eo.addEntry("ID", particle.id);
            throw eo;
        }
        particlesSet.insert(particleSetKey);
    }
#endif // STORM_DEBUG

    size_t particlesNum = particles.size();
    if(particlesNum == 0)
    {
        return;
    }

    for(MCParticle &destination : particles)
    {
        if(destination.id == std::numeric_limits<size_t>::max())
        {
            // no ID has been assigned, assign now
#ifdef STORM_WITH_MPI
            destination.rank = this->rankWorld;
#endif
            destination.id = this->myIDCounter++;
        }
    }
    // Hands the census to the engine without copying and frees the input.
    this->engine->AppendLocal(std::move(particles));
}

template<typename T, typename Grid, typename Physics>
void MonteCarloManager<T, Grid, Physics>::StageLocalParticlesForDevice(std::vector<MCParticle> &&particles, bool assignNewIDs)
{
    if(particles.empty())
    {
        return;
    }

    std::vector<MCParticle> &staged = this->detachedRankParticles[static_cast<size_t>(this->rankWorld)];
    staged.reserve(staged.size() + particles.size());
    for(MCParticle &particle : particles)
    {
        if(assignNewIDs or particle.id == std::numeric_limits<particle_id_t>::max())
        {
#ifdef STORM_WITH_MPI
            particle.rank = this->rankWorld;
#endif
            particle.id = this->myIDCounter++;
        }
        staged.push_back(std::move(particle));
    }
    std::vector<MCParticle>().swap(particles);
}
// Applies one physics event to a particle. This is the single copy of the
// transport/communication policy used by both host and device completion
// paths.
template<typename T, typename Grid, typename Physics>
typename MonteCarloManager<T, Grid, Physics>::TransportEventAction
MonteCarloManager<T, Grid, Physics>::ApplyTransportEvent(MCParticle &particle,
                                                             const StepResult &functionality,
                                                             MonteCarloStepFinalData &stepData,
                                                             [[maybe_unused]] const TransportStepContext &context)
{
    if(functionality.change == ParticleStatus::CELL_MOVE)
    {
        size_t nextCellIndex = functionality.nextCellIndex;

        assert(nextCellIndex != particle.cellIndex);
        assert(particle.timeLeft >= 0);

#ifdef STORM_DEBUG
        auto throwCellMoveOutsideBox = [&](const std::string &cellMoveTarget)
        {
            auto const [boxLL, boxUR] = this->grid.GetBoxCoordinates();
            double relDrift = 0.0;
            double maxAxisRelDrift = 0.0;
            ComputeBoxDriftDiagnostics(particle.location, boxLL, boxUR, relDrift, maxAxisRelDrift);

            STORMError eo("MonteCarloManager: CELL_MOVE moved particle outside box before a non-boundary cell move");
            eo.addEntry("Rank", this->rankWorld);
            eo.addEntry("Particle after step", particle);
            eo.addEntry("Cell move target", cellMoveTarget);
            eo.addEntry("Next cell index", nextCellIndex);
            eo.addEntry("Location before step", context.beforeStepLocation);
            eo.addEntry("Velocity before step", context.beforeStepVelocity);
            eo.addEntry("Time left before step", context.beforeStepTimeLeft);
            eo.addEntry("Box lower", boxLL);
            eo.addEntry("Box upper", boxUR);
            eo.addEntry("Relative drift", relDrift);
            eo.addEntry("Max axis relative drift", maxAxisRelDrift);
            eo.addEntry("Cell count", this->nCells);
            if(particle.cellIndex < this->nCells)
            {
                eo.addEntry("Cell index", particle.cellIndex);
                eo.addEntry("Cell center", this->grid.GetMeshPoint(particle.cellIndex));
                eo.addEntry("Inside declared cell after step", this->grid.IsPointInCell(particle.location, particle.cellIndex));
            }
            throw eo;
        };
#endif // STORM_DEBUG

        if(__builtin_expect(nextCellIndex < this->nCells, 1))
        {
#ifdef STORM_DEBUG
            if(__builtin_expect(this->grid.IsPointOutsideBox(particle.location), 0))
            {
                throwCellMoveOutsideBox("local cell move");
            }
#endif // STORM_DEBUG

#ifdef STORM_DEBUG
            size_t previousCell = particle.cellIndex;
#endif // STORM_DEBUG
            particle.location = (1 - MONTECARLO_EPSILON) * particle.location + MONTECARLO_EPSILON * this->grid.GetMeshPoint(nextCellIndex);
            particle.cellIndex = nextCellIndex;
#ifdef STORM_DEBUG
            if(not this->grid.IsPointInCell(particle.location, particle.cellIndex))
            {
                const T &declaredCell = this->grid.GetMeshPoint(particle.cellIndex);
                size_t containingIdx = this->grid.GetContainingCell(particle.location);
                const T &containingCell = this->grid.GetMeshPoint(containingIdx);
                STORMError eo("Particle is in Wrong Location");
                eo.addEntry("rank", this->rankWorld);
                eo.addEntry("Particle", particle);
                eo.addEntry("Previous Cell Index", previousCell);
                eo.addEntry("Previous Cell", this->grid.GetMeshPoint(previousCell));
                eo.addEntry("Previous Location", context.previousLocation);
                eo.addEntry("Last location is in previous cell?", this->grid.IsPointInCell(context.previousLocation, previousCell));
                eo.addEntry("Declared Cell Index", particle.cellIndex);
                eo.addEntry("Declared Cell", declaredCell);
                eo.addEntry("Declared Cell - Distance", abs(declaredCell - particle.location));
                eo.addEntry("Real Containing Cell Index", containingIdx);
                eo.addEntry("Real Containing Cell", containingCell);
                eo.addEntry("Real Cell - Distance", abs(containingCell - particle.location));
                throw eo;
            }
#endif // STORM_DEBUG
            return TransportEventAction::Continue;
        }
        else
        {
            auto it = ranksGhostMap.find(nextCellIndex);
            if(it == ranksGhostMap.end())
            {
                const size_t physicalCell = ResolvePhysicalCellIndex(this->grid, nextCellIndex, this->nCells);
                if(physicalCell < this->nCells)
                {
                    ApplyPeriodicCellMove(this->grid, particle.location, nextCellIndex, particle.velocity);
                    particle.location = (1 - MONTECARLO_EPSILON) * particle.location + MONTECARLO_EPSILON * this->grid.GetMeshPoint(physicalCell);
                    if(not this->grid.IsPointInCell(particle.location, physicalCell))
                    {
                        particle.location = this->grid.GetCellCM(physicalCell);
                    }
                    particle.cellIndex = physicalCell;
                    return TransportEventAction::Continue;
                }
#ifdef STORM_WITH_TRACING_HISTORY
                T preReflectLoc = particle.location;
                T preReflectVel = particle.velocity;
#endif // STORM_WITH_TRACING_HISTORY
                ParticleStatus status = this->boundaryCondition->apply(particle);
                this->physics->onBoundaryResult(particle, status, functionality.boundaryCrossing && this->boundaryCondition->isEscape(status));
                if(status == ParticleStatus::REFLECT)
                {
#ifdef STORM_WITH_TRACING_HISTORY
                    particle.markLastHistoryReflected(preReflectLoc, preReflectVel);
#endif // STORM_WITH_TRACING_HISTORY
                    particle.location = (1 - MONTECARLO_EPSILON) * particle.location + MONTECARLO_EPSILON * this->grid.GetMeshPoint(particle.cellIndex);
                    return TransportEventAction::Continue;
                }
                else if(status == ParticleStatus::REMOVE)
                {
                    stepData.leavingCount++;
                    this->allStepsCounter += particle.steps;
                    this->localDecrementAmount += 1;
                    ++this->progressRemovedCount;
                }
                else
                {
                    STORMError eo("Unknown boundary condition for particle");
                    eo.addEntry("Particle", particle);
                    eo.addEntry("Status", status);
                    throw eo;
                }
                return TransportEventAction::Finished;
            }

#ifdef STORM_DEBUG
            if(__builtin_expect(this->grid.IsPointOutsideBox(particle.location), 0))
            {
                throwCellMoveOutsideBox("remote rank transfer");
            }
#endif // STORM_DEBUG

            particle.location = (1 - MONTECARLO_EPSILON) * particle.location + MONTECARLO_EPSILON * this->grid.GetMeshPoint(nextCellIndex);
            this->grid.WrapPeriodicPoint(particle.location);
            auto [otherRank, neighborIndexInRank] = it->second;
#if defined(STORM_DEBUG) && defined(STORM_WITH_MPI)
            particle.checkedHere = false;
            if(particle.nextRank != std::numeric_limits<rank_t>::max())
            {
                STORMError eo("Particle was already sent, and not sent again");
                eo.addEntry("Particle", particle);
                eo.addEntry("Already Transferred To Rank", particle.nextRank);
                eo.addEntry("Being Transferred To Rank", otherRank);
                eo.addEntry("Being Transferred To Index In Rank", neighborIndexInRank);
                throw eo;
            }
            const std::vector<rank_t> &neighbors = this->grid.GetDuplicatedProcs();
            if(std::find(neighbors.cbegin(), neighbors.cend(), otherRank) == neighbors.cend())
            {
                STORMError eo("Particle is going to be transffered to a non-neighboring rank");
                eo.addEntry("Particle", particle);
                eo.addEntry("My Rank", this->rankWorld);
                eo.addEntry("Next Rank", otherRank);
                eo.addEntry("Index In Remote Rank", neighborIndexInRank);
                throw eo;
            }
            particle.cellIndexInPrevRank = particle.cellIndex;
            particle.sentByRank = this->rankWorld;
            particle.ghostIndex = nextCellIndex;
            particle.newCellValue = this->grid.GetMeshPoint(nextCellIndex);
            particle.particleIndexInLastRank = context.particleIndex;
            particle.particleTHInLastRank = context.particleIndex;
            particle.nextRank = otherRank;
            if(particle.nextRank == this->rankWorld)
            {
                STORMError eo("Particle is going to be sent to the same rank");
                eo.addEntry("Particle", particle);
                eo.addEntry("My Rank", this->rankWorld);
                eo.addEntry("Next Rank", otherRank);
                eo.addEntry("Index In Remote Rank", neighborIndexInRank);
                throw eo;
            }
#endif // STORM_DEBUG

            particle.cellIndex = neighborIndexInRank;
            this->engine->Send(otherRank, particle);
            return TransportEventAction::Finished;
        }
    }
    else if(functionality.change == ParticleStatus::REMOVE)
    {
        this->allStepsCounter += particle.steps;
        this->localDecrementAmount += 1;
        return TransportEventAction::Finished;
    }
    else if(functionality.change == ParticleStatus::DONE)
    {
        stepData.remaining.push_back(particle);
        this->allStepsCounter += particle.steps;
        this->localDecrementAmount += 1;
        return TransportEventAction::Finished;
    }
    else if(functionality.change == ParticleStatus::NO_CELL_MOVE)
    {
        return TransportEventAction::Continue;
    }

    STORMError eo("Unknown Monte Carlo particle status");
    eo.addEntry("Particle", particle);
    eo.addEntry("Status", functionality.change);
    throw eo;
}

template<typename T, typename Grid, typename Physics>
wave::WaveTransport<T> &MonteCarloManager<T, Grid, Physics>::WaveTransport()
{
    if(not this->waveTransport)
    {
        this->waveTransport = std::make_unique<wave::WaveTransport<T>>(
            this->config.waveMaxInnerSteps, this->config.localTransportBatchSize);
    }
    return *this->waveTransport;
}

/* One round of the wave transport: the particles that arrived join the pool (those queued in GPU memory are read
   there; the others, detached on the host, are uploaded), a wave advances the pool, and the particles that left the
   wave are counted, handled by the host, or sent to their ranks. Census particles stay in the pool's census until Comb;
   survivors keep transporting. */
template<typename T, typename Grid, typename Physics>
void MonteCarloManager<T, Grid, Physics>::TransportOnDevice(MonteCarloStepFinalData &stepData)
{
    wave::WaveTransport<T> &transport = this->WaveTransport();
    transport.EnablePrivateEnergyTallies();
    // A rebalance's census leaving for its cells' ranks (RemapPendingCensus) goes in the first round
    this->SendRoutedParticles();

    const std::chrono::steady_clock::time_point mergeStart = std::chrono::steady_clock::now();
    std::vector<MCParticle> &arrivals = this->mergedParticleBuffer;
    arrivals.clear();
    // The first batch keeps its storage; the others are appended to it. An empty batch is skipped: swapping it would
    // hand it the merged buffer's storage, and so, round after round, every rank's slot would keep a buffer of its own
    const auto append = [&arrivals](std::vector<MCParticle> &batch)
    {
        if(batch.empty())
            return;
        if(arrivals.empty())
            arrivals.swap(batch);
        else
            arrivals.insert(arrivals.end(), batch.begin(), batch.end());
        batch.clear();
    };
    for(size_t rank = 0; rank < static_cast<size_t>(this->sizeWorld); ++rank)
    {
        append(this->detachedRankParticles[rank]);
        const auto ingestInPlace = [this, &transport](const MCParticle *queued, size_t count)
        {
            this->gpuIngestCount += count;
            transport.IngestQueued(queued, count);
        };
        if(this->engine->LocalSize(rank) == 0 or this->engine->ConsumeInPlace(static_cast<rank_t>(rank), ingestInPlace))
        {
            continue;
        }
        this->engine->Detach(rank, this->mergeScratchBuffer);
        append(this->mergeScratchBuffer);
    }
    this->loopMergeSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - mergeStart).count();

    const std::chrono::steady_clock::time_point packStart = std::chrono::steady_clock::now();
    this->gpuIngestCount += arrivals.size();
    transport.Ingest(arrivals);
    arrivals.clear();
    this->gpuPackSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - packStart).count();
    if(transport.ActiveCount() == 0)
    {
        return;
    }

    wave::CompletedBatch<T> completed = transport.AdvanceWave(this->physics->GetWaveTransportViews());
    this->gpuDeviceSeconds += completed.deviceSeconds;
    this->gpuCopyBackSeconds += completed.copyBackSeconds;
    this->gpuLaunchCount += completed.launchCount;
    this->gpuParticleCount += completed.launchedParticles;
    this->gpuPhysicsStepCount += completed.physicsSteps;
    // Census and removed particles end their transport this step; split copies begin theirs
    this->localDecrementAmount += static_cast<CompletionCounter>(completed.censusCount + completed.removedCount);
    this->localDecrementAmount -= static_cast<CompletionCounter>(completed.createdParticles);
    this->dynamicallyAdded += completed.createdParticles;
    this->allStepsCounter += completed.censusSteps + completed.removedSteps;
    this->gpuElidedRemovalCount += completed.removedCount;
    stepData.leavingCount += completed.escapedCount;
    this->progressRemovedCount += completed.escapedCount;
    this->ApplyWaveCompletions(completed, stepData);
    this->SendRoutedParticles();
}

template<typename T, typename Grid, typename Physics>
void MonteCarloManager<T, Grid, Physics>::UploadGhostRoutes()
{
    if constexpr(wave::HasWaveTransport<Physics>::value)
    {
        if(not this->physics->UsesWaveTransport())
        {
            return;
        }
        // Debug builds (whose checks run on the host) keep the host's routing, and so do the ghosts beyond a periodic
        // boundary (the host wraps what crosses it)
        std::vector<wave::GhostRoute<T>> routes;
        std::vector<rank_t> ranks;
#ifndef STORM_DEBUG
        if(this->engine->SendsInPlace() and not this->ranksGhostMap.empty())
        {
            routes.resize(this->ranksGhostMap.rbegin()->first + 1 - this->nCells);
            std::vector<std::uint32_t> neighborOf(static_cast<size_t>(this->sizeWorld), wave::GhostRoute<T>::none);
            for(const auto &[ghost, owner] : this->ranksGhostMap)
            {
                const auto [rank, cellIndex] = owner;
                T wrapped = this->grid.GetMeshPoint(ghost);
                this->grid.WrapPeriodicPoint(wrapped);
                if(abs(wrapped - this->grid.GetMeshPoint(ghost)) > 0.0)
                {
                    continue;
                }
                std::uint32_t &neighbor = neighborOf[static_cast<size_t>(rank)];
                if(neighbor == wave::GhostRoute<T>::none)
                {
                    neighbor = static_cast<std::uint32_t>(ranks.size());
                    ranks.push_back(rank);
                }
                wave::GhostRoute<T> &route = routes[ghost - this->nCells];
                route.neighbor = neighbor;
                route.cellIndex = static_cast<cell_index_t>(cellIndex);
                route.meshPoint = this->grid.GetMeshPoint(ghost);
            }
        }
#endif // STORM_DEBUG
        this->WaveTransport().SetGhostRoutes(routes, std::move(ranks));
    }
}

template<typename T, typename Grid, typename Physics>
void MonteCarloManager<T, Grid, Physics>::SendRoutedParticles()
{
    const size_t routed = this->waveTransport->RoutedCount();
    if(routed == 0)
    {
        return;
    }
    const wave::OutboundBatch outbound = this->waveTransport->GroupOutbound(
        this->rankWorld, static_cast<particle_id_t>(this->myIDCounter), this->engine->Outbox(routed));
    this->myIDCounter += outbound.assignedIDs;
    const std::vector<rank_t> &ranks = this->waveTransport->RouteRanks();
    for(size_t k = 0; k < ranks.size(); ++k)
    {
        if(outbound.offsets[k + 1] > outbound.offsets[k])
        {
            this->engine->SendOutbox(ranks[k], outbound.offsets[k], outbound.offsets[k + 1] - outbound.offsets[k]);
        }
    }
}

template<typename T, typename Grid, typename Physics>
void MonteCarloManager<T, Grid, Physics>::ApplyWaveCompletions(wave::CompletedBatch<T> &completed, MonteCarloStepFinalData &stepData)
{
    const VOLT::Region profileRegion("storm/host_events");
    if(completed.terminals.empty() and completed.fallbacks.empty() and completed.remotes.empty())
    {
        return;
    }

    const TransportStepContext context{};
    std::vector<MCParticle> bounced;
    const std::chrono::steady_clock::time_point hostEventStart = std::chrono::steady_clock::now();
    auto ensureHostIdentity = [this](MCParticle &particle)
    {
        if(particle.id == std::numeric_limits<particle_id_t>::max())
        {
#ifdef STORM_WITH_MPI
            particle.rank = this->rankWorld;
#endif
            particle.id = this->myIDCounter++;
        }
    };

    auto processFallbacks = [this, &stepData, &context, &bounced, &ensureHostIdentity](const wave::HostView<wave::CompletedTransport<T>> transports)
    {
        for(const wave::CompletedTransport<T> &transported : transports)
        {
            if(transported.result.error != wave::TransportError::HostFallback)
            {
                STORMError eo("MonteCarloManager: non-fallback packet in fallback batch");
                eo.addEntry("Rank", this->rankWorld);
                eo.addEntry("Transport error", static_cast<int>(transported.result.error));
                throw eo;
            }
            MCParticle particle = transported.particle;
            ensureHostIdentity(particle);
            std::vector<MCParticle> particlesToAdd;
            StepResult functionality = this->physics->step(particle, particlesToAdd);
            if(functionality.change == ParticleStatus::NO_CELL_MOVE or
               this->ApplyTransportEvent(particle, functionality, stepData, context) == TransportEventAction::Continue)
            {
                bounced.push_back(std::move(particle));
            }
            this->localDecrementAmount -= static_cast<CompletionCounter>(particlesToAdd.size());
            this->dynamicallyAdded += particlesToAdd.size();
            for(MCParticle &extra : particlesToAdd)
            {
                ensureHostIdentity(extra);
                bounced.push_back(std::move(extra));
            }
        }
    };

    auto processOrdinary = [this, &stepData, &context, &bounced, &ensureHostIdentity](const wave::HostView<wave::CompletedTransport<T>> transports)
    {
        for(const wave::CompletedTransport<T> &transported : transports)
        {
            if(transported.result.error != wave::TransportError::None)
            {
                STORMError eo("MonteCarloManager: device grey transport failed");
                eo.addEntry("Rank", this->rankWorld);
                eo.addEntry("Cell index", transported.particle.cellIndex);
                eo.addEntry("Transport error", static_cast<int>(transported.result.error));
                throw eo;
            }

            MCParticle particle = transported.particle;
            ensureHostIdentity(particle);
            if(transported.result.step.change == ParticleStatus::NO_CELL_MOVE or
               this->ApplyTransportEvent(particle, transported.result.step, stepData, context) == TransportEventAction::Continue)
            {
                bounced.push_back(std::move(particle));
            }
        }
    };

    processFallbacks(completed.fallbacks);
    processOrdinary(completed.terminals);
    processOrdinary(completed.remotes);
    this->gpuHostEventSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - hostEventStart).count();

    if(not bounced.empty())
    {
        this->gpuIngestCount += bounced.size();
        this->waveTransport->Ingest(bounced);
    }
}

template<typename T, typename Grid, typename Physics>
void MonteCarloManager<T, Grid, Physics>::DrainDeviceCensus(MonteCarloStepFinalData &stepData)
{
    if(not this->waveTransport)
    {
        return;
    }
    wave::CompletedBatch<T> census = this->waveTransport->FlushPendingCensus();
    if(census.census.empty())
    {
        return;
    }
    stepData.remaining.reserve(stepData.remaining.size() + census.census.size());
    for(std::size_t i = 0; i < census.census.size(); ++i)
    {
        MCParticle particle = census.census[i];
        if(particle.id == std::numeric_limits<particle_id_t>::max())
        {
#ifdef STORM_WITH_MPI
            particle.rank = this->rankWorld;
#endif
            particle.id = this->myIDCounter++;
        }
        stepData.remaining.push_back(std::move(particle));
    }
}

template<typename T, typename Grid, typename Physics>
bool MonteCarloManager<T, Grid, Physics>::HandleAll(MonteCarloStepFinalData &stepData)
{
    if constexpr(wave::HasWaveTransport<Physics>::value)
    {
        if(this->physics->UsesWaveTransport())
        {
            this->TransportOnDevice(stepData);
            return not this->waveTransport->Busy();
        }
    }

    std::vector<MCParticle> &particlesToAdd = this->particlesToAdd;
    size_t &progressStepCounter = this->progressStepCounter;
#if defined(STORM_DEBUG) && defined(STORM_WITH_MPI)
    ++this->hostTransportVisit;
#endif
    bool isEmpty = true;
    // The ranks whose particles (this rank's own, or those a neighbor sent) are transported, a batch of each per round,
    // until none has any left; only then are the queues looked at again (fewer, larger batches)
    const auto hasParticles = [this](rank_t rank)
    {
        return not this->detachedRankParticles[static_cast<size_t>(rank)].empty() or this->engine->LocalSize(rank) != 0;
    };
    if(this->transportRanks.empty())
    {
        for(const rank_t rank : this->neighbors)
        {
            if(hasParticles(rank))
            {
                this->transportRanks.push_back(rank);
            }
        }
        if(hasParticles(this->rankWorld))
        {
            this->transportRanks.push_back(this->rankWorld);
        }
    }
    for(const rank_t rank : this->transportRanks)
    {
        std::vector<MCParticle> &localParticles = this->detachedRankParticles[static_cast<size_t>(rank)];
        if(localParticles.empty())
        {
            this->engine->Detach(rank, localParticles);
        }

        // Transports a particle until it leaves this rank's loop (censused, removed, or sent)
        auto processParticle = [&](MCParticle &particle, [[maybe_unused]] size_t particleIndex)
        {
            try
            {
#if defined(STORM_DEBUG) && defined(STORM_WITH_MPI)
                if(particle.lastSeen == this->hostTransportVisit and particle.lastSeenRank == this->rankWorld)
                {
                    STORMError eo("Particle was already handled in this transport pass");
                    eo.addEntry("My Rank", this->rankWorld);
                    eo.addEntry("Particle", particle);
                    eo.addEntry("Iteration", this->iteration);
                    eo.addEntry("In Rank Buffer (1)", particle.lastSeenRankBuf);
                    eo.addEntry("In List Index (1)", particle.lastSeenIndex);
                    eo.addEntry("In Rank Buffer (2)", rank);
                    eo.addEntry("In List Index (2)", particleIndex);
                    throw eo;
                }
                particle.lastSeen = this->hostTransportVisit;
                particle.lastSeenRankBuf = rank;
                particle.lastSeenRank = this->rankWorld;
                particle.lastSeenIndex = particleIndex;
#endif // STORM_DEBUG

                isEmpty = false;
                constexpr size_t communicationProgressInterval = 1024;
                constexpr size_t stuckParticleWarnInterval = 256 * 1024;
                while(true)
                {
                    ++progressStepCounter;
                    if((progressStepCounter % communicationProgressInterval) == 0)
                    {
                        // Histories in opaque material can outlast an entire
                        // batch. Progress queued sends and reallocations as
                        // well as completion queues while they are running.
                        this->engine->Progress();
                        this->engine->Flush(false);
                    }
                    if((progressStepCounter % stuckParticleWarnInterval) == 0 && particle.steps > 100000)
                    {
                        std::cerr << "[StuckParticle] rank=" << this->rankWorld
                                  << " localPts=" << this->grid.GetPointNo()
                                  << " " << particle
                                  << " freq=" << particle.frequency
                                  << " w/w0=" << (particle.initialWeight > 0 ? particle.weight / particle.initialWeight : 0.0) << std::endl;
                        std::string accelInfo = this->physics->getAccelerationDebugInfo(particle.cellIndex, particle.frequency);
                        if(!accelInfo.empty())
                        {
                            std::cerr << accelInfo << std::endl;
                        }
                        std::cerr << std::endl;
                    }

                    particle.steps++;
                    this->cellsStepsCounters[particle.cellIndex]++;

#if defined(STORM_DEBUG) && defined(STORM_WITH_MPI)
                    if(particle.cellIndex >= this->nCells)
                    {
                        STORMError eo("Particle has invalid cell index (ghost)");
                        eo.addEntry("Particle", particle);
                        eo.addEntry("Cell Index", particle.cellIndex);
                        eo.addEntry("Rank", this->rankWorld);
                        eo.addEntry("Buffer of Rank", rank);
                        throw eo;
                    }
                    if(particle.removedFromRank)
                    {
                        STORMError eo("Particle was removed from rank, but still in the list");
                        eo.addEntry("Particle", particle);
                        eo.addEntry("Rank", this->rankWorld);
                        eo.addEntry("Buffer of Rank", rank);
                        throw eo;
                    }
                    if(not particle.checkedHere)
                    {
                        if(particle.nextRank != this->rankWorld)
                        {
                            STORMError eo("Particle Arrived to a Wrong Rank After Transfer");
                            eo.addEntry("Particle", particle);
                            eo.addEntry("Origin", particle.sentByRank);
                            eo.addEntry("Particle Previous Location", particle.previousLocation);
                            eo.addEntry("Cell Index In Origin (Before Movement)", particle.cellIndexInPrevRank);
                            eo.addEntry("Expected", particle.nextRank);
                            eo.addEntry("Got (me)", this->rankWorld);
                            eo.addEntry("The Particle Index In Last Rank", particle.particleIndexInLastRank);
                            eo.addEntry("Particle Index In This Rank", particleIndex);
                            eo.addEntry("The Particle TH In Last Rank", particle.particleTHInLastRank);
                            eo.addEntry("Particle TH In This Rank", particleIndex);
                            eo.addEntry("New Cell Index Should Be", particle.cellIndex);
                            eo.addEntry("New Cell Value Should Be", particle.newCellValue);
                            throw eo;
                        }
                        particle.checkedHere = true;
                        particle.nextRank = std::numeric_limits<rank_t>::max();
                        particle.removedFromRank = false;
                        particle.sentByRank = std::numeric_limits<rank_t>::max();
                    }
                    if(not this->grid.IsPointInCell(particle.location, particle.cellIndex))
                    {
                        const T &declaredCell = this->grid.GetMeshPoint(particle.cellIndex);
                        size_t containingIdx = this->grid.GetContainingCell(particle.location);
                        const T &containingCell = this->grid.GetMeshPoint(containingIdx);
                        if(containingIdx != particle.cellIndex and
                           not this->grid.IsPointInCell(particle.location, containingIdx))
                        {
                            STORMError eo("Particle Arrived to a Wrong Rank After Transfer");
                            eo.addEntry("My Rank", this->rankWorld);
                            eo.addEntry("Transferred From Rank", rank);
                            eo.addEntry("Particle", particle);
                            eo.addEntry("Cell Index Transffered From Previous Rank", particle.cellIndexInPrevRank);
                            eo.addEntry("Ghost Index In Previous Rank", particle.ghostIndex);
                            eo.addEntry("New Cell Value Should Be", particle.newCellValue);
                            eo.addEntry("Declared Cell Index", particle.cellIndex);
                            eo.addEntry("Declared Cell", declaredCell);
                            eo.addEntry("Declared Cell - Distance", abs(declaredCell - particle.location));
                            eo.addEntry("Real Containing Cell Index", containingIdx);
                            eo.addEntry("Real Containing Cell", containingCell);
                            eo.addEntry("Real Cell - Distance", abs(containingCell - particle.location));
                            eo.addEntry("Particle Previous Location", particle.previousLocation);
                            eo.addEntry("Particle Previous Cell Index", particle.cellIndexInPrevRank);
                            throw eo;
                        }
                    }
#endif // STORM_DEBUG

#ifdef STORM_DEBUG
                    T prevLoc = particle.location;
#ifdef STORM_WITH_MPI
                    particle.previousLocation = particle.location;
#endif
#endif // STORM_DEBUG

#ifdef STORM_DEBUG
                    const T beforeStepLocation = particle.location;
                    const T beforeStepVelocity = particle.velocity;
                    const dt_t beforeStepTimeLeft = particle.timeLeft;
                    if(__builtin_expect(this->grid.IsPointOutsideBox(particle.location), 0))
                    {
                        auto const [boxLL, boxUR] = this->grid.GetBoxCoordinates();
                        double relDrift = 0.0;
                        double maxAxisRelDrift = 0.0;
                        ComputeBoxDriftDiagnostics(particle.location, boxLL, boxUR, relDrift, maxAxisRelDrift);

                        STORMError eo("MonteCarloManager: particle outside box before physics step");
                        eo.addEntry("Rank", this->rankWorld);
                        eo.addEntry("Particle before step", particle);
                        eo.addEntry("Location before step", beforeStepLocation);
                        eo.addEntry("Velocity before step", beforeStepVelocity);
                        eo.addEntry("Time left before step", beforeStepTimeLeft);
                        eo.addEntry("Box lower", boxLL);
                        eo.addEntry("Box upper", boxUR);
                        eo.addEntry("Relative drift", relDrift);
                        eo.addEntry("Max axis relative drift", maxAxisRelDrift);
                        eo.addEntry("Cell count", this->nCells);
                        if(particle.cellIndex < this->nCells)
                        {
                            eo.addEntry("Cell index", particle.cellIndex);
                            eo.addEntry("Cell center", this->grid.GetMeshPoint(particle.cellIndex));
                            eo.addEntry("Inside declared cell before step", this->grid.IsPointInCell(particle.location, particle.cellIndex));
                        }
                        throw eo;
                    }
#endif // STORM_DEBUG

                    StepResult functionality = this->physics->step(particle, particlesToAdd);

#ifdef STORM_DEBUG
                    if(__builtin_expect(functionality.change != ParticleStatus::REMOVE &&
                                            functionality.change != ParticleStatus::CELL_MOVE &&
                                            this->grid.IsPointOutsideBox(particle.location),
                                        0))
                    {
                        auto const [boxLL, boxUR] = this->grid.GetBoxCoordinates();
                        double relDrift = 0.0;
                        double maxAxisRelDrift = 0.0;
                        ComputeBoxDriftDiagnostics(particle.location, boxLL, boxUR, relDrift, maxAxisRelDrift);

                        STORMError eo("MonteCarloManager: physics step moved particle outside the box");
                        eo.addEntry("Rank", this->rankWorld);
                        eo.addEntry("Particle after step", particle);
                        eo.addEntry("Functionality", ParticleStatusToString(functionality.change));
                        eo.addEntry("Next cell index", functionality.nextCellIndex);
                        eo.addEntry("Location before step", beforeStepLocation);
                        eo.addEntry("Velocity before step", beforeStepVelocity);
                        eo.addEntry("Time left before step", beforeStepTimeLeft);
                        eo.addEntry("Box lower", boxLL);
                        eo.addEntry("Box upper", boxUR);
                        eo.addEntry("Relative drift", relDrift);
                        eo.addEntry("Max axis relative drift", maxAxisRelDrift);
                        eo.addEntry("Cell count", this->nCells);
                        if(particle.cellIndex < this->nCells)
                        {
                            eo.addEntry("Cell index", particle.cellIndex);
                            eo.addEntry("Cell center", this->grid.GetMeshPoint(particle.cellIndex));
                            eo.addEntry("Inside declared cell after step", this->grid.IsPointInCell(particle.location, particle.cellIndex));
                        }
                        throw eo;
                    }
#endif // STORM_DEBUG

#ifdef STORM_WITH_TRACING_HISTORY
                    particle.recordHistory(particle.cellIndex, static_cast<int>(this->rankWorld), static_cast<int>(functionality.change));
#endif // STORM_WITH_TRACING_HISTORY

                    TransportStepContext context;
#ifdef STORM_DEBUG
                    context.beforeStepLocation = beforeStepLocation;
                    context.beforeStepVelocity = beforeStepVelocity;
                    context.beforeStepTimeLeft = beforeStepTimeLeft;
                    context.previousLocation = prevLoc;
                    context.particleIndex = particleIndex;
#endif // STORM_DEBUG

                    if(this->ApplyTransportEvent(particle, functionality, stepData, context) == TransportEventAction::Finished)
                    {
                        break;
                    }
                }
            }
            catch(STORMError &eo)
            {
                eo.addEntry("Particle list index", particleIndex);
                eo.addEntry("Handler rank buffer", rank);
                throw eo;
            }
        };
        const size_t particleCount = std::min(std::max<size_t>(1, this->config.localTransportBatchSize), localParticles.size());
        for(size_t processed = 0; processed < particleCount; ++processed)
        {
            processParticle(localParticles.back(), localParticles.size() - 1);
            localParticles.pop_back();
        }
    }
    this->transportRanks.erase(std::remove_if(this->transportRanks.begin(), this->transportRanks.end(),
                                              [&](rank_t rank) { return not hasParticles(rank); }),
                               this->transportRanks.end());

    if(not particlesToAdd.empty())
    {
        this->dynamicallyAdded += particlesToAdd.size();
        this->AddParticles(std::move(particlesToAdd));
        return false;
    }
    return isEmpty;
}

#endif // STORM_MONTE_CARLO_TRANSPORT_HPP
