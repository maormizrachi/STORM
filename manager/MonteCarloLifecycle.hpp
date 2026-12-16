#ifndef STORM_MONTE_CARLO_LIFECYCLE_HPP
#define STORM_MONTE_CARLO_LIFECYCLE_HPP

template<typename T, typename Grid, typename Physics>
void MonteCarloManager<T, Grid, Physics>::step(dt_t fullDt)
{
    const VOLT::Region profileRegion("storm/step");
    std::chrono::high_resolution_clock::time_point stepStart = std::chrono::high_resolution_clock::now();

    this->nCells = this->grid.GetPointNo();
#ifdef STORM_WITH_MPI
    if(this->commWorld != MPI_COMM_NULL)
    {
        this->ranksGhostMap = GetGhostMap(this->grid);
    }
#endif
    this->UploadGhostRoutes();
    std::tie(this->ll, this->ur) = this->grid.GetBoxCoordinates();

    if(this->censusRemapPending)
    {
        this->engine->AddPeers(this->censusPeers);
    }
    this->engine->Prepare();
    this->neighbors = this->engine->Neighbors();
    this->transportRanks.clear();
    const bool reuseDeviceCensus = this->deviceCensusValid and not this->particlesChanged and this->waveTransport;
    if(this->deviceCensusValid and not reuseDeviceCensus)
    {
        this->MaterializeDeviceCensus();
    }
    this->gpuPackSeconds = 0.0;
    this->gpuDeviceSeconds = 0.0;
    this->gpuCopyBackSeconds = 0.0;
    this->gpuHostEventSeconds = 0.0;
    this->gpuLaunchCount = 0;
    this->gpuParticleCount = 0;
    this->gpuIngestCount = 0;
    this->gpuPhysicsStepCount = 0;
    this->gpuElidedRemovalCount = 0;
    if(this->waveTransport)
    {
        if(reuseDeviceCensus)
        {
            this->waveTransport->ResetStepMetrics();
        }
        else
        {
            this->waveTransport->Reset();
        }
    }
    this->loopCommunicationSeconds = 0.0;
    this->loopAmountSeconds = 0.0;
    this->loopHandleSeconds = 0.0;
    this->loopMergeSeconds = 0.0;
    this->loopRounds = 0;
    this->loopIdleRounds = 0;

    bool didRebalance = false;
#ifdef STORM_WITH_MPI
    if(this->commWorld != MPI_COMM_NULL)
    {
        didRebalance = this->grid.DidRebalance() && this->lastBuildGeneration != this->grid.GetBuildGeneration();
        this->lastBuildGeneration = this->grid.GetBuildGeneration();
    }
#endif
    if(didRebalance)
    {
        this->engine->ShrinkBuffers();
    }

    size_t initialParticlesNum = reuseDeviceCensus
                                     ? this->waveTransport->PendingCensusCount()
                                     : this->ownedParticles.size();
    this->initialParticleCount = initialParticlesNum;
    this->cellsParticleCounters.assign(this->nCells, 0);
    if(this->censusRemapPending)
    {
        if(not reuseDeviceCensus)
        {
            STORMError eo("MonteCarloManager::step: a census to move through a rebalance is not where the transport keeps it");
            throw eo;
        }
        // The packets of cells now on other ranks leave for them in the first transport round
        this->waveTransport->RemapPendingCensus(this->censusDestinations, this->rankWorld, fullDt);
        this->cellsParticleCounters = std::move(this->remappedCensusCellCounts);
        this->cellsParticleCounters.resize(this->nCells, 0);
        this->censusRemapPending = false;
        std::vector<CellDestination>().swap(this->censusDestinations);
        this->censusPeers.clear();
    }
    else if(reuseDeviceCensus)
    {
        this->waveTransport->CopyPendingCensusCellCounts(this->nCells, this->cellsParticleCounters);
    }
    else
    {
        for(const MCParticle &p : this->ownedParticles)
        {
            this->cellsParticleCounters[p.cellIndex]++;
        }
    }
    if(reuseDeviceCensus)
    {
        this->waveTransport->PromotePendingCensus(fullDt);
        this->deviceCensusValid = false;
        this->ownedParticles.clear();
        this->hostParticlesValid = false;
    }
    else if constexpr(wave::HasWaveTransport<Physics>::value)
    {
        if(this->physics->UsesWaveTransport())
        {
            this->StageLocalParticlesForDevice(std::move(this->ownedParticles), false);
        }
        else
        {
            this->PutSelfParticles(std::move(this->ownedParticles));
        }
    }
    else
    {
        this->PutSelfParticles(std::move(this->ownedParticles));
    }
    this->hostParticlesValid = false;
    this->particlesChanged = false;
    this->physics->updateGridData();

    // Per-step state; the transport of every generation batch adds to it.
    this->currentStep++;
    this->allStepsCounter = 0;
    this->cellsStepsCounters.assign(this->nCells, 0);
    this->preStepParticleCount = 0;
    this->startParticleCount = 0;
    this->stepPendingInitialParticles = initialParticlesNum;
    this->stepGenerationBatches = 0;
    this->stepLoopSeconds = 0.0;
    double batchTransportSeconds = 0.0;
    MonteCarloStepFinalData data;

    // Generation batching: a physics that supports it hands its new
    // particles over in batches of about config.maxGeneratedParticlesPerRank
    // per rank, each transported to completion before the next is generated,
    // so a generation never holds all its particles at once. Works on both
    // host transport and WaveTransport whenever source generation runs on host.
    this->stepBatchGeneration = this->config.maxGeneratedParticlesPerRank > 0;
    if constexpr(wave::HasWaveSourceGeneration<Physics, T>::value)
    {
        if(this->physics->SupportsWaveSourceGeneration())
        {
            this->stepBatchGeneration = false;
        }
    }
    if(this->stepBatchGeneration)
    {
        this->physics->setGenerationBatchSink(
            [this, &data, &batchTransportSeconds, fullDt](std::vector<MCParticle> &batch)
            {
                const std::chrono::high_resolution_clock::time_point batchStart =
                    std::chrono::high_resolution_clock::now();
                this->TransportGenerated(std::move(batch), 0, data, fullDt);
                batch.clear();
                batchTransportSeconds += std::chrono::duration<double>(
                    std::chrono::high_resolution_clock::now() - batchStart).count();
            },
            this->config.maxGeneratedParticlesPerRank);
    }
    // The sink must not outlive this step (it holds references into it).
    struct SinkReset
    {
        Physics *physics;
        bool active;
        ~SinkReset()
        {
            if(active)
            {
                physics->setGenerationBatchSink(nullptr, 0);
            }
        }
    } sinkReset{this->physics.get(), this->stepBatchGeneration};

    std::chrono::high_resolution_clock::time_point generationStart = std::chrono::high_resolution_clock::now();
    std::vector<MCParticle> newParticles1;
    std::size_t deviceEmitted = 0;
    {
        const VOLT::Region profileRegion("storm/generation");
        if constexpr(wave::HasWaveSourceGeneration<Physics, T>::value)
        {
            if(this->physics->SupportsWaveSourceGeneration())
            {
                wave::WaveSourceContext<T> context;
                context.transport = &this->WaveTransport();
                context.firstParticleId =
                    static_cast<particle_id_t>(this->myIDCounter);
                context.rank = this->rankWorld;
                context.fullDt = fullDt;
                newParticles1 = this->physics->preStepWave(context);
                deviceEmitted = context.emittedCount;
                this->myIDCounter += deviceEmitted;
            }
            else
            {
                newParticles1 = this->physics->preStep(fullDt);
            }
        }
        else
        {
            newParticles1 = this->physics->preStep(fullDt);
        }
    }
    double generationSeconds = std::chrono::duration<double>(
                                   std::chrono::high_resolution_clock::now() - generationStart)
                                   .count()
                               - batchTransportSeconds;
    if(this->stepBatchGeneration)
    {
        this->physics->setGenerationBatchSink(nullptr, 0);
        sinkReset.active = false;
    }

    this->TransportGenerated(std::move(newParticles1), deviceEmitted, data, fullDt);

    const double loopTime = this->stepLoopSeconds;
    double deviceCensusDrainSeconds = 0.0;
    bool usedDeviceCensusPostStep = false;
    bool usedDevicePopulationControl = false;
    bool retainDeviceCensus = false;
    {
        const VOLT::Region profileRegion("storm/census/device_post_step");
        const std::chrono::high_resolution_clock::time_point deviceCensusStart =
            std::chrono::high_resolution_clock::now();
        if constexpr(wave::HasWaveCensusPostStep<Physics>::value)
        {
            bool canUseDevicePostStep =
                this->physics->SupportsWaveCensusPostStep() &&
                data.remaining.empty();
#ifdef STORM_WITH_MPI
            // Device activation may run collectives, and data.remaining is a
            // per-rank quantity, so the whole communicator has to agree before
            // any rank enters activateWave.
            int deviceCensusVote = canUseDevicePostStep ? 1 : 0;
            this->engine->Reduce(&deviceCensusVote, &deviceCensusVote, 1, Reduction::Min, true);
            canUseDevicePostStep = (deviceCensusVote != 0);
#endif
            if(canUseDevicePostStep)
            {
                if(this->populationControl->SupportsDeviceActivation())
                {
                    wave::WavePopulationContext<T> context;
                    context.transport = this->waveTransport.get();
                    context.cellCount = this->nCells;
                    context.activationEpoch =
                        this->populationActivationEpoch;
                    context.rank = this->rankWorld;
#ifdef STORM_WITH_MPI
                    context.communicator = this->commWorld;
#endif
                    this->populationControl->activateWave(context);
                    ++this->populationActivationEpoch;
                    usedDevicePopulationControl = true;
                }
                if(this->populationControl->IsIdentity() ||
                   usedDevicePopulationControl)
                {
                    this->physics->postStepWithDeviceCensus(
                        data.remaining, fullDt);
                    usedDeviceCensusPostStep = true;
                }
            }
        }
        retainDeviceCensus = usedDeviceCensusPostStep and data.remaining.empty();
        if(not retainDeviceCensus and not usedDevicePopulationControl)
        {
            this->DrainDeviceCensus(data);
        }
        deviceCensusDrainSeconds = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - deviceCensusStart).count();
    }
    unsigned long long localStepCount = this->gpuPhysicsStepCount;
    for(size_t counter : this->cellsStepsCounters)
    {
        localStepCount += counter;
    }
    // Export after counting the rank-wide GPU work above, to avoid counting it twice.
    if(this->waveTransport)
        this->waveTransport->AddCellSteps(this->cellsStepsCounters);
    wave::WaveTransportMetrics executorMetrics;
    if(this->waveTransport)
    {
        executorMetrics = this->waveTransport->Metrics();
        this->gpuLastStepMaxActive = executorMetrics.maxActiveCount;
    }

    std::chrono::high_resolution_clock::time_point censusStart = std::chrono::high_resolution_clock::now();
    const double setupSeconds = std::chrono::duration<double>(censusStart - stepStart).count()
                                - generationSeconds - loopTime - deviceCensusDrainSeconds;
    // Snapshot the step diagnostics now and reduce them to rank 0 after the
    // census, one collective per operation and value type. Each buffer is a
    // concatenation of the blocks unpacked before printing.
    double localTimeMax[12] = {
        // GPU transport: pack, device+compact, compact-copy, host-events
        this->gpuPackSeconds, this->gpuDeviceSeconds, this->gpuCopyBackSeconds, this->gpuHostEventSeconds,
        // loop split: communication, amount, handle, merge
        this->loopCommunicationSeconds, this->loopAmountSeconds, this->loopHandleSeconds, this->loopMergeSeconds,
        // step: setup, generation, loop, census (set after the census)
        setupSeconds, generationSeconds, loopTime, 0.0};
    double localTimeMin[4];
    std::copy_n(localTimeMax + 4, 4, localTimeMin); // loop split
    unsigned long long localCountMax[5] = {
        localStepCount,
        static_cast<unsigned long long>(executorMetrics.maxIngestCount),
        static_cast<unsigned long long>(executorMetrics.maxActiveCount),
        this->loopRounds,
        this->loopIdleRounds};
    unsigned long long localCountSum[17] = {
        localStepCount,
        this->gpuLaunchCount,
        this->gpuParticleCount,
        this->gpuIngestCount,
        static_cast<unsigned long long>(executorMetrics.h2dBytes),
        static_cast<unsigned long long>(executorMetrics.d2hBytes + this->gpuDeferredD2HBytes),
        static_cast<unsigned long long>(executorMetrics.eliminatedHostCopyBytes),
        static_cast<unsigned long long>(executorMetrics.reallocationCount),
        static_cast<unsigned long long>(executorMetrics.synchronizationCount),
        static_cast<unsigned long long>(executorMetrics.terminalCount),
        static_cast<unsigned long long>(executorMetrics.fallbackCount),
        static_cast<unsigned long long>(executorMetrics.remoteCount),
        static_cast<unsigned long long>(executorMetrics.censusCopyCount),
        static_cast<unsigned long long>(executorMetrics.splitCreatedCount),
        this->gpuElidedRemovalCount,
        this->loopRounds,
        this->loopIdleRounds};
    this->gpuDeferredD2HBytes = 0;

    {
        const VOLT::Region profileRegion("storm/census");
        if(retainDeviceCensus)
        {
            this->ownedParticles.clear();
            this->hostParticlesValid = false;
            this->deviceCensusValid = true;
            const std::size_t assigned = this->waveTransport->AssignPendingCensusIdentities(this->rankWorld, static_cast<particle_id_t>(this->myIDCounter));
            this->myIDCounter += assigned;
        }
        else
        {
            if(usedDeviceCensusPostStep and (this->populationControl->IsIdentity() or usedDevicePopulationControl))
            {
                this->ownedParticles = std::move(data.remaining);
            }
            else
            {
                this->ownedParticles = this->populationControl->activate(data.remaining);
            }
            this->hostParticlesValid = true;
            this->deviceCensusValid = false;
            if(not usedDeviceCensusPostStep)
            {
                this->physics->postStep(this->ownedParticles, fullDt);
            }
        }
    }
    double censusSeconds = deviceCensusDrainSeconds +
                           std::chrono::duration<double>(
                               std::chrono::high_resolution_clock::now() - censusStart)
                               .count();

    localTimeMax[11] = censusSeconds;
    double timeMax[12] = {}, timeMin[4] = {};
    unsigned long long countMax[5] = {}, countSum[17] = {};
    this->engine->Reduce(localTimeMax, timeMax, 12, Reduction::Max);
    this->engine->Reduce(localTimeMin, timeMin, 4, Reduction::Min);
    this->engine->Reduce(localCountMax, countMax, 5, Reduction::Max);
    this->engine->Reduce(localCountSum, countSum, 17, Reduction::Sum);
    if(this->rankWorld == 0)
    {
        const double *maximumGpuTimes = timeMax, *maximumLoopTimes = timeMax + 4, *maximumStepTimes = timeMax + 8;
        const double *minimumLoopTimes = timeMin;
        const unsigned long long *globalStagingMaxima = countMax + 1, *maximumRounds = countMax + 3;
        const unsigned long long *globalGpuCounts = countSum + 1, *totalRounds = countSum + 15;
        const double maxSteps = static_cast<double>(countMax[0]);
        const double avgSteps = static_cast<double>(countSum[0]) / this->sizeWorld;
        std::cout << "Loop time: " << loopTime << " seconds, max steps: " << maxSteps << ", avg steps: " << avgSteps;
        if(this->stepBatchGeneration)
        {
            std::cout << ", generation batches: " << this->stepGenerationBatches;
        }
        std::cout << std::endl;

        const unsigned long long globalGpuLaunches = globalGpuCounts[0];
        const unsigned long long globalGpuParticles = globalGpuCounts[1];
        const unsigned long long globalGpuIngest = globalGpuCounts[2];
        if(globalGpuParticles > 0)
        {
            const double particlesPerLaunch = static_cast<double>(globalGpuParticles) / static_cast<double>(globalGpuLaunches);
            const double packPerLaunch = (globalGpuLaunches > 0) ? static_cast<double>(globalGpuIngest) / static_cast<double>(globalGpuLaunches) : 0.0;
            std::cout << "GPU transport max-rank time: pack=" << maximumGpuTimes[0]
                      << " s, device+compact=" << maximumGpuTimes[1]
                      << " s, compact-copy=" << maximumGpuTimes[2]
                      << " s, host-events=" << maximumGpuTimes[3]
                      << " s; global launches=" << globalGpuLaunches
                      << ", launched=" << globalGpuParticles
                      << " (" << particlesPerLaunch << "/launch)"
                      << ", packed=" << globalGpuIngest
                      << " (" << packPerLaunch << "/launch)" << std::endl;
            std::cout << "GPU staging totals: h2d_bytes="
                      << globalGpuCounts[3]
                      << " d2h_bytes=" << globalGpuCounts[4]
                      << " host_copy_bytes_eliminated="
                      << globalGpuCounts[5]
                      << " reallocations=" << globalGpuCounts[6]
                      << " synchronizations=" << globalGpuCounts[7]
                      << " terminals=" << globalGpuCounts[8]
                      << " fallbacks=" << globalGpuCounts[9]
                      << " remotes=" << globalGpuCounts[10]
                      << " census=" << globalGpuCounts[11]
                      << " splits_created=" << globalGpuCounts[12]
                      << " removed_on_device=" << globalGpuCounts[13]
                      << " max_ingest=" << globalStagingMaxima[0]
                      << " max_active=" << globalStagingMaxima[1]
                      << std::endl;
        }

        std::cout << "MC loop split max-rank: rma=" << maximumLoopTimes[0]
                  << " s, amount=" << maximumLoopTimes[1]
                  << " s, handle=" << maximumLoopTimes[2]
                  << " s, merge=" << maximumLoopTimes[3]
                  << " s; min-rank: rma=" << minimumLoopTimes[0]
                  << " s, amount=" << minimumLoopTimes[1]
                  << " s, handle=" << minimumLoopTimes[2]
                  << " s; rounds max=" << maximumRounds[0]
                  << " idle_max=" << maximumRounds[1]
                  << " rounds_sum=" << totalRounds[0]
                  << " idle_sum=" << totalRounds[1] << std::endl;

        std::cout << "MC step max-rank time: setup=" << maximumStepTimes[0]
                  << " s, generation=" << maximumStepTimes[1]
                  << " s, loop=" << maximumStepTimes[2]
                  << " s, census=" << maximumStepTimes[3]
                  << " s" << std::endl;
    }

    size_t newParticlesNum = this->ownedParticles.size();
    if(retainDeviceCensus and this->waveTransport)
    {
        newParticlesNum += this->waveTransport->PendingCensusCount();
    }
    this->endParticleCount = newParticlesNum;

    if(this->engine->Pending())
    {
        throw STORMError("End of MonteCarloManager::step: communication is pending");
    }
#ifdef STORM_WITH_MPI
    this->amountManager.reset();
#endif
    for(rank_t rank = 0; rank < static_cast<rank_t>(this->detachedRankParticles.size()); rank++)
    {
        const std::vector<MCParticle> &particles = this->detachedRankParticles[static_cast<size_t>(rank)];
        if(not particles.empty())
        {
            STORMError eo("End of MonteCarloManager::step: detached particle list is not empty");
            eo.addEntry("Rank", this->rankWorld);
            eo.addEntry("Peer Rank", rank);
            eo.addEntry("Detached Particles", particles.size());
            throw eo;
        }
    }
    if(this->waveTransport and
       (this->waveTransport->Busy() or
        (this->waveTransport->PendingCensusCount() > 0 &&
         !this->deviceCensusValid)))
    {
        STORMError eo("End of MonteCarloManager::step: device particle pool is not empty");
        eo.addEntry("Rank", this->rankWorld);
        eo.addEntry("Device particles", this->waveTransport->ActiveCount());
        eo.addEntry("Pending census packets", this->waveTransport->PendingCensusCount());
        throw eo;
    }

    if(not didRebalance)
    {
        if(this->currentStep > 0 and this->config.shrinkBuffersCycle > 0 and this->currentStep % this->config.shrinkBuffersCycle == 0)
        {
            this->engine->ShrinkBuffers();
        }
    }

    this->particlesChanged = false;
}


// Transports one batch of newly generated particles (and, in the first batch
// of a step, the census particles step() queued) to completion. Every rank
// calls it the same number of times per step: the completion detection is
// collective. Per-step tallies (cell step counters, tracker, census in
// `data`) accumulate over the batches.
template<typename T, typename Grid, typename Physics>
void MonteCarloManager<T, Grid, Physics>::TransportGenerated(
    std::vector<MCParticle> &&newParticles1, std::size_t deviceEmitted,
    MonteCarloStepFinalData &data, dt_t fullDt)
{
    const size_t initialParticlesNum = this->stepPendingInitialParticles;
    this->stepPendingInitialParticles = 0;
    ++this->stepGenerationBatches;
    std::string batchLabel;
    if(this->stepBatchGeneration)
    {
        batchLabel = " batch=" + std::to_string(this->stepGenerationBatches);
    }
    size_t preStepParticlesNum = deviceEmitted + newParticles1.size();
    this->preStepParticleCount += preStepParticlesNum;
    if constexpr(wave::HasWaveSourceGeneration<Physics, T>::value)
    {
        if(deviceEmitted > 0)
        {
            const std::vector<std::size_t> &nPhotons = this->physics->getLastSourcePhotonsPerCell();
            const std::size_t n = (nPhotons.size() < this->cellsParticleCounters.size()) ? nPhotons.size() : this->cellsParticleCounters.size();
            for(std::size_t i = 0; i < n; ++i)
            {
                this->cellsParticleCounters[i] += nPhotons[i];
            }
        }
    }
    for(const MCParticle &p : newParticles1)
    {
        this->cellsParticleCounters[p.cellIndex]++;
    }
    this->startParticleCount += initialParticlesNum + preStepParticlesNum;
    this->beginningParticleCount = this->cellsParticleCounters;

    const unsigned long long localStartParticles = static_cast<unsigned long long>(initialParticlesNum + preStepParticlesNum);
    // Every rank needs the max to tell whether it holds it.
    unsigned long long maxStartParticles = 0;
    this->engine->Reduce(&localStartParticles, &maxStartParticles, 1, Reduction::Max, true);
    int maxStartRankCandidate = (localStartParticles == maxStartParticles) ? static_cast<int>(this->rankWorld) : std::numeric_limits<int>::max();
    int maxStartRank = 0;
    this->engine->Reduce(&maxStartRankCandidate, &maxStartRank, 1, Reduction::Min);
    unsigned long long particleTotals[3] = {
        static_cast<unsigned long long>(initialParticlesNum),
        static_cast<unsigned long long>(preStepParticlesNum),
        localStartParticles};
    this->engine->Reduce(particleTotals, particleTotals, 3, Reduction::Sum);
    const auto [globalInitialParticles, globalPreStepParticles, globalStartParticles] = particleTotals;
    if(this->rankWorld == 0)
    {
        const double averageStartParticles = static_cast<double>(globalStartParticles) / this->sizeWorld;
        const double maxToAverage = (averageStartParticles > 0) ? static_cast<double>(maxStartParticles) / averageStartParticles : 0.0;
        const double maxRawPayloadMiB = static_cast<double>(maxStartParticles) * sizeof(MCParticle) / (1 << 20);
        std::cout << "MC particle counts before transport:" << batchLabel
                  << " initial=" << globalInitialParticles
                  << " prestep_generated=" << globalPreStepParticles
                  << " active_after_prestep=" << globalStartParticles
                  << std::endl;
        std::cout << "MC particle distribution after generation:"
                  << " max=" << maxStartParticles
                  << " (rank " << maxStartRank << ")"
                  << " avg=" << averageStartParticles
                  << " max/avg=" << maxToAverage
                  << " particle_size=" << sizeof(MCParticle) << " B"
                  << " max_raw_payload=" << maxRawPayloadMiB << " MiB"
                  << std::endl;
    }

    this->iteration = 0;
    this->dynamicallyAdded = 0;

    auto initializeParticle = [fullDt](MCParticle &particle)
    {
#if defined(STORM_DEBUG) && defined(STORM_WITH_MPI)
        particle.checkedHere = true;
        particle.nextRank = std::numeric_limits<rank_t>::max();
        particle.removedFromRank = false;
        particle.sentByRank = std::numeric_limits<rank_t>::max();
        particle.lastSeen = 0;
        particle.lastSeenRank = std::numeric_limits<rank_t>::max();
        particle.lastSeenRankBuf = std::numeric_limits<rank_t>::max();
        particle.lastSeenIndex = std::numeric_limits<size_t>::max();
#endif
#ifdef STORM_WITH_TRACING_HISTORY
        particle.tracingHistoryIndex = 0;
        particle.tracingHistoryCount = 0;
#endif
        particle.timeLeft = fullDt;
        particle.initialWeight = std::abs(particle.weight);
        particle.steps = 0;
    };

    this->engine->BeginTransport();
    // The packets already queued (in host or GPU memory) join the detached ones, to be initialized on the host
    for(rank_t rank = 0; rank < static_cast<rank_t>(this->detachedRankParticles.size()); rank++)
    {
        std::vector<MCParticle> queued;
        this->engine->Detach(rank, queued);
        std::vector<MCParticle> &detached = this->detachedRankParticles[static_cast<size_t>(rank)];
        detached.insert(detached.end(), queued.begin(), queued.end());
    }
    for(std::vector<MCParticle> &particles : this->detachedRankParticles)
    {
        for(MCParticle &particle : particles)
        {
            initializeParticle(particle);
        }
    }
    {
        if constexpr(wave::HasWaveTransport<Physics>::value)
        {
            if(this->physics->UsesWaveTransport() and this->config.wavePoolHeadroomFactor > 0.0 and this->stepGenerationBatches == 1)
            {
                const std::size_t batchCount = initialParticlesNum + preStepParticlesNum;
                const std::size_t peakEstimate = this->stepBatchGeneration
                    ? batchCount
                    : std::max(this->startParticleCount, this->gpuLastStepMaxActive);
                const std::size_t activeTarget =
                    static_cast<std::size_t>(std::ceil(static_cast<double>(peakEstimate) * this->config.wavePoolHeadroomFactor));
                this->WaveTransport().ReservePoolCapacity(activeTarget, std::max<std::size_t>(262144, this->config.localTransportBatchSize));
            }
            if(this->physics->UsesWaveTransport())
            {
                this->StageLocalParticlesForDevice(std::move(newParticles1), true);
            }
            else
            {
                this->AddParticles(std::move(newParticles1));
            }
        }
        else
        {
            this->AddParticles(std::move(newParticles1));
        }
        std::vector<MCParticle>().swap(newParticles1);
    }
    this->engine->Barrier();

    int64_t startingParticleNum = initialParticlesNum + preStepParticlesNum;

    this->localDecrementAmount = 0;
    this->engine->ResetCounterSnapshots();
#ifdef STORM_WITH_MPI
    this->amountManager.reset();
    if(this->commWorld != MPI_COMM_NULL)
    {
        this->amountManager = std::make_unique<AmountManager>(this->commWorld);
        this->amountManager->Initialize(startingParticleNum);
    }
#endif
    this->completionRemaining = startingParticleNum;
    this->completionDone = false;

    this->handlerMemoryBytes = this->engine->MemoryBytes();

    if(this->rankWorld == 0)
    {
        std::cout << "Communication memory on rank 0: " << this->engine->MemoryBytes()
                  << " bytes; starting local particles: " << initialParticlesNum + preStepParticlesNum << std::endl;
    }

    MEMORY_DEBUG_PRINT("Before main loop in MCM");

    const size_t amountProgressMinCycles = std::max<size_t>(1, this->config.amountProgressMinCycles);
    std::chrono::high_resolution_clock::time_point loopStart = std::chrono::high_resolution_clock::now();
    this->progressStartTime = loopStart;
    this->lastProgressPrintTime = 0.0;
    int64_t globalInitialForProgress = this->completionRemaining;
#ifdef STORM_WITH_MPI
    if(this->amountManager)
    {
        globalInitialForProgress = this->amountManager->GetValue();
    }
#endif
    this->progressStartParticles = globalInitialForProgress;
    this->progressRemovedCount = 0;

    auto buildProgressCounters = [this]()
    {
        std::array<unsigned long long, MC_PROGRESS_COUNTERS> counters{};
        counters[MC_PROGRESS_RW_STEPS] = static_cast<unsigned long long>(this->physics->getRandomWalkStepCount());
        counters[MC_PROGRESS_DDMC_STEPS] = static_cast<unsigned long long>(this->physics->getDDMCStepCount());
        counters[MC_PROGRESS_DDMC_LEAKS] = static_cast<unsigned long long>(this->physics->getDDMCLeakCount());
        counters[MC_PROGRESS_DDMC_CENSUS] = static_cast<unsigned long long>(this->physics->getDDMCCensusCount());
        counters[MC_PROGRESS_DDMC_UPSCATTER] = static_cast<unsigned long long>(this->physics->getDDMCUpscatterCount());
        counters[MC_PROGRESS_DDMC_FALLBACK] = static_cast<unsigned long long>(this->physics->getDDMCFallbackCount());
        return counters;
    };

    {
        const VOLT::Region profileRegion("storm/loop");
        try
        {
            while(
#ifdef STORM_WITH_MPI
                this->amountManager ? not this->amountManager->GetDoneRef() : not this->completionDone
#else
                not this->completionDone
#endif
            )
            {
                ++this->loopRounds;
                std::chrono::steady_clock::time_point phaseStart = std::chrono::steady_clock::now();

                this->engine->Progress();
                // MPI may leave the AVX state dirty (Open MPI's AVX reductions do), which slows the transport's math
                VOLT::ClearUpperAvxState();
                std::chrono::steady_clock::time_point handleStart = std::chrono::steady_clock::now();
                this->loopCommunicationSeconds += std::chrono::duration<double>(handleStart - phaseStart).count();

                // HandleAll returns true when this rank found nothing to transport.
                bool localWorkDone = this->HandleAll(data);
                phaseStart = std::chrono::steady_clock::now();
                this->loopHandleSeconds += std::chrono::duration<double>(phaseStart - handleStart).count();
                if(localWorkDone)
                {
                    ++this->loopIdleRounds;
                }

                this->engine->Poll();
                this->engine->Flush(localWorkDone);
                std::chrono::steady_clock::time_point amountStart = std::chrono::steady_clock::now();
                this->loopCommunicationSeconds += std::chrono::duration<double>(amountStart - phaseStart).count();

                this->completionRemaining -= this->localDecrementAmount;
#ifdef STORM_WITH_MPI
                if(this->amountManager)
                {
                    this->amountManager->Decrease(this->localDecrementAmount);
                }
#endif
                this->localDecrementAmount = 0;

                if(this->iteration % amountProgressMinCycles == 0)
                {
#ifdef STORM_WITH_MPI
                    if(this->amountManager)
                    {
                        this->amountManager->Progress();
                    }
#endif
                    this->loopAmountSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - amountStart).count();

                    std::chrono::high_resolution_clock::time_point now = std::chrono::high_resolution_clock::now();
                    double elapsedSeconds = std::chrono::duration<double>(now - this->progressStartTime).count();

                    std::array<unsigned long long, MC_PROGRESS_COUNTERS> localCounters = buildProgressCounters();
                    this->engine->PublishCounters(localCounters.data(), localCounters.size(), elapsedSeconds);

                    if(this->rankWorld == 0 && elapsedSeconds - this->lastProgressPrintTime >= 10.0)
                    {
                        this->lastProgressPrintTime = elapsedSeconds;
                        std::vector<unsigned long long> globalCounters = this->engine->CounterTotals();
                        int64_t globalRemaining = this->completionRemaining;
#ifdef STORM_WITH_MPI
                        if(this->amountManager)
                        {
                            globalRemaining = this->amountManager->GetValue();
                        }
#endif
                        int64_t globalDone = globalInitialForProgress - globalRemaining;
                        double doneFraction = (globalInitialForProgress > 0) ? static_cast<double>(globalDone) / static_cast<double>(globalInitialForProgress) : 0.0;
                        double rate = (elapsedSeconds > 0) ? static_cast<double>(globalDone) / elapsedSeconds : 0.0;
                        double eta = (rate > 0) ? static_cast<double>(globalRemaining) / rate : 0.0;
                        size_t localRemaining = this->engine->LocalSize(this->rankWorld);
                        std::cerr << "[Progress] ~"
                                  << (doneFraction * 100.0) << "% done, "
                                  << elapsedSeconds << "s elapsed, "
                                  << "~" << eta << "s ETA, "
                                  << "global_done=" << globalDone << "/" << globalInitialForProgress
                                  << " rank0_local_remaining=" << localRemaining
                                  << " rw_steps_total=" << globalCounters[MC_PROGRESS_RW_STEPS]
                                  << " ddmc_steps_total=" << globalCounters[MC_PROGRESS_DDMC_STEPS]
                                  << " ddmc_leaks=" << globalCounters[MC_PROGRESS_DDMC_LEAKS]
                                  << " ddmc_census=" << globalCounters[MC_PROGRESS_DDMC_CENSUS]
                                  << " ddmc_upscatter=" << globalCounters[MC_PROGRESS_DDMC_UPSCATTER]
                                  << " ddmc_fallback=" << globalCounters[MC_PROGRESS_DDMC_FALLBACK]
                                  << " eta_is_count_based=1"
                                  << std::endl;
                    }
                }

                bool needsCompletionVerification = this->completionRemaining == 0;
#ifdef STORM_WITH_MPI
                if(this->amountManager)
                {
                    needsCompletionVerification = this->amountManager->GetVerifyRef();
                }
#endif
                if(needsCompletionVerification)
                {
                    // A round of transport right before voting: the vote is about every queue, as it is now
                    const auto verifyHandleStart = std::chrono::steady_clock::now();
                    const bool verificationWorkDone = this->HandleAll(data);
                    this->loopHandleSeconds += std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - verifyHandleStart).count();
                    this->engine->FlushAll();
                    this->engine->Progress();
                    // A second transport pass can also complete device work.
                    // Its count updates must reach AmountManager on the next
                    // iteration before this rank can vote for completion.
                    const bool idle = verificationWorkDone && this->localDecrementAmount == 0 && !this->engine->Pending();
#ifdef STORM_WITH_MPI
                    if(this->amountManager)
                    {
                        this->amountManager->Verify(idle);
                    }
                    else
#endif
                    {
                        this->completionDone = idle && this->completionRemaining == 0;
                    }
                }

                this->iteration++;
            }
        }
        catch(const STORMError &eo)
        {
            reportError(eo);
            throw;
        }
    }

    this->engine->EndTransport();
    this->engine->FinishCounters();
    if(this->waveTransport)
        this->waveTransport->FlushEnergyTallies();
    this->stepLoopSeconds += std::chrono::duration<double>(
        std::chrono::high_resolution_clock::now() - loopStart).count();
}

#endif // STORM_MONTE_CARLO_LIFECYCLE_HPP
