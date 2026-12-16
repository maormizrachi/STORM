#ifndef STORM_RDMA_COMMUNICATION_ENGINE_HPP
#define STORM_RDMA_COMMUNICATION_ENGINE_HPP
#ifdef STORM_WITH_MPI
#include <algorithm>
#include <cassert>
#include <cmath>
#include <chrono>
#include <exception>
#include <sstream>
#include <boost/container/flat_set.hpp>
#include <mpi_utils/mpi_commands.hpp>
#include "CommunicationEngine.hpp"
#include "VOLT/Config.hpp"
#include <rma/DeviceMemory.hpp>
#include "../../utils/GhostMap.hpp"
#include "../../utils/RankSync.hpp"
#include "../parallel/RankHandler.hpp"
#include "../parallel/RegisteredSendBuffer.hpp"
#include "../parallel/ReallocationAgent.hpp"
namespace STORM
{
template<typename Grid>
std::vector<rank_t> GetNeighborList2(const Grid &tess, const boost::container::flat_map<size_t, std::pair<rank_t, size_t>> &ghostsMap)
{
    size_t n = tess.GetPointNo();
    boost::container::flat_set<rank_t> ranks;

    std::vector<size_t> allNeighboringGhosts;
    for(size_t i = 0; i < n; i++)
    {
        for(size_t ghostIdx : tess.GetNeighbors(i))
        {
            if(ghostIdx >= n)
            {
                auto it = ghostsMap.find(ghostIdx);
                if(it != ghostsMap.end())
                {
                    rank_t ownerRank = (*it).second.first;
                    ranks.insert(ownerRank);
                }
            }
        }
    }

    return std::vector<rank_t>(ranks.cbegin(), ranks.cend());
}

template<class T, class Grid>
class RDMACommunicationEngine : public CommunicationEngine<T>
{

    using MCParticle = Particle<T>;
    using RankHandler_t = RankHandler<T, Grid>;
    using RegisteredSendBuffer_t = RegisteredSendBuffer<MCParticle, RankHandler_t>;
    const Grid &grid;
    MonteCarloConfig config;
    MPI_Comm commWorld;
    rank_t rankWorld;
    rank_t sizeWorld;
    std::vector<MPI_Comm> communicators;
    std::vector<rank_t> ranksOrder, neighbors;
    // The ranks the next Prepare connects to besides the ghosts' owners (AddPeers)
    std::vector<rank_t> extraPeers;
    boost::container::flat_map<size_t, std::pair<rank_t, size_t>> ranksGhostMap;
    std::vector<RankHandler_t *> rankHandlers;
    std::vector<MCParticle> localParticles;
    std::shared_ptr<ReallocationAgent> reallocationAgent;
    RDMA_Type rdmaType;
    // The particles waiting to be sent, per destination, and the destinations whose buffer holds any
    std::vector<RegisteredSendBuffer_t> sendBuffers;
    std::vector<rank_t> sendingRanks;
    size_t progressCycle = 0;
    // The outbox (GPU memory) and its registration with each peer's handler
    MCParticle *outbox = nullptr;
    size_t outboxCapacity = 0;
    std::vector<typename RemoteMemoryAgent<MCParticle>::SourceRegistration> outboxRegistrations;

public:
    RDMACommunicationEngine(const Grid &grid, const MonteCarloConfig &config,
                            MPI_Comm comm, RDMA_Type type)
        : grid(grid), config(config), commWorld(comm), rdmaType(type)
    {
        MPI_Comm_rank(this->commWorld, &this->rankWorld);
        MPI_Comm_size(this->commWorld, &this->sizeWorld);
        // OFIContext construction exchanges endpoint addresses over commWorld and
        // must therefore happen collectively before neighbor-specific handlers are built.
        RMAFactory::Initialize(this->rdmaType, this->commWorld);

        this->ranksOrder = GetRanksOrder(this->commWorld);
        this->communicators = std::vector<MPI_Comm>(this->sizeWorld, MPI_COMM_NULL);

        this->rankHandlers = std::vector<RankHandler_t *>(this->sizeWorld, nullptr);
        this->sendBuffers.resize(this->sizeWorld);
        this->outboxRegistrations.resize(this->sizeWorld);

        auto reallocationFunction = [this](rank_t rank)
        {
            RankHandler_t *handler = this->rankHandlers[rank];
            double factor = this->config.bufferReallocationFactor;
            handler->Reallocate(factor);
        };

        auto localReallocationFunction = [this](rank_t rank, double factor) -> ReallocationMetadata
        {
            RankHandler_t *handler = this->rankHandlers[rank];
            if(handler == nullptr)
            {
                throw std::runtime_error("RDMACommunicationEngine: received async reallocation request for a missing handler");
            }
            return handler->LocalReallocate(factor);
        };

        auto metadataUpdateFunction = [this](rank_t rank, const ReallocationMetadata &metadata)
        {
            RankHandler_t *handler = this->rankHandlers[rank];
            if(handler == nullptr)
            {
                throw std::runtime_error("RDMACommunicationEngine: received async reallocation metadata for a missing handler");
            }
            handler->UpdatePeerRemoteInfo(metadata);
        };

        this->reallocationAgent = std::make_shared<ReallocationAgent>(this->commWorld, reallocationFunction,
                                                                      localReallocationFunction, metadataUpdateFunction);
    }

    ~RDMACommunicationEngine() override
    {
        if(!std::uncaught_exceptions())
        {
            for(RegisteredSendBuffer_t &buffer : this->sendBuffers)
            {
                buffer.ReleaseRegistration();
            }
            ReleaseOutbox();
            FreeHandlers();
            ClearCommunicator();
        }
    }

    rank_t Rank() const override
    {
        return rankWorld;
    }

    rank_t Size() const override
    {
        return sizeWorld;
    }

    MPI_Comm Communicator() const override
    {
        return commWorld;
    }

    const std::vector<rank_t> &Neighbors() const override
    {
        return neighbors;
    }

    void AddPeers(const std::vector<rank_t> &peers) override
    {
        this->extraPeers.insert(this->extraPeers.end(), peers.begin(), peers.end());
    }

    void Prepare() override
    {
        ranksGhostMap = GetGhostMap(grid);
        PrepareHandlers();
        for(rank_t rank : this->sendingRanks)
        {
            this->sendBuffers[rank].clear();
        }
        this->sendingRanks.clear();
        progressCycle = 0;
    }

    void Progress() override
    {
        PumpRMAProgress();
        if(!UsesAsyncReallocation() || progressCycle++ % std::max<size_t>(1, this->config.asyncReallocationProgressMinCycles) == 0 ||
           reallocationAgent->HasPendingAsyncReallocations())
        {
            ProgressReallocations();
        }
        MakeRDMAProgress();
    }

    void Poll() override
    {
        PumpRMAProgress();
    }

    //! \brief Sends each buffer that is full enough, or every buffer when the rank is idle (it then waits for nothing)
    void Flush(bool idle) override
    {
        for(size_t i = 0; i < this->sendingRanks.size();)
        {
            const rank_t rank = this->sendingRanks[i];
            RegisteredSendBuffer_t &buffer = this->sendBuffers[rank];
            const bool reallocating = this->UsesAsyncReallocation() and this->reallocationAgent->IsPendingReallocation(rank);
            if((idle or buffer.size() >= this->config.sendBufferMinSize) and not reallocating)
            {
                RankHandler_t *handler = this->rankHandlers[rank];
                const uint32_t sourceKey = buffer.SourceLkey(handler, handler->SupportsPersistentSendSourceRegistration());
                if(handler->TransferParticles(buffer.data(), buffer.size(), sourceKey))
                {
                    buffer.clear();
                }
                else
                {
                    this->ProgressReallocations();
                }
            }
            if(buffer.empty())
            {
                this->sendingRanks[i] = this->sendingRanks.back();
                this->sendingRanks.pop_back();
            }
            else
            {
                ++i;
            }
        }
    }

    void FlushAll() override
    {
        this->Flush(true);
    }

    bool Pending() const override
    {
        if(!localParticles.empty() || !sendingRanks.empty() || reallocationAgent->HasPendingAsyncReallocations())
        {
            return true;
        }
        for(RankHandler_t *handler : rankHandlers)
        {
            if(handler && !handler->LocalEmpty())
            {
                return true;
            }
        }
        return false;
    }

    void Send(rank_t destination, const MCParticle &particle) override
    {
        if(destination == this->rankWorld)
        {
            this->localParticles.push_back(particle);
            return;
        }
        RegisteredSendBuffer_t &buffer = this->sendBuffers[destination];
        if(buffer.empty())
        {
            this->sendingRanks.push_back(destination);
        }
        buffer.push_back(particle);
    }

    void AppendLocal(std::vector<MCParticle> &&particles) override
    {
        this->AdoptOrAppend(this->localParticles, std::move(particles));
    }

    void Detach(rank_t source, std::vector<MCParticle> &particles) override
    {
        if(source == this->rankWorld)
        {
            particles.swap(this->localParticles);
            return;
        }
        RankHandler_t *handler = this->rankHandlers[source];
        if(handler)
        {
            handler->DetachLocalParticles(particles);
        }
    }
    bool ConsumeInPlace(rank_t source, const std::function<void(const MCParticle *, size_t)> &consume) override
    {
        RankHandler_t *handler = source == this->rankWorld ? nullptr : this->rankHandlers[source];
        if(handler == nullptr or not handler->QueueOnDevice())
        {
            return false;
        }
        handler->ConsumeLocalParticles(consume);
        return true;
    }

    //! \brief With queues in GPU memory, the GPU's routed particles go straight from GPU memory too
    bool SendsInPlace() const override
    {
        return this->QueueMemory().IsDevice();
    }

    /* The outbox is the engine's own GPU memory, registered with each peer once: the network reads memory that is
       registered as long as it is allocated (a transport's own buffers come and go). */
    MCParticle *Outbox(size_t count) override
    {
        if(count > this->outboxCapacity)
        {
            this->ReleaseOutbox();
            this->outboxCapacity = count + count / 4;
            this->outbox = static_cast<MCParticle*>(rma_device::Allocate(this->outboxCapacity * sizeof(MCParticle), -1));
        }
        return this->outbox;
    }

    void SendOutbox(rank_t destination, size_t first, size_t count) override
    {
        RankHandler_t *handler = this->rankHandlers[destination];
        auto &registration = this->outboxRegistrations[destination];
        if(registration.handle == 0)
        {
            registration = handler->RegisterSendSource(this->outbox, this->outboxCapacity);
        }
        if(handler->TransferParticles(this->outbox + first, count, registration.lkey))
        {
            return;
        }
        // The peer's queue is being reallocated: these wait in the host's send buffer, as the particles of Send do
        std::vector<MCParticle> waiting(count);
        rma_device::Copy(waiting.data(), this->outbox + first, count * sizeof(MCParticle));
        RegisteredSendBuffer_t &buffer = this->sendBuffers[destination];
        if(buffer.empty())
        {
            this->sendingRanks.push_back(destination);
        }
        buffer.Append(waiting.data(), count);
    }

    size_t LocalSize(rank_t source) const override
    {
        if(source == this->rankWorld)
        {
            return this->localParticles.size();
        }
        RankHandler_t *handler = this->rankHandlers[source];
        return handler ? handler->LocalSize() : 0;
    }

    /*! \brief GPU memory for the queues when configured, the backend is OFI (the one that reaches GPU memory) and the
        transport runs on the GPU (which then reads them in place) */
    MemorySpace QueueMemory() const
    {
        const bool ofi = RMAFactory::ResolveResizableRDMA(this->rdmaType) == RDMA_Type::OFI_RDMA;
        const bool transportOnDevice = VOLT::GetExecution("storm.transport").backend == VOLT::Backend::Device;
        return this->config.rdmaDeviceQueues and ofi and transportOnDevice ? MemorySpace::Device() : MemorySpace::Host();
    }

    size_t MemoryBytes() const override
    {
        size_t bytes = this->localParticles.capacity() * sizeof(MCParticle);
        for(RankHandler_t *handler : rankHandlers)
        {
            if(handler)
            {
                bytes += handler->buffsize * sizeof(MCParticle);
            }
        }
        for(const RegisteredSendBuffer_t &buffer : sendBuffers)
        {
            bytes += buffer.capacity() * sizeof(MCParticle);
        }
        return bytes;
    }

    void ShrinkBuffers() override;

private:
    void ClearCommunicator();
    void FreeHandlers();
    bool UsesAsyncReallocation() const;
    void PumpRMAProgress();
    void ProgressReallocations();
    void MakeRDMAProgress();
    void PrepareHandlers();
    void RetireStaleHandlers();
    //! \brief Ends the outbox's registration with a peer (before its handler goes, or the outbox does)
    void ReleaseOutboxRegistration(rank_t rank)
    {
        auto &registration = this->outboxRegistrations[rank];
        if(registration.handle != 0)
        {
            this->rankHandlers[rank]->DeregisterSendSource(registration.handle);
        }
        registration = {};
    }

    void ReleaseOutbox()
    {
        for(rank_t rank = 0; rank < this->sizeWorld; ++rank)
        {
            this->ReleaseOutboxRegistration(rank);
        }
        if(this->outbox != nullptr)
        {
            rma_device::Free(this->outbox, false);
        }
        this->outbox = nullptr;
        this->outboxCapacity = 0;
    }

    void ResetAllBuffers()
    {
        this->localParticles.clear();
        for(RankHandler_t *handler : rankHandlers)
        {
            if(handler)
            {
                handler->Reset();
            }
        }
    }
};
template<typename T, typename Grid>
void RDMACommunicationEngine<T, Grid>::ClearCommunicator()
{
    if(this->commWorld == MPI_COMM_NULL)
    {
        return;
    }

    if(this->communicators.size() < static_cast<size_t>(this->sizeWorld))
    {
        return;
    }

    auto clearRankComm = [this](rank_t rank)
    {
        MPI_Comm &comm = this->communicators[rank];
        if(comm == MPI_COMM_NULL)
        {
            return;
        }
        MPI_Comm_free(&comm);
    };

    ForEachRankSync(this->commWorld, this->ranksOrder, clearRankComm);

    this->commWorld = MPI_COMM_NULL;
}

template<typename T, typename Grid>
void RDMACommunicationEngine<T, Grid>::FreeHandlers(void)
{
    auto freeHandler = [&](rank_t rank)
    {
        RankHandler_t *handler = this->rankHandlers[rank];
        if(handler != nullptr)
        {
            handler->Destroy();
            delete handler;
        }
        this->rankHandlers[rank] = nullptr;
    };

    ForEachRankSync(this->commWorld, this->ranksOrder, freeHandler);
}

template<typename T, typename Grid>
bool RDMACommunicationEngine<T, Grid>::UsesAsyncReallocation(void) const
{
    for(const RankHandler_t *handler : this->rankHandlers)
    {
        if(handler and handler->UsesAsyncReallocation())
        {
            return true;
        }
    }
    return false;
}

template<typename T, typename Grid>
void RDMACommunicationEngine<T, Grid>::PumpRMAProgress(void)
{
    if(this->UsesAsyncReallocation())
    {
        RMAFactory::MakeProgress(this->rdmaType);
    }
}

template<typename T, typename Grid>
void RDMACommunicationEngine<T, Grid>::ProgressReallocations(void)
{
    this->PumpRMAProgress();
    if(this->UsesAsyncReallocation())
    {
        this->reallocationAgent->ProgressAsyncReallocations();
    }
    else
    {
        this->reallocationAgent->HandleAllWaitingReallocations();
    }
}

template<typename T, typename Grid>
void RDMACommunicationEngine<T, Grid>::MakeRDMAProgress(void)
{
    RMAFactory::MakeProgress(this->rdmaType);
}

template<typename T, typename Grid>
void RDMACommunicationEngine<T, Grid>::ShrinkBuffers(void)
{
    if(this->rankWorld == 0)
    {
        std::cout << "Shrinking buffers." << std::endl;
    }
    std::vector<rank_t> shrinkList;
    boost::container::flat_set<rank_t> neighbors(this->neighbors.cbegin(), this->neighbors.cend());
    size_t avgBuffSize = 0;
    size_t numHandlers = 0;
    for(rank_t r = 0; r < static_cast<rank_t>(this->rankHandlers.size()); r++)
    {
        if(r != this->rankWorld and this->rankHandlers[r] != nullptr)
        {
            avgBuffSize += this->rankHandlers[r]->buffsize;
            numHandlers++;
        }
    }
    if(numHandlers > 0)
    {
        avgBuffSize /= numHandlers;
    }
    for(rank_t r = 0; r < static_cast<rank_t>(this->rankHandlers.size()); r++)
    {
        if(r != this->rankWorld and this->rankHandlers[r] != nullptr and
           this->rankHandlers[r]->SupportsShrinkingReallocation() and
           this->rankHandlers[r]->buffsize > this->config.minimalBuffSize)
        {
            bool isNeighbor = neighbors.find(r) != neighbors.end();
            if(!isNeighbor)
            {
                shrinkList.push_back(r);
            }
            else if(this->rankHandlers[r]->buffsize > 4 * std::max(avgBuffSize, this->config.minimalBuffSize))
            {
                shrinkList.push_back(r);
            }
        }
    }
    double shrinkPercent = this->config.shrinkPercent;
    shrinkPercent = std::max(0.0, std::min(1.0, shrinkPercent));
    if(not shrinkList.empty() and shrinkPercent < 1.0)
    {
        size_t shrinkBudget = 0;
        if(shrinkPercent > 0.0)
        {
            shrinkBudget = std::max<size_t>(
                1,
                static_cast<size_t>(std::ceil(shrinkPercent * static_cast<double>(shrinkList.size()))));
        }
        if(shrinkBudget < shrinkList.size())
        {
            shrinkList.resize(shrinkBudget);
        }
    }

    std::vector<std::vector<rank_t>> shrinkRequests(this->sizeWorld);
    for(rank_t r : shrinkList)
    {
        shrinkRequests[r].push_back(this->rankWorld);
    }

    std::vector<std::pair<rank_t, std::vector<rank_t>>> incomingShrinkRequests =
        MPI_Exchange_sparse_by_rank(shrinkRequests, this->commWorld, MPI_EXCHANGE_SPARSE_TAG + 20);

    boost::container::flat_set<rank_t> shrinkCandidates(shrinkList.cbegin(), shrinkList.cend());
    for(const auto &[requestingRank, ignoredPayload] : incomingShrinkRequests)
    {
        (void)ignoredPayload;
        shrinkCandidates.insert(requestingRank);
    }

    std::vector<std::vector<rank_t>> shrinkConfirmations(this->sizeWorld);
    for(rank_t r : shrinkCandidates)
    {
        if(r == this->rankWorld)
        {
            continue;
        }

        if(this->rankHandlers[r] != nullptr and
           this->rankHandlers[r]->SupportsShrinkingReallocation())
        {
            shrinkConfirmations[r].push_back(this->rankWorld);
        }
    }

    std::vector<std::pair<rank_t, std::vector<rank_t>>> incomingShrinkConfirmations =
        MPI_Exchange_sparse_by_rank(shrinkConfirmations, this->commWorld, MPI_EXCHANGE_SPARSE_TAG + 21);

    boost::container::flat_set<rank_t> confirmedByPeer;
    for(const auto &[confirmingRank, ignoredPayload] : incomingShrinkConfirmations)
    {
        (void)ignoredPayload;
        confirmedByPeer.insert(confirmingRank);
    }

    std::vector<rank_t> shrinkPartners;
    shrinkPartners.reserve(shrinkCandidates.size());
    for(rank_t r : shrinkCandidates)
    {
        if(r == this->rankWorld)
        {
            continue;
        }

        if(this->rankHandlers[r] == nullptr)
        {
            continue;
        }

        if(confirmedByPeer.find(r) == confirmedByPeer.end())
        {
            continue;
        }

        shrinkPartners.push_back(r);
    }

    std::sort(shrinkPartners.begin(), shrinkPartners.end());

    auto shrinkBuffer = [this](rank_t rank)
    {
        double factor;
        if(std::find(this->neighbors.cbegin(), this->neighbors.cend(), rank) != this->neighbors.cend())
        {
            factor = this->config.bufferShrinkNeighborFactor;
        }
        else
        {
            factor = this->config.bufferShrinkFactor;
        }
        this->rankHandlers[rank]->requestedFactor = factor;
        this->rankHandlers[rank]->Reallocate(factor);
    };

    for(rank_t r : shrinkPartners)
    {
        shrinkBuffer(r);
    }
}

template<typename T, typename Grid>
void RDMACommunicationEngine<T, Grid>::RetireStaleHandlers(void)
{
    boost::container::flat_set<rank_t> currentNeighbors(
        this->neighbors.cbegin(), this->neighbors.cend());
    std::vector<rank_t> staleCandidates;
    for(rank_t rank = 0; rank < static_cast<rank_t>(this->rankHandlers.size()); rank++)
    {
        if(rank != this->rankWorld and this->rankHandlers[rank] != nullptr and
           currentNeighbors.find(rank) == currentNeighbors.end())
        {
            staleCandidates.push_back(rank);
        }
    }

    int localCandidates = static_cast<int>(staleCandidates.size());
    int globalCandidates = 0;
    MPI_Allreduce(&localCandidates, &globalCandidates, 1, MPI_INT, MPI_SUM,
                  this->commWorld);
    if(globalCandidates == 0)
    {
        return;
    }

    // A request or metadata message can outlive the transport operation that
    // triggered a resize. Drain those messages globally before deleting any
    // handler referenced by ReallocationAgent callbacks.
    int globalPending = 0;
    do
    {
        RMAFactory::MakeProgress(this->rdmaType);
        this->reallocationAgent->ProgressAsyncReallocations();
        int localPending = this->reallocationAgent->HasPendingAsyncReallocations() ? 1 : 0;
        MPI_Allreduce(&localPending, &globalPending, 1, MPI_INT, MPI_MAX,
                      this->commWorld);
    } while(globalPending != 0);
    MPI_Barrier(this->commWorld);

    size_t retiredHandlers = 0;
    size_t retiredParticleBytes = 0;
    auto retirePair = [this, &currentNeighbors, &retiredHandlers,
                       &retiredParticleBytes](rank_t rank, MPI_Comm coordinationComm)
    {
        const size_t rankIndex = static_cast<size_t>(rank);
        RankHandler_t *handler = this->rankHandlers[rankIndex];
        int localSafe =
            handler != nullptr and
            currentNeighbors.find(rank) == currentNeighbors.end() and
            handler->LocalEmpty() and
            this->sendBuffers[rankIndex].empty() and
            not this->reallocationAgent->IsPendingReallocation(rank);
        int pairSafe = 0;
        MPI_Allreduce(&localSafe, &pairSafe, 1, MPI_INT, MPI_MIN,
                      coordinationComm);

        if(pairSafe)
        {
            this->sendBuffers[rankIndex].ReleaseStorage();
            this->ReleaseOutboxRegistration(rank);

            retiredParticleBytes += handler->buffsize * sizeof(MCParticle);
            handler->Destroy();
            delete handler;
            this->rankHandlers[rankIndex] = nullptr;

            MPI_Comm &oldComm = this->communicators[rankIndex];
            if(oldComm != MPI_COMM_NULL)
            {
                MPI_Comm_free(&oldComm);
            }
            retiredHandlers++;
        }

        MPI_Comm_free(&coordinationComm);
    };
    ForEachRankSyncByList(this->commWorld, staleCandidates, retirePair);

    unsigned long long localRetiredHandlers =
        static_cast<unsigned long long>(retiredHandlers);
    unsigned long long globalRetiredHandlers = 0;
    unsigned long long localRetiredBytes =
        static_cast<unsigned long long>(retiredParticleBytes);
    unsigned long long globalRetiredBytes = 0;
    MPI_Reduce(&localRetiredHandlers, &globalRetiredHandlers, 1,
               MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, this->commWorld);
    MPI_Reduce(&localRetiredBytes, &globalRetiredBytes, 1,
               MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, this->commWorld);
    if(this->rankWorld == 0 and globalRetiredHandlers > 0)
    {
        std::cout << "Retired " << globalRetiredHandlers
                  << " stale peer handlers, releasing "
                  << static_cast<double>(globalRetiredBytes) / (1024.0 * 1024.0)
                  << " MiB of particle queue capacity." << std::endl;
    }
}

template<typename T, typename Grid>
void RDMACommunicationEngine<T, Grid>::PrepareHandlers(void)
{

    this->neighbors = GetNeighborList2(this->grid, this->ranksGhostMap);
    for(rank_t rank : this->extraPeers)
    {
        if(rank != this->rankWorld and std::find(this->neighbors.begin(), this->neighbors.end(), rank) == this->neighbors.end())
        {
            this->neighbors.push_back(rank);
        }
    }
    this->extraPeers.clear();
    std::sort(this->neighbors.begin(), this->neighbors.end());

    // Retire old peer state before allocating handlers for replacement
    // neighbors. The C++ allocator can reuse the released MCParticle[]
    // storage, while each backend creates fresh peer-specific registrations,
    // windows, addresses, keys, and mutexes.
    this->RetireStaleHandlers();

    std::vector<rank_t> newNeighbors;
    for(rank_t rank : this->neighbors)
    {
        if(this->rankHandlers[rank] == nullptr)
        {
            newNeighbors.push_back(rank);
        }
    }

    int numNewNeighbors = newNeighbors.size();
    MPI_Allreduce(MPI_IN_PLACE, &numNewNeighbors, 1, MPI_INT, MPI_SUM, this->commWorld);

    if(numNewNeighbors > 0)
    {
        auto createHandler = [this](rank_t rank, MPI_Comm pairComm)
        {
            if(this->rankHandlers[rank] != nullptr)
            {
                return;
            }

            this->communicators[rank] = pairComm;
            this->rankHandlers[rank] = new RankHandler_t(this->config.initialBufferSize, this->commWorld, pairComm, this->reallocationAgent, this->rdmaType, this->config.minimalBuffSize, this->QueueMemory());
            if(this->rankHandlers[rank]->peer_rank_world != rank)
            {
                STORMError eo("Peer rank world does not match");
                eo.addEntry("Rank", rank);
                eo.addEntry("Peer Rank World", this->rankHandlers[rank]->peer_rank_world);
                throw eo;
            }
        };
        ForEachRankSyncByList(this->commWorld, newNeighbors, createHandler);
    }

    this->ResetAllBuffers();
}

} // namespace STORM
#endif
#endif
