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
    std::vector<rank_t> neighbors;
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
    void FreeHandlers();
    bool UsesAsyncReallocation() const;
    void PumpRMAProgress();
    void ProgressReallocations();
    void MakeRDMAProgress();
    void PrepareHandlers();
    void SymmetrizeNeighbors();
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
// Handlers are pairs, created and destroyed collectively over their two ranks: every rank takes its peers in increasing
// rank, which orders all pairs alike (by their lower, then higher, rank), so that no two ranks wait on each other
template<typename T, typename Grid>
void RDMACommunicationEngine<T, Grid>::FreeHandlers(void)
{
    for(rank_t rank = 0; rank < static_cast<rank_t>(this->rankHandlers.size()); rank++)
    {
        RankHandler_t *handler = this->rankHandlers[rank];
        if(handler != nullptr)
        {
            handler->Destroy();
            delete handler;
        }
        this->rankHandlers[rank] = nullptr;
    }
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

    // Neighbors are symmetric (SymmetrizeNeighbors), and so are the candidates; a pair goes when both ranks are done
    // with it
    size_t retiredHandlers = 0;
    size_t retiredParticleBytes = 0;
    for(rank_t rank : staleCandidates)
    {
        const size_t rankIndex = static_cast<size_t>(rank);
        RankHandler_t *handler = this->rankHandlers[rankIndex];
        const bool localSafe =
            handler->LocalEmpty() and
            this->sendBuffers[rankIndex].empty() and
            not this->reallocationAgent->IsPendingReallocation(rank);
        if(not handler->AgreeWithPeer(localSafe))
        {
            continue;
        }
        this->sendBuffers[rankIndex].ReleaseStorage();
        this->ReleaseOutboxRegistration(rank);

        retiredParticleBytes += handler->buffsize * sizeof(MCParticle);
        handler->Destroy();
        delete handler;
        this->rankHandlers[rankIndex] = nullptr;
        retiredHandlers++;
    }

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
    this->SymmetrizeNeighbors();

    // Retire old peer state before allocating handlers for replacement
    // neighbors. The C++ allocator can reuse the released MCParticle[]
    // storage, while each backend creates fresh peer-specific registrations,
    // windows, addresses, keys, and mutexes.
    this->RetireStaleHandlers();

    for(rank_t rank : this->neighbors)
    {
        if(rank == this->rankWorld or this->rankHandlers[rank] != nullptr)
        {
            continue;
        }
        this->rankHandlers[rank] = new RankHandler_t(this->config.initialBufferSize, this->commWorld, rank,
                                                     this->reallocationAgent, this->rdmaType,
                                                     this->config.minimalBuffSize, this->QueueMemory());
    }

    this->ResetAllBuffers();
}

//! \brief Adds the ranks that list this one as a neighbor, and sorts: a pair's ranks then agree on its handler
template<typename T, typename Grid>
void RDMACommunicationEngine<T, Grid>::SymmetrizeNeighbors(void)
{
    constexpr int NEIGHBOR_TAG = 557;
    std::vector<int> listed(static_cast<size_t>(this->sizeWorld), 0);
    for(rank_t rank : this->neighbors)
    {
        listed[static_cast<size_t>(rank)] = 1;
    }
    int listedBy = 0;
    MPI_Reduce_scatter_block(listed.data(), &listedBy, 1, MPI_INT, MPI_SUM, this->commWorld);

    std::vector<rank_t> listing(static_cast<size_t>(listedBy));
    std::vector<MPI_Request> requests;
    requests.reserve(listing.size() + this->neighbors.size());
    for(rank_t &source : listing)
    {
        requests.emplace_back();
        MPI_Irecv(&source, 1, MPI_INT, MPI_ANY_SOURCE, NEIGHBOR_TAG, this->commWorld, &requests.back());
    }
    for(rank_t rank : this->neighbors)
    {
        requests.emplace_back();
        MPI_Isend(&this->rankWorld, 1, MPI_INT, rank, NEIGHBOR_TAG, this->commWorld, &requests.back());
    }
    MPI_Waitall(static_cast<int>(requests.size()), requests.data(), MPI_STATUSES_IGNORE);

    this->neighbors.insert(this->neighbors.end(), listing.begin(), listing.end());
    std::sort(this->neighbors.begin(), this->neighbors.end());
    this->neighbors.erase(std::unique(this->neighbors.begin(), this->neighbors.end()), this->neighbors.end());
}

} // namespace STORM
#endif
#endif
