#ifndef MONTECARLO_RANK_HANDLER_HPP
#define MONTECARLO_RANK_HANDLER_HPP

#include <cassert>
#include <atomic>

#ifdef STORM_WITH_MPI

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>
#include <mpi.h>
#include <mpi_utils/mpi_commands.hpp>
#include <rma/DistributedMutex.hpp>
#include "../../particle/Particle.hpp"
#include "ReallocationAgent.hpp"
#include <rma/RMAFactory.hpp>
#include "../../StormError.hpp"
#ifdef MEMORY_DEBUG
#include "misc/memory_debug.hpp"
#endif
#include "../MonteCarloConfig.hpp"

namespace STORM {

template<typename T, typename Grid>
class RankHandler
{
public:
    using index_t = uint32_t;
    using MCParticle = Particle<T>;

    /*! space: where this rank's queue (the particles its peer sends it) lives, host or GPU memory; the particles
        themselves are sent from, and detached into, host or GPU memory alike */
    RankHandler(size_t buffsize, const MPI_Comm &comm_world, const MPI_Comm &private_comm,
                 std::shared_ptr<ReallocationAgent> &reallocationAgent,
                 RDMA_Type rdma_type = RDMA_Type::AUTO_RDMA,
                 size_t minimalBuffSize = 50, MemorySpace space = MemorySpace::Host());

    ~RankHandler();

    bool TransferParticles(const MCParticle *particles, size_t particlesNum, uint32_t source_lkey = 0);

    size_t LocalSize(void) const;

    bool LocalEmpty(void) const;

    //! \brief Moves the queued particles into result (on the host), emptying the queue
    void DetachLocalParticles(std::vector<MCParticle> &result);

    //! \brief Whether the queue is in GPU memory (or memory GPUs address), so that GPU stages read it in place
    bool QueueOnDevice(void) const
    {
        return this->size_internal > 1 and this->particles_agent->GetMemorySpace().IsDevice();
    }

    /*! \brief Hands the queued particles, where they are, to consume(particles, count): in at most two runs, since
        the ring wraps. The queue is emptied when consume returns, so consume must be done with them by then. */
    template<typename Consume>
    void ConsumeLocalParticles(const Consume &consume)
    {
        const size_t count = this->LocalSize();
        if(count == 0)
        {
            return;
        }
        this->SynchronizeLocalParticlesForRead();
        const size_t start = static_cast<size_t>(this->head % this->buffsize);
        const size_t first = std::min(count, this->buffsize - start);
        consume(static_cast<const MCParticle*>(this->particles + start), first);
        if(first < count)
        {
            consume(static_cast<const MCParticle*>(this->particles), count - first);
        }
        this->head = this->head + count;
        this->PublishLocalQueueCounter();
    }

    void Reset(void);

    void Destroy(void);

    MPI_Comm comm_world, comm;
    rank_t rank_world, rank_internal;
    rank_t size_world, size_internal;
    rank_t other_rank, peer_rank_world;

    size_t buffsize, peer_buffsize;
    MCParticle *particles;

private:
    static constexpr size_t HEAD_INDEX = 0;
    static constexpr size_t TAIL_INDEX = 1;
    static constexpr size_t BUFFER_ADDR_INDEX = 2;
    static constexpr size_t BUFFER_RKEY_INDEX = 3;
    static constexpr size_t BUFFER_COUNT_INDEX = 4;
    static constexpr size_t BUFFER_GENERATION_INDEX = 5;
    static constexpr size_t QUEUE_STORAGE_SIZE = 6;
    uint64_t queue_storage[QUEUE_STORAGE_SIZE];
    uint64_t buffer_generation;

    void SynchronizeLocalQueueForRead(void) const;
    void SynchronizeLocalParticlesForRead(void) const;
    void PublishLocalQueueCounter(void);
    void PublishLocalBufferInfo(void);
    void RefreshPeerBufferInfo(void);
    void LinearizeLocalParticles(size_t localCount, size_t oldBuffSize);
    void CopyRing(uint64_t position, size_t count, size_t capacity, MCParticle *linear, bool toRing);

public:
    volatile uint64_t &head;
    volatile uint64_t &tail;

    std::shared_ptr<ReallocationAgent> &reallocationAgent;

    void Reallocate(double factor, size_t requiredBuffSize = 0);

    ReallocationMetadata LocalReallocate(double factor);

    void UpdatePeerRemoteInfo(const ReallocationMetadata &metadata);

    bool UsesAsyncReallocation(void) const;

    bool SupportsPersistentSendSourceRegistration(void) const;

    bool SupportsShrinkingReallocation(void) const;

    typename RemoteMemoryAgent<MCParticle>::SourceRegistration RegisterSendSource(const MCParticle *particles, size_t particlesNum);

    void DeregisterSendSource(uint64_t handle);

    inline void LockSelfBuffer(void)
    {
        if(this->size_internal > 1)
        {
            this->localListMutex->Lock();
        }
    }

    inline void UnlockSelfBuffer(void)
    {
        if(this->size_internal > 1)
        {
            this->localListMutex->Unlock();
        }
    }

    double requestedFactor;
    size_t minimalBuffSize;

private:
    std::unique_ptr<RemoteMemoryAgent<MCParticle>> particles_agent;
    std::unique_ptr<RemoteMemoryAgent<uint64_t>> lengths_agent;
    std::unique_ptr<MCParticle[]> local_particles_storage;
    std::shared_ptr<DistributedMutex> localListMutex;
    std::shared_ptr<DistributedMutex> remoteListMutex;
    RDMA_Type rdma_type;
    bool destroyed;
};

template<typename T, typename Grid>
RankHandler<T, Grid>::RankHandler(size_t buffsize, const MPI_Comm &comm_world, const MPI_Comm &private_comm,
                                    std::shared_ptr<ReallocationAgent> &reallocationAgent,
                                    RDMA_Type rdma_type, size_t minimalBuffSize, MemorySpace space):
    comm_world(comm_world), comm(private_comm), buffsize(buffsize),
    particles(nullptr), queue_storage{}, buffer_generation(0),
    head(queue_storage[HEAD_INDEX]), tail(queue_storage[TAIL_INDEX]),
    reallocationAgent(reallocationAgent), rdma_type(rdma_type), destroyed(false),
    minimalBuffSize(minimalBuffSize)
{

    assert(private_comm != MPI_COMM_NULL);

    MPI_Comm_rank(this->comm_world, &this->rank_world);
    MPI_Comm_size(this->comm_world, &this->size_world);
    MPI_Comm_rank(this->comm, &this->rank_internal);
    MPI_Comm_size(this->comm, &this->size_internal);

    assert(this->size_internal == 2 or this->size_internal == 1);
    assert(this->rank_internal == 0 or this->rank_internal == 1);

    this->requestedFactor = 1;

    if(this->size_internal > 1)
    {
        this->other_rank = 1 - this->rank_internal;

        this->particles_agent = RMAFactory::CreateResizable<MCParticle>(this->rdma_type, this->buffsize, this->comm, space);
        this->lengths_agent = RMAFactory::CreateOver<uint64_t>(this->rdma_type, this->queue_storage,
                                                               QUEUE_STORAGE_SIZE, this->comm);

        this->particles = this->particles_agent->GetLocalPointer();
        this->PublishLocalBufferInfo();

        std::shared_ptr<DistributedMutex> rank0Mutex = std::make_shared<DistributedMutex>(comm, 0, this->rdma_type);
        std::shared_ptr<DistributedMutex> rank1Mutex = std::make_shared<DistributedMutex>(comm, 1, this->rdma_type);
        this->localListMutex = (this->rank_internal == 0)? rank0Mutex : rank1Mutex;
        this->remoteListMutex = (this->rank_internal == 0)? rank1Mutex : rank0Mutex;
        this->Reset();
        MPI_Barrier(this->comm);
    }
    else
    {
        this->other_rank = 0;
        this->local_particles_storage =
            std::make_unique<MCParticle[]>(std::max<size_t>(this->buffsize, 1));
        this->particles = this->local_particles_storage.get();
        this->Reset();
    }

    if(this->size_internal > 1)
    {
        MPI_Sendrecv(&this->buffsize, 1, MPI_UNSIGNED_LONG_LONG, this->other_rank, 0,
                     &this->peer_buffsize, 1, MPI_UNSIGNED_LONG_LONG, this->other_rank, 0,
                     this->comm, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&this->rank_world, 1, MPI_INT, this->other_rank, 0,
                     &this->peer_rank_world, 1, MPI_INT, this->other_rank, 0,
                     this->comm, MPI_STATUS_IGNORE);
    }
    else
    {
        this->peer_buffsize = this->buffsize;
        this->peer_rank_world = this->rank_world;
    }

    MPI_Barrier(this->comm);
}

template<typename T, typename Grid>
void RankHandler<T, Grid>::Reset(void)
{
    this->head = 0;
    this->tail = 0;
    this->PublishLocalQueueCounter();
}

template<typename T, typename Grid>
void RankHandler<T, Grid>::Destroy(void)
{
    if(this->destroyed)
    {
        return;
    }

    if(this->size_internal > 1)
    {
        // A handler may be retired and its storage reused for a different
        // peer after a rebalance. Complete every operation that can still
        // name this peer's memory before either endpoint unregisters it.
        // The barrier is on the old pair communicator, so both OFI/IBV MRs
        // and MPI windows remain valid until both endpoints have quiesced.
        this->particles_agent->QuiesceTarget(this->other_rank);
        this->lengths_agent->QuiesceTarget(this->other_rank);
        MPI_Barrier(this->comm);
        this->particles_agent->Free();
        this->lengths_agent->Free();
        DistributedMutex *mutex1 = (this->rank_internal == 0)? this->localListMutex.get() : this->remoteListMutex.get();
        DistributedMutex *mutex2 = (this->rank_internal == 1)? this->localListMutex.get() : this->remoteListMutex.get();
        mutex1->Destroy();
        mutex2->Destroy();
    }
    else
    {
        this->local_particles_storage.reset();
        this->particles = nullptr;
    }
    this->destroyed = true;
}

template<typename T, typename Grid>
RankHandler<T, Grid>::~RankHandler()
{
    if(not std::uncaught_exceptions())
    {
        if(not this->destroyed)
        {
            this->Destroy();
        }
    }
}

template<typename T, typename Grid>
void RankHandler<T, Grid>::SynchronizeLocalQueueForRead(void) const
{
    if(this->size_internal > 1 and this->lengths_agent)
    {
        this->lengths_agent->SyncLocal();
    }
    std::atomic_thread_fence(std::memory_order_acquire);
}

template<typename T, typename Grid>
void RankHandler<T, Grid>::SynchronizeLocalParticlesForRead(void) const
{
    if(this->size_internal > 1 and this->particles_agent)
    {
        this->particles_agent->SyncLocal();
    }
    std::atomic_thread_fence(std::memory_order_acquire);
}

template<typename T, typename Grid>
void RankHandler<T, Grid>::PublishLocalQueueCounter(void)
{
    std::atomic_thread_fence(std::memory_order_release);
    if(this->size_internal > 1 and this->lengths_agent)
    {
        this->lengths_agent->SyncLocal();
    }
}

template<typename T, typename Grid>
void RankHandler<T, Grid>::PublishLocalBufferInfo(void)
{
    if(this->size_internal <= 1 or not this->particles_agent or
       not this->particles_agent->SupportsLocalResize())
    {
        return;
    }

    const RemoteBufferInfo info = this->particles_agent->GetLocalRemoteInfo();
    this->queue_storage[BUFFER_ADDR_INDEX] = info.addr;
    this->queue_storage[BUFFER_RKEY_INDEX] = info.rkey;
    this->queue_storage[BUFFER_COUNT_INDEX] = static_cast<uint64_t>(info.count);
    this->queue_storage[BUFFER_GENERATION_INDEX] = ++this->buffer_generation;
    this->PublishLocalQueueCounter();
}

template<typename T, typename Grid>
void RankHandler<T, Grid>::RefreshPeerBufferInfo(void)
{
    if(this->size_internal <= 1 or not this->particles_agent->SupportsLocalResize())
    {
        return;
    }

    uint64_t remoteMetadata[4] = {};
    this->lengths_agent->Get(remoteMetadata, 4, this->other_rank, BUFFER_ADDR_INDEX);

    RemoteBufferInfo info;
    info.addr = remoteMetadata[0];
    info.rkey = remoteMetadata[1];
    info.count = static_cast<size_t>(remoteMetadata[2]);
    // CXI (and other FI_MR_VIRT_ADDR-off providers) publish addr=0 and use
    // byte offsets into the MR. A zero address is only illegal when the
    // backend actually addresses by virtual address (IBV, verbs MSG).
    const bool requireVirtualAddress = this->particles_agent->UsesVirtualAddresses();
    if((requireVirtualAddress and info.addr == 0) or info.count == 0 or remoteMetadata[3] == 0)
    {
        STORMError eo("RankHandler::RefreshPeerBufferInfo: invalid remote buffer metadata");
        eo.addEntry("My Rank", this->rank_world);
        eo.addEntry("Peer Rank", this->peer_rank_world);
        eo.addEntry("Remote Address", static_cast<size_t>(info.addr));
        eo.addEntry("Remote Key", static_cast<size_t>(info.rkey));
        eo.addEntry("Remote Count", info.count);
        eo.addEntry("Remote Generation", static_cast<size_t>(remoteMetadata[3]));
        eo.addEntry("Requires Virtual Address", static_cast<size_t>(requireVirtualAddress ? 1 : 0));
        throw eo;
    }

    this->particles_agent->UpdateRemoteInfo(this->other_rank, info);
    this->peer_buffsize = info.count;
}

template<typename T, typename Grid>
void RankHandler<T, Grid>::LinearizeLocalParticles(size_t localCount, size_t oldBuffSize)
{
    if(localCount == 0 or oldBuffSize == 0)
    {
        return;
    }

    if(this->head % oldBuffSize == 0)
    {
        return;
    }
    this->SynchronizeLocalParticlesForRead();
    std::vector<MCParticle> queued(localCount);
    this->CopyRing(this->head, localCount, oldBuffSize, queued.data(), false);
    this->CopyRing(0, localCount, oldBuffSize, queued.data(), true);
}

/* Copies count particles between this rank's ring, from its position (a head or tail counter; the ring wraps at
   capacity), and the linear array linear: into the ring (toRing), or out of it. The ring may be in host or GPU memory:
   the agent's operations on its own rank are local copies, from and to either. */
template<typename T, typename Grid>
void RankHandler<T, Grid>::CopyRing(uint64_t position, size_t count, size_t capacity, MCParticle *linear, bool toRing)
{
    const size_t start = static_cast<size_t>(position % capacity);
    const size_t first = std::min(count, capacity - start);
    auto copy = [&](size_t ringIndex, MCParticle *data, size_t n)
    {
        if(n == 0)
        {
            return;
        }
        if(this->size_internal <= 1) // no agent: the ring is host memory
        {
            toRing ? std::copy_n(data, n, this->particles + ringIndex) : std::copy_n(this->particles + ringIndex, n, data);
        }
        else if(toRing)
        {
            this->particles_agent->Put(data, n, this->rank_internal, ringIndex);
        }
        else
        {
            this->particles_agent->Get(data, n, this->rank_internal, ringIndex);
        }
    };
    copy(start, linear, first);
    copy(0, linear + first, count - first);
}

template<typename T, typename Grid>
size_t RankHandler<T, Grid>::LocalSize(void) const
{
    this->SynchronizeLocalQueueForRead();
    uint64_t localHead = this->head;
    uint64_t localTail = this->tail;
    if(localTail < localHead or localTail - localHead > this->buffsize)
    {
        STORMError eo("RankHandler::LocalSize: invalid SPSC queue counters");
        eo.addEntry("My Rank", this->rank_world);
        eo.addEntry("Peer Rank", this->peer_rank_world);
        eo.addEntry("Head", static_cast<size_t>(localHead));
        eo.addEntry("Tail", static_cast<size_t>(localTail));
        eo.addEntry("Buffer Size", this->buffsize);
        throw eo;
    }
    return static_cast<size_t>(localTail - localHead);
}

template<typename T, typename Grid>
bool RankHandler<T, Grid>::LocalEmpty(void) const
{
    return this->LocalSize() == 0;
}

template<typename T, typename Grid>
void RankHandler<T, Grid>::DetachLocalParticles(std::vector<MCParticle> &result)
{
    const size_t count = this->LocalSize();
    result.resize(count);
    if(count == 0)
    {
        return;
    }
    this->SynchronizeLocalParticlesForRead();
    this->CopyRing(this->head, count, this->buffsize, result.data(), false);
    this->head = this->head + count;
    this->PublishLocalQueueCounter();
}

template<typename T, typename Grid>
void RankHandler<T, Grid>::Reallocate(double factor, size_t requiredBuffSize)
{
#ifdef MEMORY_DEBUG
    memory_debug::check_system_memory("RankHandler::Reallocate");
#endif

    this->LockSelfBuffer();
    struct LocalBufferUnlockGuard
    {
        RankHandler *handler;
        bool active;
        ~LocalBufferUnlockGuard()
        {
            if(active)
            {
                handler->UnlockSelfBuffer();
            }
        }
    } unlockGuard{this, this->size_internal > 1};

    if(this->size_internal > 1)
    {
        double requestedFactorSelf;
        MPI_Sendrecv(&this->requestedFactor, 1, MPI_DOUBLE, this->other_rank, 0,
                     &requestedFactorSelf, 1, MPI_DOUBLE, this->other_rank, 0,
                     this->comm, MPI_STATUS_IGNORE);
        factor = std::max(factor, requestedFactorSelf);
    }

    size_t oldBuffSize = this->buffsize;
    size_t newBuffSize = std::ceil(static_cast<double>(this->buffsize) * factor);
    newBuffSize = std::max<size_t>(newBuffSize, this->minimalBuffSize);
    newBuffSize = std::max(newBuffSize, requiredBuffSize);

    size_t localCount = this->LocalSize();
    bool noParticles = (localCount == 0);
    if(newBuffSize < oldBuffSize and not noParticles)
    {
        STORMError eo("RankHandler: can not shrink memory when there are particles");
        eo.addEntry("My Rank", this->rank_world);
        eo.addEntry("Peer Rank", this->peer_rank_world);
        eo.addEntry("Particles", localCount);
        eo.addEntry("Old Buffer Size", oldBuffSize);
        eo.addEntry("New Buffer Size", newBuffSize);
        throw eo;
    }

    this->LinearizeLocalParticles(localCount, oldBuffSize);

    this->buffsize = newBuffSize;

    if(this->size_internal > 1)
    {
        int localNoParticles = noParticles ? 1 : 0;
        int peerNoParticles = 0;
        MPI_Sendrecv(&localNoParticles, 1, MPI_INT, this->other_rank, 0,
                     &peerNoParticles, 1, MPI_INT, this->other_rank, 0,
                     this->comm, MPI_STATUS_IGNORE);
        bool bothEmpty = (localNoParticles and peerNoParticles);

        if(bothEmpty)
        {
            this->particles_agent->Replace(this->buffsize);
        }
        else
        {
            this->particles_agent->Resize(this->buffsize);
        }

        this->particles = this->particles_agent->GetLocalPointer();
        if(noParticles)
        {
            this->head = 0;
            this->tail = 0;
        }
        else
        {
            this->head = 0;
            this->tail = static_cast<uint64_t>(localCount);
        }

        MPI_Sendrecv(&this->buffsize, 1, MPI_UNSIGNED_LONG_LONG, this->other_rank, 0,
                     &this->peer_buffsize, 1, MPI_UNSIGNED_LONG_LONG, this->other_rank, 0,
                     this->comm, MPI_STATUS_IGNORE);
        this->PublishLocalBufferInfo();
    }
    else
    {
        std::unique_ptr<MCParticle[]> newStorage =
            std::make_unique<MCParticle[]>(std::max<size_t>(newBuffSize, 1));
        for(size_t i = 0; i < localCount; i++)
        {
            newStorage[i] = this->particles[i];
        }
        this->local_particles_storage = std::move(newStorage);
        this->particles = this->local_particles_storage.get();

        this->head = 0;
        this->tail = static_cast<uint64_t>(localCount);
        this->peer_buffsize = this->buffsize;
    }

    this->PublishLocalQueueCounter();
    this->requestedFactor = 1;
}

template<typename T, typename Grid>
bool RankHandler<T, Grid>::UsesAsyncReallocation(void) const
{
    if(this->size_internal <= 1)
    {
        return false;
    }
    return this->particles_agent->SupportsAsyncReallocation() and
           this->lengths_agent->SupportsAsyncReallocation();
}

template<typename T, typename Grid>
ReallocationMetadata RankHandler<T, Grid>::LocalReallocate(double factor)
{
    if(not this->UsesAsyncReallocation())
    {
        throw std::runtime_error("RankHandler::LocalReallocate is only supported for native RDMA backends");
    }

#ifdef MEMORY_DEBUG
    memory_debug::check_system_memory("RankHandler::LocalReallocate");
#endif

    this->LockSelfBuffer();
    bool locked = true;
    try
    {
        factor = std::max(factor, 1.0);
        size_t newBuffSize = std::ceil(static_cast<double>(this->buffsize) * factor);
        newBuffSize = std::max<size_t>(newBuffSize, this->minimalBuffSize);
        if(newBuffSize <= this->buffsize)
        {
            newBuffSize = this->buffsize + 1;
        }

        size_t localCount = this->LocalSize();
        this->LinearizeLocalParticles(localCount, this->buffsize);

        this->buffsize = newBuffSize;
        RemoteBufferInfo particlesInfo = this->particles_agent->LocalResize(this->buffsize);
        RemoteBufferInfo lengthsInfo = this->lengths_agent->GetLocalRemoteInfo();
        this->particles = this->particles_agent->GetLocalPointer();
        this->head = 0;
        this->tail = static_cast<uint64_t>(localCount);
        this->PublishLocalBufferInfo();
        this->PublishLocalQueueCounter();

        this->UnlockSelfBuffer();
        locked = false;


        ReallocationMetadata metadata;
        metadata.particles = particlesInfo;
        metadata.lengths = lengthsInfo;
        metadata.new_buffsize = this->buffsize;
        return metadata;
    }
    catch(...)
    {
        if(locked)
        {
            this->UnlockSelfBuffer();
        }
        throw;
    }
}

template<typename T, typename Grid>
void RankHandler<T, Grid>::UpdatePeerRemoteInfo(const ReallocationMetadata &metadata)
{
    if(this->size_internal <= 1)
    {
        return;
    }
    this->particles_agent->UpdateRemoteInfo(this->other_rank, metadata.particles);
    this->lengths_agent->UpdateRemoteInfo(this->other_rank, metadata.lengths);
    this->peer_buffsize = metadata.new_buffsize;
}

template<typename T, typename Grid>
bool RankHandler<T, Grid>::SupportsPersistentSendSourceRegistration(void) const
{
    return this->size_internal > 1 and
           this->particles_agent->SupportsPersistentSourceRegistration();
}

template<typename T, typename Grid>
bool RankHandler<T, Grid>::SupportsShrinkingReallocation(void) const
{
    return this->size_internal <= 1 or this->particles_agent->SupportsShrinkingReallocation();
}

template<typename T, typename Grid>
typename RemoteMemoryAgent<typename RankHandler<T, Grid>::MCParticle>::SourceRegistration
RankHandler<T, Grid>::RegisterSendSource(const MCParticle *particles, size_t particlesNum)
{
    if(particles == nullptr or particlesNum == 0)
    {
        return {};
    }
    return this->particles_agent->RegisterExternalSource(particles, particlesNum * sizeof(MCParticle));
}

template<typename T, typename Grid>
void RankHandler<T, Grid>::DeregisterSendSource(uint64_t handle)
{
    this->particles_agent->DeregisterExternalSource(handle);
}

template<typename T, typename Grid>
bool RankHandler<T, Grid>::TransferParticles(const MCParticle *particles, size_t particlesNum, uint32_t source_lkey)
{
    size_t Np = particlesNum;
    if(particles == nullptr or particlesNum == 0)
    {
        return true;
    }

    if(this->size_internal > 1)
    {
        // After RequestReallocationAsync the peer may LocalResize and
        // ibv_dereg_mr the old MR before we receive the new rkey. Any RDMA
        // (Put, Get, or QuiesceTarget) with the stale rkey is
        // IBV_WC_REM_ACCESS_ERR. The send-buffer flush path already skips
        // pending ranks; this is the same guard for direct transfers.
        if(this->UsesAsyncReallocation() and
           this->reallocationAgent->IsPendingReallocation(this->peer_rank_world))
        {
            return false;
        }

        // The peer may resize/replace its receive queue asynchronously. Hold
        // the peer-owned mutex for the complete remote queue transaction so a
        // reallocation cannot invalidate the remote particle window between
        // reading its counters and publishing the new tail. Drop the lock
        // while asking the peer to reallocate; its callback acquires this
        // same mutex on its local side.
        this->remoteListMutex->Lock();
        this->RefreshPeerBufferInfo();

        uint64_t remoteHead = 0;
        uint64_t remoteTail = 0;
        auto getRemoteCounters = [&]()
        {
            // Tail is written only by this producer. Read it separately from head
            // so the pair cannot be a torn 16-byte snapshot while the consumer
            // advances head.
            this->lengths_agent->Get(&remoteTail, 1, this->other_rank, TAIL_INDEX);
            this->lengths_agent->Get(&remoteHead, 1, this->other_rank, HEAD_INDEX);
            if(remoteTail < remoteHead or remoteTail - remoteHead > this->peer_buffsize)
            {
                STORMError eo("RankHandler::TransferParticles: remote queue counters are out of bounds");
                eo.addEntry("Remote Head", static_cast<size_t>(remoteHead));
                eo.addEntry("Remote Tail", static_cast<size_t>(remoteTail));
                eo.addEntry("Peer Buffer Size", this->peer_buffsize);
                eo.addEntry("My Rank", this->rank_world);
                eo.addEntry("Peer Rank", this->peer_rank_world);
                throw eo;
            }
        };

        getRemoteCounters();

        size_t remoteCount = static_cast<size_t>(remoteTail - remoteHead);
        while(Np > this->peer_buffsize - remoteCount)
        {
            if(Np > std::numeric_limits<size_t>::max() - remoteCount)
            {
                STORMError eo("RankHandler::TransferParticles: transfer size overflow");
                eo.addEntry("Remote Count", remoteCount);
                eo.addEntry("Particles", Np);
                eo.addEntry("My Rank", this->rank_world);
                eo.addEntry("Peer Rank", this->peer_rank_world);
                throw eo;
            }

            size_t requiredSize = remoteCount + Np;
            size_t denominator = std::max<size_t>(1, this->peer_buffsize);
            const double requiredFactor = std::nextafter(
                static_cast<double>(requiredSize) / static_cast<double>(denominator),
                std::numeric_limits<double>::infinity());
            this->requestedFactor = std::max(1.5, requiredFactor);


            if(this->UsesAsyncReallocation())
            {
                this->particles_agent->QuiesceTarget(this->other_rank);
                this->lengths_agent->QuiesceTarget(this->other_rank);
                this->remoteListMutex->Unlock();
                this->reallocationAgent->RequestReallocationAsync(this->peer_rank_world, this->requestedFactor);
                this->requestedFactor = 1;
                return false;
            }

            this->remoteListMutex->Unlock();
            this->reallocationAgent->RequestReallocation(this->peer_rank_world);
            this->remoteListMutex->Lock();
            this->RefreshPeerBufferInfo();

            getRemoteCounters();
            remoteCount = static_cast<size_t>(remoteTail - remoteHead);
        }


        #ifdef STORM_DEBUG
        for(size_t i = 0; i < Np; i++)
        {
            const MCParticle &particle = particles[i];
            if(particle.nextRank != this->peer_rank_world)
            {
                STORMError eo("RankHandler::TransferParticles: particle will not be sent to the expected rank");
                eo.addEntry("Particle", particle);
                eo.addEntry("Origin", this->rank_world);
                eo.addEntry("Expected Rank", particle.nextRank);
                eo.addEntry("Next Rank", this->peer_rank_world);
                throw eo;
            }
        }
        #endif // STORM_DEBUG

        if(Np > std::numeric_limits<uint64_t>::max() - remoteTail)
        {
            STORMError eo("RankHandler::TransferParticles: tail counter overflow");
            eo.addEntry("Remote Tail", static_cast<size_t>(remoteTail));
            eo.addEntry("Particles", Np);
            eo.addEntry("My Rank", this->rank_world);
            eo.addEntry("Peer Rank", this->peer_rank_world);
            throw eo;
        }

        size_t start = static_cast<size_t>(remoteTail % this->peer_buffsize);
        size_t first = std::min(Np, this->peer_buffsize - start);
        this->particles_agent->Put(particles, first, this->other_rank, start, false, source_lkey);
        if(first < Np)
        {
            this->particles_agent->Put(particles + first, Np - first, this->other_rank, 0, false, source_lkey);
        }

        // This queue is SPSC: this rank is the sole producer of the peer's tail.
        // QuiesceTarget confirms all particle writes are visible at the remote.
        // The flushed Put publishes the new tail with a signaled write + drain-all,
        // which guarantees tail visibility and progresses pending MPI traffic.
        this->particles_agent->QuiesceTarget(this->other_rank);

        uint64_t newTail = remoteTail + static_cast<uint64_t>(Np);
        this->lengths_agent->Put(&newTail, 1, this->other_rank, TAIL_INDEX, true);
        this->remoteListMutex->Unlock();
    }
    else // a pair of one rank: append to the own queue
    {
        const size_t queued = this->LocalSize();
        if(queued + Np > this->buffsize)
        {
            this->Reallocate(1.5, queued + Np);
        }
        this->CopyRing(this->tail, Np, this->buffsize, const_cast<MCParticle*>(particles), true);
        std::atomic_thread_fence(std::memory_order_release);
        this->tail = this->tail + Np;
        this->PublishLocalQueueCounter();
    }
    return true;
}

} // namespace STORM

#endif // STORM_WITH_MPI
#endif // MONTECARLO_RANK_HANDLER_HPP
