#ifndef STORM_COMMUNICATION_ENGINE_HPP
#define STORM_COMMUNICATION_ENGINE_HPP

#include <cstdint>
#include <algorithm>
#include <type_traits>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>
#include "../../particle/Particle.hpp"
#include "../MonteCarloConfig.hpp"
#ifdef STORM_WITH_MPI
#include <mpi.h>
#endif

namespace STORM
{

// Engines own queued and in-flight packets. A detached batch transfers ownership
// to the caller; Send copies into engine-owned storage before returning.
template<class T>
class CommunicationEngine
{
public:
    using MCParticle = Particle<T>;
    virtual ~CommunicationEngine() = default;
    virtual void Prepare() = 0;
    virtual void BeginTransport() {}
    virtual void EndTransport() {}
    virtual void Progress() = 0;
    // Cheap network polling between compute slices; full maintenance stays in Progress.
    virtual void Poll()
    {
        Progress();
    }
    virtual void Flush(bool idle) = 0;
    virtual void FlushAll() = 0;
    virtual bool Pending() const = 0;
    virtual void Send(rank_t destination, const MCParticle &particle) = 0;
    // Takes ownership of packets for this rank's local queue. An engine whose
    // queue is empty adopts the storage without copying (the generated packets
    // are a generation's largest allocation). Leaves particles empty with its
    // memory freed.
    virtual void AppendLocal(std::vector<MCParticle> &&particles) = 0;
    virtual void Detach(rank_t source, std::vector<MCParticle> &particles) = 0;
    /* Hands the particles queued from source, where they are, to consume(particles, count) and empties the queue:
       for queues in GPU memory, read in place by a GPU stage. False, and nothing done, when the engine keeps them on
       the host (Detach them). */
    virtual bool ConsumeInPlace(rank_t source, const std::function<void(const MCParticle *, size_t)> &consume)
    {
        (void)source;
        (void)consume;
        return false;
    }
    /* For a transport that routes its particles on a GPU: whether the engine sends from GPU memory, and then its
       outbox, a buffer of at least count particles there (the engine's, so that the network reads it in place; a
       larger count invalidates the one given before). A GPU stage writes the particles into it, grouped by
       destination; SendOutbox sends the group [first, first + count) to its destination. */
    virtual bool SendsInPlace() const
    {
        return false;
    }
    virtual MCParticle *Outbox(size_t count)
    {
        (void)count;
        return nullptr;
    }
    virtual void SendOutbox(rank_t destination, size_t first, size_t count)
    {
        (void)destination;
        (void)first;
        (void)count;
    }
    virtual size_t LocalSize(rank_t source) const = 0;
    virtual const std::vector<rank_t> &Neighbors() const = 0;
    /* Ranks to connect to at the next Prepare besides the ghosts' owners, for that step only (a rebalance's census
       goes to the ranks that took its cells). Every rank must name the ranks that name it. */
    virtual void AddPeers(const std::vector<rank_t> &peers)
    {
        (void)peers;
    }
    virtual void ShrinkBuffers()
    {
    }
    virtual size_t MemoryBytes() const = 0;
    virtual rank_t Rank() const
    {
        return 0;
    }
    virtual rank_t Size() const
    {
        return 1;
    }
#ifdef STORM_WITH_MPI
    virtual MPI_Comm Communicator() const
    {
        return MPI_COMM_NULL;
    }
#endif

    enum class Reduction
    {
        Sum,
        Min,
        Max
    };
    // Diagnostics and collective votes share the engine's communicator. Serial
    // engines reduce locally even when STORM was built with MPI support.
    template<class Value>
    void Reduce(const Value *local, Value *result, size_t count, Reduction operation, bool all = false) const
    {
#ifdef STORM_WITH_MPI
        if(Communicator() != MPI_COMM_NULL)
        {
            MPI_Datatype type;
            if constexpr(std::is_same_v<Value, double>)
            {
                type = MPI_DOUBLE;
            }
            else if constexpr(std::is_same_v<Value, int>)
            {
                type = MPI_INT;
            }
            else
            {
                static_assert(std::is_same_v<Value, unsigned long long>);
                type = MPI_UNSIGNED_LONG_LONG;
            }
            MPI_Op op = operation == Reduction::Sum ? MPI_SUM : operation == Reduction::Min ? MPI_MIN
                                                                                            : MPI_MAX;
            const void *input = local == result ? MPI_IN_PLACE : static_cast<const void *>(local);
            if(all)
            {
                MPI_Allreduce(input, result, count, type, op, Communicator());
            }
            else
            {
                MPI_Reduce(local == result && Rank() != 0 ? local : input,
                           result, count, type, op, 0, Communicator());
            }
            return;
        }
#endif
        if(local != result)
        {
            std::copy_n(local, count, result);
        }
    }
    void Barrier() const
    {
#ifdef STORM_WITH_MPI
        if(Communicator() != MPI_COMM_NULL)
        {
            MPI_Barrier(Communicator());
        }
#endif
    }

    // Nonblocking diagnostic snapshots. Counter meanings belong to the caller.
    void ResetCounterSnapshots(void)
    {
        counterSnapshots.clear();
        lastCounterPublish = 0;
    }
    void PublishCounters(const unsigned long long *values, size_t count, double elapsed)
    {
        if(counterSnapshots.empty())
        {
            counterSnapshots.assign(Size(), std::vector<unsigned long long>(count));
        }
        if(Rank() == 0)
        {
            std::copy_n(values, count, counterSnapshots[0].begin());
#ifdef STORM_WITH_MPI
            if(Communicator() != MPI_COMM_NULL)
            {
                int ready = 0;
                MPI_Status status;
                for(;;)
                {
                    MPI_Iprobe(MPI_ANY_SOURCE, 9941, Communicator(), &ready, &status);
                    if(!ready)
                    {
                        break;
                    }
                    MPI_Recv(counterSnapshots[status.MPI_SOURCE].data(), count,
                             MPI_UNSIGNED_LONG_LONG, status.MPI_SOURCE, 9941, Communicator(), MPI_STATUS_IGNORE);
                }
            }
#endif
        }
#ifdef STORM_WITH_MPI
        else if(elapsed - lastCounterPublish >= 5.0)
        {
            int done = 1;
            if(counterRequest != MPI_REQUEST_NULL)
            {
                MPI_Test(&counterRequest, &done, MPI_STATUS_IGNORE);
            }
            if(done)
            {
                outgoingCounters.assign(values, values + count);
                MPI_Isend(outgoingCounters.data(), count, MPI_UNSIGNED_LONG_LONG,
                          0, 9941, Communicator(), &counterRequest);
                lastCounterPublish = elapsed;
            }
        }
#endif
    }
    std::vector<unsigned long long> CounterTotals() const
    {
        if(counterSnapshots.empty())
        {
            return {};
        }
        std::vector<unsigned long long> totals(counterSnapshots[0].size(), 0);
        for(const std::vector<unsigned long long> &snapshot : counterSnapshots)
        {
            for(size_t i = 0; i < totals.size(); ++i)
            {
                totals[i] += snapshot[i];
            }
        }
        return totals;
    }
    void FinishCounters()
    {
#ifdef STORM_WITH_MPI
        if(counterRequest != MPI_REQUEST_NULL)
        {
            MPI_Wait(&counterRequest, MPI_STATUS_IGNORE);
        }
#endif
    }

protected:
    // AppendLocal for engines whose local queue is a vector: adopt when empty,
    // append in order otherwise.
    static void AdoptOrAppend(std::vector<MCParticle> &queue, std::vector<MCParticle> &&particles)
    {
        if(queue.empty())
            queue.swap(particles);
        else
            queue.insert(queue.end(), particles.begin(), particles.end());
        std::vector<MCParticle>().swap(particles);
    }

private:
    std::vector<std::vector<unsigned long long>> counterSnapshots;
    double lastCounterPublish = 0;
#ifdef STORM_WITH_MPI
    std::vector<unsigned long long> outgoingCounters;
    MPI_Request counterRequest = MPI_REQUEST_NULL;
#endif
};

} // namespace STORM
#endif
