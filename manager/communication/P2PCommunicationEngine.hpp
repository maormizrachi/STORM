#ifndef STORM_P2P_COMMUNICATION_ENGINE_HPP
#define STORM_P2P_COMMUNICATION_ENGINE_HPP
#ifdef STORM_WITH_MPI
#include <boost/container/flat_set.hpp>
#include <mpi_utils/BuffersManager.hpp>
#include "CommunicationEngine.hpp"
#include <type_traits>
#include <stdexcept>

namespace STORM
{
template<class T, class Grid>
class P2PCommunicationEngine : public CommunicationEngine<T>
{
    using MCParticle = Particle<T>;
    static_assert(std::is_trivially_copyable_v<MCParticle>, "particles are sent as raw bytes");

public:
    P2PCommunicationEngine(const Grid &grid, const MonteCarloConfig &config, MPI_Comm comm)
        : grid(grid), config(config), comm(comm)
    {
        MPI_Comm_rank(this->comm, &rank);
        MPI_Comm_size(this->comm, &size);
        incoming.resize(size);
    }

    void Prepare() override
    {
        buffers.reset();
        neighbors = grid.GetDuplicatedProcs();
        for(std::vector<MCParticle> &queue : incoming)
        {
            std::vector<MCParticle>().swap(queue);
        }
        MakeBuffers();
    }

    // A step may run several transport epochs (generation batches), each
    // closed by EndTransport, which frees the buffers; the next epoch needs
    // them back before its first Send.
    void BeginTransport() override
    {
        if(!buffers)
        {
            MakeBuffers();
        }
    }

private:
    void MakeBuffers()
    {
        buffers = std::make_unique<BuffersManager<MCParticle>>(
            comm, [this](const MCParticle *particles, size_t count, rank_t source)
            {
                std::vector<MCParticle> &queue = incoming[source];
                queue.insert(queue.end(), particles, particles + count);
            },
            8817, std::max<size_t>(1000, 2 * config.sendBufferMinSize) * sizeof(MCParticle), config.sendBufferMinSize * sizeof(MCParticle), dispatchCycles, size, neighbors);
    }

public:
    void Progress() override
    {
        if(buffers)
        {
            buffers->HandleIncomingOutcoming();
        }
    }

    // Tear the particle buffers down as soon as the step's transport loop
    // ends (collective: every rank reaches EndTransport). Between steps this
    // engine then holds no posted MPI receives, so a manager that is kept
    // alive but no longer stepped cannot match messages meant for a newer
    // manager on the same communicator and tag.
    void EndTransport() override
    {
        buffers.reset();
        for(std::vector<MCParticle> &queue : incoming)
        {
            if(queue.empty())
            {
                std::vector<MCParticle>().swap(queue);
            }
        }
    }

    void Flush(bool) override
    {
        this->Progress();
    }

    void FlushAll() override
    {
        if(!buffers)
        {
            return;
        }
        // BuffersManager advances its dispatch age on each progress call.
        // Drain short batches without changing the shared MPI utility API.
        for(size_t cycle = 0; cycle <= dispatchCycles && buffers->GetPendingNumber(); ++cycle)
        {
            Progress();
        }
    }

    bool Pending() const override
    {
        if(buffers && (buffers->GetPendingNumber() || buffers->GetActiveSendsNumber()))
        {
            return true;
        }
        for(const std::vector<MCParticle> &queue : incoming)
        {
            if(!queue.empty())
            {
                return true;
            }
        }
        return false;
    }
    void Send(rank_t destination, const MCParticle &particle) override
    {
        if(!buffers)
        {
            throw std::runtime_error("P2PCommunicationEngine::Send called outside a transport step");
        }
        buffers->Add(destination, particle);
    }

    void AppendLocal(std::vector<MCParticle> &&particles) override
    {
        this->AdoptOrAppend(incoming[rank], std::move(particles));
    }

    void Detach(rank_t source, std::vector<MCParticle> &particles) override
    {
        particles.swap(incoming[source]);
    }

    size_t LocalSize(rank_t source) const override
    {
        return incoming[source].size();
    }

    const std::vector<rank_t> &Neighbors() const override
    {
        return neighbors;
    }

    void VisitLocal(const std::function<void(MCParticle &)> &visit) override
    {
        for(std::vector<MCParticle> &queue : incoming)
        {
            for(MCParticle &particle : queue)
            {
                visit(particle);
            }
        }
    }

    size_t MemoryBytes() const override
    {
        size_t bytes = this->buffers ? this->buffers->GetTotalMemoryBytes() : 0;
        for(const std::vector<MCParticle> &queue : this->incoming)
        {
            bytes += queue.capacity() * sizeof(MCParticle);
        }
        return bytes;
    }

    rank_t Rank() const override
    {
        return this->rank;
    }

    rank_t Size() const override
    {
        return this->size;
    }

    MPI_Comm Communicator() const override
    {
        return this->comm;
    }

private:
    static constexpr size_t dispatchCycles = 500;
    const Grid &grid;
    MonteCarloConfig config;
    MPI_Comm comm;
    rank_t rank;
    rank_t size;
    std::vector<rank_t> neighbors;
    std::vector<std::vector<MCParticle>> incoming;
    std::unique_ptr<BuffersManager<MCParticle>> buffers;
};
} // namespace STORM

#endif // STORM_WITH_MPI

#endif // STORM_P2P_COMMUNICATION_ENGINE_HPP
