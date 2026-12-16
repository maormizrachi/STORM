#ifndef STORM_RADIATION_SOURCE_CORE_HPP
#define STORM_RADIATION_SOURCE_CORE_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

#include "../../particle/Particle.hpp"
#include "../../utils/CounterRNG.hpp"
#include "../../utils/RandomInCell.hpp"
#include "../../types.hpp"
#include "../ddmc/DDMCSampling.hpp"
#include "../DirectionSampling.hpp"
#include "../../utils/LorentzTransformation.hpp"

#include "VOLT/Macros.hpp"
#include "VOLT/Math.hpp"

namespace STORM
{
namespace source
{

// What a step emits, independent of which source model filled it (thermal
// emission, Compton): a list of entries, each a number of packets of one comoving
// energy from one cell.  A cell's entries are contiguous, and entry e owns the
// packet slots [entryOffsets[e], entryOffsets[e + 1]).  Every entry is emitted
// by EmitSourcePacket and debited from its cell by the four-momentum its
// packets actually carry.
struct Plan
{
    std::vector<std::size_t> entryCell;
    std::vector<std::size_t> entryOffsets{0};
    // Comoving energy of each packet of the entry.
    std::vector<double> energyPerPhoton;
    // Comoving frequency of each packet of the entry; used only when
    // fixedFrequencies is set, otherwise the frequency is sampled from the
    // cell's thermal spectrum (or left zero for grey transport).
    std::vector<double> fixedFrequency;
    bool fixedFrequencies = false;
    // Clamp the Doppler-shifted lab frequency to the group range.
    bool clampLabFrequency = false;
    std::size_t totalPhotons = 0;
    std::uint64_t rngStreamBase = 0;
    // Base RNG key of each entry (AssignEntryRngKeys); a packet's key is
    // PhotonRngKey(entryRngKey[e], its index within the entry).
    std::vector<std::uint64_t> entryRngKey;
    // Which emission this plan is, counted alike on every rank.
    std::uint64_t emissionCall = 0;
    // Lab-frame energy of the emitted packets, summed after emission.
    double emittedEnergy = 0.0;

    void reset(const std::uint64_t streamBase)
    {
        entryCell.clear();
        entryOffsets.assign(1, 0);
        energyPerPhoton.clear();
        fixedFrequency.clear();
        fixedFrequencies = false;
        clampLabFrequency = false;
        totalPhotons = 0;
        rngStreamBase = streamBase;
        entryRngKey.clear();
        emissionCall = 0;
        emittedEnergy = 0.0;
    }

    void addEntry(const std::size_t cellIndex, const std::size_t packets, const double comovingEnergyPerPhoton,
                  const double comovingFrequency = 0.0)
    {
        if(packets == 0)
        {
            return;
        }
        entryCell.push_back(cellIndex);
        energyPerPhoton.push_back(comovingEnergyPerPhoton);
        fixedFrequency.push_back(comovingFrequency);
        totalPhotons += packets;
        entryOffsets.push_back(totalPhotons);
    }

    std::size_t entryCount() const
    {
        return entryCell.size();
    }
};

// Lab-frame four-momentum (energy, momentum) carried by one packet.
template<typename PointT>
VOLT_INLINE_FUNCTION void AddPacketFourMomentum(const double weight, const PointT &velocity, const double invClight2,
                                                double &energy, PointT &momentum)
{
    energy += weight;
    momentum.x += weight * velocity.x * invClight2;
    momentum.y += weight * velocity.y * invClight2;
    momentum.z += weight * velocity.z * invClight2;
}

template<typename PointT>
struct SampleViews
{
    const std::size_t *tetOffsets = nullptr;
    const double *tetCumVolumes = nullptr;
    const std::uint32_t *tetTris = nullptr;
    const PointT *vertices = nullptr;
    const PointT *cellCenters = nullptr;
    const cell_id_t *cellIDs = nullptr;
    const double *thermalEmissionCdf = nullptr;
    const double *energyBoundaries = nullptr;
    const PointT *cellVelocities = nullptr;
    std::size_t cellCount = 0;
    std::size_t groupCount = 0;
    const double *thermalKT = nullptr;
    ThermalFrequencyLaw thermalFrequencyLaw = ThermalFrequencyLaw::LinearInGroup;
    double fullDt = 0.0;
    double speedOfLight = 0.0;
    double invClight2 = 0.0;
    std::uint8_t sampleFrequency = 0;
    std::uint8_t applyLabFrame = 0;
    std::uint8_t clampLabFrequency = 0;
};

VOLT_INLINE_FUNCTION double CellEmissionEnergy(const double fleck, const double volume, const double temperature, const double planckOpacity,
                                                const double dt, const double arad, const double clight)
{
    const double t2 = temperature * temperature;
    const double t4 = t2 * t2;
    return fleck * volume * arad * t4 * planckOpacity * dt * clight;
}

VOLT_INLINE_FUNCTION std::size_t PhotonCount(const double cellEnergy, const double globalEnergy, const std::size_t totalParticles,
                                            const std::size_t nMin, const std::size_t nMax)
{
    if(not (cellEnergy > 0.0))
    {
        return 0;
    }
    const std::size_t proportional = (globalEnergy > 0.0)? static_cast<std::size_t>(cellEnergy / globalEnergy * static_cast<double>(totalParticles)) : nMin;
    const std::size_t lo = (nMin > proportional)? nMin : proportional;
    return (lo > nMax)? nMax : lo;
}

VOLT_INLINE_FUNCTION std::uint64_t PhotonRngKey(const std::uint64_t entryKey, const std::uint64_t indexInEntry)
{
    return CounterRNG::makeKey(entryKey, 0, indexInEntry);
}

// Keys every entry by the rank's particle seed, the emission and the entry
inline void AssignEntryRngKeys(Plan &plan, const std::uint64_t seed)
{
    const std::size_t entryCount = plan.entryCount();
    plan.entryRngKey.resize(entryCount);
    const std::uint64_t callKey = CounterRNG::makeKey(seed, 0, plan.emissionCall);
    for(std::size_t entry = 0; entry < entryCount; ++entry)
        plan.entryRngKey[entry] = CounterRNG::makeKey(callKey, 0, entry);
}

template<typename PointT>
VOLT_INLINE_FUNCTION PointT SamplePositionFromTetTables(const SampleViews<PointT> &views, const std::size_t cellIndex, const std::uint64_t rngKey, std::uint64_t &rngCounter)
{
    const PointT &center = views.cellCenters[cellIndex];
    if(views.tetOffsets == nullptr or views.tetCumVolumes == nullptr or views.tetTris == nullptr or views.vertices == nullptr)
    {
        return center;
    }
    const std::size_t begin = views.tetOffsets[cellIndex];
    const std::size_t end = views.tetOffsets[cellIndex + 1];
    if(begin >= end)
    {
        return center;
    }
    const double totalVolume = views.tetCumVolumes[end - 1];
    if(!(totalVolume > 0.0))
    {
        return center;
    }
    const double target = CounterRNG::unitOpen(rngKey, rngCounter++) * totalVolume;
    std::size_t tet = begin;
    while(tet + 1 < end && views.tetCumVolumes[tet] < target)
    {
        ++tet;
    }
    const std::size_t tri = tet * 3U;
    const PointT &a = views.vertices[views.tetTris[tri]];
    const PointT &b = views.vertices[views.tetTris[tri + 1]];
    const PointT &c = views.vertices[views.tetTris[tri + 2]];
    const double s = CounterRNG::unitOpen(rngKey, rngCounter++);
    const double t = CounterRNG::unitOpen(rngKey, rngCounter++);
    const double u = CounterRNG::unitOpen(rngKey, rngCounter++);
    return SampleTetrahedronPosition(center, a, b, c, s, t, u);
}

VOLT_INLINE_FUNCTION std::size_t EntryFromPhotonSlot(const std::size_t *offsets, const std::size_t entryCount, const std::size_t slot)
{
    std::size_t lo = 0;
    std::size_t hi = entryCount;
    while(lo + 1 < hi)
    {
        const std::size_t mid = lo + (hi - lo) / 2;
        if(offsets[mid] <= slot)
        {
            lo = mid;
        }
        else
        {
            hi = mid;
        }
    }
    return lo;
}

// One source packet, in `particle`: position in the cell, isotropic comoving direction, comoving energy
// energyPerPhoton and comoving frequency (fixedFrequency when given, else sampled from the cell's thermal spectrum),
// all boosted to the lab; its transport continues the stream (rngKey) its sampling used.
template<typename PointT>
VOLT_INLINE_FUNCTION void EmitSourcePacket(const SampleViews<PointT> &views, const std::size_t cellIndex, const std::uint64_t rngKey,
                                           const double energyPerPhoton, const double *fixedFrequency, Particle<PointT> &particle)
{
    particle.rngKey = rngKey;
    particle.rngCounter = 0;
    particle.cellIndex = static_cast<cell_index_t>(cellIndex);
    particle.cellID = (views.cellIDs != nullptr)? views.cellIDs[cellIndex] : static_cast<cell_id_t>(cellIndex);
    particle.frequency = 0.0;
    particle.weight = energyPerPhoton;

    particle.location = SamplePositionFromTetTables(views, cellIndex, rngKey, particle.rngCounter);
    particle.velocity = SampleIsotropicDirection<PointT>(rngKey, particle.rngCounter, views.speedOfLight);

    if(views.applyLabFrame != 0 && views.cellVelocities != nullptr)
    {
        LorentzBoost(particle.velocity, particle.frequency, particle.weight, Scale(views.cellVelocities[cellIndex], -1.0), views.speedOfLight);
    }

    particle.timeLeft = views.fullDt * CounterRNG::unitOpen(rngKey, particle.rngCounter++);

    if(fixedFrequency != nullptr or views.sampleFrequency != 0)
    {
        double freqCo = 0.0;
        if(fixedFrequency != nullptr)
        {
            freqCo = *fixedFrequency;
        }
        else
        {
            const double random = CounterRNG::unitOpen(rngKey, particle.rngCounter++);
            freqCo = ddmc::SampleFrequencyFromCellCdf(views.energyBoundaries, views.thermalEmissionCdf, views.groupCount, cellIndex, random, views.thermalFrequencyLaw, views.thermalKT ? views.thermalKT[cellIndex] : 0.0);
        }
        particle.frequency = freqCo;
        if(views.applyLabFrame != 0 and views.cellVelocities != nullptr)
        {
            const double doppler = DopplerShift(particle.velocity, views.cellVelocities[cellIndex], views.speedOfLight);
            if(doppler > 0.0 and VOLT::IsFinite(doppler))
            {
                particle.frequency = freqCo / doppler;
                particle.weight = energyPerPhoton / doppler;
            }
        }
        if(views.clampLabFrequency != 0 and views.groupCount > 0)
        {
            const double lowest = views.energyBoundaries[0];
            const double highest = views.energyBoundaries[views.groupCount];
            particle.frequency = (particle.frequency < lowest)? lowest : ((particle.frequency > highest)? highest : particle.frequency);
        }
    }

    particle.initialWeight = (particle.weight < 0.0)? -particle.weight : particle.weight;
}

} // namespace source
} // namespace STORM

#endif // STORM_RADIATION_SOURCE_CORE_HPP
