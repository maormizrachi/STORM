#include "WaveSources.hpp"

#include <stdexcept>

#include "VOLT/VOLT.hpp"

#include "../utils/CounterRNG.hpp"

namespace STORM
{
namespace wave
{

void EmitWaveSources(WaveSourceContext &context)
{
    if(context.transport == nullptr)
        throw std::logic_error("Wave source context has no transport");
    if(context.waveData == nullptr)
        throw std::logic_error("Wave source context has no transport data");
    if(context.plan == nullptr)
        throw std::logic_error("Wave source context has no source plan");

    const source::Plan &plan = *context.plan;
    const std::size_t entryCount = plan.entryCount();
    context.emittedCount = plan.totalPhotons;
    context.emittedFourMomentum.assign(4 * entryCount, 0.0);
    if(plan.totalPhotons == 0)
        return;

    WaveTransport &transport = *context.transport;
    const std::size_t offset = transport.AllocateActiveSlots(plan.totalPhotons);
    const VOLT::vector<std::size_t> entryOffsets(plan.entryOffsets.begin(), plan.entryOffsets.begin() + entryCount + 1);
    const VOLT::vector<std::size_t> entryCell(plan.entryCell.begin(), plan.entryCell.begin() + entryCount);
    const VOLT::vector<double> energyPerPhoton(plan.energyPerPhoton.begin(),
                                               plan.energyPerPhoton.begin() + entryCount);
    const VOLT::vector<std::uint64_t> entryRngKey(plan.entryRngKey.begin(), plan.entryRngKey.begin() + entryCount);
    const VOLT::vector<double> fixedFrequency(plan.fixedFrequency.begin(),
                                              plan.fixedFrequency.begin() + (plan.fixedFrequencies ? entryCount : 0));
    const bool fixedFrequencies = plan.fixedFrequencies;

    const GreyIMCViews<WaveVec3> views =
        context.waveData->Views(context.speedOfLight, false, context.applyLabFrame != 0, false, false);
    source::SampleViews<WaveVec3> sampleViews;
    sampleViews.tetOffsets = views.ddmc.cellTetOffsets;
    sampleViews.tetCumVolumes = views.ddmc.cellTetCumVolumes;
    sampleViews.tetTris = views.ddmc.cellTetTris;
    sampleViews.vertices = views.ddmc.cellVertices;
    sampleViews.cellCenters = views.grid.cellCenters;
    sampleViews.cellIDs = views.grid.cellIDs;
    sampleViews.thermalEmissionCdf = views.thermalEmissionCdf;
    sampleViews.energyBoundaries = views.energyBoundaries;
    sampleViews.cellVelocities = views.cellVelocities;
    sampleViews.thermalKT = views.thermalKT;
    sampleViews.thermalFrequencyLaw = views.thermalFrequencyLaw;
    sampleViews.fullDt = context.fullDt;
    sampleViews.cellCount = views.grid.cellCount;
    sampleViews.groupCount = views.groupCount;
    sampleViews.speedOfLight = context.speedOfLight;
    sampleViews.invClight2 = context.invClight2;
    sampleViews.sampleFrequency = context.sampleFrequency;
    sampleViews.applyLabFrame = context.applyLabFrame;
    sampleViews.clampLabFrequency = plan.clampLabFrequency ? 1 : 0;

    VOLT::Stage stage("storm.transport");
    const VOLT::Span<const std::size_t> offsets = stage.Read(entryOffsets);
    const VOLT::Span<const std::size_t> cells = stage.Read(entryCell);
    const VOLT::Span<const double> energies = stage.Read(energyPerPhoton);
    const VOLT::Span<const std::uint64_t> rngKeys = stage.Read(entryRngKey);
    const VOLT::Span<const double> frequencies = stage.Read(fixedFrequency);
    const VOLT::Span<WaveParticle> packets = stage.Write(transport.ActivePackets());
    const VOLT::Span<WaveParticleCold> coldPackets = stage.Write(transport.ActiveColdPackets());
    const particle_id_t firstId = context.firstParticleId;
    const rank_t rank = static_cast<rank_t>(context.rank);
    // Each entry's four-momentum (energy, px, py, pz), which the material is debited
    VOLT::vector<double> fourMomentum(4 * entryCount);
    const VOLT::Span<double> sums = stage.Write(fourMomentum);
    const double invClight2 = context.invClight2;
    stage.For(plan.totalPhotons, VOLT_LAMBDA(std::size_t slot) {
        const std::size_t entry = source::EntryFromPhotonSlot(offsets.data(), entryCount, slot);
        const std::uint64_t rngKey = source::PhotonRngKey(rngKeys[entry], slot - offsets[entry]);
        WaveVec3 location{};
        WaveVec3 velocity{};
        source::EmittedScalars scalars;
        source::EmitSourcePacket(sampleViews, cells[entry], rngKey, energies[entry],
                                 fixedFrequencies ? &frequencies[entry] : nullptr, location, velocity, scalars);
        WaveParticle particle;
        particle.location = location;
        particle.velocity = velocity;
        particle.cellIndex = scalars.cellIndex;
        particle.timeLeft = scalars.timeLeft;
        particle.weight = scalars.weight;
        particle.initialWeight = scalars.initialWeight;
        particle.frequency = scalars.frequency;
        particle.rngKey = scalars.rngKey;
        particle.rngCounter = scalars.rngCounter;
        particle.steps = 0;
        particle.radiationFlags = 0;
        WaveParticleCold cold;
        cold.id = firstId + static_cast<particle_id_t>(slot);
        cold.rank = rank;
        cold.cellID = scalars.cellID;
        cold.sourceCellID = scalars.cellID;
        packets[offset + slot] = particle;
        coldPackets[offset + slot] = cold;
        double energy = 0.0;
        WaveVec3 momentum{};
        source::AddPacketFourMomentum(particle.weight, particle.velocity, invClight2, energy, momentum);
        VOLT::AtomicAdd(&sums[4 * entry], energy);
        VOLT::AtomicAdd(&sums[4 * entry + 1], momentum.x);
        VOLT::AtomicAdd(&sums[4 * entry + 2], momentum.y);
        VOLT::AtomicAdd(&sums[4 * entry + 3], momentum.z);
    });
    const VOLT::vector<double> &hostSums = fourMomentum;
    context.emittedFourMomentum.assign(hostSums.begin(), hostSums.end());
}

} // namespace wave
} // namespace STORM
