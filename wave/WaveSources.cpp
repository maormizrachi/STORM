#include "WaveSources.hpp"

#include <stdexcept>

#include "VOLT/VOLT.hpp"

#include STORM_POINT_HEADER

#include "../utils/CounterRNG.hpp"

namespace STORM
{
namespace wave
{

template<typename PointT>
void EmitWaveSources(WaveSourceContext<PointT> &context)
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

    WaveTransport<PointT> &transport = *context.transport;
    const std::size_t offset = transport.AllocateActiveSlots(plan.totalPhotons);
    const VOLT::vector<std::size_t> entryOffsets(plan.entryOffsets.begin(), plan.entryOffsets.begin() + entryCount + 1);
    const VOLT::vector<std::size_t> entryCell(plan.entryCell.begin(), plan.entryCell.begin() + entryCount);
    const VOLT::vector<double> energyPerPhoton(plan.energyPerPhoton.begin(),
                                               plan.energyPerPhoton.begin() + entryCount);
    const VOLT::vector<std::uint64_t> entryRngKey(plan.entryRngKey.begin(), plan.entryRngKey.begin() + entryCount);
    const VOLT::vector<double> fixedFrequency(plan.fixedFrequency.begin(),
                                              plan.fixedFrequency.begin() + (plan.fixedFrequencies ? entryCount : 0));
    const bool fixedFrequencies = plan.fixedFrequencies;

    const GreyIMCViews<PointT> views = context.waveData->Views(context.speedOfLight, false, context.applyLabFrame != 0, false, false);
    source::SampleViews<PointT> sampleViews;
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
    const VOLT::Span<Particle<PointT>> packets = stage.Write(transport.ActivePackets());
    const particle_id_t firstId = context.firstParticleId;
    [[maybe_unused]] const rank_t rank = static_cast<rank_t>(context.rank);
    // Each entry's four-momentum (energy, px, py, pz), which the material is debited
    VOLT::vector<double> fourMomentum(4 * entryCount);
    const VOLT::Span<double> sums = stage.Write(fourMomentum);
    const double invClight2 = context.invClight2;
    stage.For(plan.totalPhotons, VOLT_LAMBDA(std::size_t slot) {
        const std::size_t entry = source::EntryFromPhotonSlot(offsets.data(), entryCount, slot);
        const std::uint64_t rngKey = source::PhotonRngKey(rngKeys[entry], slot - offsets[entry]);
        Particle<PointT> particle;
        source::EmitSourcePacket(sampleViews, cells[entry], rngKey, energies[entry],
                                 fixedFrequencies ? &frequencies[entry] : nullptr, particle);
        particle.id = firstId + static_cast<particle_id_t>(slot);
        particle.sourceCellID = particle.cellID;
#ifdef STORM_WITH_MPI
        particle.rank = rank;
#endif
        packets[offset + slot] = particle;
        double energy = 0.0;
        PointT momentum{};
        source::AddPacketFourMomentum(particle.weight, particle.velocity, invClight2, energy, momentum);
        VOLT::AtomicAdd(&sums[4 * entry], energy);
        VOLT::AtomicAdd(&sums[4 * entry + 1], momentum.x);
        VOLT::AtomicAdd(&sums[4 * entry + 2], momentum.y);
        VOLT::AtomicAdd(&sums[4 * entry + 3], momentum.z);
    });
    const VOLT::vector<double> &hostSums = fourMomentum;
    context.emittedFourMomentum.assign(hostSums.begin(), hostSums.end());
}

template<typename PointT>
std::size_t EmitSurfaceSource(WaveTransport<PointT> &transport, const SurfaceSource<PointT> &source,
                              const SurfaceEmission &emission)
{
    using Face = typename SurfaceSource<PointT>::Face;
    const std::size_t faceCount = source.faces.size();
    std::vector<std::size_t> faceOffsets(faceCount + 1, 0);
    for(std::size_t face = 0; face < faceCount; ++face)
        faceOffsets[face + 1] = faceOffsets[face] + source.faces[face].photons;
    const std::size_t total = faceOffsets[faceCount];
    if(total == 0)
        return 0;

    const std::size_t offset = transport.AllocateActiveSlots(total);
    const VOLT::vector<Face> faceTable(source.faces.begin(), source.faces.end());
    const VOLT::vector<std::size_t> offsetTable(faceOffsets.begin(), faceOffsets.end());
    const VOLT::vector<PointT> vertexTable(source.vertices.begin(), source.vertices.end());
    const VOLT::vector<double> cdfTable(source.spectrumCdf.begin(), source.spectrumCdf.end());
    const VOLT::vector<double> frequencyTable(source.spectrumFrequency.begin(), source.spectrumFrequency.end());
    const std::size_t spectrumSize = source.spectrumCdf.size();
    const double frequency = source.frequency;
    const SurfaceEmission start = emission;

    VOLT::Stage stage("storm.transport");
    const VOLT::Span<const Face> faces = stage.Read(faceTable);
    const VOLT::Span<const std::size_t> offsets = stage.Read(offsetTable);
    const VOLT::Span<const PointT> vertices = stage.Read(vertexTable);
    const VOLT::Span<const double> cdf = stage.Read(cdfTable);
    const VOLT::Span<const double> frequencies = stage.Read(frequencyTable);
    const VOLT::Span<Particle<PointT>> packets = stage.Write(transport.ActivePackets());
    stage.For(total, VOLT_LAMBDA(std::size_t slot) {
        const Face &face = faces[source::EntryFromPhotonSlot(offsets.data(), faceCount, slot)];
        const std::uint64_t key = CounterRNG::makeKey(start.seed, start.creationRank, start.firstStream + slot);
        std::uint64_t counter = 0;
        Particle<PointT> particle;
        PointT direction{};
        double birth = 0.0;
        SampleSurfacePacket(face, vertices.data(), cdf.data(), frequencies.data(), spectrumSize, frequency, key, counter,
                            particle.location, direction, particle.frequency, birth);
        particle.velocity = PointT(direction.x * start.speed, direction.y * start.speed, direction.z * start.speed);
        particle.id = start.firstParticleId + static_cast<particle_id_t>(slot);
#ifdef STORM_WITH_MPI
        particle.rank = static_cast<rank_t>(start.rank);
#endif
        particle.cellIndex = static_cast<cell_index_t>(face.cell);
        particle.timeLeft = start.timeSpan * birth;
        particle.weight = face.weight;
        particle.initialWeight = VOLT::Abs(face.weight);
        // The packet's transport continues the stream its sampling used
        particle.rngKey = key;
        particle.rngCounter = counter;
        packets[offset + slot] = particle;
    });
    return total;
}

// The build's point type (see storm_add_wave_library)
template void EmitWaveSources(WaveSourceContext<STORM_POINT_TYPE> &);
template std::size_t EmitSurfaceSource(WaveTransport<STORM_POINT_TYPE> &, const SurfaceSource<STORM_POINT_TYPE> &,
                                       const SurfaceEmission &);

} // namespace wave
} // namespace STORM
