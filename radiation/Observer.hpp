#ifndef STORM_RADIATION_OBSERVER_HPP
#define STORM_RADIATION_OBSERVER_HPP

#include <cstddef>
#include <cstdint>
#include <limits>

#include "elementary/PointOps.hpp"

namespace STORM {

template<typename PointT>
struct ObserverCrossing
{
    bool hit = false;
    double time = std::numeric_limits<double>::infinity();
    PointT point{};
    // Outward unit normal of the observer surface at point. Transport uses it
    // to push the packet clear of the surface after recording the crossing;
    // an observer that leaves it zero gets the largest (most conservative)
    // push.
    PointT normal{};
};

template<typename PointT>
struct ObserverCrossingRecord
{
    PointT crossingPoint{};
    PointT direction{};
    double weight = 0.0;
    double frequency = 0.0;
    std::size_t sourceCellID = std::numeric_limits<std::size_t>::max();
    // Emission weight and transport steps of the packet, for diagnostics.
    double initialWeight = 0.0;
    std::size_t steps = 0;
    // Weight-window split factor of the packet (Particle::splitFactor).
    double splitFactor = 1.0;
    // The packet reached the band through the DDMC compression cutoff
    // (RadiationTransportState::CompressionConverted).
    bool compressionConverted = false;
    // Packet provenance (particle/PacketProvenance.hpp), diagnostic only.
    std::uint8_t birthGroup = 255;
    std::uint8_t provenance0 = 0;
    std::uint8_t provenance1 = 0;
#ifdef MONTECARLO_POLARIZATION
    double stokesQ = 0.0;
    double stokesU = 0.0;
    PointT polarizationBasis{};
    bool polarizationInitialized = false;
#endif
};

template<typename PointT>
class RadiationObserver
{
public:
    using Crossing = ObserverCrossing<PointT>;
    using CrossingRecord = ObserverCrossingRecord<PointT>;

    virtual ~RadiationObserver() = default;

    virtual Crossing nextOutwardCrossing(const PointT &position,
                                         const PointT &velocity,
                                         double maxTime) const = 0;
    // Conservative lower bound on Euclidean distance from `position` to the
    // observer surface. Used by cell-local sphere acceleration to avoid
    // stepping across the observer surface without recording a crossing.
    virtual double minDistanceToSurface(const PointT &position) const
    {
        (void) position;
        return std::numeric_limits<double>::infinity();
    }
    virtual void recordCrossing(const CrossingRecord &record) = 0;
    virtual void addEmittedEnergy(double energy) = 0;
    // Optional decomposition for signed source diagnostics.  The default is
    // intentionally a no-op so existing observer implementations remain
    // source-compatible.
    virtual void addEmittedEnergyComponents(double positiveEnergy,
                                             double negativeMagnitude)
    {
        (void) positiveEnergy;
        (void) negativeMagnitude;
    }
    virtual void addAbsorbedEnergy(double energy) = 0;
    virtual void addBoxEscapeEnergy(double energy) = 0;
    virtual void addTimedOutEnergy(double energy) = 0;
    virtual void addCutoffEnergy(double energy) = 0;
    // Signed work of the comoving-frame compression (positive) and expansion
    // (negative) on DDMC packets. It changes packet weights without a source
    // or sink, so the energy budget lists it. Default: ignored.
    virtual void addCompressionWork(double energy)
    {
        (void) energy;
    }
    // Energy absorbed inward across a Marshak core/CER boundary. Default: ignored.
    virtual void addCoreSinkEnergy(double energy)
    {
        (void) energy;
    }
    // Signed comoving Compton energy work (net weight gain minus loss). Default: ignored.
    virtual void addComptonWork(double energy)
    {
        (void) energy;
    }
    // Signed bulk-fluid Lorentz/Doppler energy work. Default: ignored.
    virtual void addDopplerWork(double energy)
    {
        (void) energy;
    }
    virtual void resetTallies() = 0;
    // Transport owns the polarization switch.  Observers that expose
    // polarization tallies may override this; other observers can ignore it.
    virtual void setPolarizationEnabled(bool) {}
};

} // namespace STORM

#endif // STORM_RADIATION_OBSERVER_HPP
