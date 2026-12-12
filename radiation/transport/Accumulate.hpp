#ifndef STORM_RADIATION_TRANSPORT_ACCUMULATE_HPP
#define STORM_RADIATION_TRANSPORT_ACCUMULATE_HPP

#include "VOLT/Atomic.hpp"
#include "VOLT/Macros.hpp"

namespace STORM
{
namespace transport
{

// Private CPU tallies have one writer; shared/GPU tallies still require atomics.
template<typename Views>
VOLT_INLINE_FUNCTION
void AccumulateEnergy(const Views &views, double &target, double value)
{
    if(views.privateEnergyTallies)
        target += value;
    else
        VOLT::AtomicAdd(&target, value);
}

// Adds (x, y, z) to a vector tally that all threads share (momentum, DDMC flux)
template<typename PointT>
VOLT_INLINE_FUNCTION
void AccumulateShared(PointT &target, double x, double y, double z)
{
    VOLT::AtomicAdd(&target.x, x);
    VOLT::AtomicAdd(&target.y, y);
    VOLT::AtomicAdd(&target.z, z);
}

} // namespace transport
} // namespace STORM

#endif // STORM_RADIATION_TRANSPORT_ACCUMULATE_HPP
