#ifndef STORM_POPULATION_CONTROL_HPP
#define STORM_POPULATION_CONTROL_HPP

#include <stdexcept>
#include <vector>

#include "../particle/Particle.hpp"

namespace STORM
{
namespace wave
{
template<typename PointT>
struct WavePopulationContext;
}
}

namespace STORM {

template<typename T, typename Grid>
class PopulationControl
{
public:
    using MCParticle = Particle<T>;

    PopulationControl(const Grid &grid);

    virtual ~PopulationControl() = default;

    virtual std::vector<MCParticle> activate(const std::vector<MCParticle> &particles) = 0;
    virtual bool IsIdentity() const
    {
        return false;
    }

    virtual bool SupportsDeviceActivation() const
    {
        return false;
    }

    virtual void activateWave(wave::WavePopulationContext<T> &context) const;

protected:
    const Grid &grid;
};

template<typename T, typename Grid>
PopulationControl<T, Grid>::PopulationControl(const Grid &grid)
    : grid(grid)
{}

template<typename T, typename Grid>
void PopulationControl<T, Grid>::activateWave(wave::WavePopulationContext<T> &context) const
{
    (void)context;
    throw std::logic_error("Population control does not support device activation");
}

} // namespace STORM

#endif // STORM_POPULATION_CONTROL_HPP
