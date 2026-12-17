#include <memory>
#include <type_traits>

#include "examples/Vector3D.hpp"
#include "MadCart/CartesianMesh3D.hpp"
#include "manager/MonteCarloManagerFactory.hpp"
#include "physics/NoPhysics.hpp"

namespace
{

using Grid = MadCart::CartesianMesh3D<Vector3D>;
using Physics = STORM::NoPhysics<Vector3D, Grid>;
using StaticManager = STORM::MonteCarloManager<Vector3D, Grid, Physics>;
using ErasedManager = STORM::MonteCarloManager<Vector3D, Grid>;

static_assert(not std::is_same<StaticManager, ErasedManager>::value,
              "The concrete physics type must remain part of the manager type");
// An MPI build's manager takes its communication engine; a serial one keeps its own
#ifdef STORM_WITH_MPI
static_assert(std::is_constructible<StaticManager,
                                    const Grid &,
                                    const std::shared_ptr<Physics> &,
                                    const std::shared_ptr<STORM::PopulationControl<Vector3D, Grid>> &,
                                    const std::shared_ptr<STORM::BoundaryCondition<Vector3D, Grid>> &,
                                    const STORM::MonteCarloConfig &,
                                    std::unique_ptr<STORM::CommunicationEngine<Vector3D>>>::value,
              "The manager must accept concrete derived physics");
static_assert(not std::is_constructible<StaticManager,
                                        const Grid &,
                                        const std::shared_ptr<Physics> &,
                                        const std::shared_ptr<STORM::PopulationControl<Vector3D, Grid>> &,
                                        const std::shared_ptr<STORM::BoundaryCondition<Vector3D, Grid>> &>::value,
              "An MPI build's manager must be given its communication engine");
#else
static_assert(std::is_constructible<StaticManager,
                                    const Grid &,
                                    const std::shared_ptr<Physics> &,
                                    const std::shared_ptr<STORM::PopulationControl<Vector3D, Grid>> &,
                                    const std::shared_ptr<STORM::BoundaryCondition<Vector3D, Grid>> &>::value,
              "The manager must accept concrete derived physics");
#endif

[[maybe_unused]] STORM::MonteCarloManager<Vector3D, Grid, Physics> InstantiateStaticPhysicsFactory(
    const Grid &grid,
    const std::shared_ptr<Physics> &physics,
    const std::shared_ptr<STORM::PopulationControl<Vector3D, Grid>> &populationControl,
    const std::shared_ptr<STORM::BoundaryCondition<Vector3D, Grid>> &boundaryCondition)
{
    return STORM::CreateMonteCarloManager<Vector3D, Grid>(
        grid, physics, populationControl, boundaryCondition, STORM::ManagerType::RDMA);
}

[[maybe_unused]] STORM::MonteCarloManager<Vector3D, Grid, Physics> InstantiateP2PManager(
    const Grid &grid,
    const std::shared_ptr<Physics> &physics,
    const std::shared_ptr<STORM::PopulationControl<Vector3D, Grid>> &populationControl,
    const std::shared_ptr<STORM::BoundaryCondition<Vector3D, Grid>> &boundaryCondition,
    const STORM::MonteCarloConfig &config)
{
    return STORM::MonteCarloManager<Vector3D, Grid, Physics>(
        grid, physics, populationControl, boundaryCondition, config,
        std::make_unique<STORM::P2PCommunicationEngine<Vector3D, Grid>>(grid, config, MPI_COMM_WORLD));
}

} // namespace
