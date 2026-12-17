#ifndef STORM_STEP_RESULT_HPP
#define STORM_STEP_RESULT_HPP

#include <cstdint>
#include <limits>
#include <string>
#include "../types.hpp"

namespace STORM {

//! \brief What a step did to a particle
enum ParticleStatus
{
    NO_CELL_MOVE,
    CELL_MOVE,
    DONE,
    REMOVE,
    REFLECT
};

inline std::string ParticleStatusToString(int status)
{
    switch(status)
    {
        case NO_CELL_MOVE: return "NO_CELL_MOVE";
        case CELL_MOVE:    return "CELL_MOVE";
        case DONE:         return "DONE";
        case REMOVE:       return "REMOVE";
        case REFLECT:      return "REFLECT";
        default:           return "UNKNOWN(" + std::to_string(status) + ")";
    }
}

//! \brief The result of a step: the particle's status, and the cell it moves to
struct StepResult
{
    ParticleStatus change = ParticleStatus::NO_CELL_MOVE;
    cell_index_t nextCellIndex = std::numeric_limits<cell_index_t>::max();
    // Set when nextCellIndex is an actual outside-box boundary.  The manager
    // combines this with the boundary-condition outcome before accounting
    // escape energy.
    std::uint8_t boundaryCrossing = 0;
};

} // namespace STORM

#endif // STORM_STEP_RESULT_HPP
