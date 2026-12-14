#ifndef STORM_RADIATION_COMPTON_MASTER_TABLE_HPP
#define STORM_RADIATION_COMPTON_MASTER_TABLE_HPP

#include <cstddef>
#include <string>
#include <vector>

namespace STORM {

// How MACE Compton tables are obtained at runtime:
//   Auto:     collapse from the shipped/configured master HDF5 table when
//             available and compatible with the requested energy grid and
//             angle bins; otherwise fall back to building/reading a MACE
//             cache file (.tbl) on the fly.
//   Collapse: require collapsing from the master HDF5 table (throw if
//             unavailable or incompatible).
//   Build:    bypass the master HDF5 table and build/read an exact MACE
//             cache file (.tbl) directly on the requested grid.
enum class ComptonTableMode
{
    Auto,
    Collapse,
    Build
};

struct MasterComptonTable
{
    int formatVersion = 1;
    std::vector<double> boundaries;   // G_M + 1 [erg]
    std::vector<double> centers;      // G_M [erg]
    std::vector<double> temperatures; // N_T [K]
    std::size_t numAngleBins = 0;     // A_M
    std::string solver = "exact";
    std::string maceCommit;
    double planckCapX = 25.0;
    double cutoffRatio = 1e-14;
    double coldTemperature = 8e4;
    int ePanelOrderCold = 128;
    int ePanelOrderHot = 64;
    double taperStart = 400.0;
    double taperEnd = 500.0;

    // Row-major storage:
    //   sigma:    [N_T][G_M][G_M][A_M] [cm^2]
    //   dsigmaDT: [N_T][G_M][G_M]      [cm^2/K], summed over angle bins
    //   total:    [N_T][G_M][A_M]      [cm^2]
    //   dtotalDT: [N_T][G_M]           [cm^2/K], summed over angle bins
    std::vector<double> sigma;
    std::vector<double> dsigmaDT;
    std::vector<double> total;
    std::vector<double> dtotalDT;

    std::size_t numGroups() const
    {
        return centers.size();
    }

    std::size_t numTemperatures() const
    {
        return temperatures.size();
    }

    std::size_t sigmaIndex(std::size_t i, std::size_t g, std::size_t gp, std::size_t a) const
    {
        std::size_t const G = centers.size();
        return ((i * G + g) * G + gp) * numAngleBins + a;
    }

    std::size_t pairIndex(std::size_t i, std::size_t g, std::size_t gp) const
    {
        std::size_t const G = centers.size();
        return (i * G + g) * G + gp;
    }

    std::size_t totalIndex(std::size_t i, std::size_t g, std::size_t a) const
    {
        std::size_t const G = centers.size();
        return (i * G + g) * numAngleBins + a;
    }

    std::size_t rowIndex(std::size_t i, std::size_t g) const
    {
        return i * centers.size() + g;
    }
};

struct CollapsedComptonTable
{
    std::vector<double> boundaries;   // G + 1 [erg]
    std::vector<double> centers;      // G [erg]
    std::vector<double> temperatures; // N_T [K]
    std::size_t numAngleBins = 0;     // A_out

    std::vector<double> sigma;        // [N_T][G][G][A_out] [cm^2]
    std::vector<double> dsigmaDT;     // [N_T][G][G]        [cm^2/K], angle-summed
    std::vector<double> total;        // [N_T][G][A_out]    [cm^2]
    std::vector<double> dtotalDT;     // [N_T][G]           [cm^2/K], angle-summed

    bool exactAligned = false;
    std::size_t alignedBoundaries = 0;
    std::size_t unalignedBoundaries = 0;
    double collapseSeconds = 0.0;

    std::size_t numGroups() const
    {
        return centers.size();
    }

    std::size_t numTemperatures() const
    {
        return temperatures.size();
    }

    std::size_t sigmaIndex(std::size_t i, std::size_t g, std::size_t gp, std::size_t a) const
    {
        std::size_t const G = centers.size();
        return ((i * G + g) * G + gp) * numAngleBins + a;
    }

    std::size_t pairIndex(std::size_t i, std::size_t g, std::size_t gp) const
    {
        std::size_t const G = centers.size();
        return (i * G + g) * G + gp;
    }

    std::size_t totalIndex(std::size_t i, std::size_t g, std::size_t a) const
    {
        std::size_t const G = centers.size();
        return (i * G + g) * numAngleBins + a;
    }

    std::size_t rowIndex(std::size_t i, std::size_t g) const
    {
        return i * centers.size() + g;
    }
};

// Returns true when storm_mace was compiled with C HDF5 support.
bool ComptonMasterHDF5Supported();

// Resolves the default master HDF5 table path:
//   1) $STORM_COMPTON_MASTER_TABLE if set and non-empty
//   2) Compiled-in STORM_DEFAULT_COMPTON_MASTER_TABLE if it exists on disk
//   3) Relative path "data/compton/mace_compton_master_128g_64T_12a.h5" if it exists
//   4) Otherwise returns the compiled-in path (may not exist).
std::string DefaultComptonMasterTablePath();

ComptonTableMode ParseComptonTableMode(const std::string &text);
const char *ComptonTableModeName(ComptonTableMode mode);

// Validate structural consistency of a master table; throws std::invalid_argument on failure.
void ValidateMasterComptonTable(const MasterComptonTable &table);

// Pure C HDF5 I/O (shuffle + deflate level 6 chunked float64 datasets).
void WriteMasterComptonTableHDF5(const std::string &path, const MasterComptonTable &table);
MasterComptonTable ReadMasterComptonTableHDF5(const std::string &path);

// Under MPI (when MPI_Initialized), rank 0 reads the HDF5 file once and broadcasts
// to all ranks in MPI_COMM_WORLD; sets reportRank = (rank == 0).
MasterComptonTable ReadMasterComptonTableHDF5Collective(const std::string &path, bool &reportRank);

// Read a binary MACE .tbl file and convert it into the master HDF5 representation
// (preserving full float64 angle-resolved sigma/total and exact angle-summed derivatives).
MasterComptonTable ConvertMaceFileToMaster(const std::string &tblPath);

// Check whether the user energy grid and requested angle bins (0 = auto) can be
// collapsed from `master`. When false, populates `reason` if non-null.
bool CanCollapseFromMaster(const MasterComptonTable &master,
                           const std::vector<double> &boundaries,
                           const std::vector<double> &centers,
                           std::size_t requestedAngleBins,
                           bool requireExactSolver = true,
                           std::string *reason = nullptr);

// Collapse `master` onto the requested user grid [boundaries, centers] and angle bin count
// (0 = use master.numAngleBins; otherwise must evenly divide master.numAngleBins).
// - Aligned boundaries: exact algebraic Planck-weighted collapse (zero approximation).
// - Unaligned boundaries: shift-invariant virtual-cell collapse with exact shifted-Planck
//   sub-weights and exact analytical temperature derivatives.
CollapsedComptonTable CollapseMasterComptonTable(const MasterComptonTable &master,
                                                 const std::vector<double> &boundaries,
                                                 const std::vector<double> &centers,
                                                 std::size_t requestedAngleBins = 0);

// Exact shifted-Planck sub-interval weights and d/dT over a partition `subEdges`
// (size K+1, strictly increasing) of one group [subEdges.front(), subEdges.back()].
// Exposed for unit tests.
void ComputeShiftedPlanckSubWeights(const std::vector<double> &subEdges,
                                    double temperature,
                                    double capX,
                                    std::vector<double> &weights,
                                    std::vector<double> &dweightsDT);

} // namespace STORM

#endif // STORM_RADIATION_COMPTON_MASTER_TABLE_HPP
