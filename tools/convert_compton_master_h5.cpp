#include "radiation/compton/ComptonMasterTable.hpp"

#include "compton_table/compton_table.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char **argv)
{
    if(argc != 3)
    {
        std::cerr << "Usage: " << (argc > 0 ? argv[0] : "convert_compton_master_h5")
                  << " <input_mace.tbl> <output_master.h5>\n";
        return 2;
    }

    std::string const inputPath = argv[1];
    std::string const outputPath = argv[2];

    if(!STORM::ComptonMasterHDF5Supported())
    {
        std::cerr << "ERROR: built without STORM_WITH_COMPTON_HDF5\n";
        return 1;
    }

    try
    {
        std::cout << "Reading MACE table: " << inputPath << std::endl;
        auto const t0 = std::chrono::steady_clock::now();
        compton::table::Table const raw = compton::table::read_table(inputPath);
        auto const &d = raw.diagnostics;
        std::cout << "  key: " << raw.key << "\n"
                  << "  mace_commit: " << raw.mace_commit << "\n"
                  << "  grid: G=" << raw.spec.centers.size()
                  << ", NT=" << raw.spec.temperatures.size()
                  << ", A=" << raw.spec.num_angle_bins << "\n"
                  << "  energy range: [" << raw.spec.boundaries.front() << ", "
                  << raw.spec.boundaries.back() << "] erg\n"
                  << "  temperature range: [" << raw.spec.temperatures.front() << ", "
                  << raw.spec.temperatures.back() << "] K\n"
                  << "  max_detailed_balance_mismatch: " << d.max_detailed_balance_mismatch
                  << " (T=" << d.mismatch_temperature << " K, g=" << d.mismatch_g
                  << ", gp=" << d.mismatch_gp << ")\n"
                  << "  min_remainder_fraction: " << d.min_remainder_fraction
                  << " (T=" << d.remainder_temperature << " K, g=" << d.remainder_g
                  << ", negative_rows=" << d.negative_remainder_rows << ")\n"
                  << "  max_negative_angular_fraction: " << d.max_negative_angular_fraction
                  << " (T=" << d.negative_angular_temperature << " K, g=" << d.negative_angular_g << ")\n"
                  << "  tapered_entries: " << d.tapered_entries
                  << ", build_seconds: " << d.build_seconds << std::endl;

        STORM::MasterComptonTable const master = STORM::ConvertMaceFileToMaster(inputPath);
        std::cout << "Writing compressed HDF5 master table: " << outputPath << std::endl;
        STORM::WriteMasterComptonTableHDF5(outputPath, master);
        auto const t1 = std::chrono::steady_clock::now();

        std::cout << "Verifying bit-exact HDF5 round-trip readback..." << std::endl;
        STORM::MasterComptonTable const readBack = STORM::ReadMasterComptonTableHDF5(outputPath);
        auto const t2 = std::chrono::steady_clock::now();

        if(readBack.boundaries != master.boundaries ||
           readBack.centers != master.centers ||
           readBack.temperatures != master.temperatures ||
           readBack.numAngleBins != master.numAngleBins ||
           readBack.solver != master.solver ||
           readBack.maceCommit != master.maceCommit ||
           readBack.sigma != master.sigma ||
           readBack.dsigmaDT != master.dsigmaDT ||
           readBack.total != master.total ||
           readBack.dtotalDT != master.dtotalDT)
        {
            throw std::runtime_error("HDF5 readback mismatch!");
        }

        auto const rawBytes = std::filesystem::file_size(inputPath);
        auto const h5Bytes = std::filesystem::file_size(outputPath);
        std::size_t const masterUncompressedBytes =
            (master.boundaries.size() + master.centers.size() + master.temperatures.size() +
             master.sigma.size() + master.dsigmaDT.size() + master.total.size() + master.dtotalDT.size()) *
            sizeof(double);
        double const writeSec = std::chrono::duration<double>(t1 - t0).count();
        double const readSec = std::chrono::duration<double>(t2 - t1).count();
        std::cout << std::fixed << std::setprecision(2)
                  << "SUCCESS!\n"
                  << "  Input .tbl size:            " << (static_cast<double>(rawBytes) / (1024.0 * 1024.0)) << " MiB\n"
                  << "  Master uncompressed arrays: " << (static_cast<double>(masterUncompressedBytes) / (1024.0 * 1024.0))
                  << " MiB\n"
                  << "  Output .h5 size:            " << (static_cast<double>(h5Bytes) / (1024.0 * 1024.0)) << " MiB\n"
                  << "  Compression ratio (vs raw): "
                  << (static_cast<double>(masterUncompressedBytes) / static_cast<double>(h5Bytes)) << "x\n"
                  << "  Convert+write time:         " << writeSec << " s\n"
                  << "  Readback time:              " << readSec << " s\n";
    }
    catch(std::exception const &ex)
    {
        std::cerr << "ERROR: " << ex.what() << std::endl;
        return 1;
    }
    return 0;
}
