#include "radiation/compton/ComptonMasterTable.hpp"
#include "radiation/compton/MACEComptonBackend.hpp"

#include "compton_table/compton_table.hpp"
#include "utilities/units.hpp"

#ifdef STORM_WITH_MPI
#include <mpi.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, std::string const &message)
{
    if(!condition)
    {
        throw std::runtime_error("TEST FAILED: " + message);
    }
}

void testShiftedPlanckWeights()
{
    constexpr double kCapX = 25.0;
    // Test across Rayleigh-Jeans, thermal peak, straddling cap_x=25, and extreme Wien tail (x ~ 1e7).
    std::vector<double> const temperatures = {1e3, 3e4, 1e6, 1e8, 1.2e10};
    std::vector<std::vector<double>> const edgeSets = {
        {1e-6 * units::kev, 1.2e-6 * units::kev, 1.5e-6 * units::kev, 2.0e-6 * units::kev},
        {1e-2 * units::kev, 1.3e-2 * units::kev, 1.7e-2 * units::kev, 2.5e-2 * units::kev, 4.0e-2 * units::kev},
        {1.0 * units::kev, 1.5 * units::kev, 2.2 * units::kev, 3.5 * units::kev},
        {1e2 * units::kev, 1.3e2 * units::kev, 1.8e2 * units::kev, 2.5e2 * units::kev},
        {5e2 * units::kev, 6.5e2 * units::kev, 8.0e2 * units::kev, 1e3 * units::kev},
    };

    double maxSumErr = 0.0;
    double maxDSumErr = 0.0;
    double maxFdErr = 0.0;

    for(double const T : temperatures)
    {
        for(auto const &edges : edgeSets)
        {
            std::vector<double> w, dw, wPlus, dwPlus, wMinus, dwMinus;
            STORM::ComputeShiftedPlanckSubWeights(edges, T, kCapX, w, dw);

            double sumW = 0.0;
            double sumDW = 0.0;
            for(std::size_t k = 0; k < w.size(); ++k)
            {
                require(std::isfinite(w[k]) && w[k] >= 0.0 && w[k] <= 1.0 + 1e-14,
                        "weight out of [0,1]");
                require(std::isfinite(dw[k]), "dweight/dT is non-finite");
                sumW += w[k];
                sumDW += dw[k];
            }
            maxSumErr = std::max(maxSumErr, std::abs(sumW - 1.0));
            maxDSumErr = std::max(maxDSumErr, std::abs(sumDW) * T);

            // Finite-difference check on d(w)/dT away from the capX seam.
            double const eps = 1e-6;
            double const xLo = edges.front() / (units::k_boltz * T);
            double const xHi = edges.back() / (units::k_boltz * T);
            bool const nearCapSeam = (std::abs(xLo - kCapX) < 0.05) || (std::abs(xHi - kCapX) < 0.05);
            if(!nearCapSeam)
            {
                STORM::ComputeShiftedPlanckSubWeights(edges, T * (1.0 + eps), kCapX, wPlus, dwPlus);
                STORM::ComputeShiftedPlanckSubWeights(edges, T * (1.0 - eps), kCapX, wMinus, dwMinus);
                for(std::size_t k = 0; k < w.size(); ++k)
                {
                    double const fd = (wPlus[k] - wMinus[k]) / (2.0 * eps * T);
                    double const scale = std::max(std::abs(dw[k]), 1.0 / T);
                    double const err = std::abs(dw[k] - fd) / scale;
                    maxFdErr = std::max(maxFdErr, err);
                }
            }
        }
    }

    std::cout << "[test] shifted-Planck weights: max |sum(w)-1| = " << maxSumErr
              << ", max |T*sum(dw/dT)| = " << maxDSumErr
              << ", max rel FD error = " << maxFdErr << std::endl;
    require(maxSumErr < 1e-13, "sub-weights do not sum to 1");
    require(maxDSumErr < 1e-11, "sub-weight derivatives do not sum to 0");
    require(maxFdErr < 1e-6, "sub-weight derivatives disagree with finite difference");
}

STORM::MasterComptonTable makeSyntheticMaster(std::size_t G, std::size_t NT, std::size_t A)
{
    STORM::MasterComptonTable m;
    m.formatVersion = 1;
    m.numAngleBins = A;
    m.solver = "exact";
    m.maceCommit = "synthetic-test";
    m.boundaries.resize(G + 1);
    m.centers.resize(G);
    double const eLo = 1e-3 * units::kev;
    double const eHi = 1e2 * units::kev;
    double const r = std::pow(eHi / eLo, 1.0 / static_cast<double>(G));
    m.boundaries[0] = eLo;
    for(std::size_t g = 0; g < G; ++g)
    {
        m.boundaries[g + 1] = m.boundaries[g] * r;
        m.centers[g] = 0.5 * (m.boundaries[g] + m.boundaries[g + 1]);
    }
    m.temperatures.resize(NT);
    for(std::size_t i = 0; i < NT; ++i)
    {
        m.temperatures[i] = 1e4 * std::pow(1e5, static_cast<double>(i) / static_cast<double>(NT - 1));
    }

    m.sigma.assign(NT * G * G * A, 0.0);
    m.dsigmaDT.assign(NT * G * G, 0.0);
    m.total.assign(NT * G * A, 0.0);
    m.dtotalDT.assign(NT * G, 0.0);

    for(std::size_t i = 0; i < NT; ++i)
    {
        double const T = m.temperatures[i];
        double const tFactor = 1.0 + 0.2 * std::log(T / 1e4);
        double const dtFactor = 0.2 / T;
        for(std::size_t g = 0; g < G; ++g)
        {
            double const Eg = m.centers[g];
            double totSum = 0.0;
            for(std::size_t a = 0; a < A; ++a)
            {
                double const aw = (1.0 + 0.5 * static_cast<double>(a) / static_cast<double>(A));
                double const val = 6.65e-25 * tFactor * aw / static_cast<double>(A);
                m.total[m.totalIndex(i, g, a)] = val;
                totSum += val;
            }
            m.dtotalDT[m.rowIndex(i, g)] = totSum * (dtFactor / tFactor);

            for(std::size_t gp = 0; gp < G; ++gp)
            {
                if(gp == g)
                {
                    continue;
                }
                double const d = std::abs(static_cast<double>(gp) - static_cast<double>(g));
                if(d > 4.0)
                {
                    continue;
                }
                // Make Q_{g->gp} smooth and constant along diagonals so aligned & unaligned match tightly.
                double const Q = 1e-26 * std::exp(-1.5 * d) * tFactor;
                double const dQ = 1e-26 * std::exp(-1.5 * d) * dtFactor;
                double const Egp = m.centers[gp];
                double const sigmaSum = Q * Eg / std::abs(Egp - Eg);
                double const dsigmaSum = dQ * Eg / std::abs(Egp - Eg);
                for(std::size_t a = 0; a < A; ++a)
                {
                    m.sigma[m.sigmaIndex(i, g, gp, a)] = sigmaSum / static_cast<double>(A);
                }
                m.dsigmaDT[m.pairIndex(i, g, gp)] = dsigmaSum;
            }
        }
    }
    return m;
}

void testHDF5AndSyntheticCollapse(int rank)
{
    STORM::MasterComptonTable const synth = makeSyntheticMaster(32, 8, 12);

    // 1. Aligned collapse 32 -> 8 and angle merging 12 -> 6, 4, 1.
    std::vector<double> coarseB(9);
    std::vector<double> coarseC(8);
    for(std::size_t I = 0; I <= 8; ++I)
    {
        coarseB[I] = synth.boundaries[4 * I];
    }
    for(std::size_t I = 0; I < 8; ++I)
    {
        coarseC[I] = 0.5 * (coarseB[I] + coarseB[I + 1]);
    }

    auto const col12 = STORM::CollapseMasterComptonTable(synth, coarseB, coarseC, 0);
    auto const col4 = STORM::CollapseMasterComptonTable(synth, coarseB, coarseC, 4);
    auto const col1 = STORM::CollapseMasterComptonTable(synth, coarseB, coarseC, 1);
    require(col12.exactAligned && col12.numAngleBins == 12, "aligned 12-bin collapse flags");
    require(col4.exactAligned && col4.numAngleBins == 4, "aligned 4-bin collapse flags");
    require(col1.exactAligned && col1.numAngleBins == 1, "aligned 1-bin collapse flags");

    // Verify angle-sum invariance across angle merging 12 -> 4 -> 1.
    double maxMergeErr = 0.0;
    for(std::size_t i = 0; i < synth.numTemperatures(); ++i)
    {
        for(std::size_t I = 0; I < 8; ++I)
        {
            for(std::size_t J = 0; J < 8; ++J)
            {
                double s12 = 0.0, s4 = 0.0;
                for(std::size_t a = 0; a < 12; ++a) s12 += col12.sigma[col12.sigmaIndex(i, I, J, a)];
                for(std::size_t a = 0; a < 4; ++a) s4 += col4.sigma[col4.sigmaIndex(i, I, J, a)];
                double const s1 = col1.sigma[col1.sigmaIndex(i, I, J, 0)];
                double const scale = std::max(s12, 1e-40);
                maxMergeErr = std::max(maxMergeErr, std::abs(s12 - s4) / scale);
                maxMergeErr = std::max(maxMergeErr, std::abs(s12 - s1) / scale);
                require(std::abs(col12.dsigmaDT[col12.pairIndex(i, I, J)] -
                                 col1.dsigmaDT[col1.pairIndex(i, I, J)]) <= 1e-13 * std::max(std::abs(col12.dsigmaDT[col12.pairIndex(i, I, J)]), 1e-40),
                        "angle merge altered dsigmaDT");
            }
        }
    }
    require(maxMergeErr < 1e-14, "angle-merged sigma sum mismatch");

    // 2. Compatibility checks.
    std::string reason;
    require(!STORM::CanCollapseFromMaster(synth, coarseB, coarseC, 5, true, &reason),
            "5 angle bins must not divide 12");
    std::vector<double> outOfRangeB = coarseB;
    outOfRangeB.front() *= 0.5;
    std::vector<double> outOfRangeC = coarseC;
    outOfRangeC.front() = 0.5 * (outOfRangeB[0] + outOfRangeB[1]);
    require(!STORM::CanCollapseFromMaster(synth, outOfRangeB, outOfRangeC, 0, true, &reason),
            "out-of-range grid must be rejected");

    // 3. Mode parsing.
    require(STORM::ParseComptonTableMode("auto") == STORM::ComptonTableMode::Auto, "parse auto");
    require(STORM::ParseComptonTableMode("COLLAPSE") == STORM::ComptonTableMode::Collapse, "parse collapse");
    require(STORM::ParseComptonTableMode("build") == STORM::ComptonTableMode::Build, "parse build");

    // 4. HDF5 write/read & MPI collective read round-trip.
    if(STORM::ComptonMasterHDF5Supported())
    {
        std::filesystem::path const tmpPath =
            std::filesystem::temp_directory_path() / "storm_compton_master_unit_test.h5";
        if(rank == 0)
        {
            STORM::WriteMasterComptonTableHDF5(tmpPath.string(), synth);
        }
#ifdef STORM_WITH_MPI
        int init = 0;
        MPI_Initialized(&init);
        if(init)
        {
            MPI_Barrier(MPI_COMM_WORLD);
        }
#endif
        bool reportRank = false;
        STORM::MasterComptonTable const loaded =
            STORM::ReadMasterComptonTableHDF5Collective(tmpPath.string(), reportRank);
        require(loaded.boundaries == synth.boundaries, "HDF5 boundaries round-trip");
        require(loaded.centers == synth.centers, "HDF5 centers round-trip");
        require(loaded.temperatures == synth.temperatures, "HDF5 temperatures round-trip");
        require(loaded.numAngleBins == synth.numAngleBins, "HDF5 angleBins round-trip");
        require(loaded.solver == synth.solver, "HDF5 solver round-trip");
        require(loaded.maceCommit == synth.maceCommit, "HDF5 maceCommit round-trip");
        require(loaded.sigma == synth.sigma, "HDF5 sigma bit-exact round-trip");
        require(loaded.dsigmaDT == synth.dsigmaDT, "HDF5 dsigmaDT bit-exact round-trip");
        require(loaded.total == synth.total, "HDF5 total bit-exact round-trip");
        require(loaded.dtotalDT == synth.dtotalDT, "HDF5 dtotalDT bit-exact round-trip");
#ifdef STORM_WITH_MPI
        if(init)
        {
            MPI_Barrier(MPI_COMM_WORLD);
        }
#endif
        if(rank == 0)
        {
            std::error_code ec;
            std::filesystem::remove(tmpPath, ec);
        }
        if(rank == 0)
        {
            std::cout << "[test] HDF5 bit-exact round-trip + MPI collective read PASSED" << std::endl;
        }
    }
    if(rank == 0)
    {
        std::cout << "[test] synthetic collapse + angle-merge + validation PASSED (maxMergeErr=" << maxMergeErr
                  << ")" << std::endl;
    }
}

void testShippedMasterBackendEdgeCases(int rank)
{
    std::string const defaultPath = STORM::DefaultComptonMasterTablePath();
    if(!STORM::ComptonMasterHDF5Supported() || !std::filesystem::exists(defaultPath))
    {
        return;
    }

    // 1. Aligned 16-group subgrid with geometric centers & merged 4 angle bins.
    std::vector<double> b16(17), c16(16);
    double const eLo = 1e-6 * units::kev;
    double const eHi = 1e4 * units::kev;
    double const r16 = std::pow(eHi / eLo, 1.0 / 16.0);
    b16[0] = eLo;
    for(std::size_t g = 0; g < 16; ++g)
    {
        b16[g + 1] = b16[g] * r16;
        c16[g] = std::sqrt(b16[g] * b16[g + 1]); // geometric center!
    }
    STORM::MACEComptonTableOptions opts16;
    opts16.mode = STORM::ComptonTableMode::Collapse;
    opts16.angleBins = 4;
    STORM::MACEComptonBackendCore backend16(c16, b16, opts16);
    require(backend16.GetAngleBinCount() == 4, "merged 4 angle bins on shipped master");
    auto const tau16 = backend16.GetTauMatrix(1e7, 1e-3, 1.0, 1.0);
    require(tau16.tau.size() == 16 && tau16.tau[8][8] >= 0.0, "valid GetTauMatrix on 16g geometric-center grid");

    // 2. Unaligned 32-group till_compton/marshak grid with default Auto mode and angleBins=0 (auto -> 12).
    std::vector<double> b32(33), c32(32);
    double const r32 = std::pow(1e3 / 1e-4, 1.0 / 32.0);
    b32[0] = 1e-4 * units::kev;
    for(std::size_t g = 0; g < 32; ++g)
    {
        b32[g + 1] = b32[g] * r32;
        c32[g] = 0.5 * (b32[g] + b32[g + 1]);
    }
    STORM::MACEComptonTableOptions optsAuto; // defaults: Auto, angleBins=0
    STORM::MACEComptonBackendCore backendAuto(c32, b32, optsAuto);
    require(backendAuto.GetAngleBinCount() == 12, "default Auto mode must pick master's 12 angle bins");
    auto const tau32 = backendAuto.GetTauMatrix(5e7, 1e-3, 1.0, 1.0);
    std::vector<double> cdf;
    backendAuto.GetAngleCdf(5e7, 15, 16, cdf);
    require(cdf.size() == 13 && cdf.front() == 0.0 && cdf.back() == 1.0, "valid 12-bin angle CDF");
    require(tau32.tau[15][16] > 0.0 && tau32.tau[16][15] > 0.0, "positive off-diag rates on 32g");

    // 3. Collapse mode must throw on out-of-range grid and on non-divisor angleBins (e.g. 32).
    bool threwRange = false;
    try
    {
        std::vector<double> badB = b16;
        badB.front() *= 0.1;
        std::vector<double> badC = c16;
        badC.front() = 0.5 * (badB[0] + badB[1]);
        STORM::MACEComptonTableOptions badOpts;
        badOpts.mode = STORM::ComptonTableMode::Collapse;
        STORM::MACEComptonBackendCore badBackend(badC, badB, badOpts);
    }
    catch(std::runtime_error const &)
    {
        threwRange = true;
    }
    require(threwRange, "Collapse mode must throw on out-of-range grid");

    bool threwAngle = false;
    try
    {
        STORM::MACEComptonTableOptions badOpts;
        badOpts.mode = STORM::ComptonTableMode::Collapse;
        badOpts.angleBins = 32;
        STORM::MACEComptonBackendCore badBackend(c16, b16, badOpts);
    }
    catch(std::runtime_error const &)
    {
        threwAngle = true;
    }
    require(threwAngle, "Collapse mode must throw when requested angleBins does not divide master");

    if(rank == 0)
    {
        std::cout << "[test] shipped master HDF5 backend edge cases (16g-geom-4a, 32g-auto-12a, error guards) PASSED"
                  << std::endl;
    }
}

struct CompareReport
{
    double maxSigmaRel = 0.0;
    double p95SigmaRel = 0.0;
    double medianSigmaRel = 0.0;
    double maxTotalRel = 0.0;
    double maxTauRel = 0.0;
    double p95TauRel = 0.0;
    double medianTauRel = 0.0;
    double maxAngleCdfL1 = 0.0;
    double maxDsigmaRel = 0.0;
    double p95DsigmaRel = 0.0;
    double worstT = 0.0;
    std::size_t worstG = 0;
    std::size_t worstGp = 0;
    double collapseMs = 0.0;
    bool exactAligned = false;
};

CompareReport benchmarkAgainstReference(STORM::MasterComptonTable const &master,
                                        std::string const &refTblPath,
                                        std::string const &label,
                                        int const rank)
{
    compton::table::Table const ref = compton::table::read_table(refTblPath);
    std::size_t const G = ref.spec.centers.size();
    std::size_t const A = static_cast<std::size_t>(ref.spec.num_angle_bins);
    std::size_t const NTRef = ref.spec.temperatures.size();

    STORM::CollapsedComptonTable const col =
        STORM::CollapseMasterComptonTable(master, ref.spec.boundaries, ref.spec.centers, A);

    CompareReport rep;
    rep.collapseMs = col.collapseSeconds * 1e3;
    rep.exactAligned = col.exactAligned;

    // 1. Direct node-by-node comparison at matching temperatures.
    std::vector<double> sigmaRels;
    std::vector<double> dsigmaRels;
    std::vector<double> angleL1s;
    for(std::size_t k = 0; k < NTRef; ++k)
    {
        double const T = ref.spec.temperatures[k];
        // Find matching temperature index in master/collapsed table.
        std::size_t iMatch = std::numeric_limits<std::size_t>::max();
        for(std::size_t i = 0; i < col.numTemperatures(); ++i)
        {
            if(std::abs(col.temperatures[i] - T) <= 1e-9 * T)
            {
                iMatch = i;
                break;
            }
        }
        if(iMatch == std::numeric_limits<std::size_t>::max())
        {
            continue;
        }

        for(std::size_t g = 0; g < G; ++g)
        {
            double refTot = 0.0;
            double colTot = 0.0;
            for(std::size_t a = 0; a < A; ++a)
            {
                refTot += ref.total[ref.total_index(k, g, a)];
                colTot += col.total[col.totalIndex(iMatch, g, a)];
            }
            // Skip grid-edge groups (g==0, g==G-1) for total comparison when user grid is strictly narrower than master
            // (master includes physical scattering outside the narrow sub-grid).
            bool const interiorGroup = (g > 0 && g + 1 < G) || col.exactAligned;
            if(interiorGroup && refTot > 0.0)
            {
                rep.maxTotalRel = std::max(rep.maxTotalRel, std::abs(colTot - refTot) / refTot);
            }

            // Compute row peak to filter negligible 1e-12 tail entries from relative-error stats.
            double rowMax = 0.0;
            std::vector<double> refRow(G, 0.0);
            std::vector<double> colRow(G, 0.0);
            std::vector<double> refDRow(G, 0.0);
            std::vector<double> colDRow(G, 0.0);
            for(std::size_t gp = 0; gp < G; ++gp)
            {
                if(gp == g) continue;
                for(std::size_t a = 0; a < A; ++a)
                {
                    refRow[gp] += ref.sigma[ref.index(k, g, gp, a)];
                    colRow[gp] += col.sigma[col.sigmaIndex(iMatch, g, gp, a)];
                    refDRow[gp] += ref.dsigma_dT[ref.index(k, g, gp, a)];
                }
                colDRow[gp] = col.dsigmaDT[col.pairIndex(iMatch, g, gp)];
                rowMax = std::max(rowMax, refRow[gp]);
            }

            for(std::size_t gp = 0; gp < G; ++gp)
            {
                if(gp == g || !(refRow[gp] > 1e-4 * rowMax) || !(refRow[gp] > 1e-4 * refTot))
                {
                    continue;
                }
                double const rel = std::abs(colRow[gp] - refRow[gp]) / refRow[gp];
                sigmaRels.push_back(rel);
                if(rel > rep.maxSigmaRel)
                {
                    rep.maxSigmaRel = rel;
                    rep.worstT = T;
                    rep.worstG = g;
                    rep.worstGp = gp;
                }
                double const dScale = std::max(std::abs(refDRow[gp]), refRow[gp] / T);
                double const dRel = std::abs(colDRow[gp] - refDRow[gp]) / dScale;
                dsigmaRels.push_back(dRel);
                rep.maxDsigmaRel = std::max(rep.maxDsigmaRel, dRel);

                // Angle PDF L1 distance.
                if(colRow[gp] > 0.0)
                {
                    double l1 = 0.0;
                    for(std::size_t a = 0; a < A; ++a)
                    {
                        double const pRef = ref.sigma[ref.index(k, g, gp, a)] / refRow[gp];
                        double const pCol = col.sigma[col.sigmaIndex(iMatch, g, gp, a)] / colRow[gp];
                        l1 += std::abs(pCol - pRef);
                    }
                    angleL1s.push_back(l1);
                    rep.maxAngleCdfL1 = std::max(rep.maxAngleCdfL1, l1);
                }
            }
        }
    }

    auto percentile = [](std::vector<double> &v, double q) -> double
    {
        if(v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        std::size_t const idx = std::min(v.size() - 1, static_cast<std::size_t>(q * static_cast<double>(v.size())));
        return v[idx];
    };
    rep.medianSigmaRel = percentile(sigmaRels, 0.50);
    rep.p95SigmaRel = percentile(sigmaRels, 0.95);
    rep.p95DsigmaRel = percentile(dsigmaRels, 0.95);

    // 2. End-to-end MACEComptonBackendCore test (collective across all MPI ranks!).
    std::filesystem::path const tmpMaster =
        std::filesystem::temp_directory_path() / ("storm_bench_" + label + ".h5");
    std::filesystem::path const tmpRefH5 =
        std::filesystem::temp_directory_path() / ("storm_bench_ref_" + label + ".h5");
    if(rank == 0)
    {
        STORM::WriteMasterComptonTableHDF5(tmpMaster.string(), master);
        STORM::WriteMasterComptonTableHDF5(tmpRefH5.string(), STORM::ConvertMaceFileToMaster(refTblPath));
    }
#ifdef STORM_WITH_MPI
    int init = 0;
    MPI_Initialized(&init);
    if(init) MPI_Barrier(MPI_COMM_WORLD);
#endif
    STORM::MACEComptonTableOptions colOpts;
    colOpts.mode = STORM::ComptonTableMode::Collapse;
    colOpts.masterTablePath = tmpMaster.string();
    colOpts.angleBins = A;
    STORM::MACEComptonBackendCore colBackend(ref.spec.centers, ref.spec.boundaries, colOpts);

    STORM::MACEComptonTableOptions refOpts;
    refOpts.mode = STORM::ComptonTableMode::Collapse;
    refOpts.masterTablePath = tmpRefH5.string();
    refOpts.angleBins = A;
    STORM::MACEComptonBackendCore refBackend(ref.spec.centers, ref.spec.boundaries, refOpts);
#ifdef STORM_WITH_MPI
    if(init) MPI_Barrier(MPI_COMM_WORLD);
#endif
    if(rank == 0)
    {
        std::error_code ec;
        std::filesystem::remove(tmpMaster, ec);
        std::filesystem::remove(tmpRefH5, ec);
    }

    // Compare GetTauMatrix (both after detailed balance!) and GetAngleCdf against reference at all ref temperatures
    // plus midpoints between temperature nodes.
    std::vector<double> tauRels;
    std::vector<double> dtauRels;
    double maxCdfDiff = 0.0;
    std::vector<double> cdfCol, cdfRef;
    for(std::size_t k = 0; k < NTRef; ++k)
    {
        double const T = ref.spec.temperatures[k];
        auto const matCol = colBackend.GetTauMatrix(T, 1.0, 1.0, 1.0);
        auto const matRef = refBackend.GetTauMatrix(T, 1.0, 1.0, 1.0);
        for(std::size_t g = 0; g < G; ++g)
        {
            double refRowSum = 0.0;
            for(std::size_t gp = 0; gp < G; ++gp) refRowSum += matRef.tau[g][gp];
            for(std::size_t gp = 0; gp < G; ++gp)
            {
                if(gp == g) continue;
                if(!(matRef.tau[g][gp] > 1e-3 * refRowSum)) continue;
                double const rel = std::abs(matCol.tau[g][gp] - matRef.tau[g][gp]) / matRef.tau[g][gp];
                tauRels.push_back(rel);
                rep.maxTauRel = std::max(rep.maxTauRel, rel);

                double const dScale = std::max(std::abs(matRef.dtau_dUm[g][gp]), matRef.tau[g][gp] / T);
                dtauRels.push_back(std::abs(matCol.dtau_dUm[g][gp] - matRef.dtau_dUm[g][gp]) / dScale);

                colBackend.GetAngleCdf(T, g, gp, cdfCol);
                refBackend.GetAngleCdf(T, g, gp, cdfRef);
                for(std::size_t b = 0; b < cdfRef.size(); ++b)
                {
                    maxCdfDiff = std::max(maxCdfDiff, std::abs(cdfCol[b] - cdfRef[b]));
                }
            }
        }
    }
    rep.medianTauRel = percentile(tauRels, 0.50);
    rep.p95TauRel = percentile(tauRels, 0.95);
    double const p95DtauRel = percentile(dtauRels, 0.95);

    if(rank == 0)
    {
        std::cout << "\n=== Benchmark [" << label << "] (" << (rep.exactAligned ? "ALIGNED" : "UNALIGNED") << ", "
                  << std::fixed << std::setprecision(1) << rep.collapseMs << " ms) ===\n"
                  << std::scientific << std::setprecision(3)
                  << "  significant off-diag sigma rel err: median=" << rep.medianSigmaRel
                  << ", p95=" << rep.p95SigmaRel
                  << ", max=" << rep.maxSigmaRel
                  << " (at T=" << rep.worstT << " K, g=" << rep.worstG << " -> gp=" << rep.worstGp << ")\n"
                  << "  significant dsigma/dT rel err:      p95=" << rep.p95DsigmaRel
                  << ", max=" << rep.maxDsigmaRel << "\n"
                  << "  interior total rel err:             max=" << rep.maxTotalRel << "\n"
                  << "  angle PDF L1 err:                   max=" << rep.maxAngleCdfL1 << "\n"
                  << "  GetTauMatrix (balanced) rel err:    median=" << rep.medianTauRel
                  << ", p95=" << rep.p95TauRel
                  << ", max=" << rep.maxTauRel
                  << " | dtau p95=" << p95DtauRel
                  << " | max angle CDF diff=" << maxCdfDiff << std::endl;
    }
    return rep;
}

} // namespace

int main(int argc, char **argv)
{
    int rank = 0;
#ifdef STORM_WITH_MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif

    int exitCode = 0;
    try
    {
        if(rank == 0)
        {
            testShiftedPlanckWeights();
        }
        testHDF5AndSyntheticCollapse(rank);
        testShippedMasterBackendEdgeCases(rank);

        std::string masterPath;
        std::string refAlignedPath;
        std::string refUnalignedPath;
        for(int i = 1; i + 1 < argc; ++i)
        {
            std::string const arg = argv[i];
            if(arg == "--master")
            {
                masterPath = argv[++i];
            }
            else if(arg == "--ref-aligned")
            {
                refAlignedPath = argv[++i];
            }
            else if(arg == "--ref-unaligned")
            {
                refUnalignedPath = argv[++i];
            }
        }

        if(!masterPath.empty())
        {
            bool reportRank = false;
            STORM::MasterComptonTable const master = STORM::ReadMasterComptonTableHDF5Collective(masterPath, reportRank);
            if(!refAlignedPath.empty())
            {
                auto const rep = benchmarkAgainstReference(master, refAlignedPath, "aligned_32g", rank);
                require(rep.exactAligned, "aligned_32g must take exact aligned path");
                require(rep.p95SigmaRel < 1e-4, "aligned_32g p95 sigma rel error too large");
                require(rep.maxTotalRel < 5e-3, "aligned_32g total rel error too large");
                require(rep.p95TauRel < 1e-4, "aligned_32g p95 balanced tau rel error too large");
            }
            if(!refUnalignedPath.empty())
            {
                auto const rep = benchmarkAgainstReference(master, refUnalignedPath, "unaligned_32g", rank);
                require(!rep.exactAligned, "unaligned_32g must take unaligned subcell path");
                require(rep.medianTauRel < 5e-3, "unaligned_32g median balanced tau rel error too large");
                require(rep.p95TauRel < 3e-2, "unaligned_32g p95 balanced tau rel error too large");
            }
        }

        if(rank == 0)
        {
            std::cout << "ALL COMPTON MASTER COLLAPSE TESTS PASSED" << std::endl;
        }
    }
    catch(std::exception const &ex)
    {
        std::cerr << "[rank " << rank << "] ERROR: " << ex.what() << std::endl;
        exitCode = 1;
    }

#ifdef STORM_WITH_MPI
    MPI_Finalize();
#endif
    return exitCode;
}
