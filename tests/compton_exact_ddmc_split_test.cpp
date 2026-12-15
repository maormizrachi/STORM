// Standalone STORM integration & unit tests for Component 4:
//  1. Passive-cell PostProcessWeightSplit for Compton-upscattered packets
//     (importance == 0 cell enforces effective importance >= max(floor, 0.1)
//     whenever |weight| > 1.05 * |initialWeight|, while non-upscattered
//     packets and empty importance vectors preserve existing behavior).
//  2. Zero-allocation pointer GetAngleCdf parity on CMMCComptonBackendCore
//     and analytic Rayleigh/Thomson cubic cosine inversion moments.
//  3. End-to-end RadiationIMC (4-group Cartesian box):
//     - STA free-electrons-per-amu SFINAE trait scaling (neutral vs ionized).
//     - ComptonEventMode::Exact + DDMC + Polarization (when compiled) +
//       both static and moving box ledger closure (< 1e-12) checking
//       emitted + comptonWork + dopplerWork + compressionWork
//       == escaped + absorbed + timedOut + cutoff!

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef STORM_WITH_MPI
#include <mpi.h>
#endif

#include <units/units.hpp>
#include "examples/Vector3D.hpp"
#if __has_include("MadCart/CartesianMesh3D.hpp")
#include "MadCart/CartesianMesh3D.hpp"
#elif __has_include("cartesian/CartesianMesh3D.hpp")
#include "cartesian/CartesianMesh3D.hpp"
#endif
#include "boundary/RigidBoundary.hpp"
#include "boundary/Vacuum.hpp"
#include "manager/MonteCarloManager.hpp"
#include "population/NoPopulationControl.hpp"
#include "radiation/RadiationIMC.hpp"
#include "radiation/SphericalObserver.hpp"
#include "radiation/compton/CMMCComptonBackend.hpp"
#include "radiation/observer/PlanckFrequencySampler.hpp"
#include "radiation/transport/PostProcessWeightSplit.hpp"

namespace {

void require(bool cond, char const *msg)
{
    if(!cond)
    {
        throw std::runtime_error(msg);
    }
}

struct SplitState
{
    bool isDDMC() const { return false; }
    bool hasPendingFlux() const { return false; }
};

struct SplitParticle
{
    double weight = 0.0;
    double initialWeight = 0.0;
    float splitFactor = 1.0f;
    std::uint8_t provenance0 = 0;
    std::uint8_t provenance1 = 0;
    std::size_t cellIndex = 0;
    double frequency = 0.0;
    std::size_t id = 0;
    SplitState radiationState;
};

void testPassiveCellWeightSplitForUpscatter()
{
    constexpr std::size_t G = 4;
    std::vector<double> importance{0.0}; // passive cell!
    STORM::postprocess_split::Inputs<G> inputs;
    inputs.scalarWindow = 1.0;
    inputs.importance = &importance;
    inputs.maxCopies = 100;
    inputs.copyBudget = 10000;

    // 1. Un-upscattered heavy packet in passive cell: must NOT split.
    {
        SplitParticle p;
        p.weight = 58.0;
        p.initialWeight = 58.0;
        STORM::postprocess_split::ScalarCounters sc;
        STORM::postprocess_split::GroupCounters<G> gc;
        std::vector<SplitParticle> added;
        std::size_t const copies = STORM::postprocess_split::apply<G>(
            p, added, inputs, sc, gc, [](double) { return 0; }, [](SplitParticle &) {});
        require(copies == 0 && added.empty(), "non-upscattered packet in passive cell should not split");
        require(sc.skippedNoImportance == 1, "expected skippedNoImportance increment");
    }

    // 2. 58x Compton-upscattered packet in passive cell: must split immediately
    //    with effective importance >= 0.1 -> window = 1.0 / 0.1 = 10.0 -> ceil(58/10) = 6 copies.
    {
        SplitParticle p;
        p.initialWeight = 1.0;
        p.weight = 58.0;
        STORM::postprocess_split::ScalarCounters sc;
        STORM::postprocess_split::GroupCounters<G> gc;
        std::vector<SplitParticle> added;
        std::size_t const copies = STORM::postprocess_split::apply<G>(
            p, added, inputs, sc, gc, [](double) { return 3; }, [](SplitParticle &) {});
        require(copies == 6 && added.size() == 5, "58x upscattered packet in passive cell should split into 6");
        double totalW = p.weight;
        for(auto const &c : added) totalW += c.weight;
        require(std::abs(totalW - 58.0) < 1.0e-12, "passive split did not conserve weight");
        require(p.weight <= 10.0 + 1.0e-12, "post-split weight exceeds effective passive window");
    }

    // 3. Per-group window with importanceFloor = 0.25 > 0.1 uses max(0.25, 0.1) = 0.25 -> window = 4.0 -> 15 copies.
    {
        STORM::postprocess_split::GroupWindow<G> gw;
        gw.active = true;
        gw.maxWeight = {1.0, 1.0, 1.0, 1.0};
        gw.importanceFloor = 0.25;
        gw = STORM::postprocess_split::finalize(gw, 1.0);
        inputs.groupWindow = &gw;

        SplitParticle p;
        p.initialWeight = 1.0;
        p.weight = 58.0;
        STORM::postprocess_split::ScalarCounters sc;
        STORM::postprocess_split::GroupCounters<G> gc;
        std::vector<SplitParticle> added;
        std::size_t const copies = STORM::postprocess_split::apply<G>(
            p, added, inputs, sc, gc, [](double) { return 3; }, [](SplitParticle &) {});
        require(copies == 15 && added.size() == 14, "group importanceFloor > 0.1 should govern upscatter split");
    }

    // 4. Empty importance vector keeps splitting disabled even for upscattered packets.
    {
        std::vector<double> emptyImp;
        inputs.importance = &emptyImp;
        inputs.groupWindow = nullptr;
        SplitParticle p;
        p.initialWeight = 1.0;
        p.weight = 58.0;
        STORM::postprocess_split::ScalarCounters sc;
        STORM::postprocess_split::GroupCounters<G> gc;
        std::vector<SplitParticle> added;
        std::size_t const copies = STORM::postprocess_split::apply<G>(
            p, added, inputs, sc, gc, [](double) { return 0; }, [](SplitParticle &) {});
        require(copies == 0 && added.empty(), "empty importance vector must keep splitting disabled");
    }
    std::printf("Passive-cell WeightSplit for 58x upscatters           PASS\n");
}

#ifdef STORM_WITH_COMPTON
void testPointerAngleCdfAndThomsonSampler()
{
    std::vector<double> bounds = {
        1.0 * units::ev,
        100.0 * units::ev,
        10.0 * units::kev,
        1000.0 * units::kev
    };
    std::vector<double> centers(3);
    for(std::size_t g = 0; g < 3; ++g)
    {
        centers[g] = std::sqrt(bounds[g] * bounds[g + 1]);
    }
    STORM::CMMCComptonBackendCore cmmc(centers, bounds, 500, true, 123);
    cmmc.SetTables({1.0e5, 1.0e7});
    std::size_t const bins = cmmc.GetAngleBinCount();
    require(bins > 0 && bins <= 64, "unexpected CMMC angle bin count");
    std::vector<double> vecCdf;
    cmmc.GetAngleCdf(1.0e6, 0, 1, vecCdf);
    std::array<double, 65> stackCdf{};
    std::size_t const actual = cmmc.GetAngleCdf(1.0e6, 0, 1, stackCdf.data(), stackCdf.size());
    require(actual == vecCdf.size() && actual == bins + 1, "pointer GetAngleCdf size mismatch");
    for(std::size_t i = 0; i < actual; ++i)
    {
        require(stackCdf[i] == vecCdf[i], "pointer GetAngleCdf value mismatch against vector overload");
    }

    // Check analytic Rayleigh/Thomson cubic cosine inversion moments: <mu>=0, <mu^2>=0.4.
    constexpr int N = 200000;
    double sumMu = 0.0;
    double sumMu2 = 0.0;
    for(int i = 0; i < N; ++i)
    {
        double const u = (static_cast<double>(i) + 0.5) / static_cast<double>(N);
        double const q = 4.0 * u - 2.0;
        double const aq = std::abs(q);
        double const s = std::cbrt(aq + std::hypot(aq, 1.0));
        double const mu = std::copysign(s - 1.0 / s, q);
        require(mu >= -1.0 && mu <= 1.0, "analytic Thomson cosine out of [-1, 1]");
        sumMu += mu;
        sumMu2 += mu * mu;
    }
    require(std::abs(sumMu / N) < 1.0e-12, "analytic Thomson cosine mean != 0");
    require(std::abs(sumMu2 / N - 0.4) < 1.0e-4, "analytic Thomson cosine <mu^2> != 0.4");
    std::printf("Pointer GetAngleCdf & analytic Thomson moments        PASS\n");
}

constexpr std::size_t kBoxGroups = 4;

struct MiniCell
{
    std::size_t ID = 0;
    double density = 1.0;
    double temperature = 1.0e6;
    double internal_energy = 1.0e15;
    double Erad = 0.0;
    Vector3D velocity{0.0, 0.0, 0.0};
    std::array<double, kBoxGroups> Eg{};
};

struct MiniExtensives
{
    double internal_energy = 1.0e15;
    double mass = 1.0;
    double energy = 1.0e15;
    double Erad = 0.0;
    Vector3D momentum{0.0, 0.0, 0.0};
    std::array<double, kBoxGroups> Eg{};
};

struct MiniEOS
{
    double dT2cv(double rho, double, std::vector<double> const &, std::vector<std::string> const &) const
    {
        return rho * 1.0e8;
    }
    double de2T(double, double e, std::vector<double> const &, std::vector<std::string> const &) const
    {
        return e / 1.0e8;
    }
    double dT2e(double, double T, std::vector<double> const &, std::vector<std::string> const &) const
    {
        return T * 1.0e8;
    }
};

class MiniComptonOpacity final
    : public STORM::RadiationOpacityModel<Vector3D, MadCart::CartesianMesh3D<Vector3D>, MiniCell, kBoxGroups>
{
public:
    using Base = STORM::RadiationOpacityModel<Vector3D, MadCart::CartesianMesh3D<Vector3D>, MiniCell, kBoxGroups>;
    using GroupArray = typename Base::GroupArray;
    using GroupBoundaries = typename Base::GroupBoundaries;

    MiniComptonOpacity(double absOpacity, double freeElectronsPerAmu)
        : absOpacity_(absOpacity), freeElectronsPerAmu_(freeElectronsPerAmu)
    {}

    double CalcPlanckOpacity(const MiniCell &) override { return absOpacity_; }
    double CalcPlanckOpacityAtTemperature(const MiniCell &, double) override { return absOpacity_; }
    double CalcAbsorptionOpacity(const MiniCell &, double) override { return absOpacity_; }
    double CalcAbsorptionOpacityAtTemperature(const MiniCell &, double, double) override { return absOpacity_; }
    double CalcScatteringOpacity(const MiniCell &) override { return 0.0; }
    double CalcScatteringOpacity(const MiniCell &, double) override { return 0.0; }
    double CalcScatteringOpacityAtTemperature(const MiniCell &, double) override { return 0.0; }
    double CalcScatteringOpacityAtTemperature(const MiniCell &, double, double) override { return 0.0; }

    double CalcFreeElectronsPerAmu(const MiniCell &) const { return freeElectronsPerAmu_; }
    double CalcFreeElectronsPerAmuAtTemperature(const MiniCell &, double T) const
    {
        return (T < 1.0e4) ? (freeElectronsPerAmu_ * 1.0e-3) : freeElectronsPerAmu_;
    }

    GroupArray getEnergyCenters(const GroupBoundaries &boundaries) const override
    {
        GroupArray centers{};
        for(std::size_t g = 0; g < kBoxGroups; ++g)
        {
            centers[g] = std::sqrt(boundaries[g] * boundaries[g + 1]);
        }
        return centers;
    }

    GroupArray GetThermalGroupPdf(const MiniCell &cell, const GroupBoundaries &boundaries) const override
    {
        double const kT = units::k_boltz * cell.temperature;
        if(kT > 0.0 && std::isfinite(kT))
        {
            return STORM::planck_sampling::computeGroupPlanckPdf<kBoxGroups>(boundaries, kT);
        }
        return Base::GetThermalGroupPdf(cell, boundaries);
    }

    GroupArray GetCumulativeOpacity(const MiniCell &cell, const GroupBoundaries &boundaries) const override
    {
        GroupArray const pdf = this->GetThermalGroupPdf(cell, boundaries);
        GroupArray cum{};
        double acc = 0.0;
        for(std::size_t g = 0; g < kBoxGroups; ++g)
        {
            acc += absOpacity_ * pdf[g];
            cum[g] = acc;
        }
        return cum;
    }

    double GetThermalEnergy(const MiniCell &cell, double random, const GroupBoundaries &boundaries) const override
    {
        GroupArray const pdf = this->GetThermalGroupPdf(cell, boundaries);
        double const u = std::clamp(random, 0.0, std::nextafter(1.0, 0.0));
        double acc = 0.0;
        for(std::size_t g = 0; g < kBoxGroups; ++g)
        {
            double const next = acc + pdf[g];
            if(u <= next || g + 1 == kBoxGroups)
            {
                double const frac = (pdf[g] > 0.0) ? std::clamp((u - acc) / pdf[g], 0.0, 1.0) : 0.5;
                return boundaries[g] + frac * (boundaries[g + 1] - boundaries[g]);
            }
            acc = next;
        }
        return std::sqrt(boundaries[0] * boundaries[1]);
    }

private:
    double absOpacity_ = 0.0;
    double freeElectronsPerAmu_ = 1.0;
};

void testEndToEndComptonDdmcTraitAndLedger()
{
    using Grid = MadCart::CartesianMesh3D<Vector3D>;
    using Physics = STORM::RadiationIMC<Vector3D, Grid, MiniCell, MiniExtensives, MiniEOS,
                                        kBoxGroups, MiniComptonOpacity>;
    using Observer = STORM::SphericalObserver<Vector3D, kBoxGroups>;

    // Verify SFINAE trait detects CalcFreeElectronsPerAmuAtTemperature on MiniComptonOpacity
    // and returns false on the default STORM::RadiationOpacityModel.
    static_assert(STORM::radiation_imc_detail::has_calc_free_electrons_per_amu_at_temperature<
                      MiniComptonOpacity, MiniCell>::value,
                  "trait must detect CalcFreeElectronsPerAmuAtTemperature");
    static_assert(!STORM::radiation_imc_detail::has_calc_free_electrons_per_amu_at_temperature<
                      STORM::RadiationOpacityModel<Vector3D, Grid, MiniCell, kBoxGroups>, MiniCell>::value,
                  "trait must stay false on default STORM opacity");

    std::array<double, kBoxGroups + 1> const boundaries = {
        1.0 * units::ev,
        20.0 * units::ev,
        400.0 * units::ev,
        8.0 * units::kev,
        160.0 * units::kev
    };

    // 1. Check STA free-electron SFINAE scaling (cold 6000 K vs hot 1e7 K) via preStep.
    {
        Grid grid(Vector3D(0.0, 0.0, 0.0), Vector3D(1.0e10, 1.0e10, 1.0e10), 2, 2, 2);
        std::size_t const nCells = grid.GetPointNo();
        std::vector<MiniCell> cells(nCells);
        std::vector<MiniExtensives> exts(nCells);
        for(std::size_t i = 0; i < nCells; ++i)
        {
            cells[i].ID = i;
            cells[i].density = 1.0e-8;
            cells[i].temperature = (i < nCells / 2) ? 6.0e3 : 1.0e7;
            cells[i].Erad = units::arad * std::pow(cells[i].temperature, 4) / cells[i].density;
            exts[i].mass = cells[i].density * grid.GetVolume(i);
            exts[i].internal_energy = exts[i].mass * 1.0e15;
        }
        auto eos = std::make_shared<MiniEOS>();
        auto op = std::make_shared<MiniComptonOpacity>(1.0e-12, 0.85);
        auto bnd = std::make_shared<STORM::VacuumBoundary<Vector3D, Grid>>(grid);
        typename Physics::Parameters params;
        params.newPhotonsPerCell = 2;
        params.withMultigroupOpacity = true;
        params.withCompton = true;
        params.comptonEventMode = STORM::ComptonEventMode::Exact;
        params.comptonTableSource = STORM::ComptonTableSource::CMMC;
        params.comptonMatrixSamples = 500;
        params.withDDMC = true;
        params.withMultigroupDDMC = true;
        params.energyBoundaries = boundaries;
        params.energyBoundariesProvided = true;
        params.postProcess.enabled = true;
        params.postProcess.sourceDt = 1.0;
        params.postProcess.transportTime = 1.0;

        Physics phys(grid, bnd, cells, exts, eos, op, params);
        phys.setPostProcessVolumeEmission(
            std::vector<std::uint8_t>(nCells, 1),
            std::vector<std::uint16_t>(nCells, 0xF),
            1.0, 7);
        (void) phys.preStep(1.0);
        auto const &cdata = phys.getComptonData();
        double const coldScat = cdata[0].comptonOutRate[1] + cdata[0].comptonInGroupRate[1];
        double const hotScat = cdata[nCells - 1].comptonOutRate[1] + cdata[nCells - 1].comptonInGroupRate[1];
        require(coldScat > 0.0 && hotScat > 0.0, "Compton scattering opacities should be positive");
        require(hotScat / coldScat > 500.0,
                "STA CalcFreeElectronsPerAmuAtTemperature 1000x scaling did not propagate to GetTauMatrix");
    }

    // 2. End-to-end static AND moving box ledger closure with Exact Compton + DDMC + Polarization!
    // Use a 3x3x3 box so interior cell (1,1,1) does not touch VacuumBoundary (Unsupported for DDMC),
    // exercising interior DDMC + coupled M-matrix + causal breakout + DDMC<->IMC interfaces + Vacuum escape!
    // Emit thermally at T_gas = 5e6 K (kT_gas = 431 eV, so ~85% of emitted photons are born inside the
    // DDMC band [50 eV, 2.45 keV]) into hotter electrons via setPostProcessEffectiveElectronTemperatures(3e7 K)
    // (kT_e = 2.59 keV), guaranteeing dozens of DDMC steps, causal breakouts, positive comptonWork,
    // and live passive-cell WeightSplit events in both Pol=ON and Pol=OFF!
    std::array<double, kBoxGroups + 1> const boxBounds = {
        50.0 * units::ev,
        350.0 * units::ev,
        2.45 * units::kev,
        17.15 * units::kev,
        120.0 * units::kev
    };
    for(bool const moving : {false, true})
    {
        double const L = 1.0e10;
        double const dx = L / 3.0;
        double const meanChord = (2.0 / 3.0) * dx;
        double const rho = 40.0 / (units::Navogadro * units::sigma_thomson * meanChord);
        Grid grid(Vector3D(0.0, 0.0, 0.0), Vector3D(L, L, L), 3, 3, 3);
        std::size_t const nCells = grid.GetPointNo();
        std::vector<MiniCell> cells(nCells);
        std::vector<MiniExtensives> exts(nCells);
        for(std::size_t i = 0; i < nCells; ++i)
        {
            cells[i].ID = i;
            cells[i].density = rho;
            cells[i].temperature = 5.0e6;
            cells[i].Erad = units::arad * std::pow(1.0e6, 4) / rho;
            cells[i].velocity = moving ? Vector3D(0.03 * units::clight, 0.0, 0.0) : Vector3D(0.0, 0.0, 0.0);
            exts[i].mass = rho * grid.GetVolume(i);
            exts[i].internal_energy = exts[i].mass * 1.0e15;
        }
        auto eos = std::make_shared<MiniEOS>();
        // Small absorption opacity so omega_eff = 0.99 >= 0.9 (DDMC eligible!) while packets live ~100 scatters.
        double const sigAbs = 0.01 * (40.0 / meanChord);
        auto op = std::make_shared<MiniComptonOpacity>(sigAbs, 1.0);
        auto bnd = std::make_shared<STORM::VacuumBoundary<Vector3D, Grid>>(grid);
        typename Physics::Parameters params;
        params.newPhotonsPerCell = 32;
        params.withMultigroupOpacity = true;
        params.withCompton = true;
        params.comptonEventMode = STORM::ComptonEventMode::Exact;
        params.comptonTableSource = STORM::ComptonTableSource::CMMC;
        params.comptonMatrixSamples = 1500;
        params.withDDMC = true;
        params.withMultigroupDDMC = true;
        params.ddmcMinCellOpticalDepth = 15.0;
        params.ddmcMaxGroupCutoff = 2; // groups 0,1 DDMC; groups 2,3 IMC causal breakout
        params.energyBoundaries = boxBounds;
        params.energyBoundariesProvided = true;
        params.postProcess.enabled = true;
        params.postProcess.sourceDt = 0.05;
        params.postProcess.transportTime = 0.5;
        params.postProcess.useCellVelocities = moving;
#ifdef MONTECARLO_POLARIZATION
        params.withPolarization = true;
        params.postProcess.polarization.enabled = true;
#endif

        auto observer = std::make_shared<Observer>(
            Vector3D(0.5 * L, 0.5 * L, 0.5 * L), 0.45 * L, 4, boxBounds);
        auto physics = std::make_shared<Physics>(grid, bnd, cells, exts, eos, op, params);
        physics->setObserver(observer);
        physics->setPostProcessEffectiveElectronTemperatures(std::vector<double>(nCells, 3.0e7));
        physics->setPostProcessVolumeEmission(
            std::vector<std::uint8_t>(nCells, 1),
            std::vector<std::uint16_t>(nCells, 0x3),
            1.0, 42);
        std::vector<double> passiveImp(nCells, 0.0);
        physics->setPostProcessWeightSplit(1.0e-50, passiveImp, 4, 256);
        auto popCtrl = std::make_shared<STORM::NoPopulationControl<Vector3D, Grid>>(grid);
        STORM::MonteCarloManager<Vector3D, Grid> manager(grid, physics, popCtrl, bnd);

        // Run transport and verify live DDMC activation, causal Compton breakout,
        // passive-cell WeightSplit on upscatters, and exact energy ledger closure (< 1e-12)
        // in both static and moving frames.
        manager.step(0.05);

        double const emitted = observer->emittedEnergy();
        double const escaped = observer->boxEscapeEnergy();
        double const absorbed = observer->absorbedEnergy();
        double const timedOut = observer->timedOutEnergy();
        double const cutoff = observer->cutoffEnergy();
        double const coreSink = observer->coreSinkEnergy();
        double const compWork = observer->compressionWork();
        double const comptonWork = observer->comptonWork();
        double const dopplerWork = observer->dopplerWork();
        double const lhs = emitted + compWork + comptonWork + dopplerWork;
        double const rhs = escaped + absorbed + timedOut + cutoff + coreSink;
        double const relErr = std::abs(lhs - rhs) / std::max(1.0, std::abs(emitted));

        std::printf("Box ledger (moving=%d): emitted=%.4e comptonW=%.4e dopplerW=%.4e ddmcSteps=%zu upscat=%zu splits=%zu relErr=%.2e\n",
                    moving ? 1 : 0, emitted, comptonWork, dopplerWork,
                    physics->getDDMCStepCount(), physics->getDDMCUpscatterCount(),
                    physics->getPostProcessSplitEvents(), relErr);
        require(emitted > 0.0, "no energy emitted in Compton+DDMC box test");
        require(physics->getDDMCStepCount() >= 20, "DDMC did not activate robustly with Compton");
        require(physics->getDDMCUpscatterCount() > 0, "causal Compton breakout from DDMC did not occur");
        require(comptonWork > 0.0, "hot-electron upscattering from low band should produce net positive comptonWork");
        require(physics->getPostProcessSplitEvents() > 0, "passive-cell WeightSplit did not fire live on upscatters");
        require(relErr < 1.0e-12, "post-process energy ledger did not close to < 1e-12");
        if(moving)
        {
            require(std::abs(dopplerWork) > 0.0, "moving box produced zero Doppler work");
        }
        else
        {
            require(std::abs(dopplerWork) == 0.0, "static box produced non-zero Doppler work");
        }
    }

    // 3. Cold X-ray top-group sub-grid recoil parity (IMC vs DDMC) with exact same 4g
    //    geometry/MACE setup as RICH imc_postprocess_compton_ddmc_polarization!
    {
        double const ratio4 = std::pow(200.0 * units::kev / (10.0 * units::ev), 0.25);
        std::array<double, kBoxGroups + 1> coldBounds{};
        coldBounds[0] = 10.0 * units::ev;
        for(std::size_t g = 1; g < kBoxGroups; ++g)
        {
            coldBounds[g] = coldBounds[g - 1] * ratio4;
        }
        coldBounds[kBoxGroups] = 200.0 * units::kev;
        double const L = 1.0e10;
        double const dx = L / 3.0;
        double const meanChord = (2.0 / 3.0) * dx;
        double const rho = 25.0 / (units::Navogadro * units::sigma_thomson * meanChord);
        double const tScatter = 1.0 / (rho * units::Navogadro * units::sigma_thomson * units::clight);
        double const dtRun = 20.0 * tScatter;
        Grid grid(Vector3D(0.0, 0.0, 0.0), Vector3D(L, L, L), 3, 3, 3);
        std::size_t const nCells = grid.GetPointNo();
        std::vector<MiniCell> cells(nCells);
        std::vector<MiniExtensives> exts(nCells);
        for(std::size_t i = 0; i < nCells; ++i)
        {
            cells[i].ID = i;
            cells[i].density = rho;
            cells[i].temperature = 1.0e4;
            cells[i].Erad = 0.0;
            exts[i].mass = rho * grid.GetVolume(i);
            exts[i].internal_energy = exts[i].mass * 1.0e12;
        }
        auto runColdTop = [&](bool withDdmc, std::size_t &ddmcStepsOut) -> double
        {
            auto eos = std::make_shared<MiniEOS>();
            auto op = std::make_shared<MiniComptonOpacity>(0.0, 1.0);
            auto bnd = std::make_shared<STORM::RigidBoundary<Vector3D, Grid>>(grid);
            typename Physics::Parameters params;
            params.newPhotonsPerCell = 1;
            params.withMultigroupOpacity = true;
            params.withCompton = true;
            params.comptonEventMode = STORM::ComptonEventMode::Exact;
            params.comptonTableSource = STORM::ComptonTableSource::MACE;
            params.comptonUseInduced = false;
            params.withDDMC = withDdmc;
            params.withMultigroupDDMC = withDdmc;
            params.ddmcMinCellOpticalDepth = 10.0;
            params.energyBoundaries = coldBounds;
            params.energyBoundariesProvided = true;
            params.postProcess.enabled = true;
            params.postProcess.sourceDt = dtRun;
            params.postProcess.transportTime = dtRun;
            auto physics = std::make_shared<Physics>(grid, bnd, cells, exts, eos, op, params);
            physics->setPostProcessVolumeEmission(
                std::vector<std::uint8_t>(nCells, 0),
                std::vector<std::uint16_t>(nCells, 0),
                1.0, 5);
            auto popCtrl = std::make_shared<STORM::NoPopulationControl<Vector3D, Grid>>(grid);
            STORM::MonteCarloManager<Vector3D, Grid> manager(grid, physics, popCtrl, bnd);
            auto &pkts = manager.getParticles();
            pkts.clear();
            std::size_t const nPkts = 600;
            pkts.reserve(nPkts);
            for(std::size_t p = 0; p < nPkts; ++p)
            {
                STORM::Particle<Vector3D> pkt;
                pkt.id = p + 1;
                pkt.cellIndex = p % nCells;
                pkt.cellID = cells[pkt.cellIndex].ID;
                pkt.location = grid.GetMeshPoint(pkt.cellIndex);
                pkt.velocity = Vector3D(0.0, 0.0, units::clight);
                pkt.frequency = 160.0 * units::kev;
                pkt.weight = 1.0;
                pkt.initialWeight = 1.0;
                pkt.timeLeft = dtRun;
                pkt.rngKey = STORM::CounterRNG::makeKey(99, 0, p + 1);
                pkt.rngCounter = 0;
                pkts.push_back(pkt);
            }
            manager.step(dtRun);
            double sumW = 0.0;
            for(auto const &pkt : manager.getParticles())
            {
                sumW += pkt.weight;
            }
            ddmcStepsOut = physics->getDDMCStepCount();
            return sumW / static_cast<double>(nPkts);
        };
        std::size_t imcS = 0, ddmcS = 0;
        double const imcTop = runColdTop(false, imcS);
        double const ddmcTop = runColdTop(true, ddmcS);
        double const relDiff = std::abs(imcTop - ddmcTop) / std::max(1.0e-30, imcTop);
        std::printf("Cold X-ray top-group recoil (4g MACE): IMC=%.5f DDMC=%.5f (ddmcSteps=%zu) relDiff=%.4f\n",
                    imcTop, ddmcTop, ddmcS, relDiff);
        require(ddmcS > 0, "DDMC did not activate in top-group cold X-ray recoil check");
        require(imcTop < 0.85 && imcTop > 0.05, "IMC top-group cold recoil out of range");
        require(ddmcTop < 0.85 && ddmcTop > 0.05, "DDMC top-group cold recoil out of range");
        require(relDiff < 0.10, "top-group cold X-ray recoil IMC vs DDMC parity failed");
    }
    std::printf("End-to-end Exact Compton + DDMC + Pol + Ledger (<1e-12) PASS\n");
}
#endif

} // namespace

int main(int argc, char **argv)
{
#ifdef STORM_WITH_MPI
    MPI_Init(&argc, &argv);
#else
    (void) argc;
    (void) argv;
#endif
    int exitCode = 0;
    try
    {
        testPassiveCellWeightSplitForUpscatter();
#ifdef STORM_WITH_COMPTON
        testPointerAngleCdfAndThomsonSampler();
        testEndToEndComptonDdmcTraitAndLedger();
#endif
        std::printf("compton_exact_ddmc_split_test PASSED\n");
    }
    catch(std::exception const &e)
    {
        std::fprintf(stderr, "compton_exact_ddmc_split_test FAILED: %s\n", e.what());
        exitCode = 1;
    }
#ifdef STORM_WITH_MPI
    MPI_Finalize();
#endif
    return exitCode;
}
