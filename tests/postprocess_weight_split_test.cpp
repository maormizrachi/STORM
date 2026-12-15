// Checks postprocess_split::apply at the lineage split-factor limit
// (kMaxSplitFactor = 2^24, the largest exact integer in a float): a packet
// whose lineage would pass it splits into fewer copies, or none at the limit,
// keeps the rest of its weight and is counted in factorLimited; total weight
// is conserved and the split factor stays an exact integer. Below the limit
// the split is unchanged. A split factor outside [1, 2^24] is a data error.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "StormError.hpp"
#include "radiation/transport/PostProcessWeightSplit.hpp"

namespace {

void require(bool condition, const char *message)
{
    if(!condition)
        throw std::runtime_error(message);
}

struct TestRadiationState
{
    bool isDDMC() const { return false; }
    bool hasPendingFlux() const { return false; }
};

struct TestParticle
{
    double weight = 0.0;
    double initialWeight = 0.0;
    float splitFactor = 1.0f;
    std::uint8_t provenance0 = 0;
    std::uint8_t provenance1 = 0;
    std::size_t cellIndex = 0;
    double frequency = 0.0;
    std::size_t id = 0;
    TestRadiationState radiationState;
};

constexpr std::size_t kGroups = 2;
using Inputs = STORM::postprocess_split::Inputs<kGroups>;
using GroupWindow = STORM::postprocess_split::GroupWindow<kGroups>;
using ScalarCounters = STORM::postprocess_split::ScalarCounters;
using GroupCounters = STORM::postprocess_split::GroupCounters<kGroups>;

struct Setup
{
    std::vector<double> importance{1.0};
    GroupWindow window;
    Inputs inputs;

    Setup(double maxWeight, bool groupActive)
    {
        window.active = groupActive;
        window.maxWeight = {maxWeight, maxWeight};
        window = STORM::postprocess_split::finalize(window, maxWeight);
        inputs.scalarWindow = maxWeight;
        inputs.importance = &importance;
        inputs.maxCopies = 1000;
        inputs.copyBudget = 1000000;
        inputs.groupWindow = groupActive ? &window : nullptr;
    }
};

std::size_t split(TestParticle &particle, Setup const &setup, ScalarCounters &counters,
                  std::vector<TestParticle> &added)
{
    GroupCounters groupCounters;
    return STORM::postprocess_split::apply<kGroups>(
        particle, added, setup.inputs, counters, groupCounters,
        [](double) { return 0; }, [](TestParticle &) {});
}

double totalWeight(TestParticle const &particle, std::vector<TestParticle> const &added)
{
    double total = particle.weight;
    for(auto const &copy : added)
        total += copy.weight;
    return total;
}

void testBelowLimit(bool groupActive)
{
    Setup const setup(1.0, groupActive);
    TestParticle particle;
    particle.weight = particle.initialWeight = 5.5;
    ScalarCounters counters;
    std::vector<TestParticle> added;
    require(split(particle, setup, counters, added) == 6, "below the limit: ceil(w / W) copies");
    require(counters.factorLimited == 0, "below the limit: nothing counted as limited");
    require(particle.splitFactor == 6.0f, "below the limit: split factor multiplied by the copies");
    require(std::abs(totalWeight(particle, added) - 5.5) <= 1.0e-12, "below the limit: weight conserved");
}

void testReducedAtLimit(bool groupActive)
{
    Setup const setup(1.0, groupActive);
    TestParticle particle;
    particle.weight = particle.initialWeight = 40.0;
    particle.splitFactor = 4194304.0f; // 2^22: room for 4 more copies
    ScalarCounters counters;
    std::vector<TestParticle> added;
    require(split(particle, setup, counters, added) == 4, "near the limit: copies reduced to the room left");
    require(counters.factorLimited == 1, "near the limit: reduced split counted");
    require(static_cast<double>(particle.splitFactor) == STORM::postprocess_split::kMaxSplitFactor,
            "near the limit: split factor lands exactly on 2^24");
    require(added.size() == 3, "near the limit: three extra copies");
    require(std::abs(totalWeight(particle, added) - 40.0) <= 1.0e-12, "near the limit: weight conserved");
    require(particle.weight == 10.0, "near the limit: the packet keeps the weight above its window");

    // At the limit the packet stays whole: no throw, no copy, still counted.
    std::vector<TestParticle> more;
    require(split(particle, setup, counters, more) == 0, "at the limit: no split");
    require(more.empty(), "at the limit: no copies");
    require(counters.factorLimited == 2, "at the limit: refused split counted");
    require(particle.weight == 10.0, "at the limit: weight unchanged");
}

void testInvalidFactor()
{
    Setup const setup(1.0, true);
    TestParticle particle;
    particle.weight = particle.initialWeight = 3.0;
    particle.splitFactor = 0.0f;
    ScalarCounters counters;
    std::vector<TestParticle> added;
    bool threw = false;
    try
    {
        split(particle, setup, counters, added);
    }
    catch(STORM::StormError const &)
    {
        threw = true;
    }
    require(threw, "a split factor below 1 is a data error");
}

void testCustomMaxSplitFactor(bool groupActive)
{
    Setup setup(1.0, groupActive);
    setup.inputs.maxCopies = 1000;
    setup.inputs.maxSplitFactor = 1000.0;

    // Repeated Fermi-pumping cascade: every round doubles each packet's weight
    // and applies the weight window. Cumulative lineage cap must keep total
    // descendants <= maxSplitFactor, conserve weight, and preserve sum(1/k) = 1.
    std::vector<TestParticle> active(1);
    active[0].weight = active[0].initialWeight = 2.0;
    ScalarCounters counters;
    for(int round = 0; round < 20; ++round)
    {
        double weightBefore = 0.0;
        for(auto &p : active)
        {
            p.weight *= 2.0;
            weightBefore += p.weight;
        }
        std::vector<TestParticle> next;
        next.reserve(active.size());
        for(auto &p : active)
        {
            std::vector<TestParticle> added;
            split(p, setup, counters, added);
            next.push_back(p);
            for(auto &copy : added)
            {
                next.push_back(copy);
            }
        }
        active = std::move(next);
        double weightAfter = 0.0;
        double invFactorSum = 0.0;
        for(auto const &p : active)
        {
            require(p.splitFactor >= 1.0f && p.splitFactor <= 1000.0f,
                    "custom maxSplitFactor: lineage factor never exceeds cap");
            require(std::floor(p.splitFactor) == p.splitFactor,
                    "custom maxSplitFactor: split factor stays an exact integer");
            weightAfter += p.weight;
            invFactorSum += 1.0 / static_cast<double>(p.splitFactor);
        }
        require(active.size() <= 1000, "custom maxSplitFactor: total descendants bounded by cap");
        require(std::abs(weightAfter - weightBefore) <= 1.0e-11 * weightBefore,
                "custom maxSplitFactor: total weight conserved at every round");
        require(std::abs(invFactorSum - 1.0) <= 1.0e-12,
                "custom maxSplitFactor: sum(1/splitFactor) == 1 invariant preserved");
    }
    require(counters.factorLimited > 0, "custom maxSplitFactor: lineage limit triggered");
    require(counters.capped <= counters.events, "custom maxSplitFactor: non-splits do not inflate capped counter");

    // A packet whose splitFactor already exceeds a smaller maxSplitFactor (but
    // is still <= 2^24) cleanly refuses without throwing.
    TestParticle existing;
    existing.weight = existing.initialWeight = 50.0;
    existing.splitFactor = 2000.0f;
    ScalarCounters existingCounters;
    std::vector<TestParticle> existingAdded;
    require(split(existing, setup, existingCounters, existingAdded) == 0,
            "packet above custom maxSplitFactor refuses cleanly");
    require(existingAdded.empty() && existing.weight == 50.0 && existing.splitFactor == 2000.0f,
            "packet above custom maxSplitFactor keeps weight and splitFactor");
    require(existingCounters.factorLimited == 1 && existingCounters.capped == 0,
            "packet above custom maxSplitFactor increments factorLimited only");

    // Invalid maxSplitFactor values throw StormError.
    for(double const badMax : {0.5, 0.0, -10.0, std::numeric_limits<double>::quiet_NaN(),
                               std::numeric_limits<double>::infinity()})
    {
        Setup badSetup(1.0, groupActive);
        badSetup.inputs.maxSplitFactor = badMax;
        TestParticle p;
        p.weight = p.initialWeight = 5.0;
        ScalarCounters c;
        std::vector<TestParticle> added;
        bool threw = false;
        try
        {
            split(p, badSetup, c, added);
        }
        catch(STORM::StormError const &)
        {
            threw = true;
        }
        require(threw, "invalid maxSplitFactor throws StormError");
    }
}

} // namespace

int main()
{
    try
    {
        for(bool const groupActive : {false, true})
        {
            testBelowLimit(groupActive);
            testReducedAtLimit(groupActive);
            testCustomMaxSplitFactor(groupActive);
        }
        testInvalidFactor();
    }
    catch(std::exception const &error)
    {
        std::cerr << "postprocess_weight_split_test FAILED: " << error.what() << "\n";
        return 1;
    }
    std::cout << "postprocess_weight_split_test passed\n";
    return 0;
}
