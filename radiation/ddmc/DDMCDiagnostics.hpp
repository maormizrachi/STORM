#ifndef STORM_RADIATION_DDMC_DIAGNOSTICS_HPP
#define STORM_RADIATION_DDMC_DIAGNOSTICS_HPP

#include <array>
#include <cstddef>
#include <limits>
#include <map>
#include <tuple>

namespace STORM::radiation_imc_detail {

enum class DDMCDiagnosticEventKind : unsigned char
{
    IMCCandidate,
    IMCFrequencyReject,
    IMCIncident,
    IMCAdmitted,
    IMCReflected,
    IMCBypass,
    DDMCToDDMC,
    DDMCToIMC
};

static constexpr std::size_t DDMC_DIAGNOSTIC_GREY_GROUP = std::numeric_limits<std::size_t>::max();

struct DDMCDiagnosticEventKey
{
    DDMCDiagnosticEventKind kind = DDMCDiagnosticEventKind::IMCCandidate;
    std::size_t faceIndex = std::numeric_limits<std::size_t>::max();
    std::size_t sourceCellID = std::numeric_limits<std::size_t>::max();
    std::size_t targetCellID = std::numeric_limits<std::size_t>::max();
    std::size_t group = DDMC_DIAGNOSTIC_GREY_GROUP;

    bool operator<(DDMCDiagnosticEventKey const &other) const
    {
        return std::tie(kind, faceIndex, sourceCellID, targetCellID, group) <
               std::tie(other.kind, other.faceIndex, other.sourceCellID, other.targetCellID, other.group);
    }
};

struct DDMCDiagnosticEventAccumulator
{
    std::size_t faceIndex = std::numeric_limits<std::size_t>::max();
    std::size_t sourceCellID = std::numeric_limits<std::size_t>::max();
    std::size_t targetCellID = std::numeric_limits<std::size_t>::max();
    std::size_t group = DDMC_DIAGNOSTIC_GREY_GROUP;
    std::size_t sourceGroupCutoff = 0;
    std::size_t targetGroupCutoff = 0;
    double faceX = std::numeric_limits<double>::quiet_NaN();
    double sourceGeneratorX = std::numeric_limits<double>::quiet_NaN();
    double targetGeneratorX = std::numeric_limits<double>::quiet_NaN();
    std::size_t count = 0;
    double signedEnergy = 0.0;
    double absoluteEnergy = 0.0;
    double muSum = 0.0;
    std::size_t muCount = 0;
    double admissionProbabilitySum = 0.0;
    std::size_t admissionProbabilityCount = 0;
};

/// The DDMC counters and interface event records of a rank (RadiationIMC::ddmcDiagnostics())
struct DDMCDiagnostics
{
    double leakReciprocityResidualMax = 0.0;
    std::size_t leakReciprocityCheckCount = 0;
    std::size_t momentumFeedbackCount = 0;
    std::size_t momentumMatrixFallbackCount = 0;
    std::size_t residentLeakCount = 0;
    std::size_t transportLeakCount = 0;
    std::size_t remoteResidentLeakCount = 0;
    std::size_t mpiFaceFluxReductionCount = 0;
    std::size_t leakInvalidGeometryCount = 0;
    std::size_t unsupportedBoundaryFaceCount = 0;
    std::size_t interfaceIncidentCount = 0;
    std::size_t interfaceAdmittedCount = 0;
    std::size_t interfaceReflectedCount = 0;
    std::size_t interfaceGuAppliedCount = 0;
    std::size_t interfaceGuFallbackCount = 0;
    std::size_t interfaceBypassCount = 0;
    std::size_t interfaceSplitPacketCount = 0;
    std::size_t interfaceFluxTallyCount = 0;
    double interfaceMinimumMu = std::numeric_limits<double>::infinity();
    std::map<DDMCDiagnosticEventKey, DDMCDiagnosticEventAccumulator> diagnosticEvents;
    std::size_t externalSourceCandidateFaceCount = 0;
    std::size_t externalSourceAcceleratedFaceCount = 0;
    std::size_t externalSourceExplicitFallbackFaceCount = 0;
    std::size_t externalSourceInteriorExcludedCellCount = 0;
    std::size_t externalSourceThermalizationCount = 0;
    std::size_t externalSourceStayDDMCCount = 0;
    std::size_t externalSourceToIMCCount = 0;
    double externalSourceThermalizedEnergy = 0.0;
    double externalSourceToIMCEnergy = 0.0;
    double externalSourceMinimumFaceOpticalDepth = std::numeric_limits<double>::infinity();
    std::size_t stepCount = 0;
    std::size_t leakCount = 0;
    std::size_t censusCount = 0;
    std::size_t upscatterCount = 0;
    std::size_t fallbackCount = 0;
    std::size_t movingInterfaceBypassCount = 0;
    double movingInterfaceMaxFactor = 0.0;
    // Advection of DDMC radiation with the gas: host-path hops, and the cell
    // Peclet number |v| (L/2) / D of the eligible cells (largest value, and a
    // histogram with upper edges 0.01, 0.1, 1, 10, 100, infinity).
    std::size_t advectiveLeakCount = 0;
    // Comoving-frame compression in DDMC, since the last preStep: packets the
    // shift carried across the top of their diffusive band (converted to
    // IMC) and their energy at conversion; steps in which a packet's
    // post-process compression clock ran out; and the work of the shift on packet
    // weights, split into compression gains and expansion losses.
    std::size_t compressionCutoffCount = 0;
    double compressionCutoffEnergy = 0.0;
    std::size_t compressionLimitedStepCount = 0;
    // DDMC steps in moving gas (comoving frame active and div v != 0), where
    // the shift applies unless the compression clock has run out.
    std::size_t compressionMovingStepCount = 0;
    double compressionWorkGain = 0.0;
    double compressionWorkLoss = 0.0;
    std::size_t advectionDominatedCellCount = 0;
    double maxCellAdvectionPeclet = 0.0;
    std::array<std::size_t, 6> advectionPecletHistogram{};
};

} // namespace STORM::radiation_imc_detail

#endif // STORM_RADIATION_DDMC_DIAGNOSTICS_HPP
