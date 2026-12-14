#include "radiation/compton/ComptonMasterTable.hpp"

#include "compton_table/compton_table.hpp"
#include "planck_integral.hpp"
#include "utilities/units.hpp"

#ifdef STORM_WITH_COMPTON_HDF5
#include <hdf5.h>
#endif

#ifdef STORM_WITH_MPI
#include <mpi.h>
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace STORM {

namespace {

constexpr int kMasterFormatVersion = 1;
constexpr double kBoundarySnapRelTol = 1e-9;
constexpr double kLogUniformRelTol = 1e-7;
constexpr double kTaylorThreshold = 0.1;

// Incomplete gamma integrals I_n(d) = int_0^d u^n exp(-u) du, matching MACE's weight_function.cpp.
double incompleteGamma0(double const d)
{
    if(d <= kTaylorThreshold)
    {
        return d * (1.0 - d / 2.0 *
                              (1.0 - d / 3.0 *
                                         (1.0 - d / 4.0 *
                                                    (1.0 - d / 5.0 *
                                                               (1.0 - d / 6.0 * (1.0 - d / 7.0))))));
    }
    return 1.0 - std::exp(-d);
}

double incompleteGamma1(double const d)
{
    if(d <= kTaylorThreshold)
    {
        double const d2 = d * d;
        return d2 * (1.0 / 2.0 +
                     d * (-1.0 / 3.0 +
                          d * (1.0 / 8.0 +
                               d * (-1.0 / 30.0 +
                                    d * (1.0 / 144.0 +
                                         d * (-1.0 / 840.0 + d / 5760.0))))));
    }
    return 1.0 - std::exp(-d) * (1.0 + d);
}

double incompleteGamma2(double const d)
{
    if(d <= kTaylorThreshold)
    {
        double const d3 = d * d * d;
        return d3 * (1.0 / 3.0 +
                     d * (-1.0 / 4.0 +
                          d * (1.0 / 10.0 +
                               d * (-1.0 / 36.0 +
                                    d * (1.0 / 168.0 +
                                         d * (-1.0 / 960.0 + d / 6480.0))))));
    }
    return 2.0 - std::exp(-d) * (d * d + 2.0 * d + 2.0);
}

double incompleteGamma3(double const d)
{
    if(d <= kTaylorThreshold)
    {
        double const d4 = d * d * d * d;
        return d4 * (1.0 / 4.0 +
                     d * (-1.0 / 5.0 +
                          d * (1.0 / 12.0 +
                               d * (-1.0 / 42.0 +
                                    d * (1.0 / 192.0 +
                                         d * (-1.0 / 1080.0 + d / 7200.0))))));
    }
    return 6.0 - std::exp(-d) * (d * d * d + 3.0 * d * d + 6.0 * d + 6.0);
}

double incompleteGamma4(double const d)
{
    if(d <= kTaylorThreshold)
    {
        double const d5 = d * d * d * d * d;
        return d5 * (1.0 / 5.0 +
                     d * (-1.0 / 6.0 +
                          d * (1.0 / 14.0 +
                               d * (-1.0 / 48.0 +
                                    d * (1.0 / 216.0 +
                                         d * (-1.0 / 1200.0 + d / 7920.0))))));
    }
    double const d2 = d * d;
    return 24.0 - std::exp(-d) * (d2 * d2 + 4.0 * d2 * d + 12.0 * d2 + 24.0 * d + 24.0);
}

struct IntegralValueDeriv
{
    double value = 0.0;
    double dT = 0.0;
};

// Shifted Wien integral on [a, b] with exponent shift xRef <= a / kT (shift_x == 0 => unshifted Wien).
IntegralValueDeriv wienIntegralShifted(double const a, double const b, double const T, double const xRef)
{
    double const kT = units::k_boltz * T;
    double const xLo = a / kT;
    double const xHi = b / kT;
    double const u = xLo - xRef;
    if(u > 745.0)
    {
        return {0.0, 0.0};
    }
    double const delta = xHi - xLo;
    double const xLo2 = xLo * xLo;
    double const xLo3 = xLo2 * xLo;
    double const dOwn = kT * (xLo3 * incompleteGamma0(delta) +
                              3.0 * xLo2 * incompleteGamma1(delta) +
                              3.0 * xLo * incompleteGamma2(delta) +
                              incompleteGamma3(delta));
    double const wHiRel = (delta > 745.0) ? 0.0 : (xHi * xHi * xHi * std::exp(-delta));
    double const dOwnDT = (dOwn * (1.0 - xLo) + a * xLo3 - b * wHiRel) / T;
    double const scale = (u == 0.0) ? 1.0 : std::exp(-u);
    return {scale * dOwn, scale * (dOwnDT + (u / T) * dOwn)};
}

// Exact Planck/shifted-Wien integral matching MACE's PlanckWeightFunction, shifted by xRef.
// When xRef == 0.0: exact Planck for x < capX, unshifted Wien for x >= capX.
// When xRef > 0.0 (must have xRef >= capX and a / kT >= xRef): shifted Wien with shift xRef.
IntegralValueDeriv planckIntegralShifted(double const a,
                                         double const b,
                                         double const T,
                                         double const capX,
                                         double const xRef)
{
    if(!(b > a))
    {
        return {0.0, 0.0};
    }
    if(xRef > 0.0)
    {
        return wienIntegralShifted(a, b, T, xRef);
    }

    constexpr double pi4Over15 =
        std::numbers::pi * std::numbers::pi * std::numbers::pi * std::numbers::pi / 15.0;
    double const kT = units::k_boltz * T;
    double const xLo = a / kT;
    double const xHi = b / kT;

    if(xHi <= capX)
    {
        double const D = kT * pi4Over15 * planck_integral::planck_integral(xLo, xHi);
        double const wLo = (xLo > 0.0) ? (xLo * xLo * xLo / std::expm1(xLo)) : 0.0;
        double const wHi = xHi * xHi * xHi / std::expm1(xHi);
        return {D, (D + a * wLo - b * wHi) / T};
    }
    if(xLo >= capX)
    {
        return wienIntegralShifted(a, b, T, 0.0);
    }

    // Straddling capX: [a, E_cap] Planck + [E_cap, b] unshifted Wien.
    double const eCap = capX * kT;
    double const dPlanck = kT * pi4Over15 * planck_integral::planck_integral(xLo, capX);
    IntegralValueDeriv const wienPart = wienIntegralShifted(eCap, b, T, 0.0);
    double const D = dPlanck + wienPart.value;
    double const wLo = (xLo > 0.0) ? (xLo * xLo * xLo / std::expm1(xLo)) : 0.0;
    double const wHi = (xHi > 745.0) ? 0.0 : (xHi * xHi * xHi * std::exp(-xHi));
    return {D, (D + a * wLo - b * wHi) / T};
}

// Exact shifted-Planck mean energy E_bar = int_a^b E w(E,T) dE / int_a^b w(E,T) dE.
double planckMeanEnergy(double const a, double const b, double const T, double const capX)
{
    double const kT = units::k_boltz * T;
    double const xLo = a / kT;
    double const xHi = b / kT;

    if(xLo >= capX)
    {
        double const delta = xHi - xLo;
        double const x2 = xLo * xLo;
        double const x3 = x2 * xLo;
        double const x4 = x2 * x2;
        double const i0 = incompleteGamma0(delta);
        double const i1 = incompleteGamma1(delta);
        double const i2 = incompleteGamma2(delta);
        double const i3 = incompleteGamma3(delta);
        double const i4 = incompleteGamma4(delta);
        double const denom = x3 * i0 + 3.0 * x2 * i1 + 3.0 * xLo * i2 + i3;
        double const numer = kT * (x4 * i0 + 4.0 * x3 * i1 + 6.0 * x2 * i2 + 4.0 * xLo * i3 + i4);
        if(denom > 0.0)
        {
            return std::clamp(numer / denom, a, b);
        }
        return std::sqrt(a * b);
    }

    // 8-point Gauss-Legendre on [-1, 1] (exact to ~1e-14 on narrow intervals).
    static constexpr std::array<double, 8> glNodes = {
        -0.96028985649753623, -0.79666647741362674, -0.52553240991632899, -0.18343464249564980,
         0.18343464249564980,  0.52553240991632899,  0.79666647741362674,  0.96028985649753623};
    static constexpr std::array<double, 8> glWeights = {
        0.10122853629037626, 0.22238103445337447, 0.31370664587788729, 0.36268378337836198,
        0.36268378337836198, 0.31370664587788729, 0.22238103445337447, 0.10122853629037626};

    double const planckHi = std::min(b, capX * kT);
    double denom = 0.0;
    double numer = 0.0;
    if(planckHi > a)
    {
        double const mid = 0.5 * (a + planckHi);
        double const half = 0.5 * (planckHi - a);
        for(std::size_t q = 0; q < glNodes.size(); ++q)
        {
            double const E = mid + half * glNodes[q];
            double const x = E / kT;
            double const w = x * x * x / std::expm1(x);
            double const dE = half * glWeights[q];
            denom += w * dE;
            numer += E * w * dE;
        }
    }
    if(b > planckHi)
    {
        double const x0 = planckHi / kT;
        double const delta = xHi - x0;
        double const scale = std::exp(-x0);
        double const x2 = x0 * x0;
        double const x3 = x2 * x0;
        double const x4 = x2 * x2;
        double const i0 = incompleteGamma0(delta);
        double const i1 = incompleteGamma1(delta);
        double const i2 = incompleteGamma2(delta);
        double const i3 = incompleteGamma3(delta);
        double const i4 = incompleteGamma4(delta);
        denom += scale * kT * (x3 * i0 + 3.0 * x2 * i1 + 3.0 * x0 * i2 + i3);
        numer += scale * kT * kT * (x4 * i0 + 4.0 * x3 * i1 + 6.0 * x2 * i2 + 4.0 * x0 * i3 + i4);
    }
    if(denom > 0.0)
    {
        return std::clamp(numer / denom, a, b);
    }
    return std::sqrt(a * b);
}

bool closeRel(double const a, double const b, double const relTol)
{
    double const scale = std::max(std::abs(a), std::abs(b));
    return std::abs(a - b) <= relTol * scale;
}

std::string toLowerAscii(std::string text)
{
    for(char &c : text)
    {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return text;
}

#ifdef STORM_WITH_COMPTON_HDF5

template<herr_t (*Closer)(hid_t)>
class H5Handle
{
public:
    explicit H5Handle(hid_t id = -1) : id_(id) {}
    ~H5Handle()
    {
        if(id_ >= 0)
        {
            Closer(id_);
        }
    }
    H5Handle(const H5Handle &) = delete;
    H5Handle &operator=(const H5Handle &) = delete;
    H5Handle(H5Handle &&other) noexcept : id_(other.id_)
    {
        other.id_ = -1;
    }
    H5Handle &operator=(H5Handle &&other) noexcept
    {
        if(this != &other)
        {
            if(id_ >= 0)
            {
                Closer(id_);
            }
            id_ = other.id_;
            other.id_ = -1;
        }
        return *this;
    }

    hid_t get() const { return id_; }
    bool valid() const { return id_ >= 0; }
    herr_t close()
    {
        if(id_ < 0)
        {
            return 0;
        }
        herr_t const status = Closer(id_);
        id_ = -1;
        return status;
    }

private:
    hid_t id_ = -1;
};

using H5File = H5Handle<H5Fclose>;
using H5Group = H5Handle<H5Gclose>;
using H5Dataset = H5Handle<H5Dclose>;
using H5Space = H5Handle<H5Sclose>;
using H5Plist = H5Handle<H5Pclose>;
using H5Attr = H5Handle<H5Aclose>;
using H5Type = H5Handle<H5Tclose>;

void writeScalarAttr(hid_t loc, char const *name, hid_t memType, void const *value)
{
    H5Space space(H5Screate(H5S_SCALAR));
    if(!space.valid())
    {
        throw std::runtime_error(std::string("HDF5: failed creating scalar space for attribute ") + name);
    }
    H5Attr attr(H5Acreate2(loc, name, memType, space.get(), H5P_DEFAULT, H5P_DEFAULT));
    if(!attr.valid())
    {
        throw std::runtime_error(std::string("HDF5: failed creating attribute ") + name);
    }
    if(H5Awrite(attr.get(), memType, value) < 0)
    {
        throw std::runtime_error(std::string("HDF5: failed writing attribute ") + name);
    }
}

void writeStringAttr(hid_t loc, char const *name, std::string const &value)
{
    H5Type type(H5Tcopy(H5T_C_S1));
    if(!type.valid() ||
       H5Tset_size(type.get(), value.size() + 1) < 0 ||
       H5Tset_strpad(type.get(), H5T_STR_NULLTERM) < 0)
    {
        throw std::runtime_error(std::string("HDF5: failed creating string type for attribute ") + name);
    }
    H5Space space(H5Screate(H5S_SCALAR));
    if(!space.valid())
    {
        throw std::runtime_error(std::string("HDF5: failed creating scalar space for string attribute ") + name);
    }
    H5Attr attr(H5Acreate2(loc, name, type.get(), space.get(), H5P_DEFAULT, H5P_DEFAULT));
    if(!attr.valid() || H5Awrite(attr.get(), type.get(), value.c_str()) < 0)
    {
        throw std::runtime_error(std::string("HDF5: failed writing string attribute ") + name);
    }
}

template<typename T>
T readScalarAttr(hid_t loc, char const *name, hid_t memType)
{
    H5Attr attr(H5Aopen(loc, name, H5P_DEFAULT));
    if(!attr.valid())
    {
        throw std::runtime_error(std::string("HDF5: missing required attribute ") + name);
    }
    T value{};
    if(H5Aread(attr.get(), memType, &value) < 0)
    {
        throw std::runtime_error(std::string("HDF5: failed reading attribute ") + name);
    }
    return value;
}

std::string readStringAttr(hid_t loc, char const *name)
{
    H5Attr attr(H5Aopen(loc, name, H5P_DEFAULT));
    if(!attr.valid())
    {
        throw std::runtime_error(std::string("HDF5: missing required string attribute ") + name);
    }
    H5Type ftype(H5Aget_type(attr.get()));
    if(!ftype.valid())
    {
        throw std::runtime_error(std::string("HDF5: failed reading type for attribute ") + name);
    }
    if(H5Tis_variable_str(ftype.get()) > 0)
    {
        char *raw = nullptr;
        H5Type mtype(H5Tcopy(H5T_C_S1));
        if(!mtype.valid() || H5Tset_size(mtype.get(), H5T_VARIABLE) < 0)
        {
            throw std::runtime_error(std::string("HDF5: failed preparing variable string type for ") + name);
        }
        if(H5Aread(attr.get(), mtype.get(), &raw) < 0)
        {
            throw std::runtime_error(std::string("HDF5: failed reading variable string attribute ") + name);
        }
        std::string result = raw ? std::string(raw) : std::string();
        if(raw != nullptr)
        {
            H5free_memory(raw);
        }
        return result;
    }
    std::size_t const size = H5Tget_size(ftype.get());
    std::string buffer(size, '\0');
    H5Type mtype(H5Tcopy(H5T_C_S1));
    if(!mtype.valid() || H5Tset_size(mtype.get(), size) < 0 || H5Tset_strpad(mtype.get(), H5T_STR_NULLTERM) < 0)
    {
        throw std::runtime_error(std::string("HDF5: failed preparing fixed string type for ") + name);
    }
    if(size > 0 && H5Aread(attr.get(), mtype.get(), buffer.data()) < 0)
    {
        throw std::runtime_error(std::string("HDF5: failed reading fixed string attribute ") + name);
    }
    auto const nul = buffer.find('\0');
    if(nul != std::string::npos)
    {
        buffer.resize(nul);
    }
    return buffer;
}

void writeDoubleDataset(hid_t loc,
                        char const *name,
                        std::vector<hsize_t> const &dims,
                        std::vector<hsize_t> const &chunkDims,
                        std::vector<double> const &data,
                        bool const compress)
{
    H5Space space(H5Screate_simple(static_cast<int>(dims.size()), dims.data(), nullptr));
    if(!space.valid())
    {
        throw std::runtime_error(std::string("HDF5: failed creating dataspace for ") + name);
    }
    H5Plist dcpl(H5Pcreate(H5P_DATASET_CREATE));
    if(!dcpl.valid())
    {
        throw std::runtime_error(std::string("HDF5: failed creating dcpl for ") + name);
    }
    if(compress)
    {
        if(H5Pset_chunk(dcpl.get(), static_cast<int>(chunkDims.size()), chunkDims.data()) < 0 ||
           H5Pset_shuffle(dcpl.get()) < 0 ||
           H5Pset_deflate(dcpl.get(), 6) < 0)
        {
            throw std::runtime_error(std::string("HDF5: failed enabling shuffle+deflate on ") + name);
        }
    }
    H5Dataset dset(H5Dcreate2(loc, name, H5T_IEEE_F64LE, space.get(), H5P_DEFAULT, dcpl.get(), H5P_DEFAULT));
    if(!dset.valid())
    {
        throw std::runtime_error(std::string("HDF5: failed creating dataset ") + name);
    }
    if(!data.empty() && H5Dwrite(dset.get(), H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data()) < 0)
    {
        throw std::runtime_error(std::string("HDF5: failed writing dataset ") + name);
    }
}

std::vector<double> readDoubleDataset(hid_t loc, char const *name, std::vector<hsize_t> const &expectedDims)
{
    H5Dataset dset(H5Dopen2(loc, name, H5P_DEFAULT));
    if(!dset.valid())
    {
        throw std::runtime_error(std::string("HDF5: missing dataset ") + name);
    }
    H5Space space(H5Dget_space(dset.get()));
    if(!space.valid())
    {
        throw std::runtime_error(std::string("HDF5: failed getting dataspace for ") + name);
    }
    int const ndims = H5Sget_simple_extent_ndims(space.get());
    if(ndims != static_cast<int>(expectedDims.size()))
    {
        throw std::runtime_error(std::string("HDF5: unexpected rank for dataset ") + name);
    }
    std::vector<hsize_t> actualDims(expectedDims.size(), 0);
    if(H5Sget_simple_extent_dims(space.get(), actualDims.data(), nullptr) < 0)
    {
        throw std::runtime_error(std::string("HDF5: failed querying dims for dataset ") + name);
    }
    std::size_t totalCount = 1;
    for(std::size_t d = 0; d < expectedDims.size(); ++d)
    {
        if(actualDims[d] != expectedDims[d])
        {
            throw std::runtime_error(std::string("HDF5: unexpected dimension in dataset ") + name);
        }
        totalCount *= static_cast<std::size_t>(actualDims[d]);
    }
    std::vector<double> data(totalCount, 0.0);
    if(totalCount > 0 && H5Dread(dset.get(), H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data()) < 0)
    {
        throw std::runtime_error(std::string("HDF5: failed reading dataset ") + name);
    }
    return data;
}

#endif // STORM_WITH_COMPTON_HDF5

#ifdef STORM_WITH_MPI

void bcastDoubleVector(std::vector<double> &values, int const rank)
{
    std::uint64_t count = (rank == 0) ? static_cast<std::uint64_t>(values.size()) : 0;
    MPI_Bcast(&count, 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
    if(rank != 0)
    {
        values.resize(static_cast<std::size_t>(count));
    }
    constexpr std::size_t chunk = std::size_t{1} << 26;
    for(std::size_t offset = 0; offset < values.size(); offset += chunk)
    {
        int const n = static_cast<int>(std::min(chunk, values.size() - offset));
        MPI_Bcast(values.data() + offset, n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }
}

void bcastString(std::string &text, int const rank)
{
    std::uint64_t length = (rank == 0) ? static_cast<std::uint64_t>(text.size()) : 0;
    MPI_Bcast(&length, 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
    if(rank != 0)
    {
        text.resize(static_cast<std::size_t>(length));
    }
    if(length > 0)
    {
        MPI_Bcast(text.data(), static_cast<int>(length), MPI_CHAR, 0, MPI_COMM_WORLD);
    }
}

#endif // STORM_WITH_MPI

// Exponential sub-bin integral fraction:
//   phi(a, b; mu) = int_a^b exp(mu * s) ds / int_0^1 exp(mu * s) ds
// for 0 <= a < b <= 1, and its exact derivative dphi / dmu.
void expSubBinFraction(double const a, double const b, double const mu, double &phi, double &dphiDmu)
{
    double const width = b - a;
    if(width <= 0.0)
    {
        phi = 0.0;
        dphiDmu = 0.0;
        return;
    }
    if(a <= 0.0 && b >= 1.0)
    {
        phi = 1.0;
        dphiDmu = 0.0;
        return;
    }
    if(std::abs(mu) < 1e-4)
    {
        double const s = a + b;
        double const c1 = 0.5 * (s - 1.0);
        double const c2 = (a * a + a * b + b * b) / 6.0 - 0.25 * s + 1.0 / 12.0;
        phi = std::clamp(width * (1.0 + mu * c1 + mu * mu * c2), 0.0, 1.0);
        dphiDmu = width * (c1 + 2.0 * mu * c2);
        return;
    }
    // Stable formulation for both mu > 0 and mu < 0 without overflow.
    if(mu < 0.0)
    {
        double const ea = std::exp(mu * a);
        double const eb = std::exp(mu * b);
        double const e1 = std::exp(mu);
        double const denom = 1.0 - e1;
        double const numer = ea - eb;
        phi = std::clamp(numer / denom, 0.0, 1.0);
        double const dNumer = a * ea - b * eb;
        double const dDenom = -e1;
        dphiDmu = (dNumer * denom - numer * dDenom) / (denom * denom);
    }
    else
    {
        double const ea = std::exp(-mu * (1.0 - a));
        double const eb = std::exp(-mu * (1.0 - b));
        double const e0 = std::exp(-mu);
        double const denom = 1.0 - e0;
        double const numer = eb - ea;
        phi = std::clamp(numer / denom, 0.0, 1.0);
        // d/dmu [exp(-mu*(1-x))] = -(1-x)*exp(-mu*(1-x))
        double const dNumer = -(1.0 - b) * eb + (1.0 - a) * ea;
        double const dDenom = e0;
        dphiDmu = (dNumer * denom - numer * dDenom) / (denom * denom);
    }
}

void logLinearInterpValueDeriv(double const y0,
                               double const dy0,
                               double const y1,
                               double const dy1,
                               double const alpha,
                               double &y,
                               double &dy)
{
    if(alpha <= 0.0)
    {
        y = y0;
        dy = dy0;
        return;
    }
    if(alpha >= 1.0)
    {
        y = y1;
        dy = dy1;
        return;
    }
    if(y0 > 0.0 && y1 > 0.0)
    {
        double const logY = (1.0 - alpha) * std::log(y0) + alpha * std::log(y1);
        y = std::exp(logY);
        dy = y * ((1.0 - alpha) * (dy0 / y0) + alpha * (dy1 / y1));
    }
    else
    {
        y = (1.0 - alpha) * y0 + alpha * y1;
        dy = (1.0 - alpha) * dy0 + alpha * dy1;
    }
}

double logLinearInterpPositive(double const y0, double const y1, double const alpha)
{
    if(alpha <= 0.0)
    {
        return y0;
    }
    if(alpha >= 1.0)
    {
        return y1;
    }
    if(y0 > 0.0 && y1 > 0.0)
    {
        return std::exp((1.0 - alpha) * std::log(y0) + alpha * std::log(y1));
    }
    return (1.0 - alpha) * y0 + alpha * y1;
}

// Compute the exact aligned collapse (every user boundary snapped to a master boundary).
void collapseAligned(MasterComptonTable const &master,
                     std::vector<std::size_t> const &boundaryMasterIdx,
                     std::vector<double> const &userBoundaries,
                     std::vector<double> const &userCenters,
                     std::size_t const angleStride,
                     CollapsedComptonTable &out)
{
    std::size_t const NT = master.numTemperatures();
    std::size_t const G = userCenters.size();
    std::size_t const AM = master.numAngleBins;
    std::size_t const Aout = out.numAngleBins;

    std::vector<double> subEdges;
    std::vector<double> weights;
    std::vector<double> dweights;
    std::vector<double> masterRowSum(master.numGroups(), 0.0);

    for(std::size_t i = 0; i < NT; ++i)
    {
        double const T = master.temperatures[i];

        // Precompute shifted-Planck sub-weights for each coarse group I.
        std::vector<std::vector<double>> groupWeights(G);
        std::vector<std::vector<double>> groupDWeights(G);
        for(std::size_t I = 0; I < G; ++I)
        {
            std::size_t const mLo = boundaryMasterIdx[I];
            std::size_t const mHi = boundaryMasterIdx[I + 1];
            subEdges.resize(mHi - mLo + 1);
            for(std::size_t k = 0; k <= mHi - mLo; ++k)
            {
                subEdges[k] = master.boundaries[mLo + k];
            }
            ComputeShiftedPlanckSubWeights(subEdges, T, master.planckCapX, groupWeights[I], groupDWeights[I]);
        }

        // Collapse total & dtotal_dT.
        for(std::size_t I = 0; I < G; ++I)
        {
            std::size_t const mLo = boundaryMasterIdx[I];
            std::size_t const mHi = boundaryMasterIdx[I + 1];
            double dtotalSum = 0.0;
            for(std::size_t local = 0; local < mHi - mLo; ++local)
            {
                std::size_t const m = mLo + local;
                double const w = groupWeights[I][local];
                double const dw = groupDWeights[I][local];
                double totalM = 0.0;
                for(std::size_t aOut = 0; aOut < Aout; ++aOut)
                {
                    double binVal = 0.0;
                    for(std::size_t s = 0; s < angleStride; ++s)
                    {
                        binVal += master.total[master.totalIndex(i, m, aOut * angleStride + s)];
                    }
                    out.total[out.totalIndex(i, I, aOut)] += w * binVal;
                    totalM += binVal;
                }
                dtotalSum += dw * totalM + w * master.dtotalDT[master.rowIndex(i, m)];
            }
            out.dtotalDT[out.rowIndex(i, I)] = dtotalSum;
        }

        // Collapse off-diagonal sigma & dsigma_dT.
        for(std::size_t I = 0; I < G; ++I)
        {
            std::size_t const mLo = boundaryMasterIdx[I];
            std::size_t const mHi = boundaryMasterIdx[I + 1];
            double const CI = userCenters[I];
            for(std::size_t J = 0; J < G; ++J)
            {
                if(J == I)
                {
                    continue;
                }
                std::size_t const mpLo = boundaryMasterIdx[J];
                std::size_t const mpHi = boundaryMasterIdx[J + 1];
                double const invDeltaC = CI / (userCenters[J] - CI);

                double dsigmaSum = 0.0;
                for(std::size_t local = 0; local < mHi - mLo; ++local)
                {
                    std::size_t const m = mLo + local;
                    double const w = groupWeights[I][local];
                    double const dw = groupDWeights[I][local];
                    double const Em = master.centers[m];
                    if(w == 0.0 && dw == 0.0)
                    {
                        continue;
                    }
                    double qRowSum = 0.0;
                    double dqRowSum = 0.0;
                    for(std::size_t mp = mpLo; mp < mpHi; ++mp)
                    {
                        double const scale = (master.centers[mp] - Em) / Em;
                        double pairSum = 0.0;
                        std::size_t const srcBase = master.sigmaIndex(i, m, mp, 0);
                        std::size_t const dstBase = out.sigmaIndex(i, I, J, 0);
                        for(std::size_t aOut = 0; aOut < Aout; ++aOut)
                        {
                            double binVal = 0.0;
                            for(std::size_t s = 0; s < angleStride; ++s)
                            {
                                binVal += master.sigma[srcBase + aOut * angleStride + s];
                            }
                            pairSum += binVal;
                            if(w != 0.0 && binVal != 0.0)
                            {
                                out.sigma[dstBase + aOut] += w * invDeltaC * scale * binVal;
                            }
                        }
                        qRowSum += scale * pairSum;
                        dqRowSum += scale * master.dsigmaDT[master.pairIndex(i, m, mp)];
                    }
                    dsigmaSum += invDeltaC * (dw * qRowSum + w * dqRowSum);
                }
                out.dsigmaDT[out.pairIndex(i, I, J)] = dsigmaSum;
            }
        }
    }
    (void)userBoundaries;
    (void)AM;
    (void)weights;
    (void)dweights;
    (void)masterRowSum;
}

// Unaligned collapse via shift-invariant virtual-cell deposit (reduces to exact aligned collapse
// when boundaries coincide with master boundaries).
void collapseUnaligned(MasterComptonTable const &master,
                       std::vector<double> const &userBoundaries,
                       std::vector<double> const &userCenters,
                       std::size_t const angleStride,
                       CollapsedComptonTable &out)
{
    std::size_t const NT = master.numTemperatures();
    std::size_t const GM = master.numGroups();
    std::size_t const G = userCenters.size();
    std::size_t const Aout = out.numAngleBins;

    std::vector<double> logMasterB(GM + 1);
    for(std::size_t m = 0; m <= GM; ++m)
    {
        logMasterB[m] = std::log(master.boundaries[m]);
    }
    double const u0 = logMasterB.front();
    double const uMax = logMasterB.back();
    double const h = (uMax - u0) / static_cast<double>(GM);

    // Check whether master grid is log-uniform; map u -> continuous master index p(u) in [0, GM].
    bool masterLogUniform = true;
    for(std::size_t m = 0; m < GM; ++m)
    {
        if(!closeRel(logMasterB[m + 1] - logMasterB[m], h, kLogUniformRelTol))
        {
            masterLogUniform = false;
            break;
        }
    }
    auto uToMasterCoord = [&](double const u) -> double
    {
        if(masterLogUniform)
        {
            return std::clamp((u - u0) / h, 0.0, static_cast<double>(GM));
        }
        auto const it = std::upper_bound(logMasterB.begin(), logMasterB.end(), u);
        std::size_t const raw = static_cast<std::size_t>(std::max<std::ptrdiff_t>(0, (it - logMasterB.begin()) - 1));
        std::size_t const m = std::min(raw, GM - 1);
        double const frac = (u - logMasterB[m]) / (logMasterB[m + 1] - logMasterB[m]);
        return static_cast<double>(m) + std::clamp(frac, 0.0, 1.0);
    };

    std::vector<double> logUserB(G + 1);
    for(std::size_t I = 0; I <= G; ++I)
    {
        logUserB[I] = std::log(userBoundaries[I]);
    }

    // Precompute scale-invariant energy-transfer magnitudes Q^M_{m->m'} = (|E_{m'} - E_m| / E_m) * sigma^M
    // for the current temperature slice (merged to Aout angle bins).
    std::vector<double> qAngle(GM * GM * Aout, 0.0);
    std::vector<double> qSum(GM * GM, 0.0);
    std::vector<double> dqSum(GM * GM, 0.0);
    std::vector<double> masterTotalOut(GM * Aout, 0.0);
    std::vector<double> masterLogMeanE(GM, 0.0);

    // Scratch buffers for virtual-cell offset spectra.
    std::vector<double> specSum;
    std::vector<double> specDSum;
    std::vector<double> specAngle;
    std::vector<double> subEdges;
    std::vector<double> weights;
    std::vector<double> dweights;

    // Precompute sub-intervals of each user group I cut by master boundaries (for exact total collapse).
    struct MasterSubInterval
    {
        std::size_t masterCell = 0;
        double eLo = 0.0;
        double eHi = 0.0;
        bool isWhole = false;
    };
    std::vector<std::vector<MasterSubInterval>> totalSubIntervals(G);
    for(std::size_t I = 0; I < G; ++I)
    {
        double const bLo = userBoundaries[I];
        double const bHi = userBoundaries[I + 1];
        auto it = std::upper_bound(master.boundaries.begin(), master.boundaries.end(), bLo);
        std::size_t m = static_cast<std::size_t>(std::max<std::ptrdiff_t>(0, (it - master.boundaries.begin()) - 1));
        if(m >= GM)
        {
            m = GM - 1;
        }
        // Snap if bLo is essentially at master.boundaries[m + 1].
        if(m + 1 < GM && closeRel(bLo, master.boundaries[m + 1], kBoundarySnapRelTol))
        {
            ++m;
        }
        double cur = bLo;
        while(cur < bHi && m < GM)
        {
            double const cellLo = master.boundaries[m];
            double const cellHi = master.boundaries[m + 1];
            double const next = (closeRel(bHi, cellHi, kBoundarySnapRelTol) || cellHi < bHi) ? cellHi : bHi;
            if(next > cur && !closeRel(cur, next, 1e-13))
            {
                bool const whole = closeRel(cur, cellLo, kBoundarySnapRelTol) &&
                                   closeRel(next, cellHi, kBoundarySnapRelTol);
                totalSubIntervals[I].push_back({m, cur, next, whole});
            }
            cur = next;
            ++m;
        }
        if(totalSubIntervals[I].empty())
        {
            std::size_t const mFallback = std::min(m, GM - 1);
            totalSubIntervals[I].push_back({mFallback, bLo, bHi, false});
        }
    }

    for(std::size_t i = 0; i < NT; ++i)
    {
        double const T = master.temperatures[i];

        // 1. Build merged-angle Q^M and master total arrays for temperature T_i.
        for(std::size_t m = 0; m < GM; ++m)
        {
            masterLogMeanE[m] = std::log(planckMeanEnergy(master.boundaries[m], master.boundaries[m + 1], T,
                                                          master.planckCapX));
            for(std::size_t aOut = 0; aOut < Aout; ++aOut)
            {
                double val = 0.0;
                for(std::size_t s = 0; s < angleStride; ++s)
                {
                    val += master.total[master.totalIndex(i, m, aOut * angleStride + s)];
                }
                masterTotalOut[m * Aout + aOut] = val;
            }
            double const Em = master.centers[m];
            for(std::size_t mp = 0; mp < GM; ++mp)
            {
                std::size_t const idx = m * GM + mp;
                if(mp == m)
                {
                    qSum[idx] = 0.0;
                    dqSum[idx] = 0.0;
                    for(std::size_t aOut = 0; aOut < Aout; ++aOut)
                    {
                        qAngle[idx * Aout + aOut] = 0.0;
                    }
                    continue;
                }
                double const scale = std::abs(master.centers[mp] - Em) / Em;
                std::size_t const srcBase = master.sigmaIndex(i, m, mp, 0);
                double sum = 0.0;
                for(std::size_t aOut = 0; aOut < Aout; ++aOut)
                {
                    double binVal = 0.0;
                    for(std::size_t s = 0; s < angleStride; ++s)
                    {
                        binVal += master.sigma[srcBase + aOut * angleStride + s];
                    }
                    double const q = scale * binVal;
                    qAngle[idx * Aout + aOut] = q;
                    sum += q;
                }
                qSum[idx] = sum;
                dqSum[idx] = scale * master.dsigmaDT[master.pairIndex(i, m, mp)];
            }
        }

        // 2. Collapse total & dtotal_dT using exact shifted-Planck sub-weights and smooth log-E interpolation
        //    on boundary fragments.
        for(std::size_t I = 0; I < G; ++I)
        {
            auto const &subs = totalSubIntervals[I];
            subEdges.resize(subs.size() + 1);
            subEdges[0] = subs.front().eLo;
            for(std::size_t k = 0; k < subs.size(); ++k)
            {
                subEdges[k + 1] = subs[k].eHi;
            }
            ComputeShiftedPlanckSubWeights(subEdges, T, master.planckCapX, weights, dweights);

            double dtotalSum = 0.0;
            for(std::size_t k = 0; k < subs.size(); ++k)
            {
                double const w = weights[k];
                double const dw = dweights[k];
                std::size_t const m = subs[k].masterCell;
                if(subs[k].isWhole)
                {
                    double totalM = 0.0;
                    for(std::size_t aOut = 0; aOut < Aout; ++aOut)
                    {
                        double const binVal = masterTotalOut[m * Aout + aOut];
                        out.total[out.totalIndex(i, I, aOut)] += w * binVal;
                        totalM += binVal;
                    }
                    dtotalSum += dw * totalM + w * master.dtotalDT[master.rowIndex(i, m)];
                }
                else
                {
                    double const uFrag = std::log(planckMeanEnergy(subs[k].eLo, subs[k].eHi, T, master.planckCapX));
                    double const uM = masterLogMeanE[m];
                    std::size_t m2 = m;
                    double tInterp = 0.0;
                    if(uFrag > uM && m + 1 < GM)
                    {
                        m2 = m + 1;
                        double const du = masterLogMeanE[m2] - uM;
                        if(du > 0.0)
                        {
                            tInterp = std::clamp((uFrag - uM) / du, 0.0, 1.0);
                        }
                    }
                    else if(uFrag < uM && m > 0)
                    {
                        m2 = m - 1;
                        double const du = uM - masterLogMeanE[m2];
                        if(du > 0.0)
                        {
                            tInterp = std::clamp((uM - uFrag) / du, 0.0, 1.0);
                        }
                    }
                    double totalM = 0.0;
                    for(std::size_t aOut = 0; aOut < Aout; ++aOut)
                    {
                        double const v0 = masterTotalOut[m * Aout + aOut];
                        double const v1 = masterTotalOut[m2 * Aout + aOut];
                        double const binVal = (1.0 - tInterp) * v0 + tInterp * v1;
                        out.total[out.totalIndex(i, I, aOut)] += w * binVal;
                        totalM += binVal;
                    }
                    double const dt0 = master.dtotalDT[master.rowIndex(i, m)];
                    double const dt1 = master.dtotalDT[master.rowIndex(i, m2)];
                    double const dtVal = (1.0 - tInterp) * dt0 + tInterp * dt1;
                    dtotalSum += dw * totalM + w * dtVal;
                }
            }
            out.dtotalDT[out.rowIndex(i, I)] = dtotalSum;
        }

        // Helper: given a virtual source cell of width h starting at uStart (with Planck weight w, dw in coarse group I),
        // evaluate its shifted offset spectrum in direction `dir` (+1 for upscatter J > I, -1 for downscatter J < I)
        // and deposit into all overlapping coarse groups J in that direction.
        auto depositVirtualCell = [&](std::size_t const I,
                                      double const uStart,
                                      double const w,
                                      double const dw,
                                      int const dir)
        {
            if(w == 0.0 && dw == 0.0)
            {
                return;
            }
            double const p = std::clamp(uToMasterCoord(uStart), 0.0, static_cast<double>(GM - 1));
            std::size_t m0 = static_cast<std::size_t>(std::floor(p));
            if(m0 >= GM)
            {
                m0 = GM - 1;
            }
            double alpha = p - static_cast<double>(m0);
            if(alpha < 1e-12)
            {
                alpha = 0.0;
            }
            else if(1.0 - alpha < 1e-12 && m0 + 1 < GM)
            {
                ++m0;
                alpha = 0.0;
            }
            std::size_t const m1 = (alpha > 0.0 && m0 + 1 < GM) ? (m0 + 1) : m0;

            // For downscattering (dir < 0), use exact angle-dependent relativistic cold-recoil
            // target-energy warping so that both the elastic edge (v = uStart) and the Compton
            // recoil cutoff E'_cold(E, xi_a) = E / (1 + (E / me_c2)*(1 - xi_a)) stay aligned at
            // relativistic energies (E >= 100 keV) as well as low energies (E << me_c2).
            if(dir < 0)
            {
                double const CI = userCenters[I];
                double const dxi = 2.0 / static_cast<double>(Aout);
                double const eStar = std::exp(uStart);

                auto depositMasterRowDown = [&](std::size_t const mSrc, double const blendW)
                {
                    if(!(blendW > 0.0) || mSrc == 0)
                    {
                        return;
                    }
                    double const uSrc = logMasterB[mSrc];
                    double const eSrc = master.boundaries[mSrc];
                    for(std::size_t aOut = 0; aOut < Aout; ++aOut)
                    {
                        double const xi = -1.0 + (static_cast<double>(aOut) + 0.5) * dxi;
                        double const oneMinusXi = std::max(0.0, 1.0 - xi);
                        double const deltaSrc = std::log1p((eSrc / units::me_c2) * oneMinusXi);
                        double const deltaStar = std::log1p((eStar / units::me_c2) * oneMinusXi);
                        double const vColdSrc = uSrc - deltaSrc;
                        double const vColdStar = uStart - deltaStar;
                        double const rigidShift = vColdStar - vColdSrc;
                        double const stretch = (deltaSrc > 1e-12) ? (deltaStar / deltaSrc) : 1.0;

                        auto warpV = [&](double const v) -> double
                        {
                            if(v >= vColdSrc)
                            {
                                return uStart - (uSrc - v) * stretch;
                            }
                            return v + rigidShift;
                        };

                        for(std::size_t mp = 0; mp < mSrc; ++mp)
                        {
                            std::size_t const idx = mSrc * GM + mp;
                            double const qa = qAngle[idx * Aout + aOut];
                            double const qTot = qSum[idx];
                            if(qa == 0.0 && (qTot == 0.0 || aOut > 0))
                            {
                                continue;
                            }
                            double const fracA = (qTot > 0.0) ? (qa / qTot) : (1.0 / static_cast<double>(Aout));
                            double const dqa = fracA * dqSum[idx];
                            if(qa == 0.0 && dqa == 0.0)
                            {
                                continue;
                            }

                            double const vLo = warpV(logMasterB[mp]);
                            double const vHi = warpV(logMasterB[mp + 1]);
                            double const vSpan = vHi - vLo;
                            if(!(vSpan > 0.0) || vLo >= logUserB[I] - 1e-12 * h || vHi <= logUserB[0] + 1e-12 * h)
                            {
                                continue;
                            }

                            auto itFirst = std::upper_bound(logUserB.begin(),
                                                            logUserB.begin() + static_cast<std::ptrdiff_t>(I) + 1,
                                                            vLo);
                            std::size_t jStart = 0;
                            if(itFirst > logUserB.begin())
                            {
                                jStart = static_cast<std::size_t>((itFirst - logUserB.begin()) - 1);
                            }

                            // Estimate local exponential slope mu = d(ln Q_a)/d(bin) along increasing v
                            // from neighboring master target bins mp-1, mp, mp+1 at angle aOut.
                            double mu = 0.0;
                            double dmuDT = 0.0;
                            bool slopeReady = false;
                            auto computeDownSlope = [&]()
                            {
                                if(slopeReady)
                                {
                                    return;
                                }
                                slopeReady = true;
                                bool const haveLeft = (mp > 0 && qAngle[(mSrc * GM + (mp - 1)) * Aout + aOut] > 0.0);
                                bool const haveRight = (mp + 1 < mSrc && qAngle[(mSrc * GM + (mp + 1)) * Aout + aOut] > 0.0);
                                double rawMu = 0.0;
                                double rawDmu = 0.0;
                                // TVD minmod slope in log-space: zero at cold-recoil peaks/boxcar cliffs,
                                // exact on monotone thermal exponential wings.
                                if(haveLeft && haveRight && qa > 0.0)
                                {
                                    double const qL = qAngle[(mSrc * GM + (mp - 1)) * Aout + aOut];
                                    double const qR = qAngle[(mSrc * GM + (mp + 1)) * Aout + aOut];
                                    double const sL = std::log(qa / qL);
                                    double const sR = std::log(qR / qa);
                                    if(sL * sR > 0.0)
                                    {
                                        double const qsL = qSum[mSrc * GM + (mp - 1)];
                                        double const qsR = qSum[mSrc * GM + (mp + 1)];
                                        if(std::abs(sL) <= std::abs(sR))
                                        {
                                            rawMu = sL;
                                            if(qsL > 0.0 && qTot > 0.0)
                                            {
                                                rawDmu = dqSum[idx] / qTot - dqSum[mSrc * GM + (mp - 1)] / qsL;
                                            }
                                        }
                                        else
                                        {
                                            rawMu = sR;
                                            if(qsR > 0.0 && qTot > 0.0)
                                            {
                                                rawDmu = dqSum[mSrc * GM + (mp + 1)] / qsR - dqSum[idx] / qTot;
                                            }
                                        }
                                    }
                                }
                                constexpr double muCap = 40.0;
                                if(rawMu > muCap)
                                {
                                    mu = muCap;
                                    dmuDT = 0.0;
                                }
                                else if(rawMu < -muCap)
                                {
                                    mu = -muCap;
                                    dmuDT = 0.0;
                                }
                                else
                                {
                                    mu = rawMu;
                                    dmuDT = std::isfinite(rawDmu) ? rawDmu : 0.0;
                                }
                            };

                            for(std::size_t J = jStart; J < I; ++J)
                            {
                                double const uJLo = logUserB[J];
                                double const uJHi = logUserB[J + 1];
                                if(uJLo >= vHi - 1e-12 * h)
                                {
                                    break;
                                }
                                double const ovLo = std::max(vLo, uJLo);
                                double const ovHi = std::min(vHi, uJHi);
                                if(ovHi <= ovLo + 1e-12 * h)
                                {
                                    continue;
                                }
                                double const aLoc = std::clamp((ovLo - vLo) / vSpan, 0.0, 1.0);
                                double const bLoc = std::clamp((ovHi - vLo) / vSpan, 0.0, 1.0);
                                double phi = 1.0;
                                double dphiDT = 0.0;
                                if(aLoc > 1e-12 || bLoc < 1.0 - 1e-12)
                                {
                                    computeDownSlope();
                                    double dphiDmu = 0.0;
                                    expSubBinFraction(aLoc, bLoc, mu, phi, dphiDmu);
                                    dphiDT = dphiDmu * dmuDT;
                                }
                                double const invDeltaC = CI / std::abs(userCenters[J] - CI);
                                if(w != 0.0 && qa != 0.0 && phi > 0.0)
                                {
                                    out.sigma[out.sigmaIndex(i, I, J, aOut)] += w * blendW * phi * invDeltaC * qa;
                                }
                                out.dsigmaDT[out.pairIndex(i, I, J)] +=
                                    blendW * invDeltaC * (dw * phi * qa + w * (dphiDT * qa + phi * dqa));
                            }
                        }
                    }
                };

                if(m1 == m0 || alpha <= 0.0)
                {
                    depositMasterRowDown(m0, 1.0);
                }
                else
                {
                    depositMasterRowDown(m0, 1.0 - alpha);
                    depositMasterRowDown(m1, alpha);
                }
                return;
            }

            std::size_t const maxSteps = (dir > 0) ? (GM - 1 - m0) : m0;
            if(maxSteps == 0)
            {
                return;
            }

            // Build the offset spectrum for offsets step = 1 .. maxSteps (k = dir * step).
            specSum.assign(maxSteps + 1, 0.0);
            specDSum.assign(maxSteps + 1, 0.0);
            specAngle.assign((maxSteps + 1) * Aout, 0.0);

            for(std::size_t step = 1; step <= maxSteps; ++step)
            {
                std::size_t const mp0 = (dir > 0) ? (m0 + step) : (m0 - step);
                std::size_t const idx0 = m0 * GM + mp0;
                double q0 = qSum[idx0];
                double dq0 = dqSum[idx0];

                bool const hasM1 = (m1 != m0) && ((dir > 0) ? (m1 + step < GM) : (m1 >= step));
                double qVal = q0;
                double dqVal = dq0;
                if(hasM1)
                {
                    std::size_t const mp1 = (dir > 0) ? (m1 + step) : (m1 - step);
                    std::size_t const idx1 = m1 * GM + mp1;
                    double const q1 = qSum[idx1];
                    double const dq1 = dqSum[idx1];
                    logLinearInterpValueDeriv(q0, dq0, q1, dq1, alpha, qVal, dqVal);

                    double angleSum = 0.0;
                    for(std::size_t aOut = 0; aOut < Aout; ++aOut)
                    {
                        double const qa = logLinearInterpPositive(
                            qAngle[idx0 * Aout + aOut], qAngle[idx1 * Aout + aOut], alpha);
                        specAngle[step * Aout + aOut] = qa;
                        angleSum += qa;
                    }
                    // Renormalize angle bins so sum_a specAngle[step, a] == specSum[step] exactly.
                    if(angleSum > 0.0 && qVal > 0.0)
                    {
                        double const renorm = qVal / angleSum;
                        for(std::size_t aOut = 0; aOut < Aout; ++aOut)
                        {
                            specAngle[step * Aout + aOut] *= renorm;
                        }
                    }
                    else if(qVal > 0.0)
                    {
                        double const uniform = qVal / static_cast<double>(Aout);
                        for(std::size_t aOut = 0; aOut < Aout; ++aOut)
                        {
                            specAngle[step * Aout + aOut] = uniform;
                        }
                    }
                }
                else
                {
                    for(std::size_t aOut = 0; aOut < Aout; ++aOut)
                    {
                        specAngle[step * Aout + aOut] = qAngle[idx0 * Aout + aOut];
                    }
                }
                specSum[step] = qVal;
                specDSum[step] = dqVal;
            }

            double const CI = userCenters[I];
            std::size_t const jBegin = (dir > 0) ? (I + 1) : 0;
            std::size_t const jEnd = (dir > 0) ? G : I;

            for(std::size_t step = 1; step <= maxSteps; ++step)
            {
                double const qVal = specSum[step];
                double const dqVal = specDSum[step];
                if(qVal == 0.0 && dqVal == 0.0)
                {
                    continue;
                }
                double const vLo = uStart + static_cast<double>(dir * static_cast<int>(step)) * h;
                double const vHi = vLo + h;

                // Quick range rejection against coarse targets in direction `dir`.
                if(dir > 0)
                {
                    if(vHi <= logUserB[I + 1] + 1e-12 * h || vLo >= logUserB[G] - 1e-12 * h)
                    {
                        continue;
                    }
                }
                else
                {
                    if(vLo >= logUserB[I] - 1e-12 * h || vHi <= logUserB[0] + 1e-12 * h)
                    {
                        continue;
                    }
                }

                // Estimate local exponential slope mu = d(ln Q)/d(step) in v-direction (along increasing v)
                // and its T-derivative dmu/dT for smooth sub-bin splitting when [vLo, vHi] straddles a user boundary.
                double mu = 0.0;
                double dmuDT = 0.0;
                bool slopeReady = false;
                auto computeSlope = [&]()
                {
                    if(slopeReady)
                    {
                        return;
                    }
                    slopeReady = true;
                    // Neighbor indices along increasing v:
                    //   dir > 0: v increases with `step`, so left is step-1, right is step+1.
                    //   dir < 0: v decreases with `step`, so left (smaller v) is step+1, right (larger v) is step-1.
                    std::size_t const stepLeft = (dir > 0) ? (step - 1) : (step + 1);
                    std::size_t const stepRight = (dir > 0) ? (step + 1) : (step - 1);
                    bool const haveLeft = (stepLeft >= 1 && stepLeft <= maxSteps && specSum[stepLeft] > 0.0);
                    bool const haveRight = (stepRight >= 1 && stepRight <= maxSteps && specSum[stepRight] > 0.0);
                    double rawMu = 0.0;
                    double rawDmu = 0.0;
                    if(haveLeft && haveRight)
                    {
                        rawMu = 0.5 * std::log(specSum[stepRight] / specSum[stepLeft]);
                        rawDmu = 0.5 * (specDSum[stepRight] / specSum[stepRight] -
                                        specDSum[stepLeft] / specSum[stepLeft]);
                    }
                    else if(haveRight && qVal > 0.0)
                    {
                        rawMu = std::log(specSum[stepRight] / qVal);
                        rawDmu = specDSum[stepRight] / specSum[stepRight] - dqVal / qVal;
                    }
                    else if(haveLeft && qVal > 0.0)
                    {
                        rawMu = std::log(qVal / specSum[stepLeft]);
                        rawDmu = dqVal / qVal - specDSum[stepLeft] / specSum[stepLeft];
                    }
                    constexpr double muCap = 40.0;
                    if(rawMu > muCap)
                    {
                        mu = muCap;
                        dmuDT = 0.0;
                    }
                    else if(rawMu < -muCap)
                    {
                        mu = -muCap;
                        dmuDT = 0.0;
                    }
                    else
                    {
                        mu = rawMu;
                        dmuDT = std::isfinite(rawDmu) ? rawDmu : 0.0;
                    }
                };

                // Binary search for the first coarse target group J whose upper edge > vLo.
                auto itFirst = std::upper_bound(logUserB.begin() + static_cast<std::ptrdiff_t>(jBegin),
                                                logUserB.begin() + static_cast<std::ptrdiff_t>(jEnd) + 1,
                                                vLo);
                std::size_t jStart = jBegin;
                if(itFirst > logUserB.begin() + static_cast<std::ptrdiff_t>(jBegin))
                {
                    jStart = static_cast<std::size_t>((itFirst - logUserB.begin()) - 1);
                }

                for(std::size_t J = jStart; J < jEnd; ++J)
                {
                    double const uJLo = logUserB[J];
                    double const uJHi = logUserB[J + 1];
                    if(uJLo >= vHi - 1e-12 * h)
                    {
                        break;
                    }
                    double const ovLo = std::max(vLo, uJLo);
                    double const ovHi = std::min(vHi, uJHi);
                    if(ovHi <= ovLo + 1e-12 * h)
                    {
                        continue;
                    }
                    double const aLoc = std::clamp((ovLo - vLo) / h, 0.0, 1.0);
                    double const bLoc = std::clamp((ovHi - vLo) / h, 0.0, 1.0);
                    double phi = 1.0;
                    double dphiDT = 0.0;
                    if(aLoc > 1e-12 || bLoc < 1.0 - 1e-12)
                    {
                        computeSlope();
                        double dphiDmu = 0.0;
                        expSubBinFraction(aLoc, bLoc, mu, phi, dphiDmu);
                        dphiDT = dphiDmu * dmuDT;
                    }

                    double const invDeltaC = CI / std::abs(userCenters[J] - CI);
                    if(w != 0.0 && phi > 0.0)
                    {
                        std::size_t const dstBase = out.sigmaIndex(i, I, J, 0);
                        double const factor = w * invDeltaC * phi;
                        for(std::size_t aOut = 0; aOut < Aout; ++aOut)
                        {
                            out.sigma[dstBase + aOut] += factor * specAngle[step * Aout + aOut];
                        }
                    }
                    double const dTerm = invDeltaC * (dw * phi * qVal + w * (dphiDT * qVal + phi * dqVal));
                    out.dsigmaDT[out.pairIndex(i, I, J)] += dTerm;
                }
            }
        };

        // 3. Collapse off-diagonal sigma & dsigma_dT for every coarse source group I.
        for(std::size_t I = 0; I < G; ++I)
        {
            double const uLo = logUserB[I];
            double const uHi = logUserB[I + 1];
            double const width = uHi - uLo;
            std::size_t nFull = static_cast<std::size_t>(std::floor(width / h + 1e-9));
            double const rem = width - static_cast<double>(nFull) * h;
            bool const hasPartial = (rem > 1e-9 * h);

            // 3a. Upscattering (J > I): tile from TOP edge uHi downward in exact steps of h.
            if(I + 1 < G)
            {
                subEdges.clear();
                subEdges.push_back(userBoundaries[I]);
                if(hasPartial && nFull > 0)
                {
                    subEdges.push_back(std::exp(uHi - static_cast<double>(nFull) * h));
                }
                for(std::size_t r = nFull; r > 1; --r)
                {
                    subEdges.push_back(std::exp(uHi - static_cast<double>(r - 1) * h));
                }
                subEdges.push_back(userBoundaries[I + 1]);
                ComputeShiftedPlanckSubWeights(subEdges, T, master.planckCapX, weights, dweights);

                std::size_t sliceIdx = 0;
                if(nFull == 0)
                {
                    // Narrow group (width < h): anchor virtual cell at top edge uHi.
                    double const uStart = std::clamp(uHi - h, u0, uMax - h);
                    depositVirtualCell(I, uStart, weights[0], dweights[0], +1);
                }
                else
                {
                    if(hasPartial)
                    {
                        double const uMid = 0.5 * (uLo + (uHi - static_cast<double>(nFull) * h));
                        double const uStart = std::clamp(uMid - 0.5 * h, u0, uMax - h);
                        depositVirtualCell(I, uStart, weights[sliceIdx], dweights[sliceIdx], +1);
                        ++sliceIdx;
                    }
                    for(std::size_t r = nFull; r >= 1; --r)
                    {
                        double const uStart = uHi - static_cast<double>(r) * h;
                        depositVirtualCell(I, uStart, weights[sliceIdx], dweights[sliceIdx], +1);
                        ++sliceIdx;
                    }
                }
            }

            // 3b. Downscattering (J < I): tile from BOTTOM edge uLo upward in exact steps of h.
            if(I > 0)
            {
                subEdges.clear();
                subEdges.push_back(userBoundaries[I]);
                for(std::size_t r = 1; r <= nFull; ++r)
                {
                    if(r == nFull && !hasPartial)
                    {
                        break;
                    }
                    subEdges.push_back(std::exp(uLo + static_cast<double>(r) * h));
                }
                subEdges.push_back(userBoundaries[I + 1]);
                ComputeShiftedPlanckSubWeights(subEdges, T, master.planckCapX, weights, dweights);

                if(nFull == 0)
                {
                    // Narrow group (width < h): anchor virtual cell at bottom edge uLo.
                    double const uStart = std::clamp(uLo, u0, uMax - h);
                    depositVirtualCell(I, uStart, weights[0], dweights[0], -1);
                }
                else
                {
                    for(std::size_t r = 0; r < nFull; ++r)
                    {
                        double const uStart = uLo + static_cast<double>(r) * h;
                        depositVirtualCell(I, uStart, weights[r], dweights[r], -1);
                    }
                    if(hasPartial)
                    {
                        double const uMid = 0.5 * ((uLo + static_cast<double>(nFull) * h) + uHi);
                        double const uStart = std::clamp(uMid - 0.5 * h, u0, uMax - h);
                        depositVirtualCell(I, uStart, weights[nFull], dweights[nFull], -1);
                    }
                }
            }
        }
    }
}

} // namespace

bool ComptonMasterHDF5Supported()
{
#ifdef STORM_WITH_COMPTON_HDF5
    return true;
#else
    return false;
#endif
}

std::string DefaultComptonMasterTablePath()
{
    if(char const *envPath = std::getenv("STORM_COMPTON_MASTER_TABLE"))
    {
        if(envPath[0] != '\0')
        {
            return std::string(envPath);
        }
    }
#ifdef STORM_DEFAULT_COMPTON_MASTER_TABLE
    std::string const compiledDefault = STORM_DEFAULT_COMPTON_MASTER_TABLE;
    if(!compiledDefault.empty() && std::filesystem::exists(compiledDefault))
    {
        return compiledDefault;
    }
#else
    std::string const compiledDefault;
#endif
    std::string const relativeDefault = "data/compton/mace_compton_master_128g_64T_12a.h5";
    if(std::filesystem::exists(relativeDefault))
    {
        return relativeDefault;
    }
    return compiledDefault.empty() ? relativeDefault : compiledDefault;
}

ComptonTableMode ParseComptonTableMode(std::string const &text)
{
    std::string const lower = toLowerAscii(text);
    if(lower == "auto")
    {
        return ComptonTableMode::Auto;
    }
    if(lower == "collapse" || lower == "master" || lower == "hdf5")
    {
        return ComptonTableMode::Collapse;
    }
    if(lower == "build" || lower == "mace" || lower == "fresh")
    {
        return ComptonTableMode::Build;
    }
    throw std::invalid_argument("Invalid Compton table mode '" + text + "' (expected auto, collapse, or build)");
}

char const *ComptonTableModeName(ComptonTableMode const mode)
{
    switch(mode)
    {
    case ComptonTableMode::Auto:
        return "auto";
    case ComptonTableMode::Collapse:
        return "collapse";
    case ComptonTableMode::Build:
        return "build";
    }
    return "unknown";
}

void ValidateMasterComptonTable(MasterComptonTable const &table)
{
    std::size_t const G = table.centers.size();
    std::size_t const NT = table.temperatures.size();
    std::size_t const A = table.numAngleBins;
    if(G == 0 || table.boundaries.size() != G + 1)
    {
        throw std::invalid_argument("Master Compton table must have G >= 1 centers and G + 1 boundaries");
    }
    for(std::size_t g = 0; g < G; ++g)
    {
        if(!(table.boundaries[g] > 0.0) || !(table.boundaries[g] < table.boundaries[g + 1]) ||
           !(table.centers[g] > table.boundaries[g]) || !(table.centers[g] < table.boundaries[g + 1]))
        {
            throw std::invalid_argument("Master Compton table boundaries must increase and contain centers");
        }
    }
    if(NT < 2 || !(table.temperatures.front() > 0.0))
    {
        throw std::invalid_argument("Master Compton table must have at least 2 positive temperatures");
    }
    for(std::size_t i = 0; i + 1 < NT; ++i)
    {
        if(!(table.temperatures[i] < table.temperatures[i + 1]))
        {
            throw std::invalid_argument("Master Compton table temperatures must be strictly increasing");
        }
    }
    if(A < 1)
    {
        throw std::invalid_argument("Master Compton table must have at least 1 angle bin");
    }
    if(table.sigma.size() != NT * G * G * A ||
       table.dsigmaDT.size() != NT * G * G ||
       table.total.size() != NT * G * A ||
       table.dtotalDT.size() != NT * G)
    {
        throw std::invalid_argument("Master Compton table array sizes do not match (NT, G, A)");
    }
}

void WriteMasterComptonTableHDF5(std::string const &path, MasterComptonTable const &table)
{
#ifndef STORM_WITH_COMPTON_HDF5
    (void)path;
    (void)table;
    throw std::runtime_error("STORM was built without HDF5 support for Compton master tables");
#else
    ValidateMasterComptonTable(table);

    std::filesystem::path const finalPath(path);
    if(finalPath.has_parent_path())
    {
        std::filesystem::create_directories(finalPath.parent_path());
    }
    std::string const tempPath = path + ".tmp." + compton::table::unique_token();

    try
    {
        H5File file(H5Fcreate(tempPath.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT));
        if(!file.valid())
        {
            throw std::runtime_error("HDF5: failed creating master Compton table " + tempPath);
        }

        std::int32_t const version = kMasterFormatVersion;
        std::uint64_t const numGroups = static_cast<std::uint64_t>(table.numGroups());
        std::uint64_t const numTemps = static_cast<std::uint64_t>(table.numTemperatures());
        std::uint64_t const numAngles = static_cast<std::uint64_t>(table.numAngleBins);
        std::int32_t const eCold = static_cast<std::int32_t>(table.ePanelOrderCold);
        std::int32_t const eHot = static_cast<std::int32_t>(table.ePanelOrderHot);

        writeScalarAttr(file.get(), "format_version", H5T_NATIVE_INT32, &version);
        writeScalarAttr(file.get(), "num_groups", H5T_NATIVE_UINT64, &numGroups);
        writeScalarAttr(file.get(), "num_temperatures", H5T_NATIVE_UINT64, &numTemps);
        writeScalarAttr(file.get(), "num_angle_bins", H5T_NATIVE_UINT64, &numAngles);
        writeStringAttr(file.get(), "solver", table.solver);
        writeStringAttr(file.get(), "mace_commit", table.maceCommit);
        writeScalarAttr(file.get(), "planck_cap_x", H5T_NATIVE_DOUBLE, &table.planckCapX);
        writeScalarAttr(file.get(), "cutoff_ratio", H5T_NATIVE_DOUBLE, &table.cutoffRatio);
        writeScalarAttr(file.get(), "cold_temperature", H5T_NATIVE_DOUBLE, &table.coldTemperature);
        writeScalarAttr(file.get(), "e_panel_order_cold", H5T_NATIVE_INT32, &eCold);
        writeScalarAttr(file.get(), "e_panel_order_hot", H5T_NATIVE_INT32, &eHot);
        writeScalarAttr(file.get(), "taper_start", H5T_NATIVE_DOUBLE, &table.taperStart);
        writeScalarAttr(file.get(), "taper_end", H5T_NATIVE_DOUBLE, &table.taperEnd);

        H5Group gridGroup(H5Gcreate2(file.get(), "/grid", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT));
        if(!gridGroup.valid())
        {
            throw std::runtime_error("HDF5: failed creating /grid group");
        }
        writeDoubleDataset(gridGroup.get(), "boundaries", {numGroups + 1}, {numGroups + 1}, table.boundaries, false);
        writeDoubleDataset(gridGroup.get(), "centers", {numGroups}, {numGroups}, table.centers, false);
        writeDoubleDataset(gridGroup.get(), "temperatures", {numTemps}, {numTemps}, table.temperatures, false);

        H5Group tableGroup(H5Gcreate2(file.get(), "/table", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT));
        if(!tableGroup.valid())
        {
            throw std::runtime_error("HDF5: failed creating /table group");
        }
        hsize_t const gChunk = std::min<hsize_t>(numGroups, 64);
        hsize_t const tChunk = std::min<hsize_t>(numTemps, 8);
        writeDoubleDataset(tableGroup.get(), "sigma",
                           {numTemps, numGroups, numGroups, numAngles},
                           {1, gChunk, numGroups, numAngles},
                           table.sigma, true);
        writeDoubleDataset(tableGroup.get(), "dsigma_dT",
                           {numTemps, numGroups, numGroups},
                           {1, numGroups, numGroups},
                           table.dsigmaDT, true);
        writeDoubleDataset(tableGroup.get(), "total",
                           {numTemps, numGroups, numAngles},
                           {tChunk, numGroups, numAngles},
                           table.total, true);
        writeDoubleDataset(tableGroup.get(), "dtotal_dT",
                           {numTemps, numGroups},
                           {numTemps, numGroups},
                           table.dtotalDT, true);

        tableGroup.close();
        gridGroup.close();
        if(file.close() < 0)
        {
            throw std::runtime_error("HDF5: failed closing master Compton table " + tempPath);
        }
        std::filesystem::rename(tempPath, finalPath);
    }
    catch(...)
    {
        std::error_code ec;
        std::filesystem::remove(tempPath, ec);
        throw;
    }
#endif
}

MasterComptonTable ReadMasterComptonTableHDF5(std::string const &path)
{
#ifndef STORM_WITH_COMPTON_HDF5
    (void)path;
    throw std::runtime_error("STORM was built without HDF5 support for Compton master tables");
#else
    if(!std::filesystem::exists(path))
    {
        throw std::runtime_error("Master Compton HDF5 table not found: " + path);
    }
    H5File file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT));
    if(!file.valid())
    {
        throw std::runtime_error("HDF5: failed opening master Compton table " + path);
    }

    MasterComptonTable table;
    table.formatVersion = readScalarAttr<std::int32_t>(file.get(), "format_version", H5T_NATIVE_INT32);
    if(table.formatVersion != kMasterFormatVersion)
    {
        throw std::runtime_error("Unsupported master Compton HDF5 format_version " +
                                 std::to_string(table.formatVersion) + " in " + path);
    }
    hsize_t const numGroups = readScalarAttr<std::uint64_t>(file.get(), "num_groups", H5T_NATIVE_UINT64);
    hsize_t const numTemps = readScalarAttr<std::uint64_t>(file.get(), "num_temperatures", H5T_NATIVE_UINT64);
    hsize_t const numAngles = readScalarAttr<std::uint64_t>(file.get(), "num_angle_bins", H5T_NATIVE_UINT64);
    table.numAngleBins = static_cast<std::size_t>(numAngles);
    table.solver = readStringAttr(file.get(), "solver");
    table.maceCommit = readStringAttr(file.get(), "mace_commit");
    table.planckCapX = readScalarAttr<double>(file.get(), "planck_cap_x", H5T_NATIVE_DOUBLE);
    table.cutoffRatio = readScalarAttr<double>(file.get(), "cutoff_ratio", H5T_NATIVE_DOUBLE);
    table.coldTemperature = readScalarAttr<double>(file.get(), "cold_temperature", H5T_NATIVE_DOUBLE);
    table.ePanelOrderCold = readScalarAttr<std::int32_t>(file.get(), "e_panel_order_cold", H5T_NATIVE_INT32);
    table.ePanelOrderHot = readScalarAttr<std::int32_t>(file.get(), "e_panel_order_hot", H5T_NATIVE_INT32);
    table.taperStart = readScalarAttr<double>(file.get(), "taper_start", H5T_NATIVE_DOUBLE);
    table.taperEnd = readScalarAttr<double>(file.get(), "taper_end", H5T_NATIVE_DOUBLE);

    H5Group gridGroup(H5Gopen2(file.get(), "/grid", H5P_DEFAULT));
    if(!gridGroup.valid())
    {
        throw std::runtime_error("HDF5: missing /grid group in " + path);
    }
    table.boundaries = readDoubleDataset(gridGroup.get(), "boundaries", {numGroups + 1});
    table.centers = readDoubleDataset(gridGroup.get(), "centers", {numGroups});
    table.temperatures = readDoubleDataset(gridGroup.get(), "temperatures", {numTemps});

    H5Group tableGroup(H5Gopen2(file.get(), "/table", H5P_DEFAULT));
    if(!tableGroup.valid())
    {
        throw std::runtime_error("HDF5: missing /table group in " + path);
    }
    table.sigma = readDoubleDataset(tableGroup.get(), "sigma", {numTemps, numGroups, numGroups, numAngles});
    table.dsigmaDT = readDoubleDataset(tableGroup.get(), "dsigma_dT", {numTemps, numGroups, numGroups});
    table.total = readDoubleDataset(tableGroup.get(), "total", {numTemps, numGroups, numAngles});
    table.dtotalDT = readDoubleDataset(tableGroup.get(), "dtotal_dT", {numTemps, numGroups});

    ValidateMasterComptonTable(table);
    return table;
#endif
}

MasterComptonTable ReadMasterComptonTableHDF5Collective(std::string const &path, bool &reportRank)
{
#ifdef STORM_WITH_MPI
    int initialized = 0;
    MPI_Initialized(&initialized);
    if(initialized)
    {
        int rank = 0;
        int size = 1;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);
        reportRank = (rank == 0);
        if(size == 1)
        {
            return ReadMasterComptonTableHDF5(path);
        }

        MasterComptonTable table;
        std::string errorMessage;
        int ok = 1;
        if(rank == 0)
        {
            try
            {
                table = ReadMasterComptonTableHDF5(path);
            }
            catch(std::exception const &ex)
            {
                ok = 0;
                errorMessage = ex.what();
            }
        }
        MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if(!ok)
        {
            bcastString(errorMessage, rank);
            throw std::runtime_error(errorMessage);
        }

        std::uint64_t metaU64[4] = {
            static_cast<std::uint64_t>(table.formatVersion),
            static_cast<std::uint64_t>(table.numAngleBins),
            static_cast<std::uint64_t>(table.ePanelOrderCold),
            static_cast<std::uint64_t>(table.ePanelOrderHot)};
        double metaDbl[5] = {
            table.planckCapX,
            table.cutoffRatio,
            table.coldTemperature,
            table.taperStart,
            table.taperEnd};
        MPI_Bcast(metaU64, 4, MPI_UINT64_T, 0, MPI_COMM_WORLD);
        MPI_Bcast(metaDbl, 5, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if(rank != 0)
        {
            table.formatVersion = static_cast<int>(metaU64[0]);
            table.numAngleBins = static_cast<std::size_t>(metaU64[1]);
            table.ePanelOrderCold = static_cast<int>(metaU64[2]);
            table.ePanelOrderHot = static_cast<int>(metaU64[3]);
            table.planckCapX = metaDbl[0];
            table.cutoffRatio = metaDbl[1];
            table.coldTemperature = metaDbl[2];
            table.taperStart = metaDbl[3];
            table.taperEnd = metaDbl[4];
        }
        bcastString(table.solver, rank);
        bcastString(table.maceCommit, rank);
        bcastDoubleVector(table.boundaries, rank);
        bcastDoubleVector(table.centers, rank);
        bcastDoubleVector(table.temperatures, rank);
        bcastDoubleVector(table.sigma, rank);
        bcastDoubleVector(table.dsigmaDT, rank);
        bcastDoubleVector(table.total, rank);
        bcastDoubleVector(table.dtotalDT, rank);
        return table;
    }
#endif
    reportRank = true;
    return ReadMasterComptonTableHDF5(path);
}

MasterComptonTable ConvertMaceFileToMaster(std::string const &tblPath)
{
    compton::table::Table const raw = compton::table::read_table(tblPath);
    std::size_t const NT = raw.spec.temperatures.size();
    std::size_t const G = raw.spec.centers.size();
    std::size_t const A = static_cast<std::size_t>(raw.spec.num_angle_bins);

    MasterComptonTable master;
    master.formatVersion = kMasterFormatVersion;
    master.boundaries = raw.spec.boundaries;
    master.centers = raw.spec.centers;
    master.temperatures = raw.spec.temperatures;
    master.numAngleBins = A;
    master.solver = (raw.spec.solver == compton::table::SolverKind::exact) ? "exact" : "approximate";
    master.maceCommit = raw.mace_commit;
    master.planckCapX = raw.spec.planck_cap_x;
    master.cutoffRatio = raw.spec.cutoff_ratio;
    master.coldTemperature = raw.spec.cold_temperature;
    master.ePanelOrderCold = raw.spec.e_panel_order_cold;
    master.ePanelOrderHot = raw.spec.e_panel_order_hot;
    master.taperStart = raw.spec.taper_start;
    master.taperEnd = raw.spec.taper_end;

    master.sigma = raw.sigma;
    master.total = raw.total;
    master.dsigmaDT.assign(NT * G * G, 0.0);
    master.dtotalDT.assign(NT * G, 0.0);

    for(std::size_t i = 0; i < NT; ++i)
    {
        for(std::size_t g = 0; g < G; ++g)
        {
            double dtot = 0.0;
            for(std::size_t a = 0; a < A; ++a)
            {
                dtot += raw.dtotal_dT[raw.total_index(i, g, a)];
            }
            master.dtotalDT[master.rowIndex(i, g)] = dtot;

            for(std::size_t gp = 0; gp < G; ++gp)
            {
                double dsig = 0.0;
                for(std::size_t a = 0; a < A; ++a)
                {
                    dsig += raw.dsigma_dT[raw.index(i, g, gp, a)];
                }
                master.dsigmaDT[master.pairIndex(i, g, gp)] = dsig;
            }
        }
    }

    ValidateMasterComptonTable(master);
    return master;
}

void ComputeShiftedPlanckSubWeights(std::vector<double> const &subEdges,
                                    double const temperature,
                                    double const capX,
                                    std::vector<double> &weights,
                                    std::vector<double> &dweightsDT)
{
    if(subEdges.size() < 2)
    {
        throw std::invalid_argument("ComputeShiftedPlanckSubWeights requires at least 2 edges");
    }
    std::size_t const K = subEdges.size() - 1;
    weights.assign(K, 0.0);
    dweightsDT.assign(K, 0.0);
    if(K == 1)
    {
        weights[0] = 1.0;
        dweightsDT[0] = 0.0;
        return;
    }

    double const kT = units::k_boltz * temperature;
    double const xGroupLo = subEdges.front() / kT;
    double const xRef = (xGroupLo >= capX) ? xGroupLo : 0.0;

    std::vector<IntegralValueDeriv> parts(K);
    double totalD = 0.0;
    double totalDD = 0.0;
    for(std::size_t k = 0; k < K; ++k)
    {
        parts[k] = planckIntegralShifted(subEdges[k], subEdges[k + 1], temperature, capX, xRef);
        totalD += parts[k].value;
        totalDD += parts[k].dT;
    }

    if(!(totalD > 0.0))
    {
        weights[0] = 1.0;
        return;
    }
    double const invD = 1.0 / totalD;
    for(std::size_t k = 0; k < K; ++k)
    {
        double const w = parts[k].value * invD;
        weights[k] = w;
        dweightsDT[k] = (parts[k].dT - w * totalDD) * invD;
    }
}

bool CanCollapseFromMaster(MasterComptonTable const &master,
                           std::vector<double> const &boundaries,
                           std::vector<double> const &centers,
                           std::size_t const requestedAngleBins,
                           bool const requireExactSolver,
                           std::string *const reason)
{
    auto fail = [&](std::string msg)
    {
        if(reason != nullptr)
        {
            *reason = std::move(msg);
        }
        return false;
    };

    if(centers.empty() || boundaries.size() != centers.size() + 1)
    {
        return fail("invalid user energy grid");
    }
    for(std::size_t g = 0; g < centers.size(); ++g)
    {
        if(!(boundaries[g] > 0.0) || !(boundaries[g] < boundaries[g + 1]) ||
           !(centers[g] > boundaries[g]) || !(centers[g] < boundaries[g + 1]))
        {
            return fail("user boundaries must increase and contain their centers");
        }
    }
    if(requireExactSolver && master.solver != "exact")
    {
        return fail("master table uses solver '" + master.solver + "' rather than 'exact'");
    }
    if(boundaries.front() < master.boundaries.front() * (1.0 - kBoundarySnapRelTol) ||
       boundaries.back() > master.boundaries.back() * (1.0 + kBoundarySnapRelTol))
    {
        return fail("requested energy range exceeds the master table bounds");
    }
    if(requestedAngleBins > 0)
    {
        if(requestedAngleBins > master.numAngleBins || (master.numAngleBins % requestedAngleBins) != 0)
        {
            return fail("requested angleBins (" + std::to_string(requestedAngleBins) +
                        ") does not divide master table angle bins (" + std::to_string(master.numAngleBins) + ")");
        }
    }
    return true;
}

CollapsedComptonTable CollapseMasterComptonTable(MasterComptonTable const &master,
                                                 std::vector<double> const &boundaries,
                                                 std::vector<double> const &centers,
                                                 std::size_t const requestedAngleBins)
{
    auto const tStart = std::chrono::steady_clock::now();
    ValidateMasterComptonTable(master);

    std::string reason;
    if(!CanCollapseFromMaster(master, boundaries, centers, requestedAngleBins, false, &reason))
    {
        throw std::invalid_argument("Cannot collapse Compton master table: " + reason);
    }

    std::size_t const G = centers.size();
    std::size_t const NT = master.numTemperatures();
    std::size_t const AM = master.numAngleBins;
    std::size_t const Aout = (requestedAngleBins == 0) ? AM : requestedAngleBins;
    std::size_t const angleStride = AM / Aout;

    // Snap boundaries that match master boundaries within relative tolerance.
    std::vector<double> snappedBoundaries = boundaries;
    std::vector<std::size_t> boundaryMasterIdx(G + 1, std::numeric_limits<std::size_t>::max());
    std::size_t alignedCount = 0;
    for(std::size_t I = 0; I <= G; ++I)
    {
        double const b = boundaries[I];
        auto const it = std::lower_bound(master.boundaries.begin(), master.boundaries.end(), b);
        std::size_t bestIdx = std::numeric_limits<std::size_t>::max();
        if(it != master.boundaries.end() && closeRel(b, *it, kBoundarySnapRelTol))
        {
            bestIdx = static_cast<std::size_t>(it - master.boundaries.begin());
        }
        else if(it != master.boundaries.begin() && closeRel(b, *(it - 1), kBoundarySnapRelTol))
        {
            bestIdx = static_cast<std::size_t>((it - 1) - master.boundaries.begin());
        }
        if(bestIdx != std::numeric_limits<std::size_t>::max())
        {
            boundaryMasterIdx[I] = bestIdx;
            snappedBoundaries[I] = master.boundaries[bestIdx];
            ++alignedCount;
        }
    }
    // Clamp outer endpoints if they slightly overshot within kBoundarySnapRelTol.
    if(snappedBoundaries.front() < master.boundaries.front())
    {
        snappedBoundaries.front() = master.boundaries.front();
        boundaryMasterIdx.front() = 0;
    }
    if(snappedBoundaries.back() > master.boundaries.back())
    {
        snappedBoundaries.back() = master.boundaries.back();
        boundaryMasterIdx.back() = master.numGroups();
    }

    bool allAligned = (alignedCount == G + 1);
    if(allAligned)
    {
        for(std::size_t I = 0; I < G; ++I)
        {
            if(!(boundaryMasterIdx[I] < boundaryMasterIdx[I + 1]))
            {
                allAligned = false;
                break;
            }
        }
    }

    CollapsedComptonTable out;
    out.boundaries = boundaries;
    out.centers = centers;
    out.temperatures = master.temperatures;
    out.numAngleBins = Aout;
    out.sigma.assign(NT * G * G * Aout, 0.0);
    out.dsigmaDT.assign(NT * G * G, 0.0);
    out.total.assign(NT * G * Aout, 0.0);
    out.dtotalDT.assign(NT * G, 0.0);
    out.exactAligned = allAligned;
    out.alignedBoundaries = alignedCount;
    out.unalignedBoundaries = (G + 1) - alignedCount;

    if(allAligned)
    {
        collapseAligned(master, boundaryMasterIdx, snappedBoundaries, centers, angleStride, out);
    }
    else
    {
        collapseUnaligned(master, snappedBoundaries, centers, angleStride, out);
    }

    out.collapseSeconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
    return out;
}

} // namespace STORM
