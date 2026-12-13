#ifndef STORM_PORTABLE_VECTOR_HPP
#define STORM_PORTABLE_VECTOR_HPP

#include "VOLT/Macros.hpp"
#include "VOLT/Math.hpp"

namespace STORM
{

// Vector arithmetic on any point type with x, y, z, callable on host and device.

template<typename PointT>
VOLT_INLINE_FUNCTION
double Dot(const PointT &left, const PointT &right)
{
    return left.x * right.x + left.y * right.y + left.z * right.z;
}

template<typename PointT>
VOLT_INLINE_FUNCTION
PointT Scale(const PointT &point, const double scale)
{
    PointT result;
    result.x = point.x * scale;
    result.y = point.y * scale;
    result.z = point.z * scale;
    return result;
}

template<typename PointT>
VOLT_INLINE_FUNCTION
PointT Add(const PointT &left, const PointT &right)
{
    PointT result;
    result.x = left.x + right.x;
    result.y = left.y + right.y;
    result.z = left.z + right.z;
    return result;
}

template<typename PointT>
VOLT_INLINE_FUNCTION
PointT Cross(const PointT &left, const PointT &right)
{
    PointT result;
    result.x = left.y * right.z - left.z * right.y;
    result.y = left.z * right.x - left.x * right.z;
    result.z = left.x * right.y - left.y * right.x;
    return result;
}

template<typename PointT>
VOLT_INLINE_FUNCTION
PointT Normalize(const PointT &point)
{
    const double magnitude = VOLT::Sqrt(Dot(point, point));
    return magnitude > 0.0 ? Scale(point, 1.0 / magnitude) : PointT{};
}

} // namespace STORM

#endif // STORM_PORTABLE_VECTOR_HPP
