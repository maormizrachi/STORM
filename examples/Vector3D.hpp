#ifndef STORM_EXAMPLE_VECTOR3D_HPP
#define STORM_EXAMPLE_VECTOR3D_HPP

#include <ostream>
#include "VOLT/Macros.hpp"

struct Vector3D
{
    using coord_type = double;

    double x, y, z;

    // VOLT_INLINE_FUNCTION: GPU code makes points (STORM's wave transport)
    VOLT_INLINE_FUNCTION Vector3D() : x(0), y(0), z(0) {}
    VOLT_INLINE_FUNCTION Vector3D(double v) : x(v), y(v), z(v) {}
    VOLT_INLINE_FUNCTION Vector3D(double x, double y, double z) : x(x), y(y), z(z) {}

	double& operator[](size_t index)
	{
		double *values[3] = {&this->x, &this->y, &this->z};
		return *values[index];
	}

	double operator[](size_t index) const
	{
		double values[3] = {this->x, this->y, this->z};
		return values[index];
	}

    friend bool operator==(const Vector3D &a, const Vector3D &b) { return a.x == b.x && a.y == b.y && a.z == b.z; }
    friend Vector3D operator+(const Vector3D &a, const Vector3D &b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
    friend Vector3D operator-(const Vector3D &a, const Vector3D &b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
    friend Vector3D operator*(const Vector3D &v, double s) { return {v.x * s, v.y * s, v.z * s}; }
    friend Vector3D operator*(double s, const Vector3D &v) { return {v.x * s, v.y * s, v.z * s}; }
    friend Vector3D operator/(const Vector3D &v, double s) { return {v.x / s, v.y / s, v.z / s}; }
    friend Vector3D &operator+=(Vector3D &a, const Vector3D &b) { a.x += b.x; a.y += b.y; a.z += b.z; return a; }
    friend Vector3D &operator-=(Vector3D &a, const Vector3D &b) { a.x -= b.x; a.y -= b.y; a.z -= b.z; return a; }
    friend Vector3D &operator*=(Vector3D &v, double s) { v.x *= s; v.y *= s; v.z *= s; return v; }
    friend Vector3D &operator/=(Vector3D &v, double s) { v.x /= s; v.y /= s; v.z /= s; return v; }

    friend inline std::ostream &operator<<(std::ostream &os, const Vector3D &v)
    {
        return os << "(" << v.x << ", " << v.y << ", " << v.z << ")";
    }
};

#endif // STORM_EXAMPLE_VECTOR3D_HPP
