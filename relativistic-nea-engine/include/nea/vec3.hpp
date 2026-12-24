#pragma once
// Minimal 3-vector usable from both host and CUDA device code.
#include <cmath>

#ifdef __CUDACC__
#define NEA_HD __host__ __device__
#else
#define NEA_HD
#endif

namespace nea {

struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;
    NEA_HD Vec3() {}
    NEA_HD Vec3(double a, double b, double c) : x(a), y(b), z(c) {}
    NEA_HD double& operator[](int i) { return i == 0 ? x : (i == 1 ? y : z); }
    NEA_HD double operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
};

NEA_HD inline Vec3 operator+(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
NEA_HD inline Vec3 operator-(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
NEA_HD inline Vec3 operator-(const Vec3& a) { return {-a.x, -a.y, -a.z}; }
NEA_HD inline Vec3 operator*(double s, const Vec3& a) { return {s * a.x, s * a.y, s * a.z}; }
NEA_HD inline Vec3 operator*(const Vec3& a, double s) { return s * a; }
NEA_HD inline Vec3 operator/(const Vec3& a, double s) { return {a.x / s, a.y / s, a.z / s}; }
NEA_HD inline Vec3& operator+=(Vec3& a, const Vec3& b) { a.x += b.x; a.y += b.y; a.z += b.z; return a; }
NEA_HD inline Vec3& operator-=(Vec3& a, const Vec3& b) { a.x -= b.x; a.y -= b.y; a.z -= b.z; return a; }
NEA_HD inline double dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
NEA_HD inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
NEA_HD inline double norm2(const Vec3& a) { return dot(a, a); }
NEA_HD inline double norm(const Vec3& a) { return std::sqrt(dot(a, a)); }
NEA_HD inline Vec3 unit(const Vec3& a) { return a / norm(a); }

}  // namespace nea
