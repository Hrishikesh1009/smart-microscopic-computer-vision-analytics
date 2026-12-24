#pragma once
// Triangle-mesh shape models (DAMIT, OBJ, procedural) with geometry, inertia
// and BVH ray casting for self-shadowing.
#include <array>
#include <string>
#include <vector>

#include "nea/vec3.hpp"

namespace nea {

struct Mesh {
    std::vector<Vec3> vertices;                 // km, body frame
    std::vector<std::array<int, 3>> faces;      // counter-clockwise, outward

    // Filled by build(): per-face data and the ray-casting tree.
    std::vector<Vec3> centroid, normal;
    std::vector<double> area;                   // km^2
    double volume = 0.0;                        // km^3
    Vec3 center_of_mass;

    void build();                               // orient, measure, build BVH
    // Inertia tensor about the centre of mass for unit density (km^5),
    // row-major.
    std::array<double, 9> inertia() const;
    double equivalent_radius() const;           // km
    // True if the ray from `origin` along unit `dir` hits any face except `skip`.
    bool occluded(const Vec3& origin, const Vec3& dir, int skip) const;

    static Mesh ellipsoid(double a, double b, double c, int subdivisions);
    static Mesh load(const std::string& path);  // .obj or DAMIT shape.txt
    void scale(double s);

private:
    struct Node {
        Vec3 lo, hi;
        int left = -1, right = -1, first = 0, count = 0;
    };
    std::vector<Node> nodes_;
    std::vector<int> order_;
    int build_node(int first, int count);
};

}  // namespace nea
