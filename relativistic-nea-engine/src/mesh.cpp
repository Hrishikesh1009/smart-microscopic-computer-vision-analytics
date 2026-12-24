#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

#include "nea/constants.hpp"
#include "nea/mesh.hpp"

namespace nea {

Mesh Mesh::load(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open shape model: " + path);
    Mesh m;
    std::string first;
    std::getline(f, first);
    std::istringstream head(first);
    int nv = 0, nf = 0;
    if (head >> nv >> nf && nv > 3 && nf > 3) {  // DAMIT shape.txt
        for (int i = 0; i < nv; ++i) {
            Vec3 p;
            f >> p.x >> p.y >> p.z;
            m.vertices.push_back(p);
        }
        for (int i = 0; i < nf; ++i) {
            int a, b, c;
            f >> a >> b >> c;
            m.faces.push_back({a - 1, b - 1, c - 1});
        }
        if (!f) throw std::runtime_error("truncated DAMIT shape file: " + path);
    } else {  // Wavefront OBJ
        f.clear();
        f.seekg(0);
        std::string line;
        while (std::getline(f, line)) {
            std::istringstream s(line);
            std::string tag;
            s >> tag;
            if (tag == "v") {
                Vec3 p;
                s >> p.x >> p.y >> p.z;
                m.vertices.push_back(p);
            } else if (tag == "f") {
                std::vector<int> idx;
                std::string tok;
                while (s >> tok) {
                    const int i = std::stoi(tok.substr(0, tok.find('/')));
                    idx.push_back(i > 0 ? i - 1 : static_cast<int>(m.vertices.size()) + i);
                }
                for (size_t k = 2; k < idx.size(); ++k) m.faces.push_back({idx[0], idx[k - 1], idx[k]});
            }
        }
    }
    if (m.faces.empty()) throw std::runtime_error("no faces in shape model: " + path);
    for (const auto& t : m.faces)
        for (int i : t)
            if (i < 0 || i >= static_cast<int>(m.vertices.size()))
                throw std::runtime_error("face index out of range in " + path);
    m.build();
    return m;
}

Mesh Mesh::ellipsoid(double a, double b, double c, int subdivisions) {
    const double p = (1.0 + std::sqrt(5.0)) / 2.0;
    Mesh m;
    m.vertices = {{-1, p, 0}, {1, p, 0}, {-1, -p, 0}, {1, -p, 0}, {0, -1, p}, {0, 1, p},
                  {0, -1, -p}, {0, 1, -p}, {p, 0, -1}, {p, 0, 1}, {-p, 0, -1}, {-p, 0, 1}};
    m.faces = {{0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4},
               {11, 10, 2}, {10, 7, 6}, {7, 1, 8}, {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8},
               {3, 8, 9}, {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1}};
    for (auto& v : m.vertices) v = unit(v);
    for (int s = 0; s < subdivisions; ++s) {
        std::map<std::pair<int, int>, int> mid;
        auto middle = [&](int i, int j) {
            const auto key = std::make_pair(std::min(i, j), std::max(i, j));
            auto it = mid.find(key);
            if (it != mid.end()) return it->second;
            m.vertices.push_back(unit(m.vertices[i] + m.vertices[j]));
            return mid[key] = static_cast<int>(m.vertices.size()) - 1;
        };
        std::vector<std::array<int, 3>> next;
        for (const auto& t : m.faces) {
            const int ab = middle(t[0], t[1]), bc = middle(t[1], t[2]), ca = middle(t[2], t[0]);
            next.push_back({t[0], ab, ca});
            next.push_back({t[1], bc, ab});
            next.push_back({t[2], ca, bc});
            next.push_back({ab, bc, ca});
        }
        m.faces = next;
    }
    for (auto& v : m.vertices) v = {v.x * a, v.y * b, v.z * c};
    m.build();
    return m;
}

void Mesh::scale(double s) {
    for (auto& v : vertices) v = s * v;
    build();
}

void Mesh::build() {
    const size_t nf = faces.size();
    double vol = 0.0;
    Vec3 com;
    for (const auto& t : faces) {
        const Vec3 &a = vertices[t[0]], &b = vertices[t[1]], &c = vertices[t[2]];
        const double dv = dot(a, cross(b, c)) / 6.0;
        vol += dv;
        com += (dv / 4.0) * (a + b + c);
    }
    if (vol < 0) {  // inward winding: flip
        for (auto& t : faces) std::swap(t[1], t[2]);
        vol = -vol;
        com = -com;
    }
    volume = vol;
    center_of_mass = com / vol;
    centroid.resize(nf);
    normal.resize(nf);
    area.resize(nf);
    for (size_t i = 0; i < nf; ++i) {
        const Vec3 &a = vertices[faces[i][0]], &b = vertices[faces[i][1]], &c = vertices[faces[i][2]];
        const Vec3 n = cross(b - a, c - a);
        const double len = norm(n);
        area[i] = 0.5 * len;
        normal[i] = len > 0 ? n / len : Vec3(0, 0, 1);
        centroid[i] = (a + b + c) / 3.0;
    }
    order_.resize(nf);
    for (size_t i = 0; i < nf; ++i) order_[i] = static_cast<int>(i);
    nodes_.clear();
    build_node(0, static_cast<int>(nf));
}

int Mesh::build_node(int first, int count) {
    Node node;
    node.lo = {1e300, 1e300, 1e300};
    node.hi = {-1e300, -1e300, -1e300};
    for (int i = first; i < first + count; ++i)
        for (int k : faces[order_[i]])
            for (int c = 0; c < 3; ++c) {
                node.lo[c] = std::min(node.lo[c], vertices[k][c]);
                node.hi[c] = std::max(node.hi[c], vertices[k][c]);
            }
    node.first = first;
    node.count = count;
    const int id = static_cast<int>(nodes_.size());
    nodes_.push_back(node);
    if (count > 4) {
        const Vec3 ext = node.hi - node.lo;
        const int axis = ext.x > ext.y ? (ext.x > ext.z ? 0 : 2) : (ext.y > ext.z ? 1 : 2);
        const int half = count / 2;
        std::nth_element(order_.begin() + first, order_.begin() + first + half, order_.begin() + first + count,
                         [&](int i, int j) { return centroid[i][axis] < centroid[j][axis]; });
        const int left = build_node(first, half);
        const int right = build_node(first + half, count - half);
        nodes_[id].left = left;
        nodes_[id].right = right;
    }
    return id;
}

bool Mesh::occluded(const Vec3& o, const Vec3& d, int skip) const {
    int stack[96], top = 0;
    stack[top++] = 0;
    while (top) {
        const Node& n = nodes_[stack[--top]];
        double t0 = 0.0, t1 = 1e300;
        bool miss = false;
        for (int c = 0; c < 3 && !miss; ++c) {
            if (std::fabs(d[c]) < 1e-15) {
                miss = o[c] < n.lo[c] || o[c] > n.hi[c];
                continue;
            }
            double a = (n.lo[c] - o[c]) / d[c], b = (n.hi[c] - o[c]) / d[c];
            if (a > b) std::swap(a, b);
            t0 = std::max(t0, a);
            t1 = std::min(t1, b);
            miss = t0 > t1;
        }
        if (miss) continue;
        if (n.left >= 0) {
            stack[top++] = n.left;
            stack[top++] = n.right;
            continue;
        }
        for (int i = n.first; i < n.first + n.count; ++i) {
            const int f = order_[i];
            if (f == skip) continue;
            const Vec3 &a = vertices[faces[f][0]];
            const Vec3 e1 = vertices[faces[f][1]] - a, e2 = vertices[faces[f][2]] - a;
            const Vec3 p = cross(d, e2);
            const double det = dot(e1, p);
            if (std::fabs(det) < 1e-18) continue;
            const Vec3 s = o - a;
            const double u = dot(s, p) / det;
            if (u < 0 || u > 1) continue;
            const Vec3 q = cross(s, e1);
            const double v = dot(d, q) / det;
            if (v < 0 || u + v > 1) continue;
            if (dot(e2, q) / det > 1e-9) return true;
        }
    }
    return false;
}

std::array<double, 9> Mesh::inertia() const {
    // Exact polyhedron second moments via signed tetrahedra.
    double S[3][3] = {{0}};
    for (const auto& t : faces) {
        const Vec3 a = vertices[t[0]] - center_of_mass, b = vertices[t[1]] - center_of_mass,
                   c = vertices[t[2]] - center_of_mass;
        const double det = dot(a, cross(b, c));
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                S[i][j] += det / 120.0 *
                           (2 * a[i] * a[j] + 2 * b[i] * b[j] + 2 * c[i] * c[j] + a[i] * b[j] + a[j] * b[i] +
                            a[i] * c[j] + a[j] * c[i] + b[i] * c[j] + b[j] * c[i]);
    }
    const double tr = S[0][0] + S[1][1] + S[2][2];
    std::array<double, 9> I{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) I[3 * i + j] = (i == j ? tr : 0.0) - S[i][j];
    return I;
}

double Mesh::equivalent_radius() const { return std::cbrt(3.0 * volume / (4.0 * PI)); }

}  // namespace nea
