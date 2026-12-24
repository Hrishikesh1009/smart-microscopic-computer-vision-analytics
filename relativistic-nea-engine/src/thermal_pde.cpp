// Thermophysical model: conduction under every facet, self-shadowing, IR
// self-heating, and the integrated Yarkovsky force and YORP torque.
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "nea/thermal.hpp"

namespace nea {

namespace {

struct Frame {
    Vec3 X, Y, Z;  // spin-aligned inertial basis
};
Frame spin_frame(const Vec3& pole) {
    Frame f;
    f.Z = unit(pole);
    const Vec3 ref = std::fabs(f.Z.z) < 0.9 ? Vec3(0, 0, 1) : Vec3(1, 0, 0);
    f.X = unit(cross(ref, f.Z));
    f.Y = cross(f.Z, f.X);
    return f;
}

struct ViewLink {
    int j;
    double F;
};

// Point-to-point view factors between mutually visible facets.
std::vector<std::vector<ViewLink>> view_factors(const Mesh& m) {
    const int n = static_cast<int>(m.faces.size());
    std::vector<std::vector<ViewLink>> out(n);
#pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < n; ++i) {
        const Vec3 oi = m.centroid[i] + 1e-6 * m.normal[i];
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            const Vec3 d = m.centroid[j] - m.centroid[i];
            const double d2 = norm2(d), dist = std::sqrt(d2);
            const double ci = dot(m.normal[i], d) / dist, cj = -dot(m.normal[j], d) / dist;
            if (ci <= 1e-3 || cj <= 1e-3) continue;
            const double F = ci * cj * m.area[j] / (PI * d2 + m.area[j]);  // disc-regularised
            if (F < 1e-5) continue;
            const Vec3 dir = d / dist;
            // Occluded if anything lies between the two centroids.
            bool blocked = false;
            if (m.occluded(oi, dir, i)) {
                const Vec3 back = m.centroid[j] + 1e-6 * m.normal[j];
                blocked = m.occluded(back, -dir, j);
            }
            if (!blocked) out[i].push_back({j, F});
        }
    }
    return out;
}

}  // namespace

HeatGrid make_grid(const ThermalConfig& cfg) {
    if (cfg.n_depth < 4 || cfg.n_depth > MAX_DEPTH) throw std::runtime_error("n_depth must be in [4, 64]");
    const double rho_c = cfg.surface_density * cfg.heat_capacity;
    const double kappa = cfg.thermal_inertia * cfg.thermal_inertia / rho_c;
    const double omega = 2.0 * PI / cfg.period_s;
    const double skin = std::sqrt(kappa / (rho_c * omega));
    return {kappa, rho_c, cfg.emissivity, cfg.depth_skins * skin / (cfg.n_depth - 1), cfg.period_s / cfg.n_time,
            cfg.n_depth};
}

std::vector<double> facet_flux(const Mesh& mesh, const ThermalConfig& cfg, double r_au, const Vec3& sun_inertial,
                               const Vec3& pole) {
    const int nf = static_cast<int>(mesh.faces.size()), nt = cfg.n_time;
    const Frame fr = spin_frame(pole);
    const Vec3 s = unit(sun_inertial);
    const double sx = dot(s, fr.X), sy = dot(s, fr.Y), sz = dot(s, fr.Z);
    const double F0 = (1.0 - cfg.bond_albedo) * SOLAR_CONSTANT / (r_au * r_au);
    std::vector<double> flux(static_cast<size_t>(nt) * nf, 0.0);
#pragma omp parallel for schedule(dynamic, 1)
    for (int k = 0; k < nt; ++k) {
        const double phi = 2.0 * PI * k / nt;
        const Vec3 sb(std::cos(phi) * sx + std::sin(phi) * sy, -std::sin(phi) * sx + std::cos(phi) * sy, sz);
        for (int i = 0; i < nf; ++i) {
            const double c = dot(mesh.normal[i], sb);
            if (c <= 0.0) continue;
            if (cfg.shadowing && mesh.occluded(mesh.centroid[i] + 1e-6 * mesh.normal[i], sb, i)) continue;
            flux[static_cast<size_t>(k) * nf + i] = F0 * c;
        }
    }
    return flux;
}

void integrate_recoil(const Mesh& mesh, const ThermalConfig& cfg, const Vec3& pole, const Vec3&,
                      ThermalResult& res) {
    const Frame fr = spin_frame(pole);
    const int nt = res.n_time, nf = res.n_faces;
    res.force.assign(3 * nt, 0.0);
    res.torque.assign(3 * nt, 0.0);
    res.mean_force = Vec3();
    res.mean_torque_body = Vec3();
    // F = -(2 eps sigma / 3c) sum A T^4 n  (Lambertian re-emission)
    const double coef = -2.0 * cfg.emissivity * STEFAN_BOLTZMANN / (3.0 * CLIGHT_KM_S * 1000.0);
    for (int k = 0; k < nt; ++k) {
        Vec3 F, tau;
        for (int i = 0; i < nf; ++i) {
            const double T = res.surface_T[static_cast<size_t>(k) * nf + i];
            const double w = coef * mesh.area[i] * 1e6 * T * T * T * T;
            F += w * mesh.normal[i];
            tau += w * cross(1000.0 * (mesh.centroid[i] - mesh.center_of_mass), mesh.normal[i]);
        }
        const double phi = 2.0 * PI * k / nt, c = std::cos(phi), s = std::sin(phi);
        const double xb = c * F.x - s * F.y, yb = s * F.x + c * F.y;
        const Vec3 Fi = xb * fr.X + yb * fr.Y + F.z * fr.Z;
        for (int d = 0; d < 3; ++d) {
            res.force[3 * k + d] = Fi[d];
            res.torque[3 * k + d] = tau[d];
        }
        res.mean_force += Fi / nt;
        res.mean_torque_body += tau / nt;
    }
}

ThermalResult solve_thermal(const Mesh& mesh, const ThermalConfig& cfg, double r_au, const Vec3& sun_inertial,
                            const Vec3& pole) {
    const int nf = static_cast<int>(mesh.faces.size()), nt = cfg.n_time;
    const HeatGrid g = make_grid(cfg);
    const std::vector<double> flux = facet_flux(mesh, cfg, r_au, sun_inertial, pole);

    std::vector<std::vector<ViewLink>> links;
    if (cfg.self_heating) links = view_factors(mesh);

    ThermalResult res;
    res.n_time = nt;
    res.n_faces = nf;
    res.skin_depth_m = g.dz * (cfg.n_depth - 1) / cfg.depth_skins;
    res.surface_T.assign(static_cast<size_t>(nt) * nf, 0.0);

    // Start every column at the radiative equilibrium of its mean flux.
    std::vector<double> column(static_cast<size_t>(nf) * cfg.n_depth);
    for (int i = 0; i < nf; ++i) {
        double mean = 0.0;
        for (int k = 0; k < nt; ++k) mean += flux[static_cast<size_t>(k) * nf + i];
        mean /= nt;
        const double T = std::max(20.0, std::pow(mean / (cfg.emissivity * STEFAN_BOLTZMANN), 0.25));
        std::fill_n(column.begin() + static_cast<size_t>(i) * cfg.n_depth, cfg.n_depth, T);
        for (int k = 0; k < nt; ++k) res.surface_T[static_cast<size_t>(k) * nf + i] = T;
    }

    std::vector<double> absorbed(static_cast<size_t>(nt) * nf);
    const double es = cfg.emissivity * STEFAN_BOLTZMANN;
    for (int rot = 0; rot < cfg.max_rotations; ++rot) {
        // Absorbed flux = sunlight + IR from visible facets (previous rotation).
        absorbed = flux;
        if (cfg.self_heating) {
#pragma omp parallel for
            for (int k = 0; k < nt; ++k)
                for (int i = 0; i < nf; ++i) {
                    double q = 0.0;
                    for (const auto& l : links[i]) {
                        const double T = res.surface_T[static_cast<size_t>(k) * nf + l.j];
                        q += l.F * es * T * T * T * T;
                    }
                    absorbed[static_cast<size_t>(k) * nf + i] += cfg.emissivity * q;
                }
        }
        double change = 0.0;
#pragma omp parallel for reduction(max : change)
        for (int i = 0; i < nf; ++i) {
            double* T = column.data() + static_cast<size_t>(i) * cfg.n_depth;
            for (int k = 0; k < nt; ++k) {
                const int kn = (k + 1) % nt;
                cn_step(T, absorbed[static_cast<size_t>(k) * nf + i], absorbed[static_cast<size_t>(kn) * nf + i], g);
                double& s = res.surface_T[static_cast<size_t>(kn) * nf + i];
                change = std::max(change, std::fabs(T[0] - s));
                s = T[0];
            }
        }
        res.rotations = rot + 1;
        if (rot > 2 && change < cfg.tolerance_K) break;
    }

    double emitted = 0.0, in = 0.0;
    for (int k = 0; k < nt; ++k)
        for (int i = 0; i < nf; ++i) {
            const double T = res.surface_T[static_cast<size_t>(k) * nf + i];
            emitted += es * T * T * T * T * mesh.area[i];
            in += absorbed[static_cast<size_t>(k) * nf + i] * mesh.area[i];
        }
    res.energy_balance = in > 0 ? (emitted - in) / in : 0.0;
    integrate_recoil(mesh, cfg, pole, sun_inertial, res);
    return res;
}

}  // namespace nea
