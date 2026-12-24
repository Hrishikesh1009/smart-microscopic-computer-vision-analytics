// Python interface (module nea_engine._core). Times are days TDB from J2000;
// states are au and au/day in ICRF, solar-system barycentric.
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "nea/dynamics_ext.hpp"
#include "nea/ephemeris.hpp"
#include "nea/keyholes.hpp"
#include "nea/od.hpp"
#include "nea/propagator.hpp"
#include "nea/thermal.hpp"
#include "nea/timescales.hpp"

namespace py = pybind11;
using namespace nea;
using Arr = py::array_t<double, py::array::c_style | py::array::forcecast>;

namespace {

Arr make(const std::vector<double>& v, std::vector<py::ssize_t> shape) {
    Arr a(shape);
    std::copy(v.begin(), v.end(), a.mutable_data());
    return a;
}
std::vector<double> flat(const Arr& a) { return {a.data(), a.data() + a.size()}; }
Vec3 vec(const Arr& a) {
    if (a.size() != 3) throw std::runtime_error("expected a 3-vector");
    return {a.data()[0], a.data()[1], a.data()[2]};
}
py::array_t<double> arr(const Vec3& v) { return make({v.x, v.y, v.z}, {3}); }
Arr vecs(const std::vector<Vec3>& v) {
    Arr a({static_cast<py::ssize_t>(v.size()), static_cast<py::ssize_t>(3)});
    double* p = a.mutable_data();
    for (const auto& x : v) { *p++ = x.x; *p++ = x.y; *p++ = x.z; }
    return a;
}

py::list events(const std::vector<Event>& ev) {
    py::list out;
    for (const auto& e : ev) {
        py::dict d;
        d["particle"] = e.particle;
        d["t"] = e.t;
        d["dist_au"] = e.dist_au;
        d["r"] = arr(e.r);
        d["v"] = arr(e.v);
        out.append(d);
    }
    return out;
}

py::dict run_to_dict(RunResult&& r, size_t nout, int npart, bool variational) {
    py::dict d;
    const auto no = static_cast<py::ssize_t>(nout);
    d["states"] = make(r.states, {no, npart, 6});
    if (variational) d["partials"] = make(r.partials, {no, 6, N_PARTIALS});
    d["final_state"] = make(r.final_state, {npart, 6});
    d["approaches"] = events(r.approaches);
    d["impacts"] = events(r.impacts);
    d["steps"] = r.steps;
    d["rejected"] = r.rejected;
    d["evals"] = r.evals;
    d["min_dt"] = r.min_dt;
    d["trajectory"] = std::make_shared<Trajectory>(std::move(r.trajectory));
    py::list anomalies;
    for (const auto& e : r.watchdog_events) {
        py::dict a;
        a["type"] = "NUMERICAL_ANOMALY";
        a["t"] = e.t;
        a["dt"] = e.dt;
        a["error"] = e.error;
        a["limit"] = e.limit;
        a["rolled_back"] = e.rolled_back;
        anomalies.append(a);
    }
    d["watchdog_events"] = anomalies;
    d["watchdog_faults"] = r.watchdog_faults;
    d["watchdog_error"] = r.watchdog_error;
    d["watchdog_worst"] = r.watchdog_worst;
    return d;
}

std::vector<double> state_rows(const Arr& s) {
    if (s.size() % 6 != 0) throw std::runtime_error("state must be (6,) or (n, 6)");
    return flat(s);
}

py::dict clones_to_dict(const std::vector<CloneResult>& c) {
    const auto n = static_cast<py::ssize_t>(c.size());
    py::dict d;
    auto field = [&](const char* name, auto get) {
        Arr a(n);
        for (py::ssize_t i = 0; i < n; ++i) a.mutable_data()[i] = static_cast<double>(get(c[i]));
        d[name] = a;
    };
#define F(x) field(#x, [](const CloneResult& r) { return r.x; })
    F(sigma); F(encountered); F(impact_first); F(impact_later); F(t_ca); F(ca_dist); F(xi); F(zeta); F(b);
    F(b_capture); F(v_inf); F(a_post); F(period_post_yr); F(later_dist); F(later_t);
#undef F
    return d;
}

}  // namespace

#ifndef NEA_MODULE_NAME
#define NEA_MODULE_NAME _core
#endif

PYBIND11_MODULE(NEA_MODULE_NAME, m) {
    m.doc() = "Relativistic NEA ephemeris engine (C++20 core)";
    m.attr("AU_KM") = AU_KM;
    m.attr("C_AUD") = C_AUD;
    m.attr("GM_SUN") = GM_SUN;
    m.attr("GM_EARTH") = GM_EARTH;
    m.attr("GM_MOON") = GM_MOON;
    py::dict gm;
    for (int i = 0; i < N_MASSIVE; ++i) gm[py::int_(massive_naif_id(i))] = massive_gm(i);
    m.attr("GM") = gm;
#ifdef NEA_WITH_CUDA
    m.attr("HAS_CUDA") = true;
#else
    m.attr("HAS_CUDA") = false;
#endif

    py::class_<Ephemeris, std::shared_ptr<Ephemeris>>(m, "Ephemeris")
        .def(py::init<>())
        .def("load", &Ephemeris::load)
        .def("has", &Ephemeris::has)
        .def("coverage", &Ephemeris::coverage)
        .def("state", [](const Ephemeris& e, int id, double t) {
            Vec3 r, v, a;
            e.state(id, t, r, v, a);
            return py::make_tuple(arr(r), arr(v), arr(a));
        })
        .def("states", [](const Ephemeris& e, int id, const Arr& t) {
            const auto n = t.size();
            std::vector<Vec3> r(n), v(n);
            Vec3 a;
            for (py::ssize_t i = 0; i < n; ++i) e.state(id, t.data()[i], r[i], v[i], a);
            return py::make_tuple(vecs(r), vecs(v));
        });

    py::class_<ForceConfig>(m, "ForceConfig")
        .def(py::init<>())
        .def_readwrite("relativity", &ForceConfig::relativity)
        .def_readwrite("relativity_sources", &ForceConfig::relativity_sources)
        .def_readwrite("j2_sun", &ForceConfig::j2_sun)
        .def_readwrite("j2_earth", &ForceConfig::j2_earth)
        .def_readwrite("j4_earth", &ForceConfig::j4_earth)
        .def_readwrite("j2_jupiter", &ForceConfig::j2_jupiter)
        .def_readwrite("j2_saturn", &ForceConfig::j2_saturn)
        .def_readwrite("belt", &ForceConfig::belt)
        .def_readwrite("self_belt", &ForceConfig::self_belt)
        .def_readwrite("earth_oblate_limit_au", &ForceConfig::earth_oblate_limit_au)
        .def_readwrite("j4_limit_au", &ForceConfig::j4_limit_au);

    py::class_<NonGrav>(m, "NonGrav")
        .def(py::init<>())
        .def(py::init([](double A1, double A2, double A3) {
                 NonGrav g;
                 g.A1 = A1; g.A2 = A2; g.A3 = A3;
                 return g;
             }),
             py::arg("A1") = 0.0, py::arg("A2") = 0.0, py::arg("A3") = 0.0)
        .def_readwrite("A1", &NonGrav::A1)
        .def_readwrite("dt", &NonGrav::dt)
        .def_readwrite("A2", &NonGrav::A2)
        .def_readwrite("A3", &NonGrav::A3)
        .def_readwrite("r0", &NonGrav::r0)
        .def_readwrite("m", &NonGrav::m)
        .def_readwrite("n", &NonGrav::n)
        .def_readwrite("k", &NonGrav::k)
        .def_readwrite("aln", &NonGrav::aln)
        .def_readwrite("amrat_cr", &NonGrav::amrat_cr)
        .def_readwrite("tractor", &NonGrav::tractor)
        .def_readwrite("tractor_t0", &NonGrav::tractor_t0)
        .def_readwrite("tractor_t1", &NonGrav::tractor_t1)
        .def("set_surrogate",
             [](NonGrav& g, const Arr& coef, double power) {
                 if (coef.ndim() != 2 || coef.shape(0) != 3 || coef.shape(1) != 2 * NG_HARM + 1)
                     throw std::runtime_error("surrogate coefficients must have shape (3, 13)");
                 std::copy(coef.data(), coef.data() + coef.size(), &g.sur[0][0]);
                 g.sur_power = power;
                 g.surrogate = true;
             },
             py::arg("coefficients"), py::arg("power") = 2.0);
    m.attr("NG_HARM") = NG_HARM;

    py::class_<Ias15Options>(m, "Ias15Options")
        .def(py::init<>())
        .def_readwrite("epsilon", &Ias15Options::epsilon)
        .def_readwrite("dt_initial", &Ias15Options::dt_initial)
        .def_readwrite("dt_min", &Ias15Options::dt_min)
        .def_readwrite("dt_max", &Ias15Options::dt_max)
        .def_readwrite("criterion", &Ias15Options::criterion);

    py::class_<Trajectory, std::shared_ptr<Trajectory>>(m, "Trajectory")
        .def_property_readonly("t_begin", &Trajectory::t_begin)
        .def_property_readonly("t_end", &Trajectory::t_end)
        .def_property_readonly("step_times", [](const Trajectory& t) { return make(t.t0, {(py::ssize_t)t.t0.size()}); })
        .def_property_readonly("step_sizes", [](const Trajectory& t) { return make(t.dt, {(py::ssize_t)t.dt.size()}); })
        .def("eval", [](const Trajectory& tr, const Arr& t) {
            const py::ssize_t n = t.size();
            Arr x({n, static_cast<py::ssize_t>(tr.n)}), v({n, static_cast<py::ssize_t>(tr.n)});
            for (py::ssize_t i = 0; i < n; ++i)
                tr.eval(t.data()[i], x.mutable_data() + i * tr.n, v.mutable_data() + i * tr.n);
            return py::make_tuple(x, v);
        });

    // Generic IAS15 with a Python right-hand side (tests and prototyping).
    m.def(
        "ias15_integrate",
        [](py::function f, const Arr& x0, const Arr& v0, double t0, const Arr& outputs, const Ias15Options& o) {
            const int n = static_cast<int>(x0.size());
            auto force = [&](double t, const double* x, const double* v, double* a) {
                const Arr r = f(t, make({x, x + n}, {n}), make({v, v + n}, {n})).cast<Arr>();
                if (r.size() != n) throw std::runtime_error("force returned wrong size");
                std::copy(r.data(), r.data() + n, a);
            };
            Ias15 ig(n, force, o);
            ig.set_state(t0, x0.data(), v0.data());
            const py::ssize_t m2 = outputs.size();
            Arr xs({m2, static_cast<py::ssize_t>(n)}), vs({m2, static_cast<py::ssize_t>(n)});
            for (py::ssize_t i = 0; i < m2; ++i) {
                ig.integrate(outputs.data()[i]);
                std::copy(ig.x().begin(), ig.x().end(), xs.mutable_data() + i * n);
                std::copy(ig.v().begin(), ig.v().end(), vs.mutable_data() + i * n);
            }
            py::dict info;
            info["steps"] = ig.steps();
            info["rejected"] = ig.rejected();
            info["evals"] = ig.evals();
            return py::make_tuple(xs, vs, info);
        },
        py::arg("f"), py::arg("x0"), py::arg("v0"), py::arg("t0"), py::arg("outputs"),
        py::arg("options") = Ias15Options());

    py::class_<Impulse>(m, "Impulse")
        .def(py::init([](double t, const Arr& dv, double along, int particle) {
                 Impulse k;
                 k.t = t;
                 k.dv = vec(dv);
                 k.along_velocity = along;
                 k.particle = particle;
                 return k;
             }),
             py::arg("t"), py::arg("dv") = make({0, 0, 0}, {3}), py::arg("along_velocity") = 0.0,
             py::arg("particle") = -1);

    py::class_<Propagator>(m, "Propagator")
        .def(py::init<std::shared_ptr<Ephemeris>, ForceConfig, Ias15Options>(), py::arg("ephemeris"),
             py::arg("force") = ForceConfig(), py::arg("ias15") = Ias15Options())
        .def(
            "run",
            [](const Propagator& p, double t0, const Arr& state, const std::vector<NonGrav>& ng, double t1,
               const std::vector<double>& outputs, bool keep, bool variational, const std::vector<Impulse>& kicks,
               double ca_limit, bool detect, bool nbody, bool watchdog, double watchdog_eps) {
                RunOptions o;
                o.outputs = outputs;
                o.keep_trajectory = keep;
                o.variational = variational;
                o.impulses = kicks;
                o.ca_limit_au = ca_limit;
                o.detect = detect;
                o.watchdog = watchdog;
                o.watchdog_eps = watchdog_eps;
                const std::vector<double> s = state_rows(state);
                const int npart = static_cast<int>(s.size() / 6);
                RunResult r;
                {
                    py::gil_scoped_release nogil;
                    r = nbody ? p.run_nbody(t0, s, ng, t1, o) : p.run(t0, s, ng, t1, o);
                }
                return run_to_dict(std::move(r), outputs.size(), npart, variational);
            },
            py::arg("t0"), py::arg("state"), py::arg("nongrav"), py::arg("t1"),
            py::arg("outputs") = std::vector<double>(), py::arg("keep_trajectory") = false,
            py::arg("variational") = false, py::arg("impulses") = std::vector<Impulse>(),
            py::arg("ca_limit_au") = 0.05, py::arg("detect") = true, py::arg("nbody") = false,
            py::arg("watchdog") = false, py::arg("watchdog_eps") = 1e-14)
        .def("acceleration", [](const Propagator& p, double t, const Arr& r, const Arr& v, const NonGrav& ng) {
            return arr(p.acceleration(t, vec(r), vec(v), ng));
        });

    m.def("opik_bplane", [](const Arr& r, const Arr& v, const Arr& ve) {
        const BPlane b = opik_bplane(vec(r), vec(v), vec(ve));
        py::dict d;
        d["xi"] = b.xi; d["zeta"] = b.zeta; d["b"] = b.b; d["b_capture"] = b.b_capture; d["v_inf"] = b.v_inf;
        d["s_hat"] = arr(b.s_hat); d["xi_hat"] = arr(b.xi_hat); d["zeta_hat"] = arr(b.zeta_hat);
        d["hyperbolic"] = b.hyperbolic;
        return d;
    });

    // ---- time and frames ---------------------------------------------------
    py::class_<EopTable, std::shared_ptr<EopTable>>(m, "EopTable")
        .def(py::init<>())
        .def("set", &EopTable::set)
        .def("at", [](const EopTable& e, double mjd) {
            const auto s = e.at(mjd);
            py::dict d;
            d["xp"] = s.xp; d["yp"] = s.yp; d["dut1"] = s.dut1; d["dX"] = s.dX; d["dY"] = s.dY;
            d["in_range"] = s.in_range;
            return d;
        });
    m.def("tai_minus_utc", &tai_minus_utc);
    m.def("utc_to_tdb", py::vectorize([](double jd) { return utc_to_tdb(jd); }));
    m.def("tdb_to_utc", py::vectorize([](double t) { return tdb_to_utc(t); }));
    m.def("tt_minus_tdb_seconds", py::vectorize([](double t) { return tt_minus_tdb_seconds(t); }));
    m.def("itrs_to_gcrs_matrix", [](double jd, const EopTable& eop) {
        const auto mat = itrs_to_gcrs_matrix(jd, eop);
        return make({mat.begin(), mat.end()}, {3, 3});
    });
    m.def("site_gcrs", [](const Arr& jd, const Arr& itrs, const EopTable& eop) {
        const py::ssize_t n = jd.size();
        if (itrs.size() != 3 && itrs.size() != 3 * n) throw std::runtime_error("itrs must be (3,) or (n, 3)");
        std::vector<Vec3> r(n), v(n);
        for (py::ssize_t i = 0; i < n; ++i) {
            const double* p = itrs.data() + (itrs.size() == 3 ? 0 : 3 * i);
            const SiteState s = site_gcrs(jd.data()[i], {p[0], p[1], p[2]}, eop);
            r[i] = s.r;
            v[i] = s.v;
        }
        return py::make_tuple(vecs(r), vecs(v));
    });

    // ---- shapes and thermophysics -----------------------------------------
    py::class_<Mesh>(m, "Mesh")
        .def_static("load", &Mesh::load)
        .def_static("ellipsoid", &Mesh::ellipsoid, py::arg("a"), py::arg("b"), py::arg("c"),
                    py::arg("subdivisions") = 3)
        .def_static("from_arrays", [](const Arr& v, const py::array_t<int, py::array::c_style | py::array::forcecast>& f) {
            Mesh mesh;
            for (py::ssize_t i = 0; i < v.shape(0); ++i)
                mesh.vertices.push_back({v.at(i, 0), v.at(i, 1), v.at(i, 2)});
            for (py::ssize_t i = 0; i < f.shape(0); ++i) mesh.faces.push_back({f.at(i, 0), f.at(i, 1), f.at(i, 2)});
            mesh.build();
            return mesh;
        })
        .def("scale", &Mesh::scale)
        .def_property_readonly("vertices", [](const Mesh& s) { return vecs(s.vertices); })
        .def_property_readonly("faces", [](const Mesh& s) {
            py::array_t<int> a({static_cast<py::ssize_t>(s.faces.size()), static_cast<py::ssize_t>(3)});
            int* p = a.mutable_data();
            for (const auto& t : s.faces)
                for (int i : t) *p++ = i;
            return a;
        })
        .def_property_readonly("normals", [](const Mesh& s) { return vecs(s.normal); })
        .def_property_readonly("centroids", [](const Mesh& s) { return vecs(s.centroid); })
        .def_property_readonly("areas", [](const Mesh& s) { return make(s.area, {(py::ssize_t)s.area.size()}); })
        .def_property_readonly("volume", [](const Mesh& s) { return s.volume; })
        .def_property_readonly("center_of_mass", [](const Mesh& s) { return arr(s.center_of_mass); })
        .def_property_readonly("equivalent_radius", &Mesh::equivalent_radius)
        .def("inertia", [](const Mesh& s) {
            const auto I = s.inertia();
            return make({I.begin(), I.end()}, {3, 3});
        })
        .def("occluded", [](const Mesh& s, const Arr& o, const Arr& d, int skip) {
            return s.occluded(vec(o), vec(d), skip);
        }, py::arg("origin"), py::arg("direction"), py::arg("skip") = -1);

    py::class_<ThermalConfig>(m, "ThermalConfig")
        .def(py::init<>())
        .def_readwrite("thermal_inertia", &ThermalConfig::thermal_inertia)
        .def_readwrite("surface_density", &ThermalConfig::surface_density)
        .def_readwrite("heat_capacity", &ThermalConfig::heat_capacity)
        .def_readwrite("bond_albedo", &ThermalConfig::bond_albedo)
        .def_readwrite("emissivity", &ThermalConfig::emissivity)
        .def_readwrite("period_s", &ThermalConfig::period_s)
        .def_readwrite("n_depth", &ThermalConfig::n_depth)
        .def_readwrite("depth_skins", &ThermalConfig::depth_skins)
        .def_readwrite("n_time", &ThermalConfig::n_time)
        .def_readwrite("max_rotations", &ThermalConfig::max_rotations)
        .def_readwrite("tolerance_K", &ThermalConfig::tolerance_K)
        .def_readwrite("shadowing", &ThermalConfig::shadowing)
        .def_readwrite("self_heating", &ThermalConfig::self_heating);
    m.def("facet_flux", [](const Mesh& mesh, const ThermalConfig& c, double r, const Arr& sun, const Arr& pole) {
        const auto f = facet_flux(mesh, c, r, vec(sun), vec(pole));
        return make(f, {c.n_time, (py::ssize_t)mesh.faces.size()});
    });
    m.def("solve_thermal", [](const Mesh& mesh, const ThermalConfig& c, double r, const Arr& sun, const Arr& pole) {
        const Vec3 s = vec(sun), p = vec(pole);
        ThermalResult res;
        {
            py::gil_scoped_release nogil;
            res = solve_thermal(mesh, c, r, s, p);
        }
        py::dict d;
        d["surface_T"] = make(res.surface_T, {res.n_time, res.n_faces});
        d["force"] = make(res.force, {res.n_time, 3});
        d["torque"] = make(res.torque, {res.n_time, 3});
        d["mean_force"] = arr(res.mean_force);
        d["mean_torque_body"] = arr(res.mean_torque_body);
        d["energy_balance"] = res.energy_balance;
        d["rotations"] = res.rotations;
        d["skin_depth_m"] = res.skin_depth_m;
        return d;
    });
#ifdef NEA_WITH_CUDA
    m.def("solve_thermal_cuda", [](const Arr& flux, const ThermalConfig& c, int rotations) {
        if (flux.ndim() != 2) throw std::runtime_error("flux must be (n_time, n_faces)");
        const auto out = solve_thermal_cuda(flat(flux), (int)flux.shape(0), (int)flux.shape(1), make_grid(c), rotations);
        return make(out, {flux.shape(0), flux.shape(1)});
    });
#endif

    // ---- spin, entry, targeting ---------------------------------------------
    m.def(
        "integrate_spin",
        [](const std::array<double, 3>& I, const std::array<double, 4>& q0, const Arr& w0, double t0, double t1,
           double dt_s, int store_every, const Arr& rel_t, const Arr& rel_r, const Arr& rel_v, double mu) {
            const auto r = integrate_spin(I, q0, vec(w0), t0, t1, dt_s, store_every, flat(rel_t), flat(rel_r),
                                          flat(rel_v), mu);
            const auto n = static_cast<py::ssize_t>(r.t.size());
            py::dict d;
            d["t"] = make(r.t, {n});
            d["q"] = make(r.q, {n, 4});
            d["w"] = make(r.w, {n, 3});
            d["L"] = make(r.L, {n, 3});
            d["energy"] = make(r.energy, {n});
            return d;
        },
        py::arg("inertia"), py::arg("q0"), py::arg("w0"), py::arg("t0"), py::arg("t1"), py::arg("dt_s") = 60.0,
        py::arg("store_every") = 60, py::arg("rel_t") = Arr(0), py::arg("rel_r") = Arr(0),
        py::arg("rel_v") = Arr(0), py::arg("mu") = GM_EARTH);

    py::class_<EntryConfig>(m, "EntryConfig")
        .def(py::init<>())
        .def_readwrite("diameter_m", &EntryConfig::diameter_m)
        .def_readwrite("density", &EntryConfig::density)
        .def_readwrite("velocity", &EntryConfig::velocity)
        .def_readwrite("angle_deg", &EntryConfig::angle_deg)
        .def_readwrite("strength_Pa", &EntryConfig::strength_Pa)
        .def_readwrite("drag_cd", &EntryConfig::drag_cd)
        .def_readwrite("heat_transfer", &EntryConfig::heat_transfer)
        .def_readwrite("ablation_Q", &EntryConfig::ablation_Q)
        .def_readwrite("pancake_limit", &EntryConfig::pancake_limit)
        .def_readwrite("scale_height", &EntryConfig::scale_height);
    m.def("simulate_entry", [](const EntryConfig& c, int fragments) {
        const EntryResult e = simulate_entry(c);
        const auto n = static_cast<py::ssize_t>(e.t.size());
        py::dict d;
        d["t"] = make(e.t, {n}); d["h"] = make(e.h, {n}); d["v"] = make(e.v, {n}); d["mass"] = make(e.mass, {n});
        d["radius"] = make(e.radius, {n}); d["angle"] = make(e.angle, {n});
        d["downrange"] = make(e.downrange, {n}); d["dEdh"] = make(e.dEdh, {n});
        d["entry_energy_Mt"] = e.entry_energy_Mt;
        d["airburst"] = e.airburst;
        d["airburst_alt_m"] = e.airburst_alt_m;
        d["airburst_downrange_m"] = e.airburst_downrange_m;
        d["deposited_Mt"] = e.deposited_Mt;
        d["ground_velocity"] = e.ground_velocity;
        d["ground_mass"] = e.ground_mass;
        if (fragments > 1) {
            const StrewnField f = strewn_field(c, e, fragments);
            const auto nf = static_cast<py::ssize_t>(f.mass_kg.size());
            py::dict s;
            s["mass_kg"] = make(f.mass_kg, {nf});
            s["downrange_m"] = make(f.downrange_m, {nf});
            s["cross_m"] = make(f.cross_m, {nf});
            s["center_m"] = f.center_m;
            s["semi_major_m"] = f.semi_major_m;
            s["semi_minor_m"] = f.semi_minor_m;
            d["strewn"] = s;
        }
        return d;
    }, py::arg("config"), py::arg("fragments") = 0);
    m.def("overpressure", &overpressure);
    m.def("overpressure_collins", &overpressure_collins);
    m.def("overpressure_radius", &overpressure_radius);

    m.def(
        "lambert",
        [](const Arr& r1, const Arr& r2, double tof, double mu, bool retrograde, int max_revs) {
            py::list out;
            for (const auto& s : lambert(vec(r1), vec(r2), tof, mu, retrograde, max_revs)) {
                py::dict d;
                d["v1"] = arr(s.v1); d["v2"] = arr(s.v2); d["revs"] = s.revs; d["x"] = s.x;
                out.append(d);
            }
            return out;
        },
        py::arg("r1"), py::arg("r2"), py::arg("tof"), py::arg("mu"), py::arg("retrograde") = false,
        py::arg("max_revs") = 0);
    m.def("kinetic_impulse", &kinetic_impulse);
    m.def("tractor_accel", &tractor_accel);

    // ---- orbit determination ----------------------------------------------
    py::class_<Observation>(m, "Observation")
        .def(py::init<>())
        .def_readwrite("type", &Observation::type)
        .def_readwrite("t", &Observation::t)
        .def_readwrite("jd_utc", &Observation::jd_utc)
        .def_readwrite("value1", &Observation::value1)
        .def_readwrite("value2", &Observation::value2)
        .def_readwrite("sigma1", &Observation::sigma1)
        .def_readwrite("sigma2", &Observation::sigma2)
        .def_readwrite("freq_hz", &Observation::freq_hz)
        .def_property("obs_r", [](const Observation& o) { return arr(o.obs_r); },
                      [](Observation& o, const Arr& a) { o.obs_r = vec(a); })
        .def_property("obs_v", [](const Observation& o) { return arr(o.obs_v); },
                      [](Observation& o, const Arr& a) { o.obs_v = vec(a); })
        .def_property("tx_itrs_km", [](const Observation& o) { return arr(o.tx_itrs_km); },
                      [](Observation& o, const Arr& a) { o.tx_itrs_km = vec(a); });

    m.def("predict_observations", [](const Propagator& p, const EopTable& eop, double epoch, const Arr& state,
                                     const NonGrav& ng, const std::vector<Observation>& obs) {
        std::vector<Predicted> r;
        const auto s = flat(state);
        {
            py::gil_scoped_release nogil;
            r = predict_observations(p, eop, epoch, s, ng, obs);
        }
        const auto n = static_cast<py::ssize_t>(r.size());
        Arr v1(n), v2(n), t(n), range(n);
        for (py::ssize_t i = 0; i < n; ++i) {
            v1.mutable_data()[i] = r[i].value1;
            v2.mutable_data()[i] = r[i].value2;
            t.mutable_data()[i] = r[i].t_reference;
            range.mutable_data()[i] = r[i].range_au;
        }
        py::dict d;
        d["value1"] = v1; d["value2"] = v2; d["t_reference"] = t; d["range_au"] = range;
        return d;
    });

    py::class_<OdOptions>(m, "OdOptions")
        .def(py::init<>())
        .def_readwrite("estimate_A2", &OdOptions::estimate_A2)
        .def_readwrite("max_iterations", &OdOptions::max_iterations)
        .def_readwrite("reject_chi", &OdOptions::reject_chi)
        .def_readwrite("prior_sigma_A2", &OdOptions::prior_sigma_A2)
        .def_readwrite("estimate_A1", &OdOptions::estimate_A1)
        .def_readwrite("estimate_A3", &OdOptions::estimate_A3)
        .def_readwrite("recover_chi", &OdOptions::recover_chi)
        .def_readwrite("studentized", &OdOptions::studentized)
        .def_readwrite("reject_radar", &OdOptions::reject_radar)
        .def_readwrite("quarantine", &OdOptions::quarantine)
        .def_readwrite("convergence", &OdOptions::convergence);

    m.def("determine_orbit", [](const Propagator& p, const EopTable& eop, double epoch, const Arr& guess,
                                const NonGrav& ng, const std::vector<Observation>& obs, const OdOptions& opt) {
        OdResult r;
        const auto g = flat(guess);
        {
            py::gil_scoped_release nogil;
            r = determine_orbit(p, eop, epoch, g, ng, obs, opt);
        }
        const auto n = static_cast<py::ssize_t>(obs.size());
        py::dict d;
        d["state"] = make(r.state, {6});
        d["A2"] = r.A2;
        d["A1"] = r.A1;
        d["A3"] = r.A3;
        d["covariance"] = make(r.covariance, {7, 7});
        d["full_covariance"] = make(r.full_covariance, {9, 9});
        d["chi"] = make(r.chi, {n});
        d["leverage"] = make(r.leverage, {n});
        d["residual1"] = make(r.residual1, {n});
        d["residual2"] = make(r.residual2, {n});
        py::array_t<bool> used(n);
        for (py::ssize_t i = 0; i < n; ++i) used.mutable_data()[i] = r.used[i] != 0;
        d["used"] = used;
        d["rms"] = r.rms;
        d["iterations"] = r.iterations;
        d["rejected"] = r.rejected;
        d["converged"] = r.converged;
        return d;
    });

    // ---- keyholes -------------------------------------------------------------
    py::class_<LovSpec>(m, "LovSpec")
        .def(py::init<>())
        .def_readwrite("epoch", &LovSpec::epoch)
        .def_readwrite("state", &LovSpec::state)
        .def_readwrite("direction", &LovSpec::direction)
        .def_readwrite("encounter_lo", &LovSpec::encounter_lo)
        .def_readwrite("encounter_hi", &LovSpec::encounter_hi)
        .def_readwrite("t_end", &LovSpec::t_end)
        .def_readwrite("later_limit_au", &LovSpec::later_limit_au)
        .def_readwrite("batch", &LovSpec::batch)
        .def_readwrite("threads", &LovSpec::threads);
    m.def("propagate_lov", [](const Propagator& p, const NonGrav& ng, const LovSpec& spec, const Arr& sigmas) {
        const auto s = flat(sigmas);
        std::vector<CloneResult> r;
        {
            py::gil_scoped_release nogil;
            r = propagate_lov(p, ng, spec, s);
        }
        return clones_to_dict(r);
    });
#ifdef NEA_WITH_CUDA
    m.def("propagate_lov_cuda", [](const Propagator& p, const NonGrav& ng, const LovSpec& spec, const Arr& sigmas) {
        return clones_to_dict(propagate_lov_cuda(p, ng, spec, flat(sigmas)));
    });
#endif
}
