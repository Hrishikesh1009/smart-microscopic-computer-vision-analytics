// Reader for NAIF DAF/SPK files containing type 2 or type 3 segments.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include "nea/ephemeris.hpp"

namespace nea {

namespace {
constexpr long REC = 1024;

template <class T>
T read_at(std::ifstream& f, long byte) {
    T v{};
    f.seekg(byte);
    f.read(reinterpret_cast<char*>(&v), sizeof(T));
    if (!f) throw std::runtime_error("SPK: unexpected end of file");
    return v;
}
}  // namespace

void Ephemeris::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open SPK kernel: " + path);

    char id[8];
    f.read(id, 8);
    if (std::strncmp(id, "DAF/SPK", 7) != 0 && std::strncmp(id, "NAIF/DAF", 8) != 0)
        throw std::runtime_error("not a DAF/SPK file: " + path);
    char fmt[8];
    f.seekg(88);
    f.read(fmt, 8);
    if (std::strncmp(fmt, "LTL-IEEE", 8) != 0)
        throw std::runtime_error("only little-endian SPK kernels are supported: " + path);

    const int nd = read_at<std::int32_t>(f, 8);
    const int ni = read_at<std::int32_t>(f, 12);
    if (nd != 2 || ni != 6) throw std::runtime_error("unexpected DAF summary format: " + path);
    long record = read_at<std::int32_t>(f, 76);
    const int ss = nd + (ni + 1) / 2;

    while (record > 0) {
        const long base = (record - 1) * REC;
        const double next = read_at<double>(f, base);
        const int nsum = static_cast<int>(read_at<double>(f, base + 16));
        for (int i = 0; i < nsum; ++i) {
            const long off = base + 24 + static_cast<long>(i) * ss * 8;
            Segment s{};
            s.view.et0 = read_at<double>(f, off);
            s.view.et1 = read_at<double>(f, off + 8);
            std::int32_t ic[6];
            f.seekg(off + 16);
            f.read(reinterpret_cast<char*>(ic), sizeof(ic));
            s.target = ic[0];
            s.center = ic[1];
            s.frame = ic[2];
            s.type = ic[3];
            if (s.type != 2 && s.type != 3) continue;
            const long start = ic[4], end = ic[5];  // 1-based double addresses
            const long n = end - start + 1;
            const long at = static_cast<long>(buf_.size());
            buf_.resize(at + n);
            f.seekg((start - 1) * 8);
            f.read(reinterpret_cast<char*>(buf_.data() + at), n * 8);
            if (!f) throw std::runtime_error("SPK: truncated segment in " + path);
            s.view.init = buf_[at + n - 4];
            s.view.intlen = buf_[at + n - 3];
            s.view.rsize = static_cast<int>(buf_[at + n - 2]);
            s.view.nrec = static_cast<int>(buf_[at + n - 1]);
            s.view.offset = at;
            // Type 3 stores velocity polynomials after position; the position
            // set is differentiated analytically, so only its size matters.
            s.view.ncoef = (s.view.rsize - 2) / (s.type == 2 ? 3 : 6);
            segs_.push_back(s);
        }
        record = static_cast<long>(next);
    }
}

const Segment* Ephemeris::find(int target, double et) const {
    // Later-loaded segments take precedence, matching SPICE behaviour.
    for (auto it = segs_.rbegin(); it != segs_.rend(); ++it)
        if (it->target == target && et >= it->view.et0 - 1.0 && et <= it->view.et1 + 1.0) return &*it;
    return nullptr;
}

bool Ephemeris::has(int naif_id) const {
    return std::any_of(segs_.begin(), segs_.end(), [&](const Segment& s) { return s.target == naif_id; });
}

ChainView Ephemeris::chain(int naif_id, double t_days) const {
    ChainView c;
    const double et = t_days * DAY_S;
    int body = naif_id;
    while (body != 0) {
        const Segment* s = find(body, et);
        if (!s)
            throw std::runtime_error("no SPK data for body " + std::to_string(body) + " at JD " +
                                     std::to_string(t_days + JD_J2000));
        if (c.n == 3) throw std::runtime_error("SPK chain too long");
        c.seg[c.n++] = s->view;
        body = s->center;
    }
    return c;
}

std::array<double, 2> Ephemeris::coverage(const std::vector<int>& ids) const {
    double lo = -1e300, hi = 1e300;
    for (int id : ids) {
        int body = id;
        while (body != 0) {
            double a = 1e300, b = -1e300;
            int center = -1;
            for (const auto& s : segs_)
                if (s.target == body) {
                    a = std::min(a, s.view.et0);
                    b = std::max(b, s.view.et1);
                    center = s.center;
                }
            if (center < 0) throw std::runtime_error("no SPK data for body " + std::to_string(body));
            lo = std::max(lo, a / DAY_S);
            hi = std::min(hi, b / DAY_S);
            body = center;
        }
    }
    return {lo, hi};
}

void Ephemeris::state(int naif_id, double t_days, Vec3& r, Vec3& v, Vec3& a) const {
    const ChainView c = chain(naif_id, t_days);
    chain_state(c, buf_.data(), t_days, r, v, a);
}

Vec3 Ephemeris::position(int naif_id, double t_days) const {
    Vec3 r, v, a;
    state(naif_id, t_days, r, v, a);
    return r;
}

}  // namespace nea
