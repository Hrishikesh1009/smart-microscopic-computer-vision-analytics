// CUDA heat-diffusion kernel: one thread per surface facet, same cn_step() as
// the CPU solver. Sunlight flux (with shadows) is prepared on the host.
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "nea/cuda_launch.hpp"
#include "nea/thermal.hpp"

namespace nea {

namespace {

__global__ void heat_kernel(const double* flux, double* surface, int n_time, int n_faces, HeatGrid g,
                            int rotations) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_faces) return;
    double mean = 0.0;
    for (int k = 0; k < n_time; ++k) mean += flux[static_cast<size_t>(k) * n_faces + i];
    mean /= n_time;
    double T0 = pow(mean / (g.eps * STEFAN_BOLTZMANN), 0.25);
    if (T0 < 20.0) T0 = 20.0;
    double T[MAX_DEPTH];
    for (int z = 0; z < g.nz; ++z) T[z] = T0;
    for (int rot = 0; rot < rotations; ++rot)
        for (int k = 0; k < n_time; ++k) {
            const int kn = (k + 1) % n_time;
            cn_step(T, flux[static_cast<size_t>(k) * n_faces + i], flux[static_cast<size_t>(kn) * n_faces + i], g);
            if (rot == rotations - 1) surface[static_cast<size_t>(kn) * n_faces + i] = T[0];
        }
}

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

std::vector<double> solve_thermal_cuda(const std::vector<double>& flux, int n_time, int n_faces,
                                       const HeatGrid& grid, int rotations) {
    const size_t bytes = flux.size() * sizeof(double);
    double *d_flux = nullptr, *d_surf = nullptr;
    check(cudaMalloc(&d_flux, bytes), "cudaMalloc");
    check(cudaMalloc(&d_surf, bytes), "cudaMalloc");
    check(cudaMemcpy(d_flux, flux.data(), bytes, cudaMemcpyHostToDevice), "upload");
    const int block = 128;
    NEA_LAUNCH(heat_kernel, (n_faces + block - 1) / block, block, d_flux, d_surf, n_time, n_faces, grid, rotations);
    check(cudaGetLastError(), "heat_kernel launch");
    check(cudaDeviceSynchronize(), "heat_kernel");
    std::vector<double> out(flux.size());
    check(cudaMemcpy(out.data(), d_surf, bytes, cudaMemcpyDeviceToHost), "download");
    cudaFree(d_flux);
    cudaFree(d_surf);
    return out;
}

}  // namespace nea
