// ============================================================================
// MOPAC_RS SLANG AOT SHADER: ORBITAL_GRID (3D STO WAVEFUNCTION VOXEL GRID)
// Targets: Vulkan SPIR-V 1.3 (.spv) & NVIDIA CUDA PTX (.ptx + RTC fallback)
// License: Apache-2.0
// ============================================================================

static const float CUTOFF_R2 = 144.0f; // 12.0 Bohr squared

struct AtomData {
    float x;
    float y;
    float z;
    float zs;
    float zp;
    float zd;
    float norm_s;
    float norm_p;
    float norm_d;
    uint z_num;
    uint offset;
    uint basis_type; // 0 = S, 1 = SP, 2 = SPD
};

struct PushConstants {
    uint nx;
    uint ny;
    uint nz;
    uint natoms;
    uint norbs;
    float origin_x;
    float origin_y;
    float origin_z;
    float step_bohr;
};

void run_orbital_grid(
    uint g_idx,
    PushConstants pc,
    StructuredBuffer<AtomData> atoms,
    StructuredBuffer<float> mo_coeffs,
    RWStructuredBuffer<float> grid_values
) {
    uint total_voxels = pc.nx * pc.ny * pc.nz;
    if (g_idx >= total_voxels) {
        return;
    }

    uint slice_size = pc.ny * pc.nz;
    uint ix = g_idx / slice_size;
    uint rem = g_idx % slice_size;
    uint iy = rem / pc.nz;
    uint iz = rem % pc.nz;

    float px = pc.origin_x + float(ix) * pc.step_bohr;
    float py = pc.origin_y + float(iy) * pc.step_bohr;
    float pz = pc.origin_z + float(iz) * pc.step_bohr;

    float psi = 0.0f;

    for (uint a = 0u; a < pc.natoms; ++a) {
        float dx = px - atoms[a].x;
        float dy = py - atoms[a].y;
        float dz = pz - atoms[a].z;
        float r2 = dx * dx + dy * dy + dz * dz;

        if (r2 <= CUTOFF_R2) {
            float r = sqrt(r2);
            uint z = atoms[a].z_num;
            uint off = atoms[a].offset;
            float zs = atoms[a].zs;
            float zp = atoms[a].zp;
            float norm_s = atoms[a].norm_s;
            float norm_p = atoms[a].norm_p;

            if (z == 1u) {
                float val_s = norm_s * exp(-zs * r);
                psi += mo_coeffs[off] * val_s;
            } else if (z <= 10u) {
                float exp_s = exp(-zs * r);
                float exp_p = exp(-zp * r);
                float val_s = norm_s * r * exp_s;
                float val_px = norm_p * dx * exp_p;
                float val_py = norm_p * dy * exp_p;
                float val_pz = norm_p * dz * exp_p;

                psi += mo_coeffs[off] * val_s;
                psi += mo_coeffs[off + 1u] * val_px;
                psi += mo_coeffs[off + 2u] * val_py;
                psi += mo_coeffs[off + 3u] * val_pz;
            } else {
                float exp_s = exp(-zs * r);
                float exp_p = exp(-zp * r);
                float val_s = norm_s * r2 * exp_s;
                float val_px = norm_p * dx * r * exp_p;
                float val_py = norm_p * dy * r * exp_p;
                float val_pz = norm_p * dz * r * exp_p;

                psi += mo_coeffs[off] * val_s;
                psi += mo_coeffs[off + 1u] * val_px;
                psi += mo_coeffs[off + 2u] * val_py;
                psi += mo_coeffs[off + 3u] * val_pz;
            }

            if (atoms[a].basis_type == 2u && atoms[a].zd > 1e-8f) {
                float exp_d = exp(-atoms[a].zd * r);
                float d_prefactor = atoms[a].norm_d * exp_d;
                float val_dx2y2 = 0.5f * d_prefactor * (dx * dx - dy * dy);
                float val_dxz = d_prefactor * dx * dz;
                float val_dz2 = 0.28867513459f * d_prefactor * (2.0f * dz * dz - dx * dx - dy * dy);
                float val_dyz = d_prefactor * dy * dz;
                float val_dxy = d_prefactor * dx * dy;

                psi += mo_coeffs[off + 4u] * val_dx2y2;
                psi += mo_coeffs[off + 5u] * val_dxz;
                psi += mo_coeffs[off + 6u] * val_dz2;
                psi += mo_coeffs[off + 7u] * val_dyz;
                psi += mo_coeffs[off + 8u] * val_dxy;
            }
        }
    }

    grid_values[g_idx] = psi;
}

#ifdef TARGET_CUDA
[shader("compute")]
[numthreads(64, 1, 1)]
void mopac_orbital_grid(
    uint3 tid : SV_DispatchThreadID,
    uniform PushConstants pc,
    StructuredBuffer<AtomData> atoms,
    StructuredBuffer<float> mo_coeffs,
    RWStructuredBuffer<float> grid_values
) {
    run_orbital_grid(tid.x, pc, atoms, mo_coeffs, grid_values);
}
#else
[[vk::push_constant]] PushConstants pc;
[[vk::binding(0, 0)]] StructuredBuffer<AtomData> atoms;
[[vk::binding(1, 0)]] StructuredBuffer<float> mo_coeffs;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> grid_values;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    run_orbital_grid(tid.x, pc, atoms, mo_coeffs, grid_values);
}
#endif
