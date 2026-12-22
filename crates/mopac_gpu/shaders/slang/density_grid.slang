// ============================================================================
// MOPAC_RS SLANG AOT SHADER: DENSITY_GRID (3D TOTAL ELECTRON DENSITY CUBE)
// Targets: Vulkan SPIR-V 1.3 (.spv) & NVIDIA CUDA PTX (.ptx + RTC fallback)
// License: Apache-2.0
// ============================================================================

static const float CUTOFF_R2 = 144.0f;
static const uint MAX_ACTIVE_ATOMS = 64u;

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
    uint basis_type;
};

struct ActiveAtom {
    uint offset;
    uint count;
    float vals[9];
    float pad;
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

ActiveAtom eval_active_atom(
    StructuredBuffer<AtomData> atoms,
    uint a,
    float dx,
    float dy,
    float dz,
    float r2
) {
    ActiveAtom item;
    [ForceUnroll]
    for (int k = 0; k < 9; ++k) {
        item.vals[k] = 0.0f;
    }
    item.pad = 0.0f;

    float r = sqrt(r2);
    uint z = atoms[a].z_num;
    float zs = atoms[a].zs;
    float zp = atoms[a].zp;
    float norm_s = atoms[a].norm_s;
    float norm_p = atoms[a].norm_p;

    item.offset = atoms[a].offset;

    if (z == 1u) {
        item.count = 1u;
        item.vals[0] = norm_s * exp(-zs * r);
    } else if (z <= 10u) {
        float exp_s = exp(-zs * r);
        float exp_p = exp(-zp * r);
        item.count = 4u;
        item.vals[0] = norm_s * r * exp_s;
        item.vals[1] = norm_p * dx * exp_p;
        item.vals[2] = norm_p * dy * exp_p;
        item.vals[3] = norm_p * dz * exp_p;
    } else {
        float exp_s = exp(-zs * r);
        float exp_p = exp(-zp * r);
        item.count = 4u;
        item.vals[0] = norm_s * r2 * exp_s;
        item.vals[1] = norm_p * dx * r * exp_p;
        item.vals[2] = norm_p * dy * r * exp_p;
        item.vals[3] = norm_p * dz * r * exp_p;
    }

    if (atoms[a].basis_type == 2u && atoms[a].zd > 1e-8f) {
        float exp_d = exp(-atoms[a].zd * r);
        float d_prefactor = atoms[a].norm_d * exp_d;
        item.count = 9u;
        item.vals[4] = 0.5f * d_prefactor * (dx * dx - dy * dy);
        item.vals[5] = d_prefactor * dx * dz;
        item.vals[6] = 0.28867513459f * d_prefactor * (2.0f * dz * dz - dx * dx - dy * dy);
        item.vals[7] = d_prefactor * dy * dz;
        item.vals[8] = d_prefactor * dx * dy;
    }

    return item;
}

void run_density_grid(
    uint g_idx,
    PushConstants pc,
    StructuredBuffer<AtomData> atoms,
    StructuredBuffer<float> density_matrix,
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

    ActiveAtom active_atoms[MAX_ACTIVE_ATOMS];
    float rho = 0.0f;
    uint cursor_a = 0u;

    while (cursor_a < pc.natoms) {
        uint n_active = 0u;
        while (cursor_a < pc.natoms && n_active < MAX_ACTIVE_ATOMS) {
            float dx = px - atoms[cursor_a].x;
            float dy = py - atoms[cursor_a].y;
            float dz = pz - atoms[cursor_a].z;
            float r2 = dx * dx + dy * dy + dz * dz;

            if (r2 <= CUTOFF_R2) {
                active_atoms[n_active] = eval_active_atom(atoms, cursor_a, dx, dy, dz, r2);
                n_active++;
            }
            cursor_a++;
        }

        if (n_active == 0u) {
            break;
        }

        for (uint i = 0u; i < n_active; ++i) {
            uint off_i = active_atoms[i].offset;
            uint count_i = active_atoms[i].count;

            for (uint j = 0u; j < n_active; ++j) {
                uint off_j = active_atoms[j].offset;
                uint count_j = active_atoms[j].count;

                for (uint ki = 0u; ki < count_i; ++ki) {
                    float v_mu = active_atoms[i].vals[ki];
                    if (abs(v_mu) > 1e-7f) {
                        uint mu = off_i + ki;
                        uint row_offset = mu * pc.norbs;

                        for (uint kj = 0u; kj < count_j; ++kj) {
                            float v_nu = active_atoms[j].vals[kj];
                            if (abs(v_nu) > 1e-7f) {
                                uint nu = off_j + kj;
                                float p_elem = density_matrix[row_offset + nu];
                                rho += p_elem * v_mu * v_nu;
                            }
                        }
                    }
                }
            }
        }

        for (uint b = cursor_a; b < pc.natoms; ++b) {
            float dx = px - atoms[b].x;
            float dy = py - atoms[b].y;
            float dz = pz - atoms[b].z;
            float r2 = dx * dx + dy * dy + dz * dz;

            if (r2 <= CUTOFF_R2) {
                ActiveAtom atom_b = eval_active_atom(atoms, b, dx, dy, dz, r2);
                uint off_b = atom_b.offset;
                uint count_b = atom_b.count;

                for (uint i = 0u; i < n_active; ++i) {
                    uint off_i = active_atoms[i].offset;
                    uint count_i = active_atoms[i].count;

                    for (uint ki = 0u; ki < count_i; ++ki) {
                        float v_mu = active_atoms[i].vals[ki];
                        if (abs(v_mu) > 1e-7f) {
                            uint mu = off_i + ki;
                            uint row_mu = mu * pc.norbs;

                            for (uint kb = 0u; kb < count_b; ++kb) {
                                float v_nu = atom_b.vals[kb];
                                if (abs(v_nu) > 1e-7f) {
                                    uint nu = off_b + kb;
                                    float p_sum = density_matrix[row_mu + nu]
                                        + density_matrix[nu * pc.norbs + mu];
                                    rho += p_sum * v_mu * v_nu;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    grid_values[g_idx] = rho;
}

#ifdef TARGET_CUDA
[shader("compute")]
[numthreads(64, 1, 1)]
void mopac_density_grid(
    uint3 tid : SV_DispatchThreadID,
    uniform PushConstants pc,
    StructuredBuffer<AtomData> atoms,
    StructuredBuffer<float> density_matrix,
    RWStructuredBuffer<float> grid_values
) {
    run_density_grid(tid.x, pc, atoms, density_matrix, grid_values);
}
#else
[[vk::push_constant]] PushConstants pc;
[[vk::binding(0, 0)]] StructuredBuffer<AtomData> atoms;
[[vk::binding(1, 0)]] StructuredBuffer<float> density_matrix;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> grid_values;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    run_density_grid(tid.x, pc, atoms, density_matrix, grid_values);
}
#endif
