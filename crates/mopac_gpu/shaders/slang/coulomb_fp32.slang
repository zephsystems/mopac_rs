// ============================================================================
// MOPAC_RS SLANG AOT SHADER: COULOMB_FP32 (SINGLE-PRECISION HTVS GAMMA_AB)
// Targets: Vulkan SPIR-V 1.3 (.spv) & NVIDIA CUDA PTX (.ptx + RTC fallback)
// License: Apache-2.0
// ============================================================================

struct AtomDataFP32 {
    float x;
    float y;
    float z;
    float gss;
};

struct PushConstants {
    uint num_atoms;
    uint batch_offset;
    float ev_angstrom_factor;
    uint matrix_offset;
};

void run_coulomb_fp32(
    uint2 gid,
    PushConstants pc,
    StructuredBuffer<AtomDataFP32> atoms,
    RWStructuredBuffer<float> gamma_ab
) {
    uint i = gid.x;
    uint j = gid.y;
    if (i >= pc.num_atoms || j >= pc.num_atoms) {
        return;
    }

    uint idx_a = pc.batch_offset + i;
    uint idx_b = pc.batch_offset + j;

    float dx = atoms[idx_a].x - atoms[idx_b].x;
    float dy = atoms[idx_a].y - atoms[idx_b].y;
    float dz = atoms[idx_a].z - atoms[idx_b].z;
    float r2 = dx * dx + dy * dy + dz * dz;

    float gss_a = atoms[idx_a].gss;
    float gss_b = atoms[idx_b].gss;

    float rho_a = pc.ev_angstrom_factor / (2.0f * gss_a);
    float rho_b = pc.ev_angstrom_factor / (2.0f * gss_b);
    float rho_sum = rho_a + rho_b;

    float gamma = pc.ev_angstrom_factor * rsqrt(r2 + rho_sum * rho_sum);
    gamma_ab[pc.matrix_offset + i * pc.num_atoms + j] = gamma;
}

#ifdef TARGET_CUDA
[shader("compute")]
[numthreads(16, 16, 1)]
void mopac_coulomb_fp32(
    uint3 tid : SV_DispatchThreadID,
    uniform PushConstants pc,
    StructuredBuffer<AtomDataFP32> atoms,
    RWStructuredBuffer<float> gamma_ab
) {
    run_coulomb_fp32(tid.xy, pc, atoms, gamma_ab);
}
#else
[[vk::push_constant]] PushConstants pc;
[[vk::binding(0, 0)]] StructuredBuffer<AtomDataFP32> atoms;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> gamma_ab;

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    run_coulomb_fp32(tid.xy, pc, atoms, gamma_ab);
}
#endif
