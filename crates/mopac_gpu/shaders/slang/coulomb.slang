// ============================================================================
// MOPAC_RS SLANG AOT SHADER: COULOMB (FP64 KLOPMAN-OHNO GAMMA_AB)
// Targets: Vulkan SPIR-V 1.3 (.spv) & NVIDIA CUDA PTX (.ptx + RTC fallback)
// License: Apache-2.0
// ============================================================================

struct AtomData {
    double x;
    double y;
    double z;
    double gss;
};

struct PushConstants {
    uint num_atoms;
    uint pad0;
    double ev_angstrom_factor;
};

void run_coulomb_f64(
    uint2 gid,
    PushConstants pc,
    StructuredBuffer<AtomData> atoms,
    RWStructuredBuffer<double> gamma_ab
) {
    uint i = gid.x;
    uint j = gid.y;
    if (i >= pc.num_atoms || j >= pc.num_atoms) {
        return;
    }

    double dx = atoms[i].x - atoms[j].x;
    double dy = atoms[i].y - atoms[j].y;
    double dz = atoms[i].z - atoms[j].z;
    double r2 = dx * dx + dy * dy + dz * dz;

    double gss_a = atoms[i].gss;
    double gss_b = atoms[j].gss;

    double rho_a = pc.ev_angstrom_factor / (2.0lf * gss_a);
    double rho_b = pc.ev_angstrom_factor / (2.0lf * gss_b);
    double rho_sum = rho_a + rho_b;

    double gamma = pc.ev_angstrom_factor / sqrt(r2 + rho_sum * rho_sum);
    gamma_ab[i * pc.num_atoms + j] = gamma;
}

#ifdef TARGET_CUDA
[shader("compute")]
[numthreads(16, 16, 1)]
void mopac_coulomb_f64(
    uint3 tid : SV_DispatchThreadID,
    uniform PushConstants pc,
    StructuredBuffer<AtomData> atoms,
    RWStructuredBuffer<double> gamma_ab
) {
    run_coulomb_f64(tid.xy, pc, atoms, gamma_ab);
}
#else
[[vk::push_constant]] PushConstants pc;
[[vk::binding(0, 0)]] StructuredBuffer<AtomData> atoms;
[[vk::binding(1, 0)]] RWStructuredBuffer<double> gamma_ab;

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    run_coulomb_f64(tid.xy, pc, atoms, gamma_ab);
}
#endif
