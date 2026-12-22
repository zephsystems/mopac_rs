// ============================================================================
// MOPAC_RS SLANG AOT SHADER: CORE_REPULSION (FP64 NUCLEAR CORE-CORE ENERGY)
// Targets: Vulkan SPIR-V 1.3 (.spv) & NVIDIA CUDA PTX (.ptx + RTC fallback)
// License: Apache-2.0
// ============================================================================

struct GaussianParam {
    double a;
    double b;
    double c;
    double pad;
};

struct ElementGpuParams {
    double x;
    double y;
    double z;
    double gss;
    double alpha;
    double core_charge;
    double z_cbrt;
    uint z_num;
    uint num_gaussians;
    GaussianParam gaussians[4];
};

struct PushConstants {
    uint num_atoms;
    uint pad0;
    double ev_angstrom_factor;
};

double d_exp(double x) {
    if (x < -700.0lf) return 0.0lf;
    if (x > 700.0lf) return 1.0lf / 0.0lf;
#ifdef TARGET_CUDA
    return exp(x);
#else
    const double inv_ln2 = 1.44269504088896340736lf;
    const double ln2_hi = 0.69314718055994530942lf;
    const double ln2_lo = 2.31904681384629955842e-17lf;
    double k = floor(x * inv_ln2 + 0.5lf);
    double r = (x - k * ln2_hi) - k * ln2_lo;
    double p = 1.0lf / 362880.0lf;
    p = 1.0lf / 40320.0lf + r * p;
    p = 1.0lf / 5040.0lf + r * p;
    p = 1.0lf / 720.0lf + r * p;
    p = 1.0lf / 120.0lf + r * p;
    p = 1.0lf / 24.0lf + r * p;
    p = 1.0lf / 6.0lf + r * p;
    p = 0.5lf + r * p;
    p = 1.0lf + r * p;
    double val = 1.0lf + r * p;
    return ldexp(val, int(k));
#endif
}

void run_core_repulsion_f64(
    uint2 gid,
    PushConstants pc,
    StructuredBuffer<ElementGpuParams> atoms,
    RWStructuredBuffer<double> e_core_core
) {
    uint i = gid.x;
    uint j = gid.y;

    if (i >= pc.num_atoms || j >= pc.num_atoms) {
        return;
    }

    if (i == j) {
        e_core_core[i * pc.num_atoms + j] = 0.0lf;
        return;
    }

    double dx = atoms[i].x - atoms[j].x;
    double dy = atoms[i].y - atoms[j].y;
    double dz = atoms[i].z - atoms[j].z;
    double r2 = dx * dx + dy * dy + dz * dz;
    double r = sqrt(r2);

    if (r < 1e-10lf) {
        e_core_core[i * pc.num_atoms + j] = 0.0lf;
        return;
    }

    double gss_a = atoms[i].gss;
    double gss_b = atoms[j].gss;

    double rho_a = pc.ev_angstrom_factor / (2.0lf * gss_a);
    double rho_b = pc.ev_angstrom_factor / (2.0lf * gss_b);
    double rho_sum = rho_a + rho_b;
    double gamma = pc.ev_angstrom_factor / sqrt(r2 + rho_sum * rho_sum);

    double h_scale_a = 1.0lf;
    if ((atoms[i].z_num == 7u || atoms[i].z_num == 8u) && atoms[j].z_num == 1u) {
        h_scale_a = r;
    }
    double h_scale_b = 1.0lf;
    if ((atoms[j].z_num == 7u || atoms[j].z_num == 8u) && atoms[i].z_num == 1u) {
        h_scale_b = r;
    }

    double exp_a = h_scale_a * d_exp(-atoms[i].alpha * r);
    double exp_b = h_scale_b * d_exp(-atoms[j].alpha * r);
    double base_scale = 1.0lf + exp_a + exp_b;
    double base_rep = atoms[i].core_charge * atoms[j].core_charge * gamma * base_scale;

    double g_sum = 0.0lf;
    for (uint k = 0u; k < atoms[i].num_gaussians; ++k) {
        double dr = r - atoms[i].gaussians[k].c;
        double expnt = atoms[i].gaussians[k].b * dr * dr;
        if (expnt < 25.0lf) {
            g_sum += atoms[i].gaussians[k].a * d_exp(-expnt);
        }
    }
    for (uint k = 0u; k < atoms[j].num_gaussians; ++k) {
        double dr = r - atoms[j].gaussians[k].c;
        double expnt = atoms[j].gaussians[k].b * dr * dr;
        if (expnt < 25.0lf) {
            g_sum += atoms[j].gaussians[k].a * d_exp(-expnt);
        }
    }

    double gauss_term = (atoms[i].core_charge * atoms[j].core_charge / r) * g_sum;

    double ax = r / (atoms[i].z_cbrt + atoms[j].z_cbrt);
    double e_lj = 0.0lf;
    if (ax < 3.0lf) {
        double ax2 = ax * ax;
        double ax4 = ax2 * ax2;
        double ax12 = ax4 * ax4 * ax4;
        e_lj = min(1.0e-8lf / ax12, 1.0e5lf);
    }

    e_core_core[i * pc.num_atoms + j] = base_rep + gauss_term + e_lj;
}

#ifdef TARGET_CUDA
[shader("compute")]
[numthreads(16, 16, 1)]
void mopac_core_repulsion_f64(
    uint3 tid : SV_DispatchThreadID,
    uniform PushConstants pc,
    StructuredBuffer<ElementGpuParams> atoms,
    RWStructuredBuffer<double> e_core_core
) {
    run_core_repulsion_f64(tid.xy, pc, atoms, e_core_core);
}
#else
[[vk::push_constant]] PushConstants pc;
[[vk::binding(0, 0)]] StructuredBuffer<ElementGpuParams> atoms;
[[vk::binding(1, 0)]] RWStructuredBuffer<double> e_core_core;

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    run_core_repulsion_f64(tid.xy, pc, atoms, e_core_core);
}
#endif
