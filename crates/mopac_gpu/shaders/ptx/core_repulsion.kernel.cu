

#line 7 "mopac_slang/core_repulsion.slang"
struct GaussianParam_0
{
    double a_0;
    double b_0;
    double c_0;
    double pad_0;
};


#line 72
static __device__ GaussianParam_0 slang_ldg_0(GaussianParam_0 * ptr_0)
{

#line 72
    double _S1 = __ldg(&ptr_0->a_0);

#line 72
    double _S2 = __ldg(&ptr_0->b_0);

#line 72
    double _S3 = __ldg(&ptr_0->c_0);

#line 72
    double _S4 = __ldg(&ptr_0->pad_0);

#line 72
    GaussianParam_0 _S5 = { _S1, _S2, _S3, _S4 };

#line 72
    return _S5;
}


#line 33
static __device__ double d_exp_0(double x_0)
{

#line 34
    if(x_0 < -700.0)
    {

#line 34
        return 0.0;
    }

#line 35
    if(x_0 > 700.0)
    {

#line 35
        return SLANG_INFINITY;
    }
    return (F64_exp((x_0)));
}


#line 27
struct PushConstants_0
{
    uint num_atoms_0;
    uint pad0_0;
    double ev_angstrom_factor_0;
};


#line 14
struct ElementGpuParams_0
{
    double x_1;
    double y_0;
    double z_0;
    double gss_0;
    double alpha_0;
    double core_charge_0;
    double z_cbrt_0;
    uint z_num_0;
    uint num_gaussians_0;
    FixedArray<GaussianParam_0, 4>  gaussians_0;
};


#line 58
static __device__ void run_core_repulsion_f64_0(uint2  gid_0, PushConstants_0 * pc_0, StructuredBuffer<ElementGpuParams_0> atoms_0, RWStructuredBuffer<double> e_core_core_0)
{

#line 64
    uint i_0 = gid_0.x;
    uint j_0 = gid_0.y;

#line 65
    uint _S6 = pc_0->num_atoms_0;

#line 65
    bool _S7;

    if(i_0 >= (pc_0->num_atoms_0))
    {

#line 67
        _S7 = true;

#line 67
    }
    else
    {

#line 67
        _S7 = j_0 >= _S6;

#line 67
    }

#line 67
    if(_S7)
    {

#line 68
        return;
    }

    if(i_0 == j_0)
    {

#line 72
        *(&(e_core_core_0)[i_0 * _S6 + j_0]) = 0.0;
        return;
    }

#line 73
    double _S8 = __ldg(&(&(atoms_0)[i_0])->x_1);

#line 73
    double _S9 = __ldg(&(&(atoms_0)[j_0])->x_1);


    double dx_0 = _S8 - _S9;

#line 76
    double _S10 = __ldg(&(&(atoms_0)[i_0])->y_0);

#line 76
    double _S11 = __ldg(&(&(atoms_0)[j_0])->y_0);
    double dy_0 = _S10 - _S11;

#line 77
    double _S12 = __ldg(&(&(atoms_0)[i_0])->z_0);

#line 77
    double _S13 = __ldg(&(&(atoms_0)[j_0])->z_0);
    double dz_0 = _S12 - _S13;
    double r2_0 = dx_0 * dx_0 + dy_0 * dy_0 + dz_0 * dz_0;
    double r_0 = (F64_sqrt((r2_0)));

    if(r_0 < 1.00000000000000004e-10)
    {

#line 83
        *(&(e_core_core_0)[i_0 * _S6 + j_0]) = 0.0;
        return;
    }

#line 84
    double _S14 = __ldg(&(&(atoms_0)[i_0])->gss_0);

#line 84
    double _S15 = __ldg(&(&(atoms_0)[j_0])->gss_0);

#line 92
    double rho_sum_0 = pc_0->ev_angstrom_factor_0 / (2.0 * _S14) + pc_0->ev_angstrom_factor_0 / (2.0 * _S15);
    double gamma_0 = pc_0->ev_angstrom_factor_0 / (F64_sqrt((r2_0 + rho_sum_0 * rho_sum_0)));

#line 93
    uint _S16 = __ldg(&(&(atoms_0)[i_0])->z_num_0);


    if(_S16 == 7U)
    {

#line 96
        _S7 = true;

#line 96
    }
    else
    {

#line 96
        uint _S17 = __ldg(&(&(atoms_0)[i_0])->z_num_0);

#line 96
        _S7 = _S17 == 8U;

#line 96
    }

#line 96
    if(_S7)
    {

#line 96
        uint _S18 = __ldg(&(&(atoms_0)[j_0])->z_num_0);

#line 96
        _S7 = _S18 == 1U;

#line 96
    }
    else
    {

#line 96
        _S7 = false;

#line 96
    }

#line 96
    double h_scale_a_0;

#line 96
    if(_S7)
    {

#line 96
        h_scale_a_0 = r_0;

#line 96
    }
    else
    {

#line 96
        h_scale_a_0 = 1.0;

#line 96
    }

#line 96
    uint _S19 = __ldg(&(&(atoms_0)[j_0])->z_num_0);



    if(_S19 == 7U)
    {

#line 100
        _S7 = true;

#line 100
    }
    else
    {

#line 100
        uint _S20 = __ldg(&(&(atoms_0)[j_0])->z_num_0);

#line 100
        _S7 = _S20 == 8U;

#line 100
    }

#line 100
    if(_S7)
    {

#line 100
        uint _S21 = __ldg(&(&(atoms_0)[i_0])->z_num_0);

#line 100
        _S7 = _S21 == 1U;

#line 100
    }
    else
    {

#line 100
        _S7 = false;

#line 100
    }

#line 100
    double h_scale_b_0;

#line 100
    if(_S7)
    {

#line 100
        h_scale_b_0 = r_0;

#line 100
    }
    else
    {

#line 100
        h_scale_b_0 = 1.0;

#line 100
    }

#line 100
    double _S22 = __ldg(&(&(atoms_0)[i_0])->alpha_0);



    double exp_a_0 = h_scale_a_0 * d_exp_0(- _S22 * r_0);

#line 104
    double _S23 = __ldg(&(&(atoms_0)[j_0])->alpha_0);

    double base_scale_0 = 1.0 + exp_a_0 + h_scale_b_0 * d_exp_0(- _S23 * r_0);

#line 106
    double _S24 = __ldg(&(&(atoms_0)[i_0])->core_charge_0);

#line 106
    double _S25 = __ldg(&(&(atoms_0)[j_0])->core_charge_0);
    double base_rep_0 = _S24 * _S25 * gamma_0 * base_scale_0;

#line 107
    uint k_0 = 0U;

#line 107
    double g_sum_0 = 0.0;


    for(;;)
    {

#line 110
        uint _S26 = __ldg(&(&(atoms_0)[i_0])->num_gaussians_0);

#line 110
        if(k_0 < _S26)
        {
        }
        else
        {

#line 110
            break;
        }

#line 110
        GaussianParam_0 _S27 = slang_ldg_0(&(&(atoms_0)[i_0])->gaussians_0[k_0]);
        double dr_0 = r_0 - _S27.c_0;

#line 111
        GaussianParam_0 _S28 = slang_ldg_0(&(&(atoms_0)[i_0])->gaussians_0[k_0]);
        double expnt_0 = _S28.b_0 * dr_0 * dr_0;
        if(expnt_0 < 25.0)
        {

#line 113
            GaussianParam_0 _S29 = slang_ldg_0(&(&(atoms_0)[i_0])->gaussians_0[k_0]);

#line 113
            g_sum_0 = g_sum_0 + _S29.a_0 * d_exp_0(- expnt_0);

#line 113
        }

#line 110
        k_0 = k_0 + 1U;

#line 110
    }

#line 110
    k_0 = 0U;

#line 117
    for(;;)
    {

#line 117
        uint _S30 = __ldg(&(&(atoms_0)[j_0])->num_gaussians_0);

#line 117
        if(k_0 < _S30)
        {
        }
        else
        {

#line 117
            break;
        }

#line 117
        GaussianParam_0 _S31 = slang_ldg_0(&(&(atoms_0)[j_0])->gaussians_0[k_0]);
        double dr_1 = r_0 - _S31.c_0;

#line 118
        GaussianParam_0 _S32 = slang_ldg_0(&(&(atoms_0)[j_0])->gaussians_0[k_0]);
        double expnt_1 = _S32.b_0 * dr_1 * dr_1;
        if(expnt_1 < 25.0)
        {

#line 120
            GaussianParam_0 _S33 = slang_ldg_0(&(&(atoms_0)[j_0])->gaussians_0[k_0]);

#line 120
            g_sum_0 = g_sum_0 + _S33.a_0 * d_exp_0(- expnt_1);

#line 120
        }

#line 117
        k_0 = k_0 + 1U;

#line 117
    }

#line 117
    double _S34 = __ldg(&(&(atoms_0)[i_0])->core_charge_0);

#line 117
    double _S35 = __ldg(&(&(atoms_0)[j_0])->core_charge_0);

#line 125
    double gauss_term_0 = _S34 * _S35 / r_0 * g_sum_0;

#line 125
    double _S36 = __ldg(&(&(atoms_0)[i_0])->z_cbrt_0);

#line 125
    double _S37 = __ldg(&(&(atoms_0)[j_0])->z_cbrt_0);

    double ax_0 = r_0 / (_S36 + _S37);

#line 127
    double e_lj_0;

    if(ax_0 < 3.0)
    {

#line 130
        double ax2_0 = ax_0 * ax_0;
        double ax4_0 = ax2_0 * ax2_0;

#line 131
        e_lj_0 = (F64_min((1.00000000000000002e-08 / (ax4_0 * ax4_0 * ax4_0)), (1.0e+05)));

#line 129
    }
    else
    {

#line 129
        e_lj_0 = 0.0;

#line 129
    }

#line 136
    *(&(e_core_core_0)[i_0 * _S6 + j_0]) = base_rep_0 + gauss_term_0 + e_lj_0;
    return;
}



extern "C" __global__ void mopac_core_repulsion_f64(PushConstants_0 pc_1, StructuredBuffer<ElementGpuParams_0> atoms_1, RWStructuredBuffer<double> e_core_core_1)
{


    uint3  _S38 = blockIdx * blockDim + threadIdx;

    uint2  _S39 = uint2 {_S38.x, _S38.y};

#line 148
    PushConstants_0 _S40 = pc_1;

#line 148
    run_core_repulsion_f64_0(_S39, &_S40, atoms_1, e_core_core_1);
    return;
}

