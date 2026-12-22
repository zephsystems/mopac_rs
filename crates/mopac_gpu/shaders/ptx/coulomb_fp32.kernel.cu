

#line 7 "mopac_slang/coulomb_fp32.slang"
struct AtomDataFP32_0
{
    float x_0;
    float y_0;
    float z_0;
    float gss_0;
};


#line 36
static __device__ AtomDataFP32_0 slang_ldg_0(AtomDataFP32_0 * ptr_0)
{

#line 36
    float _S1 = __ldg(&ptr_0->x_0);

#line 36
    float _S2 = __ldg(&ptr_0->y_0);

#line 36
    float _S3 = __ldg(&ptr_0->z_0);

#line 36
    float _S4 = __ldg(&ptr_0->gss_0);

#line 36
    AtomDataFP32_0 _S5 = { _S1, _S2, _S3, _S4 };

#line 36
    return _S5;
}


#line 14
struct PushConstants_0
{
    uint num_atoms_0;
    uint batch_offset_0;
    float ev_angstrom_factor_0;
    uint matrix_offset_0;
};


#line 21
static __device__ void run_coulomb_fp32_0(uint2  gid_0, PushConstants_0 * pc_0, StructuredBuffer<AtomDataFP32_0> atoms_0, RWStructuredBuffer<float> gamma_ab_0)
{

#line 27
    uint i_0 = gid_0.x;
    uint j_0 = gid_0.y;

#line 28
    uint _S6 = pc_0->num_atoms_0;

#line 28
    bool _S7;
    if(i_0 >= (pc_0->num_atoms_0))
    {

#line 29
        _S7 = true;

#line 29
    }
    else
    {

#line 29
        _S7 = j_0 >= _S6;

#line 29
    }

#line 29
    if(_S7)
    {

#line 30
        return;
    }

    uint idx_a_0 = pc_0->batch_offset_0 + i_0;
    uint idx_b_0 = pc_0->batch_offset_0 + j_0;

#line 34
    AtomDataFP32_0 _S8 = slang_ldg_0((&(atoms_0)[idx_a_0]));

#line 34
    AtomDataFP32_0 _S9 = slang_ldg_0((&(atoms_0)[idx_b_0]));

    float dx_0 = _S8.x_0 - _S9.x_0;

#line 36
    AtomDataFP32_0 _S10 = slang_ldg_0((&(atoms_0)[idx_a_0]));

#line 36
    AtomDataFP32_0 _S11 = slang_ldg_0((&(atoms_0)[idx_b_0]));
    float dy_0 = _S10.y_0 - _S11.y_0;

#line 37
    AtomDataFP32_0 _S12 = slang_ldg_0((&(atoms_0)[idx_a_0]));

#line 37
    AtomDataFP32_0 _S13 = slang_ldg_0((&(atoms_0)[idx_b_0]));
    float dz_0 = _S12.z_0 - _S13.z_0;
    float r2_0 = dx_0 * dx_0 + dy_0 * dy_0 + dz_0 * dz_0;

#line 39
    AtomDataFP32_0 _S14 = slang_ldg_0((&(atoms_0)[idx_a_0]));

#line 39
    AtomDataFP32_0 _S15 = slang_ldg_0((&(atoms_0)[idx_b_0]));

#line 46
    float rho_sum_0 = pc_0->ev_angstrom_factor_0 / (2.0f * _S14.gss_0) + pc_0->ev_angstrom_factor_0 / (2.0f * _S15.gss_0);


    *(&(gamma_ab_0)[pc_0->matrix_offset_0 + i_0 * _S6 + j_0]) = pc_0->ev_angstrom_factor_0 * (F32_rsqrt((r2_0 + rho_sum_0 * rho_sum_0)));
    return;
}



extern "C" __global__ void mopac_coulomb_fp32(PushConstants_0 pc_1, StructuredBuffer<AtomDataFP32_0> atoms_1, RWStructuredBuffer<float> gamma_ab_1)
{


    uint3  _S16 = blockIdx * blockDim + threadIdx;

    uint2  _S17 = uint2 {_S16.x, _S16.y};

#line 61
    PushConstants_0 _S18 = pc_1;

#line 61
    run_coulomb_fp32_0(_S17, &_S18, atoms_1, gamma_ab_1);
    return;
}

