

#line 7 "mopac_slang/coulomb.slang"
struct AtomData_0
{
    double x_0;
    double y_0;
    double z_0;
    double gss_0;
};


#line 32
static __device__ AtomData_0 slang_ldg_0(AtomData_0 * ptr_0)
{

#line 32
    double _S1 = __ldg(&ptr_0->x_0);

#line 32
    double _S2 = __ldg(&ptr_0->y_0);

#line 32
    double _S3 = __ldg(&ptr_0->z_0);

#line 32
    double _S4 = __ldg(&ptr_0->gss_0);

#line 32
    AtomData_0 _S5 = { _S1, _S2, _S3, _S4 };

#line 32
    return _S5;
}


#line 14
struct PushConstants_0
{
    uint num_atoms_0;
    uint pad0_0;
    double ev_angstrom_factor_0;
};


#line 20
static __device__ void run_coulomb_f64_0(uint2  gid_0, PushConstants_0 * pc_0, StructuredBuffer<AtomData_0> atoms_0, RWStructuredBuffer<double> gamma_ab_0)
{

#line 26
    uint i_0 = gid_0.x;
    uint j_0 = gid_0.y;

#line 27
    uint _S6 = pc_0->num_atoms_0;

#line 27
    bool _S7;
    if(i_0 >= (pc_0->num_atoms_0))
    {

#line 28
        _S7 = true;

#line 28
    }
    else
    {

#line 28
        _S7 = j_0 >= _S6;

#line 28
    }

#line 28
    if(_S7)
    {

#line 29
        return;
    }

#line 29
    AtomData_0 _S8 = slang_ldg_0((&(atoms_0)[i_0]));

#line 29
    AtomData_0 _S9 = slang_ldg_0((&(atoms_0)[j_0]));


    double dx_0 = _S8.x_0 - _S9.x_0;

#line 32
    AtomData_0 _S10 = slang_ldg_0((&(atoms_0)[i_0]));

#line 32
    AtomData_0 _S11 = slang_ldg_0((&(atoms_0)[j_0]));
    double dy_0 = _S10.y_0 - _S11.y_0;

#line 33
    AtomData_0 _S12 = slang_ldg_0((&(atoms_0)[i_0]));

#line 33
    AtomData_0 _S13 = slang_ldg_0((&(atoms_0)[j_0]));
    double dz_0 = _S12.z_0 - _S13.z_0;
    double r2_0 = dx_0 * dx_0 + dy_0 * dy_0 + dz_0 * dz_0;

#line 35
    AtomData_0 _S14 = slang_ldg_0((&(atoms_0)[i_0]));

#line 35
    AtomData_0 _S15 = slang_ldg_0((&(atoms_0)[j_0]));

#line 42
    double rho_sum_0 = pc_0->ev_angstrom_factor_0 / (2.0 * _S14.gss_0) + pc_0->ev_angstrom_factor_0 / (2.0 * _S15.gss_0);


    *(&(gamma_ab_0)[i_0 * _S6 + j_0]) = pc_0->ev_angstrom_factor_0 / (F64_sqrt((r2_0 + rho_sum_0 * rho_sum_0)));
    return;
}



extern "C" __global__ void mopac_coulomb_f64(PushConstants_0 pc_1, StructuredBuffer<AtomData_0> atoms_1, RWStructuredBuffer<double> gamma_ab_1)
{


    uint3  _S16 = blockIdx * blockDim + threadIdx;

    uint2  _S17 = uint2 {_S16.x, _S16.y};

#line 57
    PushConstants_0 _S18 = pc_1;

#line 57
    run_coulomb_f64_0(_S17, &_S18, atoms_1, gamma_ab_1);
    return;
}

