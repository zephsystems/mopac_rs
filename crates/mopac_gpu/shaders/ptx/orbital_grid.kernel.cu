

#line 9 "mopac_slang/orbital_grid.slang"
struct AtomData_0
{
    float x_0;
    float y_0;
    float z_0;
    float zs_0;
    float zp_0;
    float zd_0;
    float norm_s_0;
    float norm_p_0;
    float norm_d_0;
    uint z_num_0;
    uint offset_0;
    uint basis_type_0;
};


#line 54
static __device__ AtomData_0 slang_ldg_0(AtomData_0 * ptr_0)
{

#line 54
    float _S1 = __ldg(&ptr_0->x_0);

#line 54
    float _S2 = __ldg(&ptr_0->y_0);

#line 54
    float _S3 = __ldg(&ptr_0->z_0);

#line 54
    float _S4 = __ldg(&ptr_0->zs_0);

#line 54
    float _S5 = __ldg(&ptr_0->zp_0);

#line 54
    float _S6 = __ldg(&ptr_0->zd_0);

#line 54
    float _S7 = __ldg(&ptr_0->norm_s_0);

#line 54
    float _S8 = __ldg(&ptr_0->norm_p_0);

#line 54
    float _S9 = __ldg(&ptr_0->norm_d_0);

#line 54
    uint _S10 = __ldg(&ptr_0->z_num_0);

#line 54
    uint _S11 = __ldg(&ptr_0->offset_0);

#line 54
    uint _S12 = __ldg(&ptr_0->basis_type_0);

#line 54
    AtomData_0 _S13 = { _S1, _S2, _S3, _S4, _S5, _S6, _S7, _S8, _S9, _S10, _S11, _S12 };

#line 54
    return _S13;
}


#line 24
struct PushConstants_0
{
    uint nx_0;
    uint ny_0;
    uint nz_0;
    uint natoms_0;
    uint norbs_0;
    float origin_x_0;
    float origin_y_0;
    float origin_z_0;
    float step_bohr_0;
};


#line 36
static __device__ void run_orbital_grid_0(uint g_idx_0, PushConstants_0 * pc_0, StructuredBuffer<AtomData_0> atoms_0, StructuredBuffer<float> mo_coeffs_0, RWStructuredBuffer<float> grid_values_0)
{



    uint _S14 = pc_0->ny_0;

#line 41
    uint _S15 = pc_0->nz_0;


    if(g_idx_0 >= (pc_0->nx_0 * pc_0->ny_0 * pc_0->nz_0))
    {

#line 45
        return;
    }

    uint slice_size_0 = _S14 * _S15;
    uint ix_0 = g_idx_0 / slice_size_0;
    uint rem_0 = g_idx_0 % slice_size_0;
    uint iy_0 = rem_0 / _S15;
    uint iz_0 = rem_0 % _S15;

    float _S16 = pc_0->origin_x_0 + float(ix_0) * pc_0->step_bohr_0;
    float _S17 = pc_0->origin_y_0 + float(iy_0) * pc_0->step_bohr_0;
    float _S18 = pc_0->origin_z_0 + float(iz_0) * pc_0->step_bohr_0;

#line 56
    uint a_0 = 0U;

#line 56
    float psi_0 = 0.0f;



    for(;;)
    {

#line 60
        if(a_0 < (pc_0->natoms_0))
        {
        }
        else
        {

#line 60
            break;
        }

#line 60
        AtomData_0 _S19 = slang_ldg_0((&(atoms_0)[a_0]));
        float dx_0 = _S16 - _S19.x_0;

#line 61
        AtomData_0 _S20 = slang_ldg_0((&(atoms_0)[a_0]));
        float dy_0 = _S17 - _S20.y_0;

#line 62
        AtomData_0 _S21 = slang_ldg_0((&(atoms_0)[a_0]));
        float dz_0 = _S18 - _S21.z_0;
        float _S22 = dx_0 * dx_0;

#line 64
        float _S23 = dy_0 * dy_0;

#line 64
        float r2_0 = _S22 + _S23 + dz_0 * dz_0;

#line 64
        float psi_1;

        if(r2_0 <= 144.0f)
        {

#line 67
            float r_0 = (F32_sqrt((r2_0)));

#line 67
            AtomData_0 _S24 = slang_ldg_0((&(atoms_0)[a_0]));

#line 67
            AtomData_0 _S25 = slang_ldg_0((&(atoms_0)[a_0]));

#line 67
            AtomData_0 _S26 = slang_ldg_0((&(atoms_0)[a_0]));

#line 67
            AtomData_0 _S27 = slang_ldg_0((&(atoms_0)[a_0]));

#line 67
            AtomData_0 _S28 = slang_ldg_0((&(atoms_0)[a_0]));

#line 67
            AtomData_0 _S29 = slang_ldg_0((&(atoms_0)[a_0]));

#line 75
            if((_S24.z_num_0) == 1U)
            {

#line 76
                float val_s_0 = _S28.norm_s_0 * (F32_exp((- _S26.zs_0 * r_0)));

#line 76
                float _S30 = __ldg((&(mo_coeffs_0)[_S25.offset_0]));

#line 76
                psi_1 = psi_0 + _S30 * val_s_0;

#line 75
            }
            else
            {
                if((_S24.z_num_0) <= 10U)
                {
                    float exp_p_0 = (F32_exp((- _S27.zp_0 * r_0)));
                    float val_s_1 = _S28.norm_s_0 * r_0 * (F32_exp((- _S26.zs_0 * r_0)));
                    float val_px_0 = _S29.norm_p_0 * dx_0 * exp_p_0;
                    float val_py_0 = _S29.norm_p_0 * dy_0 * exp_p_0;
                    float val_pz_0 = _S29.norm_p_0 * dz_0 * exp_p_0;

#line 84
                    float _S31 = __ldg((&(mo_coeffs_0)[_S25.offset_0]));

                    float psi_2 = psi_0 + _S31 * val_s_1;

#line 86
                    float _S32 = __ldg((&(mo_coeffs_0)[_S25.offset_0 + 1U]));
                    float psi_3 = psi_2 + _S32 * val_px_0;

#line 87
                    float _S33 = __ldg((&(mo_coeffs_0)[_S25.offset_0 + 2U]));
                    float psi_4 = psi_3 + _S33 * val_py_0;

#line 88
                    float _S34 = __ldg((&(mo_coeffs_0)[_S25.offset_0 + 3U]));

#line 88
                    psi_1 = psi_4 + _S34 * val_pz_0;

#line 78
                }
                else
                {

#line 92
                    float exp_p_1 = (F32_exp((- _S27.zp_0 * r_0)));
                    float val_s_2 = _S28.norm_s_0 * r2_0 * (F32_exp((- _S26.zs_0 * r_0)));
                    float val_px_1 = _S29.norm_p_0 * dx_0 * r_0 * exp_p_1;
                    float val_py_1 = _S29.norm_p_0 * dy_0 * r_0 * exp_p_1;
                    float val_pz_1 = _S29.norm_p_0 * dz_0 * r_0 * exp_p_1;

#line 96
                    float _S35 = __ldg((&(mo_coeffs_0)[_S25.offset_0]));

                    float psi_5 = psi_0 + _S35 * val_s_2;

#line 98
                    float _S36 = __ldg((&(mo_coeffs_0)[_S25.offset_0 + 1U]));
                    float psi_6 = psi_5 + _S36 * val_px_1;

#line 99
                    float _S37 = __ldg((&(mo_coeffs_0)[_S25.offset_0 + 2U]));
                    float psi_7 = psi_6 + _S37 * val_py_1;

#line 100
                    float _S38 = __ldg((&(mo_coeffs_0)[_S25.offset_0 + 3U]));

#line 100
                    psi_1 = psi_7 + _S38 * val_pz_1;

#line 78
                }

#line 75
            }

#line 75
            AtomData_0 _S39 = slang_ldg_0((&(atoms_0)[a_0]));

#line 75
            bool _S40;

#line 104
            if((_S39.basis_type_0) == 2U)
            {

#line 104
                AtomData_0 _S41 = slang_ldg_0((&(atoms_0)[a_0]));

#line 104
                _S40 = (_S41.zd_0) > 9.99999993922529029e-09f;

#line 104
            }
            else
            {

#line 104
                _S40 = false;

#line 104
            }

#line 104
            float psi_8;

#line 104
            if(_S40)
            {

#line 104
                AtomData_0 _S42 = slang_ldg_0((&(atoms_0)[a_0]));
                float exp_d_0 = (F32_exp((- _S42.zd_0 * r_0)));

#line 105
                AtomData_0 _S43 = slang_ldg_0((&(atoms_0)[a_0]));
                float d_prefactor_0 = _S43.norm_d_0 * exp_d_0;
                float val_dx2y2_0 = 0.5f * d_prefactor_0 * (_S22 - _S23);
                float _S44 = d_prefactor_0 * dx_0;

#line 108
                float val_dxz_0 = _S44 * dz_0;
                float val_dz2_0 = 0.28867512941360474f * d_prefactor_0 * (2.0f * dz_0 * dz_0 - _S22 - _S23);
                float val_dyz_0 = d_prefactor_0 * dy_0 * dz_0;
                float val_dxy_0 = _S44 * dy_0;

#line 111
                float _S45 = __ldg((&(mo_coeffs_0)[_S25.offset_0 + 4U]));

                float psi_9 = psi_1 + _S45 * val_dx2y2_0;

#line 113
                float _S46 = __ldg((&(mo_coeffs_0)[_S25.offset_0 + 5U]));
                float psi_10 = psi_9 + _S46 * val_dxz_0;

#line 114
                float _S47 = __ldg((&(mo_coeffs_0)[_S25.offset_0 + 6U]));
                float psi_11 = psi_10 + _S47 * val_dz2_0;

#line 115
                float _S48 = __ldg((&(mo_coeffs_0)[_S25.offset_0 + 7U]));
                float psi_12 = psi_11 + _S48 * val_dyz_0;

#line 116
                float _S49 = __ldg((&(mo_coeffs_0)[_S25.offset_0 + 8U]));

#line 116
                psi_8 = psi_12 + _S49 * val_dxy_0;

#line 104
            }
            else
            {

#line 104
                psi_8 = psi_1;

#line 104
            }

#line 104
            psi_1 = psi_8;

#line 66
        }
        else
        {

#line 66
            psi_1 = psi_0;

#line 66
        }

#line 60
        a_0 = a_0 + 1U;

#line 60
        psi_0 = psi_1;

#line 60
    }

#line 122
    *(&(grid_values_0)[g_idx_0]) = psi_0;
    return;
}



extern "C" __global__ void mopac_orbital_grid(PushConstants_0 pc_1, StructuredBuffer<AtomData_0> atoms_1, StructuredBuffer<float> mo_coeffs_1, RWStructuredBuffer<float> grid_values_1)
{

#line 135
    uint _S50 = (blockIdx * blockDim + threadIdx).x;

#line 135
    PushConstants_0 _S51 = pc_1;

#line 135
    run_orbital_grid_0(_S50, &_S51, atoms_1, mo_coeffs_1, grid_values_1);
    return;
}

