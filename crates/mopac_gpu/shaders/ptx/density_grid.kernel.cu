

#line 10 "mopac_slang/density_grid.slang"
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


#line 103
static __device__ AtomData_0 slang_ldg_0(AtomData_0 * ptr_0)
{

#line 103
    float _S1 = __ldg(&ptr_0->x_0);

#line 103
    float _S2 = __ldg(&ptr_0->y_0);

#line 103
    float _S3 = __ldg(&ptr_0->z_0);

#line 103
    float _S4 = __ldg(&ptr_0->zs_0);

#line 103
    float _S5 = __ldg(&ptr_0->zp_0);

#line 103
    float _S6 = __ldg(&ptr_0->zd_0);

#line 103
    float _S7 = __ldg(&ptr_0->norm_s_0);

#line 103
    float _S8 = __ldg(&ptr_0->norm_p_0);

#line 103
    float _S9 = __ldg(&ptr_0->norm_d_0);

#line 103
    uint _S10 = __ldg(&ptr_0->z_num_0);

#line 103
    uint _S11 = __ldg(&ptr_0->offset_0);

#line 103
    uint _S12 = __ldg(&ptr_0->basis_type_0);

#line 103
    AtomData_0 _S13 = { _S1, _S2, _S3, _S4, _S5, _S6, _S7, _S8, _S9, _S10, _S11, _S12 };

#line 103
    return _S13;
}


#line 25
struct ActiveAtom_0
{
    uint offset_1;
    uint count_0;
    FixedArray<float, 9>  vals_0;
    float pad_0;
};


#line 44
static __device__ ActiveAtom_0 eval_active_atom_0(StructuredBuffer<AtomData_0> atoms_0, uint a_0, float dx_0, float dy_0, float dz_0, float r2_0)
{

#line 52
    ActiveAtom_0 item_0;


    (&item_0)->vals_0[int(0)] = 0.0f;

#line 55
    (&item_0)->vals_0[int(1)] = 0.0f;

#line 55
    (&item_0)->vals_0[int(2)] = 0.0f;

#line 55
    (&item_0)->vals_0[int(3)] = 0.0f;

#line 55
    (&item_0)->vals_0[int(4)] = 0.0f;

#line 55
    (&item_0)->vals_0[int(5)] = 0.0f;

#line 55
    (&item_0)->vals_0[int(6)] = 0.0f;

#line 55
    (&item_0)->vals_0[int(7)] = 0.0f;

#line 55
    (&item_0)->vals_0[int(8)] = 0.0f;

    (&item_0)->pad_0 = 0.0f;

    float r_0 = (F32_sqrt((r2_0)));

#line 59
    AtomData_0 _S14 = slang_ldg_0((&(atoms_0)[a_0]));

#line 59
    AtomData_0 _S15 = slang_ldg_0((&(atoms_0)[a_0]));

#line 59
    AtomData_0 _S16 = slang_ldg_0((&(atoms_0)[a_0]));

#line 59
    AtomData_0 _S17 = slang_ldg_0((&(atoms_0)[a_0]));

#line 59
    AtomData_0 _S18 = slang_ldg_0((&(atoms_0)[a_0]));

#line 59
    AtomData_0 _S19 = slang_ldg_0((&(atoms_0)[a_0]));

#line 66
    (&item_0)->offset_1 = _S19.offset_0;

    if((_S14.z_num_0) == 1U)
    {

#line 69
        (&item_0)->count_0 = 1U;
        (&item_0)->vals_0[int(0)] = _S17.norm_s_0 * (F32_exp((- _S15.zs_0 * r_0)));

#line 68
    }
    else
    {
        if((_S14.z_num_0) <= 10U)
        {

#line 72
            float exp_s_0 = (F32_exp((- _S15.zs_0 * r_0)));
            float exp_p_0 = (F32_exp((- _S16.zp_0 * r_0)));
            (&item_0)->count_0 = 4U;
            (&item_0)->vals_0[int(0)] = _S17.norm_s_0 * r_0 * exp_s_0;
            (&item_0)->vals_0[int(1)] = _S18.norm_p_0 * dx_0 * exp_p_0;
            (&item_0)->vals_0[int(2)] = _S18.norm_p_0 * dy_0 * exp_p_0;
            (&item_0)->vals_0[int(3)] = _S18.norm_p_0 * dz_0 * exp_p_0;

#line 71
        }
        else
        {

#line 80
            float exp_s_1 = (F32_exp((- _S15.zs_0 * r_0)));
            float exp_p_1 = (F32_exp((- _S16.zp_0 * r_0)));
            (&item_0)->count_0 = 4U;
            (&item_0)->vals_0[int(0)] = _S17.norm_s_0 * r2_0 * exp_s_1;
            (&item_0)->vals_0[int(1)] = _S18.norm_p_0 * dx_0 * r_0 * exp_p_1;
            (&item_0)->vals_0[int(2)] = _S18.norm_p_0 * dy_0 * r_0 * exp_p_1;
            (&item_0)->vals_0[int(3)] = _S18.norm_p_0 * dz_0 * r_0 * exp_p_1;

#line 71
        }

#line 68
    }

#line 68
    AtomData_0 _S20 = slang_ldg_0((&(atoms_0)[a_0]));

#line 68
    bool _S21;

#line 89
    if((_S20.basis_type_0) == 2U)
    {

#line 89
        AtomData_0 _S22 = slang_ldg_0((&(atoms_0)[a_0]));

#line 89
        _S21 = (_S22.zd_0) > 9.99999993922529029e-09f;

#line 89
    }
    else
    {

#line 89
        _S21 = false;

#line 89
    }

#line 89
    if(_S21)
    {

#line 89
        AtomData_0 _S23 = slang_ldg_0((&(atoms_0)[a_0]));
        float exp_d_0 = (F32_exp((- _S23.zd_0 * r_0)));

#line 90
        AtomData_0 _S24 = slang_ldg_0((&(atoms_0)[a_0]));
        float d_prefactor_0 = _S24.norm_d_0 * exp_d_0;
        (&item_0)->count_0 = 9U;
        float _S25 = dx_0 * dx_0;

#line 93
        float _S26 = dy_0 * dy_0;

#line 93
        (&item_0)->vals_0[int(4)] = 0.5f * d_prefactor_0 * (_S25 - _S26);
        float _S27 = d_prefactor_0 * dx_0;

#line 94
        (&item_0)->vals_0[int(5)] = _S27 * dz_0;
        (&item_0)->vals_0[int(6)] = 0.28867512941360474f * d_prefactor_0 * (2.0f * dz_0 * dz_0 - _S25 - _S26);
        (&item_0)->vals_0[int(7)] = d_prefactor_0 * dy_0 * dz_0;
        (&item_0)->vals_0[int(8)] = _S27 * dy_0;

#line 89
    }

#line 100
    return item_0;
}


#line 32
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


#line 103
static __device__ void run_density_grid_0(uint g_idx_0, PushConstants_0 * pc_0, StructuredBuffer<AtomData_0> atoms_1, StructuredBuffer<float> density_matrix_0, RWStructuredBuffer<float> grid_values_0)
{



    uint j_0;

#line 108
    uint kj_0;

#line 108
    uint ki_0;

#line 108
    float rho_0;

#line 108
    float rho_1;

#line 108
    float rho_2;

#line 108
    uint _S28 = pc_0->ny_0;

#line 108
    uint _S29 = pc_0->nz_0;


    if(g_idx_0 >= (pc_0->nx_0 * pc_0->ny_0 * pc_0->nz_0))
    {

#line 112
        return;
    }

    uint slice_size_0 = _S28 * _S29;
    uint ix_0 = g_idx_0 / slice_size_0;
    uint rem_0 = g_idx_0 % slice_size_0;
    uint iy_0 = rem_0 / _S29;
    uint iz_0 = rem_0 % _S29;

    float _S30 = pc_0->origin_x_0 + float(ix_0) * pc_0->step_bohr_0;
    float _S31 = pc_0->origin_y_0 + float(iy_0) * pc_0->step_bohr_0;
    float _S32 = pc_0->origin_z_0 + float(iz_0) * pc_0->step_bohr_0;

    FixedArray<ActiveAtom_0, 64>  active_atoms_0;

#line 125
    uint cursor_a_0 = 0U;

#line 125
    float rho_3 = 0.0f;



    for(;;)
    {

#line 129
        uint _S33 = pc_0->natoms_0;

#line 129
        if(cursor_a_0 < (pc_0->natoms_0))
        {
        }
        else
        {

#line 129
            break;
        }

#line 129
        uint n_active_0 = 0U;

        for(;;)
        {

#line 131
            bool _S34;

#line 131
            if(cursor_a_0 < _S33)
            {

#line 131
                _S34 = n_active_0 < 64U;

#line 131
            }
            else
            {

#line 131
                _S34 = false;

#line 131
            }

#line 131
            if(_S34)
            {
            }
            else
            {

#line 131
                break;
            }

#line 131
            AtomData_0 _S35 = slang_ldg_0((&(atoms_1)[cursor_a_0]));
            float dx_1 = _S30 - _S35.x_0;

#line 132
            AtomData_0 _S36 = slang_ldg_0((&(atoms_1)[cursor_a_0]));
            float dy_1 = _S31 - _S36.y_0;

#line 133
            AtomData_0 _S37 = slang_ldg_0((&(atoms_1)[cursor_a_0]));
            float dz_1 = _S32 - _S37.z_0;
            float r2_1 = dx_1 * dx_1 + dy_1 * dy_1 + dz_1 * dz_1;

            if(r2_1 <= 144.0f)
            {

#line 138
                active_atoms_0[n_active_0] = eval_active_atom_0(atoms_1, cursor_a_0, dx_1, dy_1, dz_1, r2_1);

#line 138
                n_active_0 = n_active_0 + 1U;

#line 137
            }

#line 137
            cursor_a_0 = cursor_a_0 + 1U;

#line 131
        }

#line 144
        if(n_active_0 == 0U)
        {

#line 145
            break;
        }

#line 145
        uint i_0 = 0U;

#line 145
        float rho_4 = rho_3;


        for(;;)
        {

#line 148
            if(i_0 < n_active_0)
            {
            }
            else
            {

#line 148
                break;
            }

#line 149
            uint _S38 = (&active_atoms_0[i_0])->offset_1;
            uint _S39 = (&active_atoms_0[i_0])->count_0;

#line 150
            j_0 = 0U;

#line 150
            rho_2 = rho_4;

            for(;;)
            {

#line 152
                if(j_0 < n_active_0)
                {
                }
                else
                {

#line 152
                    break;
                }

#line 153
                uint _S40 = (&active_atoms_0[j_0])->offset_1;
                uint _S41 = (&active_atoms_0[j_0])->count_0;

#line 154
                ki_0 = 0U;

#line 154
                rho_0 = rho_2;

                for(;;)
                {

#line 156
                    if(ki_0 < _S39)
                    {
                    }
                    else
                    {

#line 156
                        break;
                    }

#line 157
                    float v_mu_0 = (&active_atoms_0[i_0])->vals_0[ki_0];
                    if((F32_abs(((&active_atoms_0[i_0])->vals_0[ki_0]))) > 1.00000001168609742e-07f)
                    {
                        uint _S42 = (_S38 + ki_0) * pc_0->norbs_0;

#line 160
                        kj_0 = 0U;

#line 160
                        rho_1 = rho_0;

                        for(;;)
                        {

#line 162
                            if(kj_0 < _S41)
                            {
                            }
                            else
                            {

#line 162
                                break;
                            }

#line 163
                            float v_nu_0 = (&active_atoms_0[j_0])->vals_0[kj_0];
                            if((F32_abs(((&active_atoms_0[j_0])->vals_0[kj_0]))) > 1.00000001168609742e-07f)
                            {

#line 164
                                float _S43 = __ldg((&(density_matrix_0)[_S42 + (_S40 + kj_0)]));

#line 164
                                rho_1 = rho_1 + _S43 * v_mu_0 * v_nu_0;

#line 164
                            }

#line 162
                            kj_0 = kj_0 + 1U;

#line 162
                        }

#line 158
                    }
                    else
                    {

#line 158
                        rho_1 = rho_0;

#line 158
                    }

#line 156
                    ki_0 = ki_0 + 1U;

#line 156
                    rho_0 = rho_1;

#line 156
                }

#line 152
                j_0 = j_0 + 1U;

#line 152
                rho_2 = rho_0;

#line 152
            }

#line 148
            i_0 = i_0 + 1U;

#line 148
            rho_4 = rho_2;

#line 148
        }

#line 148
        j_0 = cursor_a_0;

#line 148
        rho_0 = rho_4;

#line 175
        for(;;)
        {

#line 175
            if(j_0 < _S33)
            {
            }
            else
            {

#line 175
                break;
            }

#line 175
            AtomData_0 _S44 = slang_ldg_0((&(atoms_1)[j_0]));
            float dx_2 = _S30 - _S44.x_0;

#line 176
            AtomData_0 _S45 = slang_ldg_0((&(atoms_1)[j_0]));
            float dy_2 = _S31 - _S45.y_0;

#line 177
            AtomData_0 _S46 = slang_ldg_0((&(atoms_1)[j_0]));
            float dz_2 = _S32 - _S46.z_0;
            float r2_2 = dx_2 * dx_2 + dy_2 * dy_2 + dz_2 * dz_2;

            if(r2_2 <= 144.0f)
            {

#line 182
                ActiveAtom_0 atom_b_0 = eval_active_atom_0(atoms_1, j_0, dx_2, dy_2, dz_2, r2_2);

#line 182
                kj_0 = 0U;

#line 182
                rho_1 = rho_0;



                for(;;)
                {

#line 186
                    if(kj_0 < n_active_0)
                    {
                    }
                    else
                    {

#line 186
                        break;
                    }

#line 187
                    uint _S47 = (&active_atoms_0[kj_0])->offset_1;
                    uint _S48 = (&active_atoms_0[kj_0])->count_0;

#line 188
                    ki_0 = 0U;

#line 188
                    float rho_5 = rho_1;

                    for(;;)
                    {

#line 190
                        if(ki_0 < _S48)
                        {
                        }
                        else
                        {

#line 190
                            break;
                        }

#line 191
                        float v_mu_1 = (&active_atoms_0[kj_0])->vals_0[ki_0];
                        if((F32_abs(((&active_atoms_0[kj_0])->vals_0[ki_0]))) > 1.00000001168609742e-07f)
                        {

#line 193
                            uint mu_0 = _S47 + ki_0;

#line 193
                            uint _S49 = pc_0->norbs_0;
                            uint _S50 = mu_0 * pc_0->norbs_0;

#line 194
                            uint kb_0 = 0U;

#line 194
                            rho_2 = rho_5;

                            for(;;)
                            {

#line 196
                                if(kb_0 < (atom_b_0.count_0))
                                {
                                }
                                else
                                {

#line 196
                                    break;
                                }

#line 196
                                uint _S51 = kb_0;

                                if((F32_abs((atom_b_0.vals_0[kb_0]))) > 1.00000001168609742e-07f)
                                {

#line 199
                                    uint nu_0 = atom_b_0.offset_1 + kb_0;

#line 199
                                    float _S52 = __ldg((&(density_matrix_0)[_S50 + nu_0]));

#line 199
                                    float _S53 = __ldg((&(density_matrix_0)[nu_0 * _S49 + mu_0]));

#line 199
                                    rho_2 = rho_2 + (_S52 + _S53) * v_mu_1 * atom_b_0.vals_0[_S51];

#line 198
                                }

#line 196
                                kb_0 = kb_0 + 1U;

#line 196
                            }

#line 192
                        }
                        else
                        {

#line 192
                            rho_2 = rho_5;

#line 192
                        }

#line 190
                        ki_0 = ki_0 + 1U;

#line 190
                        rho_5 = rho_2;

#line 190
                    }

#line 186
                    kj_0 = kj_0 + 1U;

#line 186
                    rho_1 = rho_5;

#line 186
                }

#line 186
                rho_2 = rho_1;

#line 181
            }
            else
            {

#line 181
                rho_2 = rho_0;

#line 181
            }

#line 175
            j_0 = j_0 + 1U;

#line 175
            rho_0 = rho_2;

#line 175
        }

#line 175
        rho_3 = rho_0;

#line 129
    }

#line 212
    *(&(grid_values_0)[g_idx_0]) = rho_3;
    return;
}



extern "C" __global__ void mopac_density_grid(PushConstants_0 pc_1, StructuredBuffer<AtomData_0> atoms_2, StructuredBuffer<float> density_matrix_1, RWStructuredBuffer<float> grid_values_1)
{

#line 225
    uint _S54 = (blockIdx * blockDim + threadIdx).x;

#line 225
    PushConstants_0 _S55 = pc_1;

#line 225
    run_density_grid_0(_S54, &_S55, atoms_2, density_matrix_1, grid_values_1);
    return;
}

