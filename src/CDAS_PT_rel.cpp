# include "blas_link.h"
# include "libint_link.h"
# include "matr.h"
# include "timer.h"
#include "defaults.h"
# include "doCI_data.h"
# include "PT_tensors.h"
# include "RI.h"
# include "inp_out.h"
# include "CDAS_PT.h"
# include "CAS.h"
# include "ecp.h"
# include "aldet_rel.h"

# define max(a,b)  (((a)<(b))?(b):(a))


int CDAS_PT2_rel(molecule * M, cdas_par * cdas, char * job_name){

#ifdef _USE_GRPP    

    
    if(RI==0){
        fprintf(out_stream,"WARNING: RI=0 is not supported for any PT\n");
        exit(0);
    }
    if(RI)gen_RI_AA(M);

    cdas->write_info(M->n_act_el_alp[0],
                   M->n_act_el_bet[0],
                   M->n_act_orb   [0],
                   M->CI[0].mult);
    if(fabs(cdas->edshift)>1E-8)
        fprintf(out_stream,"\n\nWARNING: nonzero ISA denominator shift is not typical for CDAS-PT2\n\n");
    
    char * name = new char[BUF_LINE_LENGTH];
    
    int n_s=cdas->cas->n_s;
    
    int n_ao  = M->n_ao;
    int n_act = M->n_act_orb[0];
    int n_cor = M->n_cor_orb;
    int n_mo  = n_ao;
    if(D5){
        M->calc_d5_n_ao();
        n_mo = M->n_ao_d5;
    }
    int n_virt = n_mo-n_cor-n_act;
    

    if(RI)RI_core_realloc(n_cor+n_act, n_ao);
    
    
    if(cdas->have_eps){
        if(n_act!=cdas->eps.size()){
            fprintf(out_stream,"ERROR:wrong dim of eps(%d) != n_act(%d)\n",cdas->eps.size(),n_act);
            exit(1);
        }
    }
    if(cdas->orb_e){
        if((cdas->n_orb<1)||(cdas->n_orb>(n_act+1))){
            fprintf(out_stream,"ERROR: could not use orbital %d for active space of size %d\n",cdas->n_orb,n_act);
            exit(0);
        }
    }
    
    
    double * eps = M->orb_energy;
    
    //transposed vectors for calculation of 2e integrals
    double * COR_VEC;//cor
    double * ACT_VEC;//active
    double * VIRT_VEC;//virtual
    
    
    COR_VEC = new double[n_ao * n_cor];
    ACT_VEC = new double[n_ao * n_act];
    VIRT_VEC = new double[n_ao * n_virt];
    
    double * J = new double[n_ao*n_ao];
    double * K = new double[n_ao*n_ao];
    
    double * act_INTS   = new double[n_act*n_act*n_act*n_act];
    
    double * d_x1= new double[n_s*n_s];
    double * d_y1= new double[n_s*n_s];
    double * d_z1= new double[n_s*n_s];
    double * d_x_CV = new double[n_cor*n_virt];
    double * d_y_CV = new double[n_cor*n_virt];
    double * d_z_CV = new double[n_cor*n_virt];
    double * d_x_AV = new double[n_act*n_virt];
    double * d_y_AV = new double[n_act*n_virt];
    double * d_z_AV = new double[n_act*n_virt];
    double * d_x_CA = new double[n_cor*n_act];
    double * d_y_CA = new double[n_cor*n_act];
    double * d_z_CA = new double[n_cor*n_act];
        
    //H1 
    double * H_AV;
    double * H_AA;
    double * H_CA;
    double * H_CV;
    H_AV = new double[n_act*n_virt];
    H_AA = new double[n_act*n_act];
    H_CA = new double[n_cor*n_act];
    H_CV = new double[n_cor*n_virt];
    
    
    
    CAS_engine * CAS = M->CAS;
    double E_core = CAS->CI->E_core();
       
    fflush(out_stream);
    copy_MO_to_CVEC(M->MO_VEC,n_cor,n_act, n_virt,n_ao,COR_VEC,ACT_VEC,VIRT_VEC);
        
    double * eps_a = eps   + n_cor;
    double * eps_e = eps_a + n_act;

    fprintf(out_stream,"\n");
    fprintf(out_stream,"Orbital energies (3 blocks):\n");
    fprintf(out_stream,"core     :");fPrintMatr(out_stream,eps  ,1,n_cor,0);
    fprintf(out_stream,"active F :");fPrintMatr(out_stream,eps_a,1,n_act,0);
    if(cdas->have_eps){
        for(int i=0; i<n_act;i++)eps_a[i]=cdas->eps[i];
    }
    if(cdas->HOMO){
        //the n_alp-th lowest active energy: under $SYMM eps_a ascends per irrep, not overall
        std::vector<double> e_act(eps_a, eps_a+n_act);
        std::nth_element(e_act.begin(), e_act.begin()+M->n_act_el_alp[0]-1, e_act.end());
        for(int i=0; i<n_act;i++)eps_a[i]=e_act[M->n_act_el_alp[0]-1];
    }
    if(cdas->sing_e){
        for(int i=0; i<n_act;i++)eps_a[i]=cdas->eps[0];
    }
    if(cdas->orb_e){
        for(int i=0; i<n_act;i++)eps_a[i]=eps_a[cdas->n_orb-1];
    }
    
    if(cdas->have_eps+cdas->HOMO+cdas->sing_e+cdas->orb_e){
        fprintf(out_stream,"active PT:");fPrintMatr(out_stream,eps_a,1,n_act,0);
    }
    fprintf(out_stream,"vacant   :");fPrintMatr(out_stream,eps_e,1,n_virt,0);
    fprintf(out_stream,"\n\n");
        
    fprintf(out_stream,"_______________________________________________________________________\n\n\n");
    
    CAS->calc_DM_C();
    
    double * H_core = new double[n_ao*n_ao];;
    
    set_zero_matr(act_INTS,n_act*n_act*n_act*n_act);
    set_zero_matr(J ,n_ao*n_ao);
    set_zero_matr(K ,n_ao*n_ao);
    if(RI==0)
        calc_2el_MO_INTS(M->s, n_ao, CAS->DM_C, J, K, act_INTS, ACT_VEC, ACT_VEC, n_act);
    else
        calc_2el_MO_INTS_RI(   n_ao, CAS->DM_C, J, K, act_INTS, M->MO_VEC, M->MO_VEC+n_ao*n_cor, M->MO_VEC+n_ao*n_cor, n_cor, n_act,0);
    
    for(int i=0;i<n_ao*n_ao;i++)H_core[i]=M->H_AO[i]+2*J[i]-K[i];//-F_backup[i];
    
    
    
    
    set_zero_matr(d_x1, n_s*n_s);
    set_zero_matr(d_y1, n_s*n_s);
    set_zero_matr(d_z1, n_s*n_s);    
    
    transform_from_col_MO(d_x_CV, M->Dx_AO, n_ao, COR_VEC, n_cor, VIRT_VEC, n_virt);
    transform_from_col_MO(d_y_CV, M->Dy_AO, n_ao, COR_VEC, n_cor, VIRT_VEC, n_virt);
    transform_from_col_MO(d_z_CV, M->Dz_AO, n_ao, COR_VEC, n_cor, VIRT_VEC, n_virt);
    
    transform_from_col_MO(d_x_AV, M->Dx_AO, n_ao, ACT_VEC, n_act, VIRT_VEC, n_virt);
    transform_from_col_MO(d_y_AV, M->Dy_AO, n_ao, ACT_VEC, n_act, VIRT_VEC, n_virt);
    transform_from_col_MO(d_z_AV, M->Dz_AO, n_ao, ACT_VEC, n_act, VIRT_VEC, n_virt);
    
    transform_from_col_MO(d_x_CA, M->Dx_AO, n_ao, COR_VEC, n_cor, ACT_VEC, n_act);
    transform_from_col_MO(d_y_CA, M->Dy_AO, n_ao, COR_VEC, n_cor, ACT_VEC, n_act);
    transform_from_col_MO(d_z_CA, M->Dz_AO, n_ao, COR_VEC, n_cor, ACT_VEC, n_act);
    
    
    
    //H1
    transform_from_col_MO(H_AV, H_core, n_ao, ACT_VEC, n_act, VIRT_VEC, n_virt);
    transform_from_col_MO(H_CA, H_core, n_ao, COR_VEC, n_cor, ACT_VEC, n_act);
    transform_from_col_MO(H_CV, H_core, n_ao, COR_VEC, n_cor, VIRT_VEC, n_virt);
    
    for(int i=0;i<n_ao*n_ao;i++)H_core[i]=M->H_AO[i]+2*J[i]-K[i];
    transform_from_col_MO(H_AA, H_core, n_ao, ACT_VEC, n_act, ACT_VEC, n_act);
    
    fprintf(out_stream,"Start calculation of PT2 correction\n");
    RI_data R;
    R.set_par(M,n_cor, n_act, n_virt);
    R.MO_calc(M->MO_VEC, n_ao);
    fprintf(out_stream,"\n");
    fprintf(out_stream,"\n");
    if(RI)printf_timer("RI orbital transformation");
    fprintf(out_stream,"\n");
    fflush(out_stream);
    
    
    //PT — declaration only (ctor nulls pointers); the n_a^6 tables are
    //allocated below by set_par.
    PT_tensors T;

    //the PT stage may drive its own solver; the engine gets its original back before return
    casci_solver * CI_engine = CAS->CI;
    if(CAS->CI->as_aldet()!=nullptr){
        CAS->CI->as_aldet()->simple_import_data(act_INTS, act_INTS, H_AA, E_core);
    }
    else{
        fprintf(out_stream,"ERROR: CISOLVER=dmrg selected, but it is not supported by relativistic CDAS\n");
        exit(EXIT_FAILURE);
    }
    T.set_par(&R, eps, n_cor, n_act, n_virt, H_AV, H_CA, H_CV, cdas->edshift, M);
        if(cdas->IPEA){
            // delete include verssioh in the top ^
        T.IPEA(CAS->CI,cdas->cas->w_state);
        T.E2_calc_IPEA();
    }
    else if(cdas->MPPT){
        if(CAS->CI->as_aldet()==nullptr){
            fprintf(out_stream,"ERROR: MPPT is supported by the aldet solver only; use cisolver=aldet\n\n");
            exit(1);
        }
        T.MPPT(CAS->CI->as_aldet(), 0,cdas->cas->w_state);
        T.E2_calc_EE();
    }
    else{
        T.E2_calc_EE();
    }

    printf_timer("PT tensors calculation");
    fprintf(out_stream,"_______________________________________________________________________\n\n\n");
    if(CAS->CI->as_aldet() == nullptr){
        fprintf(out_stream,"ERROR: CDAS-PT (rel) requires the determinant CI backend (cisolver=aldet)\n");
        exit(EXIT_FAILURE);
    }
    CAS->CI->as_aldet()->PT2_import_data(T.RF_P3_JK,
                            T.RF_P3_AB,
                            T.RF_PV_JK,
                            T.RF_PV_AB,
                            T.RF_PH,
                            T.RF_PS);
    CAS->tensors_recalc(0);
//         CAS->CI_calc(1,1);
        
    double E0 = CAS->CI->as_aldet()->E_core;//+CAS->CI->as_aldet()->T0;
//     for(int i=0;i<n_act*n_act;i++)H_AA[i]+=T.RF_PH[i];
    
    double * so_x_vv = new double[n_act*n_act];
    double * so_y_vv = new double[n_act*n_act];
    double * so_z_vv = new double[n_act*n_act];
    double * so_x = new double[n_ao*n_ao];set_zero_matr(so_x, n_ao*n_ao);
    double * so_y = new double[n_ao*n_ao];set_zero_matr(so_y, n_ao*n_ao);
    double * so_z = new double[n_ao*n_ao];set_zero_matr(so_z, n_ao*n_ao);

    set_zero_matr(so_x_vv,n_act*n_act);
    set_zero_matr(so_y_vv,n_act*n_act);
    set_zero_matr(so_z_vv,n_act*n_act);
    grpp_engine.calc_SO_AO(so_x,so_y,so_z);
    
    transform_from_col_MO(so_x_vv,so_x, n_ao, ACT_VEC, n_act, ACT_VEC, n_act);
    transform_from_col_MO(so_y_vv,so_y, n_ao, ACT_VEC, n_act, ACT_VEC, n_act);
    transform_from_col_MO(so_z_vv,so_z, n_ao, ACT_VEC, n_act, ACT_VEC, n_act);
    
    aldet_rel_data CI_rel;
    
    CI_rel.get_dim(CAS->CI->as_aldet()->n_act,CAS->CI->as_aldet()->na, CAS->CI->as_aldet()->nb, 2, CAS->CI->as_aldet()->print_number);
    CI_rel.init_zero_vec(-1,0);
    
    double * AA = new double[n_act*n_act*n_act*n_act];
    double * AB = new double[n_act*n_act*n_act*n_act];
    
    for(int i=0; i<n_act*n_act*n_act*n_act;i++)AA[i]=CAS->CI->as_aldet()->act_INTS_AA[i];//+T.RF_PV_JK[i];
    for(int i=0; i<n_act*n_act*n_act*n_act;i++)AB[i]=CAS->CI->as_aldet()->act_INTS_AB[i];//+T.RF_PV_AB[i];
    
    CI_rel.simple_import_data(AA,
                              AB,
                              CAS->CI->as_aldet()->F_act_A,
                              E0);
    CI_rel.SO_update(so_x_vv,so_y_vv,so_z_vv);
    
    
    CI_rel.gen_ext_ind();
    CI_rel.PT2_import_data(T.RF_P3_JK,
                           T.RF_P3_AB,
                           T.RF_PV_JK,
                           T.RF_PV_AB,
                           T.RF_PH,
                           T.RF_PS);
    CI_rel.PT_update();
    
    CI_rel.H_full_calc_and_diag(0);
    
    CI_rel.print_states(0,CI_rel.Nd,1);
        
    fprintf(out_stream,"\n\nCDAS-PT2 Energy summary:\n");
    int dim=10;
    PrintEnergy(CI_rel.E_states[0],10,1);

    fprintf(out_stream,"\n");
    
    CI_rel.H_mult(0,dim);
    double * tmp = new double[dim*dim];
    
    cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,
                dim,dim,CI_rel.Nd,1.0,
                CI_rel.coef_r[0],CI_rel.n_states[0],
                CI_rel.Hv_r     ,CI_rel.n_states[0],0.0,
                tmp    ,dim);//check it!!!!
    cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,
                dim,dim,CI_rel.Nd,1.0,
                CI_rel.coef_i[0],CI_rel.n_states[0],
                CI_rel.Hv_i     ,CI_rel.n_states[0],1.0,
                tmp    ,dim);//check it!!!!
    printf("real\n");
    PrintMatr10(tmp, dim , dim,0);
    
    cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,
                dim,dim,CI_rel.Nd,1.0,
                CI_rel.coef_r[0],CI_rel.n_states[0],
                CI_rel.Hv_i     ,CI_rel.n_states[0],0.0,
                tmp    ,dim);//check it!!!!
    cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,
                dim,dim,CI_rel.Nd,-1.0,
                CI_rel.coef_i[0],CI_rel.n_states[0],
                CI_rel.Hv_r     ,CI_rel.n_states[0],1.0,
                tmp    ,dim);//check it!!!!
    printf("imaginary\n");
    PrintMatr10(tmp, dim , dim,0);
        
    printf_timer("CDAS-PT2");
    
    
    delete[] H_CV;
    delete[] H_CA;
    delete[] H_AA;
    delete[] H_AV;
    delete[] H_core;
    delete[] COR_VEC;
    delete[] ACT_VEC;
    delete[] VIRT_VEC;
    
    delete[] d_x1  ;
    delete[] d_y1  ;
    delete[] d_z1  ;
    delete[] d_x_CV;
    delete[] d_y_CV;
    delete[] d_z_CV;
    delete[] d_x_AV;
    delete[] d_y_AV;
    delete[] d_z_AV;
    delete[] d_x_CA;
    delete[] d_y_CA;
    delete[] d_z_CA;
    
    delete[] name;
    
    delete[] J       ;
    delete[] K       ;
    delete[] act_INTS ;
#endif
#ifndef _USE_GRPP
    printf("CDAS_PT2_rel can not be used without GRPP\n");
    exit(0);
#endif
    return 0;
 
}
