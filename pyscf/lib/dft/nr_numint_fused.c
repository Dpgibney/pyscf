/* Copyright 2014-2020 The PySCF Developers. All Rights Reserved.

   Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.

 *
 * The BLAS level 3 sparse XC kernels of nr_numint_sparse.c with the AO values
 * computed in place.
 *
 * VXCeval_rho_sparse_gemm, VXCdot_ao_mo_sparse_gemm, VXCdot_aow_ao_sparse_gemm,
 * VXCdot_ao_aow_sparse_gemm and VXCdot_ao_wv_ao_sparse_gemm gather, for each
 * group of GEMM_NBLK blocks of BLKSIZE grid points, the AO values of the shells
 * unscreened on any of the blocks from an AO array that eval_ao wrote to
 * memory. eval_ao is bound by writing that array, and the kernels read it back.
 * The kernels below compute the AO values of each group directly in the gather
 * buffers, with the functions eval_ao calls (GTOcontract_exp0/1,
 * GTOshell_eval_grid_cart(_deriv1), CINTc2s_ket_sph1), and pass them through
 * the same dgemm/dsyrk calls and sums. Their results equal those of the kernels
 * above bit for bit, for each density matrix or potential of a batch, while the
 * AO values of a group are computed once for the whole batch.
 *
 * The contracted radial parts of the AO values of each block and unscreened
 * shell, sum_p c_p exp(-a_p r^2), and for first derivatives also
 * sum_p -2 a_p c_p exp(-a_p r^2), can be kept in a cache (VXCfused_radial_fill)
 * and read instead of computed. A cache for first derivatives also serves
 * kernels that need no derivatives.
 *
 * The kernels take one block of block_loop: coords[3,ldc] are the coordinates
 * of its grid points, screen_index[nblk,nbas] its rows of the screen index and
 * roffs[nblk,nbas] the positions of its radial parts in rcache (rcache = NULL:
 * computed).
 */

#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include "config.h"
#include "gto/grid_ao_drv.h"
#include "np_helper/np_helper.h"
#include "vhf/fblas.h"
#include "nr_numint_gemm.h"

// GEMM_NBLK for the Python side (numint._GridAOData.group_naos)
int VXCfused_gemm_nblk()
{
        return GEMM_NBLK;
}

// STREAMS_PER_THREAD for the Python side: the kernels that sum partial matrices
// keep up to that many per thread (_slot_nstreams)
int VXCfused_streams_per_thread()
{
        return STREAMS_PER_THREAD;
}

// The work buffer of _eval_group for ncomp AO components
#define EVAL_WORK(ncomp)        (BLKSIZE*(3 + NPRIMAX*2 + NCTR_CART*(ncomp)))
#define FUSED_LDA       0
#define FUSED_GGA       1
#define FUSED_MGGA      2

void GTOshell_eval_grid_cart(double *gto, double *ri, double *exps,
                             double *coord, double *alpha, double *coeff,
                             double *env, int l, int np, int nc,
                             size_t nao, size_t ngrids, size_t blksize);
void GTOshell_eval_grid_cart_deriv1(double *gto, double *ri, double *exps,
                                    double *coord, double *alpha, double *coeff,
                                    double *env, int l, int np, int nc,
                                    size_t nao, size_t ngrids, size_t blksize);
void GTOshell_eval_grid_cart_deriv2(double *gto, double *ri, double *exps,
                                    double *coord, double *alpha, double *coeff,
                                    double *env, int l, int np, int nc,
                                    size_t nao, size_t ngrids, size_t blksize);
void GTOshell_eval_grid_cart_deriv3(double *gto, double *ri, double *exps,
                                    double *coord, double *alpha, double *coeff,
                                    double *env, int l, int np, int nc,
                                    size_t nao, size_t ngrids, size_t blksize);

// The functions of GTOval_sph_deriv0..3: contracted (deriv 0, 1) or primitive
// (deriv 2, 3) exponentials, and the polynomial parts
static const FPtr_exp _eval_exp[] = {
        GTOcontract_exp0, GTOcontract_exp1, GTOprim_exp, GTOprim_exp};
static const FPtr_eval _eval_poly[] = {
        GTOshell_eval_grid_cart, GTOshell_eval_grid_cart_deriv1,
        GTOshell_eval_grid_cart_deriv2, GTOshell_eval_grid_cart_deriv3};
double *CINTc2s_ket_sph1(double *sph, double *cart, int lds, int ldc, int l);
double CINTcommon_fac_sp(int l);

/*
 * aobuf[c,n,k] for the components c < (deriv+1)(deriv+2)(deriv+3)/6, deriv <= 3,
 * n < g->nao and k < ng: the AO value (c = 0) or its derivative c of the n-th AO
 * of group g at grid point blk0*BLKSIZE+k of the block, as eval_ao
 * (GTOval_sph_deriv0..3) computes it, and zero on the blocks where the shell of
 * the AO is screened. The radial parts rcache are for deriv <= 1.
 */
static void _eval_group(double *aobuf, int deriv, GemmGroup *g, int ng,
                        double *coords, size_t ldc, int blk0,
                        double *rcache, int64_t *roffs, int nbas,
                        int *atm, int *bas, double *env, double *work)
{
        const int ncomp = (deriv+1)*(deriv+2)*(deriv+3)/6;
        const size_t comp_size = (size_t)g->nao * ng;
        const size_t ig0 = (size_t)blk0 * BLKSIZE;
        FPtr_exp fexp = _eval_exp[deriv];
        FPtr_eval feval = _eval_poly[deriv];
        double *grid2atm = work;
        double *eprim = grid2atm + 3*BLKSIZE;
        double *cart = eprim + NPRIMAX*BLKSIZE*2;
        int s, b, k0, k, r, c, ic, ish, l, np, nc, deg, dcart, bgrids;
        size_t n = 0;
        double *ri, *p_exp, *pcoeff, *pao, *pcart, *pc, *px;
        for (s = 0; s < g->nshl; s++) {
                ish = g->shl[s];
                l  = bas[ish*BAS_SLOTS+ANG_OF];
                np = bas[ish*BAS_SLOTS+NPRIM_OF];
                nc = bas[ish*BAS_SLOTS+NCTR_OF];
                deg = 2 * l + 1;
                dcart = (l+1)*(l+2)/2;
                ri = env + atm[bas[ish*BAS_SLOTS+ATOM_OF]*ATM_SLOTS+PTR_COORD];
                p_exp  = env + bas[ish*BAS_SLOTS+PTR_EXP];
                pcoeff = env + bas[ish*BAS_SLOTS+PTR_COEFF];
                for (b = 0, k0 = 0; k0 < ng; b++, k0 += BLKSIZE) {
                        bgrids = MIN(BLKSIZE, ng - k0);
                        pao = aobuf + n * ng + k0;
                        if (!(g->blkmask[s] & (1 << b))) {
                                for (c = 0; c < ncomp; c++) {
                                for (r = 0; r < nc*deg; r++) {
                                        px = pao + c * comp_size + r * (size_t)ng;
                                        for (k = 0; k < bgrids; k++) {
                                                px[k] = 0;
                                        }
                                } }
                                continue;
                        }
                        // as _fill_grid2atm of grid_ao_drv.c
                        px = coords + ig0 + k0;
                        for (k = 0; k < bgrids; k++) {
                                grid2atm[0*BLKSIZE+k] = px[0*ldc+k] - ri[0];
                                grid2atm[1*BLKSIZE+k] = px[1*ldc+k] - ri[1];
                                grid2atm[2*BLKSIZE+k] = px[2*ldc+k] - ri[2];
                        }
                        if (rcache != NULL) {
                                pc = rcache + roffs[(size_t)(blk0+b)*nbas+ish];
                                memcpy(eprim, pc, sizeof(double)*nc*BLKSIZE);
                                if (deriv == 1) {
                                        memcpy(eprim+NPRIMAX*BLKSIZE, pc+nc*BLKSIZE,
                                               sizeof(double)*nc*BLKSIZE);
                                }
                        } else {
                                (*fexp)(eprim, grid2atm, p_exp, pcoeff, l, np, nc,
                                        bgrids, CINTcommon_fac_sp(l));
                        }
                        // as GTOeval_sph_iter of grid_ao_drv.c
                        if (l <= 1) {
                                (*feval)(pao, ri, eprim, grid2atm, p_exp, pcoeff,
                                         env, l, np, nc, g->nao, ng, bgrids);
                        } else {
                                (*feval)(cart, ri, eprim, grid2atm, p_exp, pcoeff,
                                         env, l, np, nc, nc*dcart, bgrids, bgrids);
                                pcart = cart;
                                for (c = 0; c < ncomp; c++) {
                                for (ic = 0; ic < nc; ic++) {
                                        CINTc2s_ket_sph1(pao + c * comp_size + ic * deg * (size_t)ng,
                                                         pcart, ng, bgrids, l);
                                        pcart += dcart * bgrids;
                                } }
                        }
                }
                n += nc * deg;
        }
}

/*
 * The radial parts of the AO values of every block of BLKSIZE grid points and
 * every shell unscreened on it: nctr doubles per grid point for deriv 0,
 * 2*nctr for deriv 1, at rcache + roffs[ib*nbas+ish]. coords[3,ngrids].
 */
void VXCfused_radial_fill(double *rcache, int64_t *roffs, int deriv,
                          double *coords, int ngrids, uint8_t *screen_index,
                          int *atm, int natm, int *bas, int nbas, double *env)
{
        const size_t Ngrids = ngrids;
        const int nblk = (ngrids + BLKSIZE - 1) / BLKSIZE;
        FPtr_exp fexp = deriv == 0 ? GTOcontract_exp0 : GTOcontract_exp1;
#pragma omp parallel
{
        double *grid2atm = malloc(sizeof(double) * BLKSIZE*(3 + NPRIMAX*2));
        double *eprim = grid2atm + 3*BLKSIZE;
        int ib, ish, k, l, nc, bgrids;
        double *ri, *pc, *px;
#pragma omp for schedule(dynamic, 4)
        for (ib = 0; ib < nblk; ib++) {
                bgrids = MIN(BLKSIZE, ngrids - ib*BLKSIZE);
                px = coords + (size_t)ib * BLKSIZE;
                for (ish = 0; ish < nbas; ish++) {
                        if (!screen_index[(size_t)ib*nbas+ish]) {
                                continue;
                        }
                        l  = bas[ish*BAS_SLOTS+ANG_OF];
                        nc = bas[ish*BAS_SLOTS+NCTR_OF];
                        ri = env + atm[bas[ish*BAS_SLOTS+ATOM_OF]*ATM_SLOTS+PTR_COORD];
                        for (k = 0; k < bgrids; k++) {
                                grid2atm[0*BLKSIZE+k] = px[0*Ngrids+k] - ri[0];
                                grid2atm[1*BLKSIZE+k] = px[1*Ngrids+k] - ri[1];
                                grid2atm[2*BLKSIZE+k] = px[2*Ngrids+k] - ri[2];
                        }
                        (*fexp)(eprim, grid2atm, env + bas[ish*BAS_SLOTS+PTR_EXP],
                                env + bas[ish*BAS_SLOTS+PTR_COEFF], l,
                                bas[ish*BAS_SLOTS+NPRIM_OF], nc, bgrids,
                                CINTcommon_fac_sp(l));
                        pc = rcache + roffs[(size_t)ib*nbas+ish];
                        memcpy(pc, eprim, sizeof(double)*nc*BLKSIZE);
                        if (deriv == 1) {
                                memcpy(pc+nc*BLKSIZE, eprim+NPRIMAX*BLKSIZE,
                                       sizeof(double)*nc*BLKSIZE);
                        }
                }
        }
        free(grid2atm);
}
}

// rho[k] = sum_n a[n,k] * c[n,k] over the blocks where the shell of the n-th AO
// is unscreened: the sums of _gemm_contract_rho (nr_numint_sparse.c) on the
// buffer a of _eval_group
static void _contract_group(double *rho, double *a, double *c, GemmGroup *g,
                            int *ao_loc, int ng)
{
        int s, i, b, k, k0, k1;
        int n = 0;
        double *pa, *pc;
        for (k = 0; k < ng; k++) {
                rho[k] = 0;
        }
        for (s = 0; s < g->nshl; s++) {
        for (i = ao_loc[g->shl[s]]; i < ao_loc[g->shl[s]+1]; i++, n++) {
                pa = a + n * (size_t)ng;
                pc = c + n * (size_t)ng;
                for (b = 0, k0 = 0; k0 < ng; b++, k0 += BLKSIZE) {
                        if (g->blkmask[s] & (1 << b)) {
                                k1 = MIN(k0 + BLKSIZE, ng);
                                for (k = k0; k < k1; k++) {
                                        rho[k] += pa[k] * pc[k];
                                }
                        }
                }
        } }
}

static void _zero_rho(double *rho, int nset, int nrho, size_t Ngrids, int ig0, int ng)
{
        int i, k;
        double *prho;
        for (i = 0; i < nset * nrho; i++) {
                prho = rho + i * Ngrids + ig0;
                for (k = 0; k < ng; k++) {
                        prho[k] = 0;
                }
        }
}

/*
 * VXCeval_rho_sparse_gemm for each of the real symmetric dms[nset,nao,nao]:
 * rho[i,0], for nderiv >= 1 also rho[i,1:4] (the gradient) and for nderiv == 2
 * also rho[i,4] (tau) of rho[nset,nrho,ngrids].
 */
void VXCfused_eval_rho(double *rho, double *dms, int nset, int nderiv,
                       int nao, int ngrids, double *coords, int ldc,
                       uint8_t *screen_index, int *ao_loc,
                       int *atm, int natm, int *bas, int nbas, double *env,
                       double *rcache, int64_t *roffs)
{
        const size_t Nao = nao;
        const size_t Ngrids = ngrids;
        const int deriv = nderiv == 0 ? 0 : 1;
        const int ncomp = deriv == 0 ? 1 : 4;
        const int nrho = nderiv == 0 ? 1 : (nderiv == 1 ? 4 : 5);
        const int nblk = (ngrids + BLKSIZE - 1) / BLKSIZE;
        const int ngroup = (nblk + GEMM_NBLK - 1) / GEMM_NBLK;
        const int max_nao = MAX(1, _gemm_max_group_aos(screen_index, ngrids, nbas, ao_loc));
#pragma omp parallel
{
        const char TRANS_N = 'N';
        const char TRANS_T = 'T';
        const double D0 = 0;
        const double D1 = 1;
        GemmGroup g;
        _gemm_group_init(&g, nbas);
        double *aobuf = malloc(sizeof(double) * max_nao * (GEMM_NGRIDS*(ncomp+1) + max_nao));
        double *cbuf = aobuf + max_nao * GEMM_NGRIDS * ncomp;
        double *dmbuf = cbuf + max_nao * GEMM_NGRIDS;
        double *work = malloc(sizeof(double) * EVAL_WORK(4));
        double rho1[GEMM_NGRIDS];
        double *dm, *rhoi, *prho, *pin, *pout, *pa;
        int igroup, blk0, blk1, ig0, ng, ns, i, s, s1, j, c, k, n;
// each group writes its own grid points of rho, so the result does not depend
// on the schedule
#pragma omp for schedule(dynamic, 4)
        for (igroup = 0; igroup < ngroup; igroup++) {
                blk0 = igroup * GEMM_NBLK;
                blk1 = MIN(blk0 + GEMM_NBLK, nblk);
                ig0 = blk0 * BLKSIZE;
                ng = MIN(blk1 * BLKSIZE, ngrids) - ig0;
                _gemm_group_shells(&g, screen_index, blk0, blk1, nbas, ao_loc);
                ns = g.nao;
                if (ns == 0) {
                        _zero_rho(rho, nset, nrho, Ngrids, ig0, ng);
                        continue;
                }
                _eval_group(aobuf, deriv, &g, ng, coords, ldc, blk0, rcache, roffs,
                            nbas, atm, bas, env, work);
                for (i = 0; i < nset; i++) {
                        dm = dms + i * Nao * Nao;
                        rhoi = rho + i * nrho * Ngrids;
                        // dmbuf[m,n] = dm[j,j1] for the m-th AO j and the n-th AO j1
                        n = 0;
                        for (s = 0; s < g.nseg; s++) {
                        for (j = g.seg_ao[s]; j < g.seg_ao[s] + g.seg_len[s]; j++, n++) {
                                pin = dm + j * Nao;
                                pout = dmbuf + n * (size_t)ns;
                                for (s1 = 0; s1 < g.nseg; s1++) {
                                        for (k = 0; k < g.seg_len[s1]; k++) {
                                                pout[g.seg_off[s1]+k] = pin[g.seg_ao[s1]+k];
                                        }
                                }
                        } }
                        // cbuf[n,k] = sum_m dmbuf[m,n] * aobuf[0,m,k]
                        dgemm_(&TRANS_N, &TRANS_T, &ng, &ns, &ns, &D1, aobuf, &ng,
                               dmbuf, &ns, &D0, cbuf, &ng);
                        _gemm_contract_buf(rhoi + ig0, aobuf, cbuf, ns, ng);
                        if (nderiv == 0) {
                                continue;
                        }
                        for (c = 1; c < 4; c++) {
                                _contract_group(rho1, aobuf + c * (size_t)ns * ng, cbuf,
                                                &g, ao_loc, ng);
                                prho = rhoi + c * Ngrids + ig0;
                                for (k = 0; k < ng; k++) {
                                        prho[k] = rho1[k] * 2;
                                }
                        }
                        if (nderiv == 1) {
                                continue;
                        }
                        prho = rhoi + 4 * Ngrids + ig0;
                        for (k = 0; k < ng; k++) {
                                prho[k] = 0;
                        }
                        for (c = 1; c < 4; c++) {
                                pa = aobuf + c * (size_t)ns * ng;
                                dgemm_(&TRANS_N, &TRANS_T, &ng, &ns, &ns, &D1, pa, &ng,
                                       dmbuf, &ns, &D0, cbuf, &ng);
                                _gemm_contract_buf(rho1, pa, cbuf, ns, ng);
                                for (k = 0; k < ng; k++) {
                                        prho[k] += rho1[k] * .5;
                                }
                        }
                }
        }
        _gemm_group_free(&g);
        free(aobuf);
        free(work);
}
}

// rho[k] = sum_o a[o,k] * b[o,k], in the order of VXC_dcontract_rho
static void _contract_mo(double *rho, double *a, double *b, int nocc, int ng)
{
        int o, k;
        for (k = 0; k < ng; k++) {
                rho[k] = a[k] * b[k];
        }
        for (o = 1; o < nocc; o++) {
                for (k = 0; k < ng; k++) {
                        rho[k] += a[o*(size_t)ng+k] * b[o*(size_t)ng+k];
                }
        }
}

/*
 * The densities of eval_rho2 from the orbitals cmo[i] = mo_coeff[:,occ] *
 * sqrt(mo_occ[occ]) of each set i, given as consecutive [nao,nocc[i]] arrays
 * in cmo: rho[i,0], for nderiv >= 1 also rho[i,1:4] and for nderiv == 2 also
 * rho[i,4] (tau) of rho[nset,nrho,ngrids]. The products of the AO values with
 * the orbitals are those of VXCdot_ao_mo_sparse_gemm, and the sums those of
 * _contract_rho (VXC_dcontract_rho) in eval_rho2, except for the GGA gradient:
 * 2 sum_n ao[c,n] Z[n] with Z = cmo (ao[0] cmo)^T, one GEMM for the three
 * components instead of three. It equals eval_rho2's to rounding.
 */
void VXCfused_eval_rho_mo(double *rho, double *cmo, int *nocc, int nset, int nderiv,
                          int nao, int ngrids, double *coords, int ldc,
                          uint8_t *screen_index, int *ao_loc,
                          int *atm, int natm, int *bas, int nbas, double *env,
                          double *rcache, int64_t *roffs)
{
        const size_t Ngrids = ngrids;
        const int deriv = nderiv == 0 ? 0 : 1;
        const int ncomp = deriv == 0 ? 1 : 4;
        const int nrho = nderiv == 0 ? 1 : (nderiv == 1 ? 4 : 5);
        const int nblk = (ngrids + BLKSIZE - 1) / BLKSIZE;
        const int ngroup = (nblk + GEMM_NBLK - 1) / GEMM_NBLK;
        const int max_nao = MAX(1, _gemm_max_group_aos(screen_index, ngrids, nbas, ao_loc));
        size_t *cmo_off = malloc(sizeof(size_t) * (nset + 1));
        int iset, max_nocc = 1;
        cmo_off[0] = 0;
        for (iset = 0; iset < nset; iset++) {
                cmo_off[iset+1] = cmo_off[iset] + (size_t)nao * nocc[iset];
                max_nocc = MAX(max_nocc, nocc[iset]);
        }
#pragma omp parallel
{
        const char TRANS_N = 'N';
        const char TRANS_T = 'T';
        const double D0 = 0;
        const double D1 = 1;
        GemmGroup g;
        _gemm_group_init(&g, nbas);
        // v1: Z[ns,ng] for GGA, ao[c]*cbuf for meta-GGA
        const int nv1 = nderiv == 1 ? max_nao : max_nocc;
        double *aobuf = malloc(sizeof(double) * (max_nao * (GEMM_NGRIDS*ncomp + (size_t)max_nocc)
                                                 + (max_nocc + (size_t)nv1) * GEMM_NGRIDS));
        double *cbuf = aobuf + max_nao * GEMM_NGRIDS * ncomp;
        double *v0 = cbuf + max_nao * (size_t)max_nocc;
        double *v1 = v0 + max_nocc * GEMM_NGRIDS;
        double *work = malloc(sizeof(double) * EVAL_WORK(4));
        double rho1[GEMM_NGRIDS];
        double *rhoi, *prho, *pin, *pout, *ptau;
        int igroup, blk0, blk1, ig0, ng, ns, nc, i, s, c, k;
        size_t nseg_c;
#pragma omp for schedule(dynamic, 4)
        for (igroup = 0; igroup < ngroup; igroup++) {
                blk0 = igroup * GEMM_NBLK;
                blk1 = MIN(blk0 + GEMM_NBLK, nblk);
                ig0 = blk0 * BLKSIZE;
                ng = MIN(blk1 * BLKSIZE, ngrids) - ig0;
                _gemm_group_shells(&g, screen_index, blk0, blk1, nbas, ao_loc);
                ns = g.nao;
                if (ns == 0) {
                        _zero_rho(rho, nset, nrho, Ngrids, ig0, ng);
                        continue;
                }
                _eval_group(aobuf, deriv, &g, ng, coords, ldc, blk0, rcache, roffs,
                            nbas, atm, bas, env, work);
                for (i = 0; i < nset; i++) {
                        nc = nocc[i];
                        rhoi = rho + i * nrho * Ngrids;
                        if (nc == 0) {
                                _zero_rho(rhoi, 1, nrho, Ngrids, ig0, ng);
                                continue;
                        }
                        // cbuf[n,o] = cmo[i][j,o] for the n-th AO j of the group
                        pout = cbuf;
                        for (s = 0; s < g.nseg; s++) {
                                pin = cmo + cmo_off[i] + g.seg_ao[s] * (size_t)nc;
                                nseg_c = g.seg_len[s] * (size_t)nc;
                                for (k = 0; k < nseg_c; k++) {
                                        pout[k] = pin[k];
                                }
                                pout += nseg_c;
                        }
                        // v0[o,k] = sum_n aobuf[0,n,k] * cbuf[n,o]
                        dgemm_(&TRANS_N, &TRANS_T, &ng, &nc, &ns, &D1, aobuf, &ng,
                               cbuf, &nc, &D0, v0, &ng);
                        _contract_mo(rhoi + ig0, v0, v0, nc, ng);
                        if (nderiv == 0) {
                                continue;
                        }
                        if (nderiv == 1) {
                                // sum_o v0[o,k] (ao[c] cbuf)[o,k] = sum_n aobuf[c,n,k] Z[n,k]
                                // with Z[n,k] = sum_o cbuf[n,o] v0[o,k]: one GEMM for the
                                // three gradient components (the AO values are zero on the
                                // screened blocks _contract_group skips)
                                dgemm_(&TRANS_N, &TRANS_N, &ng, &ns, &nc, &D1, v0, &ng,
                                       cbuf, &nc, &D0, v1, &ng);
                                for (c = 1; c < 4; c++) {
                                        _contract_group(rho1, aobuf + c * (size_t)ns * ng, v1,
                                                        &g, ao_loc, ng);
                                        prho = rhoi + c * Ngrids + ig0;
                                        for (k = 0; k < ng; k++) {
                                                prho[k] = rho1[k] * 2;
                                        }
                                }
                                continue;
                        }
                        ptau = rhoi + 4 * Ngrids + ig0;
                        for (k = 0; k < ng; k++) {
                                ptau[k] = 0;
                        }
                        for (c = 1; c < 4; c++) {
                                dgemm_(&TRANS_N, &TRANS_T, &ng, &nc, &ns, &D1,
                                       aobuf + c * (size_t)ns * ng, &ng,
                                       cbuf, &nc, &D0, v1, &ng);
                                _contract_mo(rho1, v0, v1, nc, ng);
                                prho = rhoi + c * Ngrids + ig0;
                                for (k = 0; k < ng; k++) {
                                        prho[k] = rho1[k] * 2;
                                }
                                _contract_mo(rho1, v1, v1, nc, ng);
                                for (k = 0; k < ng; k++) {
                                        ptau[k] += rho1[k];
                                }
                        }
                        for (k = 0; k < ng; k++) {
                                ptau[k] *= .5;
                        }
                }
        }
        _gemm_group_free(&g);
        free(aobuf);
        free(work);
}
        free(cmo_off);
}

/*
 * The XC matrices of the potentials wv[nset,nwv,ngrids], added to
 * vmat[nset,nao,nao] (and vtau[nset,nao,nao]), as the *_sparse_gemm kernels
 * add them for each set:
 *   FUSED_LDA  (nwv = 1): VXCdot_aow_ao_sparse_gemm(vmat[i], ao, ao, wv[i], hermi),
 *              vmat[i] += ao[0]^T wv[i] ao[0]; with hermi (symmetric), by dsyrk on
 *              the lower triangle, which is then copied to the upper one.
 *   FUSED_GGA  (nwv = 4): VXCdot_ao_aow_sparse_gemm(vmat[i], ao, wv[i], 4),
 *              vmat[i] += ao[0]^T sum_c wv[i,c] ao[c].
 *   FUSED_MGGA (nwv = 5): as FUSED_GGA with wv[i,0:4], and
 *              VXCdot_ao_wv_ao_sparse_gemm(vtau[i], ao[1:4], wv[i,4], 3),
 *              vtau[i] += sum_c ao[c]^T wv[i,4] ao[c] for c = 1,2,3, symmetric.
 * Each thread keeps nset (FUSED_MGGA: 2*nset) private [nao,nao] matrices.
 */
void VXCfused_dot_wv(double *vmat, double *vtau, double *wv, int nset, int xctype,
                     int hermi, int nao, int ngrids, double *coords, int ldc,
                     uint8_t *screen_index, int *ao_loc,
                     int *atm, int natm, int *bas, int nbas, double *env,
                     double *rcache, int64_t *roffs)
{
        const size_t Nao = nao;
        const size_t Ngrids = ngrids;
        const size_t nn = Nao * Nao;
        const int nwv = xctype == FUSED_LDA ? 1 : (xctype == FUSED_GGA ? 4 : 5);
        const int deriv = xctype == FUSED_LDA ? 0 : 1;
        const int ncomp = deriv == 0 ? 1 : 4;
        // the products for vmat by dsyrk (LDA with a symmetric hermi) or by dgemm;
        // with vhermi, the lower triangle of vmat is summed and copied to the upper
        const int symmetric = xctype == FUSED_LDA && (hermi == HERMITIAN || hermi == SYMMETRIC);
        const int vhermi = xctype == FUSED_LDA ? hermi : 0;
        const int npriv = xctype == FUSED_MGGA ? 2 * nset : nset;
        const int nblk = (ngrids + BLKSIZE - 1) / BLKSIZE;
        const int ngroup = (nblk + GEMM_NBLK - 1) / GEMM_NBLK;
        const int max_nao = _gemm_max_group_aos(screen_index, ngrids, nbas, ao_loc);
        const int nstream = _slot_nstreams(ngroup);
        int iset;
        if (max_nao > 0 && nset > 0) {
        SlotStreams st;
        _slot_streams_init(&st, ngroup, nstream);
        double **vparts = _slot_parts_alloc(nstream, npriv * nn);
#pragma omp parallel
{
        const char TRANS_N = 'N';
        const char TRANS_T = 'T';
        const char UPLO = 'U';  // cbuf[n,m] for m <= n in C order
        const double D0 = 0;
        const double D1 = 1;
        const double DM1 = -1;
        GemmGroup g;
        _gemm_group_init(&g, nbas);
        char *skip = malloc(sizeof(char) * nstream);
        // AO values, then the gathered operands (3 components at most), then the product
        double *aobuf = malloc(sizeof(double) * max_nao * (GEMM_NGRIDS*(ncomp+3) + (size_t)max_nao));
        double *opbuf = aobuf + max_nao * GEMM_NGRIDS * ncomp;
        double *cbuf = opbuf + max_nao * GEMM_NGRIDS * 3;
        double *work = malloc(sizeof(double) * EVAL_WORK(4));
        double sqrtw[GEMM_NGRIDS];
        int pidx[GEMM_NGRIDS];
        int igroup, blk0, blk1, ig0, ng, ns, np, nk, sign, i, j, k, k0, k1;
        int b, s, c, p, n, mask, comp0, ncsym, set, slot, stream;
        size_t comp_size;
        double w, beta;
        double *wvi, *wsym, *pbuf, *pa, *pw, *vout, *vpriv;
// the deterministic dynamic schedule of _slot_take, as in _dot_ao_ao_gemm: vmat is
// reproducible for a given number of threads and equals the *_sparse_gemm
// kernels' result
        stream = -1;
        while ((slot = _slot_take(&st, &stream, skip)) >= 0) {
        vpriv = _slot_part(&st, vparts, stream, slot, npriv * nn);
        for (igroup = slot * SLOT_GROUPS;
             igroup < MIN((slot+1) * SLOT_GROUPS, ngroup); igroup++) {
                blk0 = igroup * GEMM_NBLK;
                blk1 = MIN(blk0 + GEMM_NBLK, nblk);
                ig0 = blk0 * BLKSIZE;
                ng = MIN(blk1 * BLKSIZE, ngrids) - ig0;
                _gemm_group_shells(&g, screen_index, blk0, blk1, nbas, ao_loc);
                ns = g.nao;
                if (ns == 0) {
                        continue;
                }
                comp_size = (size_t)ns * ng;
                _eval_group(aobuf, deriv, &g, ng, coords, ldc, blk0, rcache, roffs,
                            nbas, atm, bas, env, work);
                for (set = 0; set < npriv; set++) {
                        i = xctype == FUSED_MGGA ? set / 2 : set;
                        wvi = wv + (size_t)i * nwv * Ngrids;
                        vout = vpriv + set * nn;
                        if (xctype == FUSED_MGGA && set % 2 == 1) {
                                // the tau term: dsyrk of ao[1:4] scaled by sqrt|wv[i,4]|
                                wsym = wvi + 4 * Ngrids;
                                comp0 = 1;
                                ncsym = 3;
                        } else if (symmetric) {
                                wsym = wvi;
                                comp0 = 0;
                                ncsym = 1;
                        } else {
                                // opbuf[n,k] = sum_c wv[i,c,ig0+k] * ao[c,n,k] for
                                // c < nwv (LDA: 1, GGA and MGGA: 4), zero where
                                // the shell is screened (_gemm_gather with weights)
                                pbuf = opbuf;
                                n = 0;
                                for (s = 0; s < g.nshl; s++) {
                                for (j = ao_loc[g.shl[s]]; j < ao_loc[g.shl[s]+1]; j++, n++) {
                                        pa = aobuf + n * (size_t)ng;
                                        for (b = 0, k0 = 0; k0 < ng; b++, k0 += BLKSIZE) {
                                                k1 = MIN(k0 + BLKSIZE, ng);
                                                if (!(g.blkmask[s] & (1 << b))) {
                                                        for (k = k0; k < k1; k++) {
                                                                pbuf[k] = 0;
                                                        }
                                                        continue;
                                                }
                                                pw = wvi + ig0;
                                                for (k = k0; k < k1; k++) {
                                                        pbuf[k] = pa[k] * pw[k];
                                                }
                                                for (c = 1; c < MIN(nwv, 4); c++) {
                                                        pw = wvi + c * Ngrids + ig0;
                                                        for (k = k0; k < k1; k++) {
                                                                pbuf[k] += pa[c*comp_size+k] * pw[k];
                                                        }
                                                }
                                        }
                                        pbuf += ng;
                                } }
                                if (xctype == FUSED_LDA) {
                                        // cbuf[n,m] = sum_k opbuf[n,k] * ao[0,m,k]
                                        dgemm_(&TRANS_T, &TRANS_N, &ns, &ns, &ng, &D1,
                                               aobuf, &ng, opbuf, &ng, &D0, cbuf, &ns);
                                } else {
                                        // cbuf[n,m] = sum_k ao[0,n,k] * opbuf[m,k]
                                        dgemm_(&TRANS_T, &TRANS_N, &ns, &ns, &ng, &D1,
                                               opbuf, &ng, aobuf, &ng, &D0, cbuf, &ns);
                                }
                                _gemm_scatter_add(vout, cbuf, &g, Nao, vhermi);
                                continue;
                        }
                        // dsyrk needs the form A^T A, so the grid points are split by
                        // the sign of the weight and the AO values scaled by
                        // sqrt(|w|) (_dot_ao_ao_gemm, symmetric branch)
                        beta = 0;
                        for (sign = 1; sign >= -1; sign -= 2) {
                                np = 0;
                                for (k = 0; k < ng; k++) {
                                        w = wsym[ig0+k] * sign;
                                        // NaN goes to the positive set so that it propagates
                                        if (w > 0 || (sign > 0 && w != w)) {
                                                pidx[np] = k;
                                                sqrtw[np] = sqrt(w);
                                                np++;
                                        }
                                }
                                if (np == 0) {
                                        continue;
                                }
                                // opbuf[n,c*np+p] = ao[comp0+c,n,pidx[p]] * sqrtw[p],
                                // zero where the shell is screened (_gemm_gather_points)
                                pbuf = opbuf;
                                n = 0;
                                for (s = 0; s < g.nshl; s++) {
                                        mask = g.blkmask[s];
                                        for (j = ao_loc[g.shl[s]]; j < ao_loc[g.shl[s]+1]; j++, n++) {
                                        for (c = 0; c < ncsym; c++) {
                                                pa = aobuf + (comp0+c) * comp_size + n * (size_t)ng;
                                                for (p = 0; p < np; p++) {
                                                        if (mask & (1 << (pidx[p] / BLKSIZE))) {
                                                                pbuf[p] = pa[pidx[p]] * sqrtw[p];
                                                        } else {
                                                                pbuf[p] = 0;
                                                        }
                                                }
                                                pbuf += np;
                                        } }
                                }
                                nk = np * ncsym;
                                dsyrk_(&UPLO, &TRANS_T, &ns, &nk, (sign > 0 ? &D1 : &DM1),
                                       opbuf, &nk, &beta, cbuf, &ns);
                                beta = 1;
                        }
                        if (beta == 0) {  // the weight is zero on all points of the group
                                continue;
                        }
                        _gemm_scatter_add(vout, cbuf, &g, Nao, 1);
                }
        }
        _slot_release(&st, stream);
        }
        int tril;
#pragma omp barrier
#pragma omp for schedule(static)
        for (k = 0; k < npriv * nao; k++) {
                set = k / nao;
                j = k % nao;
                i = xctype == FUSED_MGGA ? set / 2 : set;
                if (xctype == FUSED_MGGA && set % 2 == 1) {
                        vout = vtau + i * nn;
                        tril = 1;
                } else {
                        vout = vmat + i * nn;
                        tril = vhermi;
                }
                _slot_streams_add(vout + j*Nao, vparts, nstream, set * nn + j * Nao,
                                  tril ? j+1 : nao);
        }
        _gemm_group_free(&g);
        free(skip);
        free(aobuf);
        free(work);
}
        _slot_parts_free(vparts, nstream);
        _slot_streams_free(&st);
        }
        if (max_nao > 0) {
                for (iset = 0; iset < nset; iset++) {
                        if (vhermi != 0) {
                                NPdsymm_triu(nao, vmat + iset * nn, vhermi);
                        }
                        if (xctype == FUSED_MGGA) {
                                NPdsymm_triu(nao, vtau + iset * nn, HERMITIAN);
                        }
                }
        }
}

// dst[n*ld+k] = sum_t aobuf[c_t,n,k] * wv[u_t,ig0+k] (u_t < 0: weight 1) for the
// nt = term[0] pairs (c_t, u_t) = (term[1+2t], term[2+2t]), and zero on the
// blocks where the shell of the n-th AO is screened
static void _combine(double *dst, size_t ld, double *aobuf, size_t comp_size,
                     int *term, double *wv, size_t Ngrids, int ig0,
                     GemmGroup *g, int *ao_loc, int ng)
{
        const int nt = term[0];
        int s, i, n, b, k0, k1, k, t;
        double *pd, *pa, *pw;
        n = 0;
        for (s = 0; s < g->nshl; s++) {
        for (i = ao_loc[g->shl[s]]; i < ao_loc[g->shl[s]+1]; i++, n++) {
                pd = dst + n * ld;
                for (b = 0, k0 = 0; k0 < ng; b++, k0 += BLKSIZE) {
                        k1 = MIN(k0 + BLKSIZE, ng);
                        if (!(g->blkmask[s] & (1 << b))) {
                                for (k = k0; k < k1; k++) {
                                        pd[k] = 0;
                                }
                                continue;
                        }
                        for (t = 0; t < nt; t++) {
                                pa = aobuf + term[1+2*t] * comp_size + n * (size_t)ng;
                                if (term[2+2*t] < 0) {
                                        if (t == 0) {
                                                for (k = k0; k < k1; k++) {
                                                        pd[k] = pa[k];
                                                }
                                        } else {
                                                for (k = k0; k < k1; k++) {
                                                        pd[k] += pa[k];
                                                }
                                        }
                                } else {
                                        pw = wv + term[2+2*t] * Ngrids + ig0;
                                        if (t == 0) {
                                                for (k = k0; k < k1; k++) {
                                                        pd[k] = pa[k] * pw[k];
                                                }
                                        } else {
                                                for (k = k0; k < k1; k++) {
                                                        pd[k] += pa[k] * pw[k];
                                                }
                                        }
                                }
                        }
                }
        } }
}

/* Whether the weights wv[c*ldwv+q], c < nwv, q < ng, are all zero */
static int _wv_all_zero(double *wv, size_t ldwv, int nwv, int ng)
{
        double *pw;
        int c, q;
        for (c = 0; c < nwv; c++) {
                pw = wv + c * ldwv;
                for (q = 0; q < ng; q++) {
                        if (pw[q] != 0) {
                                return 0;
                        }
                }
        }
        return 1;
}

/* Whether every entry of a term {nt, c_0, u_0, ...} carries a weight (u_t >= 0) */
static int _term_weighted(int *term)
{
        int t;
        for (t = 0; t < term[0]; t++) {
                if (term[2+2*t] < 0) {
                        return 0;
                }
        }
        // an empty factor is zero as well
        return 1;
}

/*
 * Sums of products of weighted AO values (up to third derivatives, computed in
 * place), for the XC terms of nuclear gradients and Hessians: for each set k of
 * weights wv[nset,nwv,ngrids] and each output o,
 *   out[k,o,i,j] += sum_s sum_g bra[k,o,s,i,g] * ket[k,s,j,g]
 * where every factor is a combination sum_t ao[c_t,:,g] * wv[k,u_t,g] given by
 * a term {nt, c_0, u_0, ..., c_3, u_3} (u_t < 0: weight 1; TERM_SLOTS ints):
 * ket_terms[nseg] and bra_terms[nout,nseg]. The segments s are stacked along
 * the grid points, so each (k,o) takes one GEMM per group, and the kets are
 * shared by all outputs. out[nset,nout,nao,nao]; deriv <= 3 is the derivative
 * order of the AO components used; rcache only for deriv <= 1. Where every
 * segment has a weighted factor, a set whose weights are all zero on a group
 * of points is skipped there (the weights of one atom's points among the sets
 * of all atoms: one pass over the grid for all of them).
 */
#define TERM_SLOTS      9
void VXCfused_dot_terms(double *out, double *wv, int nset, int nwv,
                        int nout, int nseg, int *ket_terms, int *bra_terms, int deriv,
                        int nao, int ngrids, double *coords, int ldc,
                        uint8_t *screen_index, int *ao_loc,
                        int *atm, int natm, int *bas, int nbas, double *env,
                        double *rcache, int64_t *roffs)
{
        const size_t Nao = nao;
        const size_t Ngrids = ngrids;
        const size_t nn = Nao * Nao;
        const int ncomp = (deriv+1)*(deriv+2)*(deriv+3)/6;
        const int npriv = nset * nout;
        const int nblk = (ngrids + BLKSIZE - 1) / BLKSIZE;
        const int ngroup = (nblk + GEMM_NBLK - 1) / GEMM_NBLK;
        const int max_nao = _gemm_max_group_aos(screen_index, ngrids, nbas, ao_loc);
        const int nstream = _slot_nstreams(ngroup);
        if (deriv > 1) {
                rcache = NULL;
        }
        // zero weights give zero products if a factor of every segment is weighted
        int skip_zero = 1;
        int io, is;
        for (io = 0; io < nout; io++) {
        for (is = 0; is < nseg; is++) {
                if (!_term_weighted(ket_terms + is * TERM_SLOTS) &&
                    !_term_weighted(bra_terms + (io * nseg + is) * TERM_SLOTS)) {
                        skip_zero = 0;
                }
        } }
        if (max_nao > 0 && npriv > 0) {
        SlotStreams st;
        _slot_streams_init(&st, ngroup, nstream);
        double **vparts = _slot_parts_alloc(nstream, npriv * nn);
#pragma omp parallel
{
        const char TRANS_N = 'N';
        const char TRANS_T = 'T';
        const double D0 = 0;
        const double D1 = 1;
        GemmGroup g;
        _gemm_group_init(&g, nbas);
        char *skip = malloc(sizeof(char) * nstream);
        double *aobuf = malloc(sizeof(double) * max_nao * GEMM_NGRIDS * ncomp);
        double *ketbuf = malloc(sizeof(double) * max_nao * GEMM_NGRIDS * nseg * 2);
        double *brabuf = ketbuf + max_nao * GEMM_NGRIDS * nseg;
        double *cbuf = malloc(sizeof(double) * max_nao * max_nao);
        double *work = malloc(sizeof(double) * EVAL_WORK(ncomp));
        int igroup, blk0, blk1, ig0, ng, ns, nk, k, o, s, i, slot, stream;
        size_t comp_size;
        double *wvk, *vpriv;
// the deterministic dynamic schedule of _slot_take: out is reproducible for a
// given number of threads
        stream = -1;
        while ((slot = _slot_take(&st, &stream, skip)) >= 0) {
        vpriv = _slot_part(&st, vparts, stream, slot, npriv * nn);
        for (igroup = slot * SLOT_GROUPS;
             igroup < MIN((slot+1) * SLOT_GROUPS, ngroup); igroup++) {
                blk0 = igroup * GEMM_NBLK;
                blk1 = MIN(blk0 + GEMM_NBLK, nblk);
                ig0 = blk0 * BLKSIZE;
                ng = MIN(blk1 * BLKSIZE, ngrids) - ig0;
                _gemm_group_shells(&g, screen_index, blk0, blk1, nbas, ao_loc);
                ns = g.nao;
                if (ns == 0) {
                        continue;
                }
                comp_size = (size_t)ns * ng;
                nk = nseg * ng;
                _eval_group(aobuf, deriv, &g, ng, coords, ldc, blk0, rcache, roffs,
                            nbas, atm, bas, env, work);
                for (k = 0; k < nset; k++) {
                        wvk = wv + (size_t)k * nwv * Ngrids;
                        if (skip_zero && _wv_all_zero(wvk + ig0, Ngrids, nwv, ng)) {
                                continue;
                        }
                        for (s = 0; s < nseg; s++) {
                                _combine(ketbuf + s * ng, nk, aobuf, comp_size,
                                         ket_terms + s * TERM_SLOTS, wvk, Ngrids, ig0,
                                         &g, ao_loc, ng);
                        }
                        for (o = 0; o < nout; o++) {
                                for (s = 0; s < nseg; s++) {
                                        _combine(brabuf + s * ng, nk, aobuf, comp_size,
                                                 bra_terms + (o * nseg + s) * TERM_SLOTS,
                                                 wvk, Ngrids, ig0, &g, ao_loc, ng);
                                }
                                // cbuf[n,m] = sum_q brabuf[n,q] * ketbuf[m,q]
                                dgemm_(&TRANS_T, &TRANS_N, &ns, &ns, &nk, &D1, ketbuf, &nk,
                                       brabuf, &nk, &D0, cbuf, &ns);
                                _gemm_scatter_add(vpriv + (k * nout + o) * nn, cbuf, &g, Nao, 0);
                        }
                }
        }
        _slot_release(&st, stream);
        }
#pragma omp barrier
#pragma omp for schedule(static)
        for (i = 0; i < npriv * nao; i++) {
                _slot_streams_add(out + i*Nao, vparts, nstream, i*Nao, nao);
        }
        _gemm_group_free(&g);
        free(skip);
        free(aobuf);
        free(ketbuf);
        free(cbuf);
        free(work);
}
        _slot_parts_free(vparts, nstream);
        _slot_streams_free(&st);
        }
}

// out[n,l] = src[i,l] for the n-th AO i of the group, src[nao,ncol]
static void _gather_rows(double *out, double *src, int ncol, GemmGroup *g)
{
        const size_t Ncol = ncol;
        size_t n, q;
        int s;
        for (s = 0; s < g->nseg; s++) {
                double *pin = src + g->seg_ao[s] * Ncol;
                n = g->seg_len[s] * Ncol;
                for (q = 0; q < n; q++) {
                        out[q] = pin[q];
                }
                out += n;
        }
}

// dst[n*ldd + t*m + j] = src[n*lds + t*ng + pts[j]]: the points pts[m] of each of
// the nseg segments stacked along the points
static void _take_points(double *dst, size_t ldd, double *src, size_t lds, int ns,
                         int nseg, int ng, int *pts, int m)
{
        int n, t, j;
        double *pd, *ps;
        for (n = 0; n < ns; n++) {
        for (t = 0; t < nseg; t++) {
                pd = dst + n * ldd + (size_t)t * m;
                ps = src + n * lds + (size_t)t * ng;
                for (j = 0; j < m; j++) {
                        pd[j] = ps[pts[j]];
                }
        } }
}

/*
 * VXCfused_dot_terms for one set of weights wv[nwv,ngrids], apart for the points
 * of each atom and as products with the real orbitals Q[nao,nq] (C order): with
 * v_A[o] the matrix VXCfused_dot_terms adds for output o from the points g of
 * atom A = owner[g] alone (owner[g] < 0 or >= natm_out: no atom),
 *     out[A,o] += v_A[o] Q + v_A[o]^T Q,     out[natm_out,nout,nao,nq].
 * These are the grid-response terms of the Fock matrix derivatives, where the
 * points of an atom move with it: the gradient-type matrices of each atom's
 * points, as the Hessian takes them (times the occupied orbitals). On the
 * points of atom A in a group, with ZK = ket^T Q and ZB[o] = bra[o]^T Q (the
 * segments stacked along the points), v Q = bra[o] ZK and v^T Q = ket ZB[o]:
 * GEMMs of ns x nq x (the points of A), so that all atoms together take one
 * pass over the grid, wherever their points are. A thread takes atoms of its
 * own, whose rows of out are no one else's, and for each of them the groups of
 * points that hold points of the atom: out does not depend on the threads.
 */
void VXCfused_dot_terms_owner_mo(double *out, double *wv, int nwv, int *owner, int natm_out,
                                 int nout, int nseg, int *ket_terms, int *bra_terms, int deriv,
                                 double *Q, int nq,
                                 int nao, int ngrids, double *coords, int ldc,
                                 uint8_t *screen_index, int *ao_loc,
                                 int *atm, int natm, int *bas, int nbas, double *env,
                                 double *rcache, int64_t *roffs)
{
        const size_t Nao = nao;
        const size_t Ngrids = ngrids;
        const int ncomp = (deriv+1)*(deriv+2)*(deriv+3)/6;
        const int nblk = (ngrids + BLKSIZE - 1) / BLKSIZE;
        const int ngroup = (nblk + GEMM_NBLK - 1) / GEMM_NBLK;
        const int max_nao = _gemm_max_group_aos(screen_index, ngrids, nbas, ao_loc);
        if (deriv > 1) {
                rcache = NULL;
        }
        if (max_nao <= 0 || natm_out <= 0 || nout <= 0 || nq <= 0) {
                return;
        }
        // zero weights give zero products if a factor of every segment is weighted
        int skip_zero = 1;
        int io, is;
        for (io = 0; io < nout; io++) {
        for (is = 0; is < nseg; is++) {
                if (!_term_weighted(ket_terms + is * TERM_SLOTS) &&
                    !_term_weighted(bra_terms + (io * nseg + is) * TERM_SLOTS)) {
                        skip_zero = 0;
                }
        } }
        // the groups that hold points of each atom
        int *grp_ptr = calloc(natm_out + 2, sizeof(int));
        char *seen = malloc(sizeof(char) * natm_out);
        int igrp, ig, ia, g0, g1;
        for (igrp = 0; igrp < ngroup; igrp++) {
                g0 = igrp * GEMM_NGRIDS;
                g1 = MIN(g0 + GEMM_NGRIDS, ngrids);
                memset(seen, 0, natm_out);
                for (ig = g0; ig < g1; ig++) {
                        ia = owner[ig];
                        if (ia >= 0 && ia < natm_out && !seen[ia]) {
                                seen[ia] = 1;
                                grp_ptr[ia+2]++;
                        }
                }
        }
        for (ia = 0; ia < natm_out; ia++) {
                grp_ptr[ia+2] += grp_ptr[ia+1];
        }
        // grp_ptr[ia+1] is the position to fill for atom ia; after the fill it is its end
        int *grp_lst = malloc(sizeof(int) * (grp_ptr[natm_out+1] + 1));
        for (igrp = 0; igrp < ngroup; igrp++) {
                g0 = igrp * GEMM_NGRIDS;
                g1 = MIN(g0 + GEMM_NGRIDS, ngrids);
                memset(seen, 0, natm_out);
                for (ig = g0; ig < g1; ig++) {
                        ia = owner[ig];
                        if (ia >= 0 && ia < natm_out && !seen[ia]) {
                                seen[ia] = 1;
                                grp_lst[grp_ptr[ia+1]++] = igrp;
                        }
                }
        }
        free(seen);
#pragma omp parallel
{
        const char TRANS_N = 'N';
        const char TRANS_T = 'T';
        const double D0 = 0;
        const double D1 = 1;
        const size_t nkmax = (size_t)GEMM_NGRIDS * nseg;
        GemmGroup g;
        _gemm_group_init(&g, nbas);
        double *aobuf = malloc(sizeof(double) * max_nao * GEMM_NGRIDS * ncomp);
        double *ketbuf = malloc(sizeof(double) * max_nao * nkmax * 4);
        double *brabuf = ketbuf + (size_t)max_nao * nkmax;
        double *kc = brabuf + (size_t)max_nao * nkmax;
        double *bc = kc + (size_t)max_nao * nkmax;
        double *zk = malloc(sizeof(double) * nkmax * nq * 2);
        double *zb = zk + nkmax * nq;
        double *qg = malloc(sizeof(double) * max_nao * nq * 2);
        double *vbuf = qg + (size_t)max_nao * nq;
        double *work = malloc(sizeof(double) * EVAL_WORK(ncomp));
        int *pts = malloc(sizeof(int) * GEMM_NGRIDS);
        int A, l, igroup, blk0, blk1, ig0, ng, ns, nk, nka, m, o, s, q, c, any;
        size_t comp_size, i, nrow;
        double *outa, *pin, *pout;
#pragma omp for schedule(dynamic, 1)
        for (A = 0; A < natm_out; A++) {
                outa = out + (size_t)A * nout * Nao * nq;
                for (l = grp_ptr[A]; l < grp_ptr[A+1]; l++) {
                        igroup = grp_lst[l];
                        blk0 = igroup * GEMM_NBLK;
                        blk1 = MIN(blk0 + GEMM_NBLK, nblk);
                        ig0 = blk0 * BLKSIZE;
                        ng = MIN(blk1 * BLKSIZE, ngrids) - ig0;
                        // the points of the atom in the group
                        m = 0;
                        any = 0;
                        for (q = 0; q < ng; q++) {
                                if (owner[ig0+q] == A) {
                                        pts[m++] = q;
                                        for (c = 0; c < nwv; c++) {
                                                any |= wv[c * Ngrids + ig0 + q] != 0;
                                        }
                                }
                        }
                        if (m == 0 || (skip_zero && !any)) {
                                continue;
                        }
                        _gemm_group_shells(&g, screen_index, blk0, blk1, nbas, ao_loc);
                        ns = g.nao;
                        if (ns == 0) {
                                continue;
                        }
                        comp_size = (size_t)ns * ng;
                        nk = nseg * ng;
                        nka = nseg * m;
                        _eval_group(aobuf, deriv, &g, ng, coords, ldc, blk0, rcache, roffs,
                                    nbas, atm, bas, env, work);
                        // qg[n,l] = Q[i_n,l]: as a column-major matrix, Q^T (nq x ns)
                        _gather_rows(qg, Q, nq, &g);
                        for (s = 0; s < nseg; s++) {
                                _combine(ketbuf + s * ng, nk, aobuf, comp_size,
                                         ket_terms + s * TERM_SLOTS, wv, Ngrids, ig0,
                                         &g, ao_loc, ng);
                        }
                        _take_points(kc, nka, ketbuf, nk, ns, nseg, ng, pts, m);
                        // zk[j,l] = sum_n kc[n,j] qg[n,l]
                        dgemm_(&TRANS_N, &TRANS_T, &nka, &nq, &ns, &D1, kc, &nka,
                               qg, &nq, &D0, zk, &nka);
                        for (o = 0; o < nout; o++) {
                                for (s = 0; s < nseg; s++) {
                                        _combine(brabuf + s * ng, nk, aobuf, comp_size,
                                                 bra_terms + (o * nseg + s) * TERM_SLOTS,
                                                 wv, Ngrids, ig0, &g, ao_loc, ng);
                                }
                                _take_points(bc, nka, brabuf, nk, ns, nseg, ng, pts, m);
                                // vbuf[n,l] = sum_j bc[n,j] zk[j,l]   (v Q)
                                dgemm_(&TRANS_T, &TRANS_N, &nq, &ns, &nka, &D1, zk, &nka,
                                       bc, &nka, &D0, vbuf, &nq);
                                // zb[j,l] = sum_n bc[n,j] qg[n,l], then
                                // vbuf[n,l] += sum_j kc[n,j] zb[j,l]   (v^T Q)
                                dgemm_(&TRANS_N, &TRANS_T, &nka, &nq, &ns, &D1, bc, &nka,
                                       qg, &nq, &D0, zb, &nka);
                                dgemm_(&TRANS_T, &TRANS_N, &nq, &ns, &nka, &D1, zb, &nka,
                                       kc, &nka, &D1, vbuf, &nq);
                                pin = vbuf;
                                for (s = 0; s < g.nseg; s++) {
                                        pout = outa + ((size_t)o * Nao + g.seg_ao[s]) * nq;
                                        nrow = g.seg_len[s] * (size_t)nq;
                                        for (i = 0; i < nrow; i++) {
                                                pout[i] += pin[i];
                                        }
                                        pin += nrow;
                                }
                        }
                }
        }
        _gemm_group_free(&g);
        free(aobuf);
        free(ketbuf);
        free(zk);
        free(qg);
        free(work);
        free(pts);
}
        free(grp_ptr);
        free(grp_lst);
}

/*
 * VXCfused_dot_terms contracted with the density matrices D[k] = Q[k] Q[k]^T on
 * its second index, without the [nao,nao] matrices:
 *   out[k,o,i] += sum_s sum_g bra[k,o,s,i,g] * sum_j ket[k,s,j,g] D[k]_ji
 * for real Q[nset,nao,nq] (C order), which is einsum('koij,ij->koi') of the
 * matrices of VXCfused_dot_terms with D[k]: what the XC term of a nuclear
 * gradient takes of them. On the points of a group, with FQ = ket Q,
 * sum_j ket_j D_ji = (FQ Q^T)_i: two GEMMs of nseg*ng x ns x nq per set, shared
 * by the outputs, instead of one of nseg*ng x ns x ns per output, and a dot
 * product over the points per AO and output. out[nset,nout,nao].
 */
void VXCfused_dot_terms_q(double *out, double *wv, int nset, int nwv,
                          int nout, int nseg, int *ket_terms, int *bra_terms, int deriv,
                          double *Q, int nq,
                          int nao, int ngrids, double *coords, int ldc,
                          uint8_t *screen_index, int *ao_loc,
                          int *atm, int natm, int *bas, int nbas, double *env,
                          double *rcache, int64_t *roffs)
{
        const size_t Nao = nao;
        const size_t Ngrids = ngrids;
        const int ncomp = (deriv+1)*(deriv+2)*(deriv+3)/6;
        const int npriv = nset * nout;
        const int nblk = (ngrids + BLKSIZE - 1) / BLKSIZE;
        const int ngroup = (nblk + GEMM_NBLK - 1) / GEMM_NBLK;
        const int max_nao = _gemm_max_group_aos(screen_index, ngrids, nbas, ao_loc);
        const int nstream = _slot_nstreams(ngroup);
        if (deriv > 1) {
                rcache = NULL;
        }
        if (max_nao <= 0 || npriv <= 0 || nq <= 0) {
                return;
        }
        SlotStreams st;
        _slot_streams_init(&st, ngroup, nstream);
        double **vparts = _slot_parts_alloc(nstream, npriv * Nao);
#pragma omp parallel
{
        const char TRANS_N = 'N';
        const char TRANS_T = 'T';
        const double D0 = 0;
        const double D1 = 1;
        GemmGroup g;
        _gemm_group_init(&g, nbas);
        char *skip = malloc(sizeof(char) * nstream);
        double *aobuf = malloc(sizeof(double) * max_nao * GEMM_NGRIDS * ncomp);
        double *ketbuf = malloc(sizeof(double) * max_nao * GEMM_NGRIDS * nseg * 3);
        double *brabuf = ketbuf + (size_t)max_nao * GEMM_NGRIDS * nseg;
        double *mbuf = brabuf + (size_t)max_nao * GEMM_NGRIDS * nseg;
        double *fq = malloc(sizeof(double) * GEMM_NGRIDS * nseg * nq);
        double *qg = malloc(sizeof(double) * max_nao * nq);
        double *work = malloc(sizeof(double) * EVAL_WORK(ncomp));
        int igroup, blk0, blk1, ig0, ng, ns, nk, k, o, s, a, q, slot, stream;
        size_t comp_size, n;
        double *wvk, *vpriv, *pb, *pm;
        double sum;
        stream = -1;
        while ((slot = _slot_take(&st, &stream, skip)) >= 0) {
        vpriv = _slot_part(&st, vparts, stream, slot, npriv * Nao);
        for (igroup = slot * SLOT_GROUPS;
             igroup < MIN((slot+1) * SLOT_GROUPS, ngroup); igroup++) {
                blk0 = igroup * GEMM_NBLK;
                blk1 = MIN(blk0 + GEMM_NBLK, nblk);
                ig0 = blk0 * BLKSIZE;
                ng = MIN(blk1 * BLKSIZE, ngrids) - ig0;
                _gemm_group_shells(&g, screen_index, blk0, blk1, nbas, ao_loc);
                ns = g.nao;
                if (ns == 0) {
                        continue;
                }
                comp_size = (size_t)ns * ng;
                nk = nseg * ng;
                _eval_group(aobuf, deriv, &g, ng, coords, ldc, blk0, rcache, roffs,
                            nbas, atm, bas, env, work);
                for (k = 0; k < nset; k++) {
                        wvk = wv + (size_t)k * nwv * Ngrids;
                        // qg[n,l] = Q[k][i_n,l]: as a column-major matrix, Q^T (nq x ns)
                        _gather_rows(qg, Q + (size_t)k * Nao * nq, nq, &g);
                        for (s = 0; s < nseg; s++) {
                                _combine(ketbuf + s * ng, nk, aobuf, comp_size,
                                         ket_terms + s * TERM_SLOTS, wvk, Ngrids, ig0,
                                         &g, ao_loc, ng);
                        }
                        // fq[q,l] = sum_n ketbuf[n,q] qg[n,l], then mbuf[n,q] = sum_l fq[q,l] qg[n,l]
                        dgemm_(&TRANS_N, &TRANS_T, &nk, &nq, &ns, &D1, ketbuf, &nk,
                               qg, &nq, &D0, fq, &nk);
                        dgemm_(&TRANS_N, &TRANS_N, &nk, &ns, &nq, &D1, fq, &nk,
                               qg, &nq, &D0, mbuf, &nk);
                        for (o = 0; o < nout; o++) {
                                for (s = 0; s < nseg; s++) {
                                        _combine(brabuf + s * ng, nk, aobuf, comp_size,
                                                 bra_terms + (o * nseg + s) * TERM_SLOTS,
                                                 wvk, Ngrids, ig0, &g, ao_loc, ng);
                                }
                                for (s = 0; s < g.nseg; s++) {
                                for (a = 0; a < g.seg_len[s]; a++) {
                                        n = g.seg_off[s] + a;
                                        pb = brabuf + n * nk;
                                        pm = mbuf + n * nk;
                                        sum = 0;
#pragma omp simd reduction(+:sum)
                                        for (q = 0; q < nk; q++) {
                                                sum += pb[q] * pm[q];
                                        }
                                        vpriv[(k * nout + o) * Nao + g.seg_ao[s] + a] += sum;
                                } }
                        }
                }
        }
        _slot_release(&st, stream);
        }
        _gemm_group_free(&g);
        free(skip);
        free(aobuf);
        free(ketbuf);
        free(fq);
        free(qg);
        free(work);
}
        _slot_streams_add(out, vparts, nstream, 0, npriv * Nao);
        _slot_parts_free(vparts, nstream);
        _slot_streams_free(&st);
}

/*
 * The densities rho[c*ldrho+q] (c < nrho, q < ng) on a group of the symmetric
 * matrix D = A B^T + B A^T, from the rows abuf[ns,r] of A for the AOs of the
 * group and TB[c] = ao[c] B (tb[c,l,q]). TA[c] = ao[c] A goes to ta[c,l,q],
 * and for GGA Z = A TB[0]^T to zbuf[ns,ng].
 */
static void _lowrank_rho(double *rho, size_t ldrho, double *aobuf, double *abuf,
                         double *ta, double *tb, double *zbuf, int nderiv,
                         int ns, int ng, int r)
{
        const char TRANS_N = 'N';
        const char TRANS_T = 'T';
        const double D0 = 0;
        const double D1 = 1;
        const size_t Nr = r;
        const int nta = nderiv == 2 ? 4 : 1;
        double *prho, *pa, *pb, *pa0, *pb0, *pao, *pz;
        int c, i, l, q;
        for (c = 0; c < nta; c++) {
                dgemm_(&TRANS_N, &TRANS_T, &ng, &r, &ns, &D1,
                       aobuf + c * (size_t)ns * ng, &ng, abuf, &r,
                       &D0, ta + c * Nr * ng, &ng);
        }
        _contract_mo(rho, ta, tb, r, ng);
        for (q = 0; q < ng; q++) {
                rho[q] *= 2;
        }
        if (nderiv == 0) {
                return;
        }
        if (nderiv == 1) {
                // zbuf[n,q] = sum_l abuf[n,l] tb[0,l,q]
                dgemm_(&TRANS_N, &TRANS_N, &ng, &ns, &r, &D1,
                       tb, &ng, abuf, &r, &D0, zbuf, &ng);
                for (c = 1; c < 4; c++) {
                        prho = rho + c * ldrho;
                        pb = tb + c * Nr * ng;
                        _contract_mo(prho, ta, pb, r, ng);
                        pao = aobuf + c * (size_t)ns * ng;
                        for (i = 0; i < ns; i++) {
                                pa = pao + i * (size_t)ng;
                                pz = zbuf + i * (size_t)ng;
                                for (q = 0; q < ng; q++) {
                                        prho[q] += pa[q] * pz[q];
                                }
                        }
                        for (q = 0; q < ng; q++) {
                                prho[q] *= 2;
                        }
                }
                return;
        }
        for (c = 1; c < 4; c++) {
                prho = rho + c * ldrho;
                pa = ta + c * Nr * ng;
                pb = tb + c * Nr * ng;
                for (q = 0; q < ng; q++) {
                        prho[q] = pa[q] * tb[q] + ta[q] * pb[q];
                }
                for (l = 1; l < r; l++) {
                        pa0 = ta + l * (size_t)ng;
                        pb0 = tb + l * (size_t)ng;
                        for (q = 0; q < ng; q++) {
                                prho[q] += pa[l*ng+q] * pb0[q] + pa0[q] * pb[l*ng+q];
                        }
                }
                for (q = 0; q < ng; q++) {
                        prho[q] *= 2;
                }
        }
        prho = rho + 4 * ldrho;
        for (q = 0; q < ng; q++) {
                prho[q] = 0;
        }
        for (c = 1; c < 4; c++) {
                pa = ta + c * Nr * ng;
                pb = tb + c * Nr * ng;
                for (l = 0; l < r; l++) {
                        for (q = 0; q < ng; q++) {
                                prho[q] += pa[l*ng+q] * pb[l*ng+q];
                        }
                }
        }
}

/*
 * The densities of the symmetric matrices D[k] = A[k] B^T + B A[k]^T for real
 * A[nset,nao,r] and B[nao,r] (A[k] and B in C order): rho[k,0], for nderiv >= 1
 * also rho[k,1:4] (the gradient) and for nderiv == 2 also rho[k,4] (tau) of
 * rho[nset,nrho,ngrids]. With TA[c] = ao[c] A[k] and TB[c] = ao[c] B,
 *   rho[0]   = 2 sum_l TA[0]_l TB[0]_l
 *   rho[1+x] = 2 sum_l TA[1+x]_l TB[0]_l + TA[0]_l TB[1+x]_l
 *   rho[4]   = sum_x sum_l TA[1+x]_l TB[1+x]_l
 * TB is shared by the sets. GGA takes sum_l TA[1+x]_l TB[0]_l as
 * sum_i ao[1+x]_i Z_i with Z = A TB[0]^T: per set two GEMMs of the size of TA
 * (TA[0] and Z) instead of four.
 */
void VXCfused_eval_rho_lowrank(double *rho, double *A, double *B, int nset, int r,
                               int nderiv, int nao, int ngrids, double *coords, int ldc,
                               uint8_t *screen_index, int *ao_loc,
                               int *atm, int natm, int *bas, int nbas, double *env,
                               double *rcache, int64_t *roffs)
{
        const size_t Ngrids = ngrids;
        const size_t Nr = r;
        const int deriv = nderiv == 0 ? 0 : 1;
        const int ncomp = deriv == 0 ? 1 : 4;
        // the components of TB (GGA and MGGA: 4) and of TA (MGGA: 4)
        const int ntb = nderiv == 0 ? 1 : 4;
        const int nta = nderiv == 2 ? 4 : 1;
        const int nrho = nderiv == 0 ? 1 : (nderiv == 1 ? 4 : 5);
        const int nblk = (ngrids + BLKSIZE - 1) / BLKSIZE;
        const int ngroup = (nblk + GEMM_NBLK - 1) / GEMM_NBLK;
        const int max_nao = MAX(1, _gemm_max_group_aos(screen_index, ngrids, nbas, ao_loc));
#pragma omp parallel
{
        const char TRANS_N = 'N';
        const char TRANS_T = 'T';
        const double D0 = 0;
        const double D1 = 1;
        GemmGroup g;
        _gemm_group_init(&g, nbas);
        double *aobuf = malloc(sizeof(double) * (max_nao * (GEMM_NGRIDS*ncomp + Nr*2)
                                                 + Nr * GEMM_NGRIDS * (ntb + nta)));
        double *bbuf = aobuf + max_nao * GEMM_NGRIDS * ncomp;
        double *abuf = bbuf + max_nao * Nr;
        double *tb = abuf + max_nao * Nr;
        double *ta = tb + Nr * GEMM_NGRIDS * ntb;
        // Z[i,q] (GGA)
        double *zbuf = nderiv == 1 ? malloc(sizeof(double) * max_nao * GEMM_NGRIDS) : NULL;
        double *work = malloc(sizeof(double) * EVAL_WORK(4));
        int igroup, blk0, blk1, ig0, ng, ns, k, c;
#pragma omp for schedule(dynamic, 4)
        for (igroup = 0; igroup < ngroup; igroup++) {
                blk0 = igroup * GEMM_NBLK;
                blk1 = MIN(blk0 + GEMM_NBLK, nblk);
                ig0 = blk0 * BLKSIZE;
                ng = MIN(blk1 * BLKSIZE, ngrids) - ig0;
                _gemm_group_shells(&g, screen_index, blk0, blk1, nbas, ao_loc);
                ns = g.nao;
                if (ns == 0 || r == 0) {
                        _zero_rho(rho, nset, nrho, Ngrids, ig0, ng);
                        continue;
                }
                _eval_group(aobuf, deriv, &g, ng, coords, ldc, blk0, rcache, roffs,
                            nbas, atm, bas, env, work);
                _gather_rows(bbuf, B, r, &g);
                // tb[c,l,q] = sum_n aobuf[c,n,q] * bbuf[n,l]
                for (c = 0; c < ntb; c++) {
                        dgemm_(&TRANS_N, &TRANS_T, &ng, &r, &ns, &D1,
                               aobuf + c * (size_t)ns * ng, &ng, bbuf, &r,
                               &D0, tb + c * Nr * ng, &ng);
                }
                for (k = 0; k < nset; k++) {
                        _gather_rows(abuf, A + k * nao * Nr, r, &g);
                        _lowrank_rho(rho + k * nrho * Ngrids + ig0, Ngrids, aobuf, abuf,
                                     ta, tb, zbuf, nderiv, ns, ng, r);
                }
        }
        _gemm_group_free(&g);
        free(aobuf);
        free(zbuf);
        free(work);
}
}

/*
 * The parts of the stacked GEMM of _ao_mo_dot that all sets share:
 * bra[:,0] = ao[0]; for MGGA bra[:,1+x] = ao[x]; for GGA and MGGA
 * ket[:,1] = fq[0].
 */
static void _ao_mo_shared(double *bra, double *ket, double *aobuf, double *fq,
                          int xctype, int nseg, int ns, int ng, int nq)
{
        const size_t nk = nseg * ng;
        double *src, *dst;
        int n, p, q, x;
        for (n = 0; n < ns; n++) {
                src = aobuf + n * (size_t)ng;
                dst = bra + n * nk;
                for (q = 0; q < ng; q++) {
                        dst[q] = src[q];
                }
                if (xctype == FUSED_MGGA) {
                        for (x = 1; x < 4; x++) {
                                src = aobuf + (x * (size_t)ns + n) * ng;
                                dst = bra + n * nk + (1+x) * ng;
                                for (q = 0; q < ng; q++) {
                                        dst[q] = src[q];
                                }
                        }
                }
        }
        if (xctype != FUSED_LDA) {
                for (p = 0; p < nq; p++) {
                        src = fq + p * (size_t)ng;
                        dst = ket + p * nk + ng;
                        for (q = 0; q < ng; q++) {
                                dst[q] = src[q];
                        }
                }
        }
}

/*
 * vk[i,:] += (v Q)[i,:] for the AOs i of a group, v the XC matrix of the
 * potential wv[c*ldwv+q] (q < ng) on the group, from fq[c,p,q] = (ao[c] Q)
 * and the shared parts that _ao_mo_shared set in bra and ket.
 */
static void _ao_mo_dot(double *vk, double *wvk, size_t ldwv, double *aobuf, double *fq,
                       double *ket, double *bra, double *vbuf, GemmGroup *g,
                       int xctype, int nseg, int ns, int ng, int nq)
{
        const char TRANS_N = 'N';
        const char TRANS_T = 'T';
        const double D0 = 0;
        const double D1 = 1;
        const int ncomp = xctype == FUSED_LDA ? 1 : 4;
        const int nk = nseg * ng;
        double *pw, *src, *dst, *pin, *pout;
        int c, s, n, p, q, x;
        size_t nseg_n;
        // ket[:,0] = sum_c wv[c] fq[c]
        for (p = 0; p < nq; p++) {
                dst = ket + p * (size_t)nk;
                src = fq + p * (size_t)ng;
                for (q = 0; q < ng; q++) {
                        dst[q] = src[q] * wvk[q];
                }
                for (c = 1; c < ncomp; c++) {
                        src = fq + (c * (size_t)nq + p) * ng;
                        pw = wvk + c * ldwv;
                        for (q = 0; q < ng; q++) {
                                dst[q] += src[q] * pw[q];
                        }
                }
        }
        if (xctype != FUSED_LDA) {
                // bra[:,1] = sum_c wv[c] ao[c]
                for (n = 0; n < ns; n++) {
                        dst = bra + n * (size_t)nk + ng;
                        src = aobuf + n * (size_t)ng;
                        for (q = 0; q < ng; q++) {
                                dst[q] = src[q] * wvk[q];
                        }
                        for (c = 1; c < 4; c++) {
                                src = aobuf + (c * (size_t)ns + n) * ng;
                                pw = wvk + c * ldwv;
                                for (q = 0; q < ng; q++) {
                                        dst[q] += src[q] * pw[q];
                                }
                        }
                }
        }
        if (xctype == FUSED_MGGA) {
                // ket[:,1+x] = wv[4] fq[x]
                pw = wvk + 4 * ldwv;
                for (x = 1; x < 4; x++) {
                for (p = 0; p < nq; p++) {
                        dst = ket + p * (size_t)nk + (1+x) * ng;
                        src = fq + (x * (size_t)nq + p) * ng;
                        for (q = 0; q < ng; q++) {
                                dst[q] = src[q] * pw[q];
                        }
                } }
        }
        // vbuf[n,p] = sum_K bra[n,K] * ket[p,K], added to the rows of the
        // group's AOs in vk
        dgemm_(&TRANS_T, &TRANS_N, &nq, &ns, &nk, &D1, ket, &nk,
               bra, &nk, &D0, vbuf, &nq);
        pin = vbuf;
        for (s = 0; s < g->nseg; s++) {
                pout = vk + g->seg_ao[s] * (size_t)nq;
                nseg_n = g->seg_len[s] * (size_t)nq;
                for (q = 0; q < nseg_n; q++) {
                        pout[q] += pin[q];
                }
                pin += nseg_n;
        }
}

/*
 * The XC matrices of the potentials wv[nset,nwv,ngrids] times the real orbitals
 * Q[nao,nq] (C order): out[k] += v[k] Q, out[nset,nao,nq], for the matrices
 * v[k] that the fxc contractions build from the (already halved) weights wv[k]:
 *   FUSED_LDA:  v = ao[0]^T wv[0] ao[0]
 *   FUSED_GGA:  v = M + M^T, M = ao[0]^T sum_c wv[c] ao[c] (c < 4)
 *   FUSED_MGGA: as GGA, plus sum_x ao[x]^T wv[4] ao[x] (x = 1,2,3)
 * With FQ[c] = ao[c] Q on the points of a group,
 *   v Q = ao[0]^T (sum_c wv[c] FQ[c]) + (sum_c wv[c] ao[c])^T FQ[0]
 *         + sum_x ao[x]^T (wv[4] FQ[x])
 * whose terms are stacked along the points: one GEMM (ns x nq x K) per set and
 * group for the rows of the ns AOs of the group.
 */
void VXCfused_dot_ao_mo(double *out, double *wv, int nset, int xctype,
                        double *Q, int nq,
                        int nao, int ngrids, double *coords, int ldc,
                        uint8_t *screen_index, int *ao_loc,
                        int *atm, int natm, int *bas, int nbas, double *env,
                        double *rcache, int64_t *roffs)
{
        const size_t Ngrids = ngrids;
        const size_t nvq = (size_t)nao * nq;
        const int nwv = xctype == FUSED_LDA ? 1 : (xctype == FUSED_GGA ? 4 : 5);
        const int deriv = xctype == FUSED_LDA ? 0 : 1;
        const int ncomp = deriv == 0 ? 1 : 4;
        const int nseg = xctype == FUSED_LDA ? 1 : (xctype == FUSED_GGA ? 2 : 5);
        const int nblk = (ngrids + BLKSIZE - 1) / BLKSIZE;
        const int ngroup = (nblk + GEMM_NBLK - 1) / GEMM_NBLK;
        const int max_nao = _gemm_max_group_aos(screen_index, ngrids, nbas, ao_loc);
        const int nstream = _slot_nstreams(ngroup);
        int i;
        if (max_nao > 0 && nset > 0 && nq > 0) {
        SlotStreams st;
        _slot_streams_init(&st, ngroup, nstream);
        double **vparts = _slot_parts_alloc(nstream, nset * nvq);
#pragma omp parallel
{
        const char TRANS_N = 'N';
        const char TRANS_T = 'T';
        const double D0 = 0;
        const double D1 = 1;
        GemmGroup g;
        _gemm_group_init(&g, nbas);
        char *skip = malloc(sizeof(char) * nstream);
        double *aobuf = malloc(sizeof(double) * max_nao * (GEMM_NGRIDS*ncomp + (size_t)nq));
        double *qbuf = aobuf + max_nao * GEMM_NGRIDS * ncomp;
        double *fq = malloc(sizeof(double) * ((size_t)nq * GEMM_NGRIDS * (ncomp + nseg)
                                              + max_nao * ((size_t)GEMM_NGRIDS * nseg + nq)));
        double *ket = fq + (size_t)nq * GEMM_NGRIDS * ncomp;  // [nq,K]
        double *bra = ket + (size_t)nq * GEMM_NGRIDS * nseg;  // [ns,K]
        double *vbuf = bra + (size_t)max_nao * GEMM_NGRIDS * nseg;  // [ns,nq]
        double *work = malloc(sizeof(double) * EVAL_WORK(4));
        int igroup, blk0, blk1, ig0, ng, ns, k, c, slot, stream;
        double *vpriv;
// the deterministic dynamic schedule of _slot_take: out is reproducible for a
// given number of threads
        stream = -1;
        while ((slot = _slot_take(&st, &stream, skip)) >= 0) {
        vpriv = _slot_part(&st, vparts, stream, slot, nset * nvq);
        for (igroup = slot * SLOT_GROUPS;
             igroup < MIN((slot+1) * SLOT_GROUPS, ngroup); igroup++) {
                blk0 = igroup * GEMM_NBLK;
                blk1 = MIN(blk0 + GEMM_NBLK, nblk);
                ig0 = blk0 * BLKSIZE;
                ng = MIN(blk1 * BLKSIZE, ngrids) - ig0;
                _gemm_group_shells(&g, screen_index, blk0, blk1, nbas, ao_loc);
                ns = g.nao;
                if (ns == 0) {
                        continue;
                }
                _eval_group(aobuf, deriv, &g, ng, coords, ldc, blk0, rcache, roffs,
                            nbas, atm, bas, env, work);
                // the rows of Q of the AOs of the group
                _gather_rows(qbuf, Q, nq, &g);
                // fq[c,p,q] = sum_n aobuf[c,n,q] * qbuf[n,p]
                for (c = 0; c < ncomp; c++) {
                        dgemm_(&TRANS_N, &TRANS_T, &ng, &nq, &ns, &D1,
                               aobuf + c * (size_t)ns * ng, &ng, qbuf, &nq,
                               &D0, fq + c * (size_t)nq * ng, &ng);
                }
                _ao_mo_shared(bra, ket, aobuf, fq, xctype, nseg, ns, ng, nq);
                for (k = 0; k < nset; k++) {
                        // nothing to add for a potential that is zero on the group
                        if (_wv_all_zero(wv + (size_t)k * nwv * Ngrids + ig0, Ngrids,
                                         nwv, ng)) {
                                continue;
                        }
                        _ao_mo_dot(vpriv + k * nvq, wv + (size_t)k * nwv * Ngrids + ig0,
                                   Ngrids, aobuf, fq, ket, bra, vbuf, &g,
                                   xctype, nseg, ns, ng, nq);
                }
        }
        _slot_release(&st, stream);
        }
#pragma omp barrier
#pragma omp for schedule(static)
        for (i = 0; i < nset * nao; i++) {
                _slot_streams_add(out + i * (size_t)nq, vparts, nstream, i * (size_t)nq,
                                  nq);
        }
        _gemm_group_free(&g);
        free(skip);
        free(aobuf);
        free(fq);
        free(work);
}
        _slot_parts_free(vparts, nstream);
        _slot_streams_free(&st);
        }
}

#define WV_POINTS       512
/*
 * wv[x*ldwv+g] = sum_y rho1[y*ldrho+g] fxc[(x*nvar+y)*ldfxc+g] weight[g] for
 * the points g < n, each term taken as (rho1 * fxc) * weight and the terms
 * added in the order of y, as numpy.einsum('yg,xyg,g->xg') computes them; for
 * nvar == 1, wv = (weight * rho1) * fxc, as numpy evaluates
 * weight * rho1 * fxc[0]. With trans, fxc[(y*nvar+x)*ldfxc+g] instead, the
 * contraction of nr_uks_fxc over the first index of the kernel.
 */
static void _fxc_wv_points(double *wv, size_t ldwv, double *rho1, size_t ldrho,
                           double *fxc, size_t ldfxc, double *weight, int nvar, int n,
                           int trans)
{
        const size_t sx = trans ? 1 : nvar;
        const size_t sy = trans ? nvar : 1;
        double *r, *wx, *f;
        int x, y, g;
        if (nvar == 1) {
                for (g = 0; g < n; g++) {
                        wv[g] = weight[g] * rho1[g] * fxc[g];
                }
                return;
        }
        for (x = 0; x < nvar; x++) {
                wx = wv + x * ldwv;
                f = fxc + x * sx * ldfxc;
                for (g = 0; g < n; g++) {
                        wx[g] = rho1[g] * f[g] * weight[g];
                }
                for (y = 1; y < nvar; y++) {
                        r = rho1 + y * ldrho;
                        f = fxc + (x * sx + y * sy) * ldfxc;
                        for (g = 0; g < n; g++) {
                                wx[g] += r[g] * f[g] * weight[g];
                        }
                }
        }
}

/*
 * The potentials of the fxc contractions for nset sets: wv[k] =
 * numpy.einsum('yg,xyg,g->xg', rho1[k], fxc, weight) (nvar == 1: weight *
 * rho1[k] * fxc[0]) bit for bit, see _fxc_wv_points. rho1 and wv are
 * [nset,nvar,ngrids], weight [ngrids], and fxc[x,y,g] is
 * fxc[(x*nvar+y)*ldfxc+g]. The points go in blocks whose fxc stays in cache for
 * all sets.
 */
void VXCfused_fxc_wv(double *wv, double *rho1, double *fxc, double *weight,
                     int nset, int nvar, int ngrids, int ldfxc)
{
        const size_t Ngrids = ngrids;
        const int nblk = (ngrids + WV_POINTS - 1) / WV_POINTS;
#pragma omp parallel
{
        int ib, g0, k;
#pragma omp for schedule(static)
        for (ib = 0; ib < nblk; ib++) {
                g0 = ib * WV_POINTS;
                for (k = 0; k < nset; k++) {
                        _fxc_wv_points(wv + k * nvar * Ngrids + g0, Ngrids,
                                       rho1 + k * nvar * Ngrids + g0, Ngrids,
                                       fxc + g0, ldfxc, weight + g0, nvar,
                                       MIN(WV_POINTS, ngrids - g0), 0);
                }
        }
}
}

/*
 * The body of VXCfused_fxc_lowrank (nspin = 1) and VXCfused_fxc_lowrank_uks
 * (nspin = 2), with out[s], A[s], B[s] and r[s] for the spins s < nspin. The
 * kernel fxc has nspin*nrho rows; for two spins they are (s,x) of
 * cache_xc_kernel's fxc[s,x,t,y], and the potential of spin t is that of
 * nr_uks_fxc, wv[t,y] = sum_{s,x} rho1[s,x] fxc[s,x,t,y] weight.
 */
static void _fxc_lowrank(int nspin, double **out, double **A, double **B, int *r, int nset,
                         double *fxc, int ldfxc, double *weight, int nderiv,
                         int nao, int ngrids, double *coords, int ldc,
                         uint8_t *screen_index, int *ao_loc,
                         int *atm, int natm, int *bas, int nbas, double *env,
                         double *rcache, int64_t *roffs)
{
        const int xctype = nderiv;
        const int nrho = nderiv == 0 ? 1 : (nderiv == 1 ? 4 : 5);
        const int nvar = nrho * nspin;
        const int deriv = nderiv == 0 ? 0 : 1;
        const int ncomp = deriv == 0 ? 1 : 4;
        const int nta = nderiv == 2 ? 4 : 1;
        const int nseg = xctype == FUSED_LDA ? 1 : (xctype == FUSED_GGA ? 2 : 5);
        const int nblk = (ngrids + BLKSIZE - 1) / BLKSIZE;
        const int ngroup = (nblk + GEMM_NBLK - 1) / GEMM_NBLK;
        const int max_nao = _gemm_max_group_aos(screen_index, ngrids, nbas, ao_loc);
        const int nstream = _slot_nstreams(ngroup);
        const size_t nrow = (size_t)nset * nao;  // the rows of out[s]
        // a partial matrix holds out[0] and then out[1], from voff[s]
        size_t nvq[2], voff[2], rsum = 0, rmax = 0;
        int i;
        for (i = 0; i < nspin; i++) {
                nvq[i] = (size_t)nao * r[i];
                voff[i] = nrow * rsum;
                rsum += r[i];
                rmax = MAX(rmax, (size_t)r[i]);
        }
        const size_t vsize = nrow * rsum;
        if (max_nao > 0 && nset > 0 && rsum > 0) {
        SlotStreams st;
        _slot_streams_init(&st, ngroup, nstream);
        double **vparts = _slot_parts_alloc(nstream, vsize);
#pragma omp parallel
{
        const char TRANS_N = 'N';
        const char TRANS_T = 'T';
        const double D0 = 0;
        const double D1 = 1;
        GemmGroup g;
        _gemm_group_init(&g, nbas);
        char *skip = malloc(sizeof(char) * nstream);
        double *aobuf = malloc(sizeof(double) * (max_nao * (GEMM_NGRIDS*ncomp + rsum + rmax)
                                                 + GEMM_NGRIDS * (rsum * ncomp + rmax * nta)
                                                 + GEMM_NGRIDS * nvar * 2));
        // the rows of B[s] and TB[s][c] = FQ[c] = ao[c] B[s] for each spin
        double *bbuf[2], *tb[2], *ket[2];
        bbuf[0] = aobuf + max_nao * GEMM_NGRIDS * ncomp;
        bbuf[1] = bbuf[0] + max_nao * r[0];
        double *abuf = bbuf[0] + max_nao * rsum;
        tb[0] = abuf + max_nao * rmax;
        tb[1] = tb[0] + (size_t)r[0] * GEMM_NGRIDS * ncomp;
        double *ta = tb[0] + rsum * GEMM_NGRIDS * ncomp;
        double *rho = ta + rmax * GEMM_NGRIDS * nta;  // [nvar,ng]
        double *wv = rho + GEMM_NGRIDS * nvar;  // [nvar,ng]
        ket[0] = malloc(sizeof(double) * (rsum * GEMM_NGRIDS * nseg
                                          + max_nao * ((size_t)GEMM_NGRIDS * (nseg+1) + rmax)));
        ket[1] = ket[0] + (size_t)r[0] * GEMM_NGRIDS * nseg;
        double *bra = ket[0] + rsum * GEMM_NGRIDS * nseg;  // [ns,K]
        double *vbuf = bra + (size_t)max_nao * GEMM_NGRIDS * nseg;  // [ns,r]
        double *zbuf = vbuf + max_nao * rmax;  // Z[i,q] (GGA)
        double *work = malloc(sizeof(double) * EVAL_WORK(4));
        int igroup, blk0, blk1, ig0, ng, ns, k, c, q, s, slot, stream;
        double *vpriv, *prho, *pwv;
// the deterministic dynamic schedule of _slot_take: out is reproducible for a
// given number of threads
        stream = -1;
        while ((slot = _slot_take(&st, &stream, skip)) >= 0) {
        vpriv = _slot_part(&st, vparts, stream, slot, vsize);
        for (igroup = slot * SLOT_GROUPS;
             igroup < MIN((slot+1) * SLOT_GROUPS, ngroup); igroup++) {
                blk0 = igroup * GEMM_NBLK;
                blk1 = MIN(blk0 + GEMM_NBLK, nblk);
                ig0 = blk0 * BLKSIZE;
                ng = MIN(blk1 * BLKSIZE, ngrids) - ig0;
                _gemm_group_shells(&g, screen_index, blk0, blk1, nbas, ao_loc);
                ns = g.nao;
                if (ns == 0) {
                        continue;
                }
                _eval_group(aobuf, deriv, &g, ng, coords, ldc, blk0, rcache, roffs,
                            nbas, atm, bas, env, work);
                for (s = 0; s < nspin; s++) {
                        if (r[s] == 0) {
                                continue;
                        }
                        _gather_rows(bbuf[s], B[s], r[s], &g);
                        // tb[s][c,l,q] = sum_n aobuf[c,n,q] * bbuf[s][n,l]
                        for (c = 0; c < ncomp; c++) {
                                dgemm_(&TRANS_N, &TRANS_T, &ng, r + s, &ns, &D1,
                                       aobuf + c * (size_t)ns * ng, &ng, bbuf[s], r + s,
                                       &D0, tb[s] + c * (size_t)r[s] * ng, &ng);
                        }
                        _ao_mo_shared(bra, ket[s], aobuf, tb[s], xctype, nseg, ns, ng, r[s]);
                }
                for (k = 0; k < nset; k++) {
                        for (s = 0; s < nspin; s++) {
                                prho = rho + s * nrho * ng;
                                if (r[s] == 0) {
                                        for (q = 0; q < nrho * ng; q++) {
                                                prho[q] = 0;
                                        }
                                        continue;
                                }
                                _gather_rows(abuf, A[s] + k * nvq[s], r[s], &g);
                                _lowrank_rho(prho, ng, aobuf, abuf, ta, tb[s], zbuf, nderiv,
                                             ns, ng, r[s]);
                        }
                        _fxc_wv_points(wv, ng, rho, ng, fxc + ig0, ldfxc, weight + ig0,
                                       nvar, ng, nspin == 2);
                        for (s = 0; s < nspin; s++) {
                                pwv = wv + s * nrho * ng;
                                if (xctype != FUSED_LDA) {
                                        for (q = 0; q < ng; q++) {
                                                pwv[q] *= .5;
                                        }
                                }
                                if (xctype == FUSED_MGGA) {
                                        for (q = 0; q < ng; q++) {
                                                pwv[4*ng+q] *= .5;
                                        }
                                }
                                if (r[s] > 0) {
                                        _ao_mo_dot(vpriv + voff[s] + k * nvq[s], pwv, ng,
                                                   aobuf, tb[s], ket[s], bra, vbuf, &g,
                                                   xctype, nseg, ns, ng, r[s]);
                                }
                        }
                }
        }
        _slot_release(&st, stream);
        }
#pragma omp barrier
#pragma omp for schedule(static)
        for (i = 0; i < nspin * nrow; i++) {
                s = i >= nrow;
                k = i - s * nrow;
                _slot_streams_add(out[s] + k * (size_t)r[s], vparts, nstream,
                                  voff[s] + k * (size_t)r[s], r[s]);
        }
        _gemm_group_free(&g);
        free(skip);
        free(aobuf);
        free(ket[0]);
        free(work);
}
        _slot_parts_free(vparts, nstream);
        _slot_streams_free(&st);
        }
}

/*
 * The XC responses of the symmetric matrices D[k] = A[k] B^T + B A[k]^T (A
 * [nset,nao,r] and B[nao,r] real, in C order) times B, in one pass over the
 * grid: out[k] += v1[k] B, out[nset,nao,r], for the potentials v1[k] of the
 * fxc contractions with the kernel fxc[x,y,g] = fxc[(x*nvar+y)*ldfxc+g] and
 * the grid weights. Each group of points evaluates its AO values and
 * TB[c] = ao[c] B once for all sets; per set it takes the densities as
 * VXCfused_eval_rho_lowrank, the potentials as VXCfused_fxc_wv and halves them
 * as _dot_wv does, and adds v1 B as VXCfused_dot_ao_mo with Q = B, whose
 * products FQ[c] = ao[c] Q are TB[c]. These equal the results of those kernels
 * on the same points to rounding (the sums over the groups go in another
 * order).
 */
void VXCfused_fxc_lowrank(double *out, double *A, double *B, int nset, int r,
                          double *fxc, int ldfxc, double *weight, int nderiv,
                          int nao, int ngrids, double *coords, int ldc,
                          uint8_t *screen_index, int *ao_loc,
                          int *atm, int natm, int *bas, int nbas, double *env,
                          double *rcache, int64_t *roffs)
{
        _fxc_lowrank(1, &out, &A, &B, &r, nset, fxc, ldfxc, weight, nderiv,
                     nao, ngrids, coords, ldc, screen_index, ao_loc,
                     atm, natm, bas, nbas, env, rcache, roffs);
}

/*
 * VXCfused_fxc_lowrank for the spin densities of UKS, D_s[k] = A_s[k] B_s^T +
 * B_s A_s[k]^T (s = a, b; A_s[nset,nao,r_s] and B_s[nao,r_s]):
 * out_s[k] += v1_s[k] B_s, out_s[nset,nao,r_s], for the potentials of
 * nr_uks_fxc with the kernel fxc[s,x,t,y,g] of cache_xc_kernel (spin=1),
 * fxc[((s*nrho+x)*2*nrho+t*nrho+y)*ldfxc+g]. The AO values of a group serve
 * both spins.
 */
void VXCfused_fxc_lowrank_uks(double *outa, double *outb, double *Aa, double *Ab,
                              double *Ba, double *Bb, int nset, int ra, int rb,
                              double *fxc, int ldfxc, double *weight, int nderiv,
                              int nao, int ngrids, double *coords, int ldc,
                              uint8_t *screen_index, int *ao_loc,
                              int *atm, int natm, int *bas, int nbas, double *env,
                              double *rcache, int64_t *roffs)
{
        double *out[2] = {outa, outb};
        double *A[2] = {Aa, Ab};
        double *B[2] = {Ba, Bb};
        int r[2] = {ra, rb};
        _fxc_lowrank(2, out, A, B, r, nset, fxc, ldfxc, weight, nderiv,
                     nao, ngrids, coords, ldc, screen_index, ao_loc,
                     atm, natm, bas, nbas, env, rcache, roffs);
}

/*
 * VXCfused_fxc_lowrank and VXCfused_fxc_lowrank_uks with matrix products of
 * each group of points in single precision (VXCfused_fxc_lowrank_s,
 * VXCfused_fxc_lowrank_uks_s): about 9/10 of their time is in those products.
 *
 * The AO values of a group and TB[c] = ao[c] B are computed in double
 * precision and rounded, as are the rows of A. TA[c] = ao[c] A[k] (and for GGA
 * Z = A[k] TB[0]^T) are SGEMMs. The densities are the sums, in double
 * precision, of the products of these rounded values, and the potentials come
 * from them in double precision as in _fxc_lowrank. Their errors are those of
 * a density with a rounding error of about 6e-8 of its terms on each point:
 * of the AO values times the coefficients of A[k], which for a factor with
 * large coefficients on nearly linearly dependent AOs are far more than the
 * density that they sum to. The caller keeps such factors out
 * (numint.single_precision_sets).
 *
 * The stacked product of _ao_mo_dot, the rows of v1[k] B of the group's AOs
 * from its GEMM_NGRIDS points, is an SGEMM of the rounded potentials, AO
 * values and TB for the AOs i with row_d[i] == 0, and a DGEMM of the values
 * themselves for the others; both are added to the partial matrices in double
 * precision. The rounding errors of the SGEMM, about 6e-8 of the products of
 * one group, are independent between the AO rows: a transformation of the rows
 * to orbitals with large coefficients, such as the virtual orbitals of a basis
 * with diffuse functions, multiplies them by the size of the coefficients,
 * where it cancels the values themselves. row_d is how the caller keeps the
 * rows with large coefficients out of that (row_d = NULL: all rows by SGEMM).
 *
 * Factors A or B with a value beyond FXC_SINGLE_MAX (or not a number) are left
 * to _fxc_lowrank. Potentials beyond it on a group are scaled into the range
 * by a power of two, which their rounding does not see. The threads flush
 * what is below the range of single precision (1e-38) to zero while they are
 * in the kernel.
 */
#if defined(__SSE2__)
#include <xmmintrin.h>
#endif

void sgemm_(const char*, const char*, const int*, const int*, const int*, const float*,
            const float*, const int*, const float*, const int*, const float*, float*,
            const int*);

#define FXC_SINGLE_MAX  1e17

static int _beyond_single(const double *x, size_t n)
{
        int beyond = 0;
        size_t i;
        for (i = 0; i < n; i++) {
                beyond |= !(fabs(x[i]) < FXC_SINGLE_MAX);
        }
        return beyond;
}

// out[n,l] = src[i,l], rounded, for the n-th AO i of the group, src[nao,ncol]
static void _gather_rows_s(float *out, double *src, int ncol, GemmGroup *g)
{
        const size_t Ncol = ncol;
        size_t n, q;
        int s;
        for (s = 0; s < g->nseg; s++) {
                double *pin = src + g->seg_ao[s] * Ncol;
                n = g->seg_len[s] * Ncol;
                for (q = 0; q < n; q++) {
                        out[q] = (float)pin[q];
                }
                out += n;
        }
}

// rho[k] = sum_o a[o,k] * b[o,k], the products and their sum in double precision
static void _contract_mo_s(double *rho, const float *a, const float *b, int nocc, int ng)
{
        int o, k;
        for (k = 0; k < ng; k++) {
                rho[k] = (double)a[k] * b[k];
        }
        for (o = 1; o < nocc; o++) {
                const float *pa = a + o * (size_t)ng;
                const float *pb = b + o * (size_t)ng;
                for (k = 0; k < ng; k++) {
                        rho[k] += (double)pa[k] * pb[k];
                }
        }
}

/*
 * _lowrank_rho for the rounded AO values aos, rows abuf of A and TB (tb):
 * TA (ta) and Z (zbuf) by SGEMM, the densities rho from them in double
 * precision.
 */
static void _lowrank_rho_s(double *rho, size_t ldrho, float *aos, float *abuf,
                           float *ta, float *tb, float *zbuf, int nderiv,
                           int ns, int ng, int r)
{
        const char TRANS_N = 'N';
        const char TRANS_T = 'T';
        const float S0 = 0;
        const float S1 = 1;
        const size_t Nr = r;
        const int nta = nderiv == 2 ? 4 : 1;
        double *prho;
        const float *pa, *pb, *pa0, *pb0, *pao, *pz;
        int c, i, l, q;
        for (c = 0; c < nta; c++) {
                sgemm_(&TRANS_N, &TRANS_T, &ng, &r, &ns, &S1,
                       aos + c * (size_t)ns * ng, &ng, abuf, &r,
                       &S0, ta + c * Nr * ng, &ng);
        }
        _contract_mo_s(rho, ta, tb, r, ng);
        for (q = 0; q < ng; q++) {
                rho[q] *= 2;
        }
        if (nderiv == 0) {
                return;
        }
        if (nderiv == 1) {
                // zbuf[n,q] = sum_l abuf[n,l] tb[0,l,q]
                sgemm_(&TRANS_N, &TRANS_N, &ng, &ns, &r, &S1,
                       tb, &ng, abuf, &r, &S0, zbuf, &ng);
                for (c = 1; c < 4; c++) {
                        prho = rho + c * ldrho;
                        _contract_mo_s(prho, ta, tb + c * Nr * ng, r, ng);
                        pao = aos + c * (size_t)ns * ng;
                        for (i = 0; i < ns; i++) {
                                pa = pao + i * (size_t)ng;
                                pz = zbuf + i * (size_t)ng;
                                for (q = 0; q < ng; q++) {
                                        prho[q] += (double)pa[q] * pz[q];
                                }
                        }
                        for (q = 0; q < ng; q++) {
                                prho[q] *= 2;
                        }
                }
                return;
        }
        for (c = 1; c < 4; c++) {
                prho = rho + c * ldrho;
                for (q = 0; q < ng; q++) {
                        prho[q] = 0;
                }
                for (l = 0; l < r; l++) {
                        pa = ta + (c * Nr + l) * ng;
                        pb = tb + (c * Nr + l) * ng;
                        pa0 = ta + l * (size_t)ng;
                        pb0 = tb + l * (size_t)ng;
                        for (q = 0; q < ng; q++) {
                                prho[q] += (double)pa[q] * pb0[q] + (double)pa0[q] * pb[q];
                        }
                }
                for (q = 0; q < ng; q++) {
                        prho[q] *= 2;
                }
        }
        prho = rho + 4 * ldrho;
        for (q = 0; q < ng; q++) {
                prho[q] = 0;
        }
        for (c = 1; c < 4; c++) {
                for (l = 0; l < r; l++) {
                        pa = ta + (c * Nr + l) * ng;
                        pb = tb + (c * Nr + l) * ng;
                        for (q = 0; q < ng; q++) {
                                prho[q] += (double)pa[q] * pb[q];
                        }
                }
        }
}

/*
 * wvs[c*ng+q] = wv[c*ldwv+q] / scale rounded to single precision (c < nwv,
 * q < ng) for the scale that is returned: 1, or the power of two that brings
 * potentials beyond FXC_SINGLE_MAX into the range (the products with wvs are
 * to be multiplied by it); 0, with nothing written, if all of wv is zero.
 */
static double _wv_to_single(float *wvs, const double *wv, size_t ldwv, int nwv, int ng)
{
        double big = 0;
        int c, q, e, nan = 0;
        for (c = 0; c < nwv; c++) {
                const double *pw = wv + c * ldwv;
                for (q = 0; q < ng; q++) {
                        const double a = fabs(pw[q]);
                        nan |= a != a;
                        big = a > big ? a : big;
                }
        }
        if (big == 0 && !nan) {
                return 0;
        }
        // potentials that are not numbers or not finite are rounded as they
        // are: the products are then not numbers either, as _ao_mo_dot's
        double scale = 1;
        if (!nan && !(big < FXC_SINGLE_MAX) && isfinite(big)) {
                frexp(big, &e);
                scale = ldexp(1., e);
        }
        const double inv = 1 / scale;
        for (c = 0; c < nwv; c++) {
                const double *pw = wv + c * ldwv;
                float *ps = wvs + c * (size_t)ng;
                for (q = 0; q < ng; q++) {
                        ps[q] = (float)(pw[q] * inv);
                }
        }
        return scale;
}

/*
 * _ao_mo_shared and _ao_mo_dot for nr of the group's AOs, rows[m] their
 * positions among its ns AOs and aoidx[m] their AO indices (the rows of vk):
 * in double precision (_d: the values themselves, a DGEMM) and in single
 * precision (_s: the rounded AO values ao, FQ and potential, an SGEMM). The
 * potential is wvk[c*ng+q], and the product times scale is added to vk in
 * double precision.
 */
#define DEF_AO_MO_ROWS(SUFFIX, REAL, GEMM) \
static void _ao_mo_rows_shared##SUFFIX(REAL *bra, REAL *ket, const REAL *ao, const REAL *fq, \
                                       const int *rows, int nr, int xctype, int nseg, \
                                       int ns, int ng, int nq) \
{ \
        const size_t nk = nseg * ng; \
        const REAL *src; \
        REAL *dst; \
        int m, p, q, x; \
        for (m = 0; m < nr; m++) { \
                src = ao + rows[m] * (size_t)ng; \
                dst = bra + m * nk; \
                for (q = 0; q < ng; q++) { \
                        dst[q] = src[q]; \
                } \
                if (xctype == FUSED_MGGA) { \
                        for (x = 1; x < 4; x++) { \
                                src = ao + (x * (size_t)ns + rows[m]) * ng; \
                                dst = bra + m * nk + (1+x) * ng; \
                                for (q = 0; q < ng; q++) { \
                                        dst[q] = src[q]; \
                                } \
                        } \
                } \
        } \
        if (xctype != FUSED_LDA) { \
                for (p = 0; p < nq; p++) { \
                        src = fq + p * (size_t)ng; \
                        dst = ket + p * nk + ng; \
                        for (q = 0; q < ng; q++) { \
                                dst[q] = src[q]; \
                        } \
                } \
        } \
} \
 \
static void _ao_mo_rows_dot##SUFFIX(double *vk, const REAL *wvk, const REAL *ao, const REAL *fq, \
                                    REAL *ket, REAL *bra, REAL *vbuf, const int *rows, \
                                    const int *aoidx, int nr, int xctype, int nseg, \
                                    int ns, int ng, int nq, double scale) \
{ \
        const char TRANS_N = 'N'; \
        const char TRANS_T = 'T'; \
        const REAL R0 = 0; \
        const REAL R1 = 1; \
        const int ncomp = xctype == FUSED_LDA ? 1 : 4; \
        const int nk = nseg * ng; \
        const REAL *pw, *src, *pin; \
        REAL *dst; \
        double *pout; \
        int c, m, p, q, x; \
        /* ket[:,0] = sum_c wv[c] fq[c] */ \
        for (p = 0; p < nq; p++) { \
                dst = ket + p * (size_t)nk; \
                src = fq + p * (size_t)ng; \
                for (q = 0; q < ng; q++) { \
                        dst[q] = src[q] * wvk[q]; \
                } \
                for (c = 1; c < ncomp; c++) { \
                        src = fq + (c * (size_t)nq + p) * ng; \
                        pw = wvk + c * (size_t)ng; \
                        for (q = 0; q < ng; q++) { \
                                dst[q] += src[q] * pw[q]; \
                        } \
                } \
        } \
        if (xctype != FUSED_LDA) { \
                /* bra[:,1] = sum_c wv[c] ao[c] */ \
                for (m = 0; m < nr; m++) { \
                        dst = bra + m * (size_t)nk + ng; \
                        src = ao + rows[m] * (size_t)ng; \
                        for (q = 0; q < ng; q++) { \
                                dst[q] = src[q] * wvk[q]; \
                        } \
                        for (c = 1; c < 4; c++) { \
                                src = ao + (c * (size_t)ns + rows[m]) * ng; \
                                pw = wvk + c * (size_t)ng; \
                                for (q = 0; q < ng; q++) { \
                                        dst[q] += src[q] * pw[q]; \
                                } \
                        } \
                } \
        } \
        if (xctype == FUSED_MGGA) { \
                /* ket[:,1+x] = wv[4] fq[x] */ \
                pw = wvk + 4 * (size_t)ng; \
                for (x = 1; x < 4; x++) { \
                for (p = 0; p < nq; p++) { \
                        dst = ket + p * (size_t)nk + (1+x) * ng; \
                        src = fq + (x * (size_t)nq + p) * ng; \
                        for (q = 0; q < ng; q++) { \
                                dst[q] = src[q] * pw[q]; \
                        } \
                } } \
        } \
        /* vbuf[m,p] = sum_K bra[m,K] * ket[p,K], added to the rows of the AOs in vk */ \
        GEMM(&TRANS_T, &TRANS_N, &nq, &nr, &nk, &R1, ket, &nk, \
             bra, &nk, &R0, vbuf, &nq); \
        for (m = 0; m < nr; m++) { \
                pout = vk + aoidx[m] * (size_t)nq; \
                pin = vbuf + m * (size_t)nq; \
                for (p = 0; p < nq; p++) { \
                        pout[p] += scale * pin[p]; \
                } \
        } \
}

DEF_AO_MO_ROWS(_d, double, dgemm_)
DEF_AO_MO_ROWS(_s, float, sgemm_)

static void _fxc_lowrank_s(int nspin, double **out, double **A, double **B, int *r, int nset,
                           uint8_t *row_d, double *fxc, int ldfxc, double *weight, int nderiv,
                           int nao, int ngrids, double *coords, int ldc,
                           uint8_t *screen_index, int *ao_loc,
                           int *atm, int natm, int *bas, int nbas, double *env,
                           double *rcache, int64_t *roffs)
{
        const int xctype = nderiv;
        const int nrho = nderiv == 0 ? 1 : (nderiv == 1 ? 4 : 5);
        const int nvar = nrho * nspin;
        const int deriv = nderiv == 0 ? 0 : 1;
        const int ncomp = deriv == 0 ? 1 : 4;
        const int nta = nderiv == 2 ? 4 : 1;
        const int nseg = xctype == FUSED_LDA ? 1 : (xctype == FUSED_GGA ? 2 : 5);
        const int nblk = (ngrids + BLKSIZE - 1) / BLKSIZE;
        const int ngroup = (nblk + GEMM_NBLK - 1) / GEMM_NBLK;
        const int max_nao = _gemm_max_group_aos(screen_index, ngrids, nbas, ao_loc);
        const int nstream = _slot_nstreams(ngroup);
        const size_t nrow = (size_t)nset * nao;  // the rows of out[s]
        // a partial matrix holds out[0] and then out[1], from voff[s]
        size_t nvq[2], voff[2], rsum = 0, rmax = 0;
        int i, beyond = 0;
        for (i = 0; i < nspin; i++) {
                nvq[i] = (size_t)nao * r[i];
                voff[i] = nrow * rsum;
                rsum += r[i];
                rmax = MAX(rmax, (size_t)r[i]);
                beyond |= _beyond_single(B[i], nvq[i]);
                beyond |= _beyond_single(A[i], nvq[i] * nset);
        }
        if (beyond) {
                _fxc_lowrank(nspin, out, A, B, r, nset, fxc, ldfxc, weight, nderiv,
                             nao, ngrids, coords, ldc, screen_index, ao_loc,
                             atm, natm, bas, nbas, env, rcache, roffs);
                return;
        }
        const size_t vsize = nrow * rsum;
        if (max_nao > 0 && nset > 0 && rsum > 0) {
        SlotStreams st;
        _slot_streams_init(&st, ngroup, nstream);
        double **vparts = _slot_parts_alloc(nstream, vsize);
#pragma omp parallel
{
        const char TRANS_N = 'N';
        const char TRANS_T = 'T';
        const double D0 = 0;
        const double D1 = 1;
#if defined(__SSE2__)
        // flush-to-zero and denormals-are-zero, for this thread while it is here
        const unsigned int csr = _mm_getcsr();
        _mm_setcsr(csr | 0x8040);
#endif
        GemmGroup g;
        _gemm_group_init(&g, nbas);
        char *skip = malloc(sizeof(char) * nstream);
        // in double precision: the AO values of a group, the rows of B of one
        // spin, the densities and potentials of a set, TB[s][c] = FQ[c] and
        // the kets of each spin, and the bra [ns,K] and the product [ns,r] of
        // the rows of row_d
        double *aobuf = malloc(sizeof(double) * (max_nao * (GEMM_NGRIDS*(ncomp+nseg) + rmax*2)
                                                 + GEMM_NGRIDS * (rsum * (ncomp+nseg) + nvar * 2)));
        double *bbuf = aobuf + (size_t)max_nao * GEMM_NGRIDS * ncomp;
        double *bra_d = bbuf + max_nao * rmax;
        double *vbuf_d = bra_d + (size_t)max_nao * GEMM_NGRIDS * nseg;
        double *rho = vbuf_d + max_nao * rmax;  // [nvar,ng]
        double *wv = rho + GEMM_NGRIDS * nvar;  // [nvar,ng]
        double *tbd[2], *ket_d[2];
        tbd[0] = wv + GEMM_NGRIDS * nvar;
        tbd[1] = tbd[0] + (size_t)r[0] * GEMM_NGRIDS * ncomp;
        ket_d[0] = tbd[0] + rsum * GEMM_NGRIDS * ncomp;
        ket_d[1] = ket_d[0] + (size_t)r[0] * GEMM_NGRIDS * nseg;
        // rounded: the AO values, the rows of A[k] of one spin, Z (GGA), the
        // bra and the product of the other rows, TB[s][c] and the kets of
        // each spin, TA and the potential of one spin
        float *aos = malloc(sizeof(float) * (max_nao * (GEMM_NGRIDS*(ncomp+1+nseg) + rmax*2)
                                             + GEMM_NGRIDS * (rsum * (ncomp+nseg)
                                                              + rmax * nta + nrho)));
        float *abuf = aos + (size_t)max_nao * GEMM_NGRIDS * ncomp;
        float *zbuf = abuf + max_nao * rmax;
        float *bra_s = zbuf + (size_t)max_nao * GEMM_NGRIDS;
        float *vbuf_s = bra_s + (size_t)max_nao * GEMM_NGRIDS * nseg;
        float *tb[2], *ket_s[2];
        tb[0] = vbuf_s + max_nao * rmax;
        tb[1] = tb[0] + (size_t)r[0] * GEMM_NGRIDS * ncomp;
        ket_s[0] = tb[0] + rsum * GEMM_NGRIDS * ncomp;
        ket_s[1] = ket_s[0] + (size_t)r[0] * GEMM_NGRIDS * nseg;
        float *ta = ket_s[0] + rsum * GEMM_NGRIDS * nseg;
        float *wvs = ta + rmax * GEMM_NGRIDS * nta;
        // the group's AOs by the precision of their rows: positions among
        // its AOs and AO indices
        int *rows_s = malloc(sizeof(int) * max_nao * 4);
        int *rows_d = rows_s + max_nao;
        int *aoidx_s = rows_d + max_nao;
        int *aoidx_d = aoidx_s + max_nao;
        int nr_s, nr_d, iao;
        double *work = malloc(sizeof(double) * EVAL_WORK(4));
        int igroup, blk0, blk1, ig0, ng, ns, k, c, q, s, slot, stream;
        size_t n, m;
        double *vpriv, *prho, *pwv;
        double scale;
// the deterministic dynamic schedule of _slot_take: out is reproducible for a
// given number of threads
        stream = -1;
        while ((slot = _slot_take(&st, &stream, skip)) >= 0) {
        vpriv = _slot_part(&st, vparts, stream, slot, vsize);
        for (igroup = slot * SLOT_GROUPS;
             igroup < MIN((slot+1) * SLOT_GROUPS, ngroup); igroup++) {
                blk0 = igroup * GEMM_NBLK;
                blk1 = MIN(blk0 + GEMM_NBLK, nblk);
                ig0 = blk0 * BLKSIZE;
                ng = MIN(blk1 * BLKSIZE, ngrids) - ig0;
                _gemm_group_shells(&g, screen_index, blk0, blk1, nbas, ao_loc);
                ns = g.nao;
                if (ns == 0) {
                        continue;
                }
                _eval_group(aobuf, deriv, &g, ng, coords, ldc, blk0, rcache, roffs,
                            nbas, atm, bas, env, work);
                n = (size_t)ncomp * ns * ng;
                for (m = 0; m < n; m++) {
                        aos[m] = (float)aobuf[m];
                }
                nr_s = nr_d = 0;
                q = 0;
                for (s = 0; s < g.nseg; s++) {
                        for (iao = g.seg_ao[s]; iao < g.seg_ao[s] + g.seg_len[s]; iao++, q++) {
                                if (row_d != NULL && row_d[iao]) {
                                        rows_d[nr_d] = q;
                                        aoidx_d[nr_d++] = iao;
                                } else {
                                        rows_s[nr_s] = q;
                                        aoidx_s[nr_s++] = iao;
                                }
                        }
                }
                for (s = 0; s < nspin; s++) {
                        if (r[s] == 0) {
                                continue;
                        }
                        _gather_rows(bbuf, B[s], r[s], &g);
                        // tbd[s][c,l,q] = sum_n aobuf[c,n,q] * bbuf[n,l], and rounded
                        for (c = 0; c < ncomp; c++) {
                                dgemm_(&TRANS_N, &TRANS_T, &ng, r + s, &ns, &D1,
                                       aobuf + c * (size_t)ns * ng, &ng, bbuf, r + s,
                                       &D0, tbd[s] + c * (size_t)r[s] * ng, &ng);
                        }
                        n = (size_t)ncomp * r[s] * ng;
                        for (m = 0; m < n; m++) {
                                tb[s][m] = (float)tbd[s][m];
                        }
                        if (nr_s > 0) {
                                _ao_mo_rows_shared_s(bra_s, ket_s[s], aos, tb[s], rows_s, nr_s,
                                                     xctype, nseg, ns, ng, r[s]);
                        }
                        if (nr_d > 0) {
                                _ao_mo_rows_shared_d(bra_d, ket_d[s], aobuf, tbd[s], rows_d, nr_d,
                                                     xctype, nseg, ns, ng, r[s]);
                        }
                }
                for (k = 0; k < nset; k++) {
                        for (s = 0; s < nspin; s++) {
                                prho = rho + s * nrho * ng;
                                if (r[s] == 0) {
                                        for (q = 0; q < nrho * ng; q++) {
                                                prho[q] = 0;
                                        }
                                        continue;
                                }
                                _gather_rows_s(abuf, A[s] + k * nvq[s], r[s], &g);
                                _lowrank_rho_s(prho, ng, aos, abuf, ta, tb[s], zbuf, nderiv,
                                               ns, ng, r[s]);
                        }
                        _fxc_wv_points(wv, ng, rho, ng, fxc + ig0, ldfxc, weight + ig0,
                                       nvar, ng, nspin == 2);
                        for (s = 0; s < nspin; s++) {
                                pwv = wv + s * nrho * ng;
                                if (xctype != FUSED_LDA) {
                                        for (q = 0; q < ng; q++) {
                                                pwv[q] *= .5;
                                        }
                                }
                                if (xctype == FUSED_MGGA) {
                                        for (q = 0; q < ng; q++) {
                                                pwv[4*ng+q] *= .5;
                                        }
                                }
                                if (r[s] == 0) {
                                        continue;
                                }
                                scale = nr_s > 0 ? _wv_to_single(wvs, pwv, ng, nrho, ng) : 1;
                                if (scale == 0) {
                                        // no potential on the group
                                        continue;
                                }
                                if (nr_s > 0) {
                                        _ao_mo_rows_dot_s(vpriv + voff[s] + k * nvq[s], wvs,
                                                          aos, tb[s], ket_s[s], bra_s, vbuf_s,
                                                          rows_s, aoidx_s, nr_s, xctype, nseg,
                                                          ns, ng, r[s], scale);
                                }
                                if (nr_d > 0) {
                                        _ao_mo_rows_dot_d(vpriv + voff[s] + k * nvq[s], pwv,
                                                          aobuf, tbd[s], ket_d[s], bra_d, vbuf_d,
                                                          rows_d, aoidx_d, nr_d, xctype, nseg,
                                                          ns, ng, r[s], 1.);
                                }
                        }
                }
        }
        _slot_release(&st, stream);
        }
#pragma omp barrier
#pragma omp for schedule(static)
        for (i = 0; i < nspin * nrow; i++) {
                s = i >= nrow;
                k = i - s * nrow;
                _slot_streams_add(out[s] + k * (size_t)r[s], vparts, nstream,
                                  voff[s] + k * (size_t)r[s], r[s]);
        }
        _gemm_group_free(&g);
        free(skip);
        free(aobuf);
        free(aos);
        free(rows_s);
        free(work);
#if defined(__SSE2__)
        _mm_setcsr(csr);
#endif
}
        _slot_parts_free(vparts, nstream);
        _slot_streams_free(&st);
        }
}

void VXCfused_fxc_lowrank_s(double *out, double *A, double *B, int nset, int r,
                            uint8_t *row_d, double *fxc, int ldfxc, double *weight, int nderiv,
                            int nao, int ngrids, double *coords, int ldc,
                            uint8_t *screen_index, int *ao_loc,
                            int *atm, int natm, int *bas, int nbas, double *env,
                            double *rcache, int64_t *roffs)
{
        _fxc_lowrank_s(1, &out, &A, &B, &r, nset, row_d, fxc, ldfxc, weight, nderiv,
                       nao, ngrids, coords, ldc, screen_index, ao_loc,
                       atm, natm, bas, nbas, env, rcache, roffs);
}

void VXCfused_fxc_lowrank_uks_s(double *outa, double *outb, double *Aa, double *Ab,
                                double *Ba, double *Bb, int nset, int ra, int rb,
                                uint8_t *row_d, double *fxc, int ldfxc, double *weight,
                                int nderiv,
                                int nao, int ngrids, double *coords, int ldc,
                                uint8_t *screen_index, int *ao_loc,
                                int *atm, int natm, int *bas, int nbas, double *env,
                                double *rcache, int64_t *roffs)
{
        double *out[2] = {outa, outb};
        double *A[2] = {Aa, Ab};
        double *B[2] = {Ba, Bb};
        int r[2] = {ra, rb};
        _fxc_lowrank_s(2, out, A, B, r, nset, row_d, fxc, ldfxc, weight, nderiv,
                       nao, ngrids, coords, ldc, screen_index, ao_loc,
                       atm, natm, bas, nbas, env, rcache, roffs);
}
