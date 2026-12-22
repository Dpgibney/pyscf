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
 * Author: Qiming Sun <osirpt.sun@gmail.com>
 */

#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <assert.h>
#include <math.h>
#include "config.h"
#include "gto/grid_ao_drv.h"
#include "np_helper/np_helper.h"
#include "vhf/fblas.h"

#define BOXSIZE         56

typedef struct { double x, y, z; } double3;

int VXCao_empty_blocks(int8_t *empty, uint8_t *non0table, int *shls_slice,
                       int *ao_loc)
{
        if (non0table == NULL || shls_slice == NULL || ao_loc == NULL) {
                return 0;
        }

        const int sh0 = shls_slice[0];
        const int sh1 = shls_slice[1];

        int bas_id;
        int box_id = 0;
        int bound = BOXSIZE;
        int has0 = 0;
        empty[box_id] = 1;
        for (bas_id = sh0; bas_id < sh1; bas_id++) {
                if (ao_loc[bas_id] == bound) {
                        has0 |= empty[box_id];
                        box_id++;
                        bound += BOXSIZE;
                        empty[box_id] = 1;
                }
                empty[box_id] &= !non0table[bas_id];
                if (ao_loc[bas_id+1] > bound) {
                        has0 |= empty[box_id];
                        box_id++;
                        bound += BOXSIZE;
                        empty[box_id] = !non0table[bas_id];
                }
        }
        return has0;
}

static void dot_ao_dm(double *vm, double *ao, double *dm,
                      int nao, int nocc, int ngrids, int bgrids,
                      uint8_t *non0table, int *shls_slice, int *ao_loc)
{
        int nbox = (nao+BOXSIZE-1) / BOXSIZE;
        int8_t empty[nbox];
        int has0 = VXCao_empty_blocks(empty, non0table, shls_slice, ao_loc);

        const char TRANS_T = 'T';
        const char TRANS_N = 'N';
        const double D1 = 1;
        double beta = 0;

        if (has0) {
                int box_id, blen, i, j;
                size_t b0;

                for (box_id = 0; box_id < nbox; box_id++) {
                        if (!empty[box_id]) {
                                b0 = box_id * BOXSIZE;
                                blen = MIN(nao-b0, BOXSIZE);
                                dgemm_(&TRANS_N, &TRANS_T, &bgrids, &nocc, &blen,
                                       &D1, ao+b0*ngrids, &ngrids, dm+b0*nocc, &nocc,
                                       &beta, vm, &ngrids);
                                beta = 1.0;
                        }
                }
                if (beta == 0) { // all empty
                        for (i = 0; i < nocc; i++) {
                                for (j = 0; j < bgrids; j++) {
                                        vm[i*ngrids+j] = 0;
                                }
                        }
                }
        } else {
                dgemm_(&TRANS_N, &TRANS_T, &bgrids, &nocc, &nao,
                       &D1, ao, &ngrids, dm, &nocc, &beta, vm, &ngrids);
        }
}


/* vm[nocc,ngrids] = ao[i,ngrids] * dm[i,nocc] */
void VXCdot_ao_dm(double *vm, double *ao, double *dm,
                  int nao, int nocc, int ngrids, int nbas,
                  uint8_t *non0table, int *shls_slice, int *ao_loc)
{
        const int nblk = (ngrids+BLKSIZE-1) / BLKSIZE;

#pragma omp parallel
{
        int ip, ib;
#pragma omp for nowait schedule(static)
        for (ib = 0; ib < nblk; ib++) {
                ip = ib * BLKSIZE;
                dot_ao_dm(vm+ip, ao+ip, dm,
                          nao, nocc, ngrids, MIN(ngrids-ip, BLKSIZE),
                          non0table+ib*nbas, shls_slice, ao_loc);
        }
}
}

/*static void make_box_loc(int *box_loc, uint8_t *non0table, int nbas, int ngrids)
{
        if (nbas < 1) {
                return;
        }
        const int nblk = (ngrids+BLKSIZE-1) / BLKSIZE;
        int *sizes = malloc(nblk * sizeof(int));
#pragma omp parallel for
        for (int iblk = 0; iblk < nblk; iblk++) {
                sizes[iblk] = 0;
                uint8_t prev_non0 = non0table[iblk * nbas];
        }
}*/

static void sgx_ao_dm(double *vm, double *ao, double *dm,
                      int nao, int nocc, int ngrids, int bgrids,
                      uint8_t *non0table, int *shls_slice, int *ao_loc)
{
        const char TRANS_T = 'T';
        const char TRANS_N = 'N';
        const double D1 = 1;
        const double beta = 1.0;

        int ish, blen;
        size_t i, j;
        size_t b0;

        for (i = 0; i < nocc; i++) {
                for (j = 0; j < bgrids; j++) {
                        vm[i*ngrids+j] = 0;
                }
        }
        for (ish = shls_slice[0]; ish < shls_slice[1]; ish++) {
                if (non0table[ish]) {
                        b0 = ao_loc[ish];
                        blen = ao_loc[ish + 1] - b0;
                        dgemm_(&TRANS_N, &TRANS_T, &bgrids, &nocc, &blen,
                               &D1, ao+b0*ngrids, &ngrids, dm+b0*nocc, &nocc,
                               &beta, vm, &ngrids);
                }
        }
}

/* vm[nocc,ngrids] = ao[i,ngrids] * dm[i,nocc] */
void VXCsgx_ao_dm(double *vm, double *ao, double *dm,
                  int nao, int nocc, int ngrids, int nbas,
                  uint8_t *non0table, int *shls_slice, int *ao_loc)
{
        const int blksize = BLKSIZE;
        const int nblk = (ngrids+blksize-1) / blksize;

#pragma omp parallel
{
        int ip, ib;
#pragma omp for nowait schedule(static)
        for (ib = 0; ib < nblk; ib++) {
                ip = ib * blksize;
                sgx_ao_dm(vm+ip, ao+ip, dm,
                          nao, nocc, ngrids, MIN(ngrids-ip, blksize),
                          non0table+ib*nbas, shls_slice, ao_loc);
        }
}
}

/*void VXCsgx_ao_dm_v2(double *vm, double *ao, double *dm,
                  int nao, int nocc, int ngrids, int nbas,
                  uint8_t *non0table, int *shls_slice, int *ao_loc)
{
        size_t Nao = nao;
        size_t Ngrids = ngrids;
        NPdset0(vm, Nao * ngrids);
        const char TRANS_N = 'N';
        const double D1 = 1;
        const int nblk = (ngrids+BLKSIZE-1) / BLKSIZE;

#pragma omp parallel
{
        int shlsize, ish;
        size_t j0, j1;
        int ni;
        NPomp_split(&j0, &j1, nao);
        int ip, ib;
        int bgrids;
        const int nj = j1 - j0;
        for (ib = 0; ib < nblk; ib++) {
                ip = ib * BLKSIZE;
                bgrids = MIN(ip + BLKSIZE, ngrids) - ip;
                for (ish = shls_slice[0]; ish < shls_slice[1]; ish++) {
                        if (non0table[ib * nbas + ish]) {
                                ni = ao_loc[ish + 1] - ao_loc[ish];
                                dgemm_(&TRANS_N, &TRANS_N, &bgrids, &nj, &ni, &D1,
                                       ao+ao_loc[ish]*Ngrids+ip, &ngrids,
                                       dm+j0*Nao+ao_loc[ish], &ngrids,
                                       &D1, vm+j0*Ngrids+ip, &ngrids);
                        }
                }
        }
}
}*/

void VXCsgx_ao_ao(double *vv, double *ao1, double *ao2,
                  int nao, int ngrids, int nbas,
                  uint8_t *non0table, int *shls_slice, int *ao_loc)
{
        size_t Nao = nao;
        size_t Ngrids = ngrids;
        const char TRANS_T = 'T';
        const char TRANS_N = 'N';
        const double D1 = 1;
        const int nblk = (ngrids+BLKSIZE-1) / BLKSIZE;
        NPdset0(vv, Nao * Nao);

#pragma omp parallel
{
        int ish;
        size_t j0, j1;
        int ni;
        NPomp_split(&j0, &j1, nao);
        int ip, ib;
        int bgrids;
        const int nj = j1 - j0;
        for (ib = 0; ib < nblk; ib++) {
                ip = ib * BLKSIZE;
                bgrids = MIN(ip + BLKSIZE, ngrids) - ip;
                for (ish = shls_slice[0]; ish < shls_slice[1]; ish++) {
                        if (non0table[ib * nbas + ish]) {
                                ni = ao_loc[ish + 1] - ao_loc[ish];
                                dgemm_(&TRANS_T, &TRANS_N, &ni, &nj, &bgrids, &D1,
                                       ao1+ao_loc[ish]*Ngrids+ip, &ngrids,
                                       ao2+j0*Ngrids+ip, &ngrids,
                                       &D1, vv+j0*nao+ao_loc[ish], &nao);
                        }
                }
        }
}
}


/* vv[n,m] = ao1[n,ngrids] * ao2[m,ngrids] */
static void dot_ao_ao(double *vv, double *ao1, double *ao2,
                      int nao, int ngrids, int bgrids, int hermi,
                      uint8_t *non0table, int *shls_slice, int *ao_loc)
{
        int nbox = (nao+BOXSIZE-1) / BOXSIZE;
        int8_t empty[nbox];
        int has0 = VXCao_empty_blocks(empty, non0table, shls_slice, ao_loc);

        const char TRANS_T = 'T';
        const char TRANS_N = 'N';
        const double D1 = 1;
        if (has0) {
                int ib, jb, leni, lenj;
                int j1 = nbox;
                size_t b0i, b0j;

                for (ib = 0; ib < nbox; ib++) {
                if (!empty[ib]) {
                        b0i = ib * BOXSIZE;
                        leni = MIN(nao-b0i, BOXSIZE);
                        if (hermi) {
                                j1 = ib + 1;
                        }
                        for (jb = 0; jb < j1; jb++) {
                        if (!empty[jb]) {
                                b0j = jb * BOXSIZE;
                                lenj = MIN(nao-b0j, BOXSIZE);
                                dgemm_(&TRANS_T, &TRANS_N, &lenj, &leni, &bgrids, &D1,
                                       ao2+b0j*ngrids, &ngrids, ao1+b0i*ngrids, &ngrids,
                                       &D1, vv+b0i*nao+b0j, &nao);
                        } }
                } }
        } else {
                dgemm_(&TRANS_T, &TRANS_N, &nao, &nao, &bgrids,
                       &D1, ao2, &ngrids, ao1, &ngrids, &D1, vv, &nao);
        }
}


/* vv[nao,nao] = ao1[i,nao] * ao2[i,nao] */
void VXCdot_ao_ao(double *vv, double *ao1, double *ao2,
                  int nao, int ngrids, int nbas, int hermi,
                  uint8_t *non0table, int *shls_slice, int *ao_loc)
{
        const int nblk = (ngrids+BLKSIZE-1) / BLKSIZE;
        size_t Nao = nao;
        NPdset0(vv, Nao * Nao);

#pragma omp parallel
{
        int ip, ib;
        double *v_priv = calloc(Nao*Nao+2, sizeof(double));
#pragma omp for nowait schedule(static)
        for (ib = 0; ib < nblk; ib++) {
                ip = ib * BLKSIZE;
                dot_ao_ao(v_priv, ao1+ip, ao2+ip,
                          nao, ngrids, MIN(ngrids-ip, BLKSIZE), hermi,
                          non0table+ib*nbas, shls_slice, ao_loc);
        }
#pragma omp critical
        {
                for (ip = 0; ip < Nao*Nao; ip++) {
                        vv[ip] += v_priv[ip];
                }
        }
        free(v_priv);
}
        if (hermi != 0) {
                NPdsymm_triu(nao, vv, hermi);
        }
}

#define HERMI_DOT_CHUNK 256
/*
 * vv[nao,nao] += sum_c sum_g wv[g] ao[c,i,g] ao[c,j,g] for real ao[ncomp,nao,ngrids].
 * The product is symmetric, so it is evaluated with dsyrk, which costs half of
 * the equivalent dgemm. dsyrk needs the form A^T A, so the grid points are split
 * by the sign of wv and the AO values scaled by sqrt(|wv|): vv += P^T P - N^T N.
 */
void VXCdot_ao_wv_ao_hermi(double *vv, double *ao, double *wv,
                           int ncomp, int nao, int ngrids)
{
        const size_t Nao = nao;
        const size_t Ngrids = ngrids;
        const size_t nn = Nao * Nao;
        const int nchunk = (ngrids + HERMI_DOT_CHUNK - 1) / HERMI_DOT_CHUNK;
        double **vprivs = malloc(sizeof(double *) * omp_get_max_threads());
#pragma omp parallel
{
        const char UPLO = 'U';  // upper triangle in Fortran order: vpriv[i*nao+j] for j <= i
        const char TRANS_T = 'T';
        const double D1 = 1;
        const double DM1 = -1;
        double *vpriv = calloc(nn, sizeof(double));
        // Published here so the barrier at the end of the omp for below makes it
        // visible before NPomp_dsum_reduce_inplace reads vprivs[0].
        vprivs[omp_get_thread_num()] = vpriv;
        double *buf = malloc(sizeof(double) * Nao * ncomp * HERMI_DOT_CHUNK);
        double scale[HERMI_DOT_CHUNK];
        int idx[HERMI_DOT_CHUNK];
        int ichunk, ip0, ip1, ip, n, ns, k, sign, i, j, c;
        double w;
        double *pbuf, *pao;
// static: each thread sums a fixed set of chunks, so vv is reproducible for a given
        // number of threads
#pragma omp for schedule(static)
        for (ichunk = 0; ichunk < nchunk; ichunk++) {
                ip0 = ichunk * HERMI_DOT_CHUNK;
                ip1 = MIN(ip0 + HERMI_DOT_CHUNK, ngrids);
                for (sign = 1; sign >= -1; sign -= 2) {
                        ns = 0;
                        for (ip = ip0; ip < ip1; ip++) {
                                w = wv[ip] * sign;
                                // NaN goes to the positive set so that it propagates
                                if (w > 0 || (sign > 0 && w != w)) {
                                        idx[ns] = ip;
                                        scale[ns] = sqrt(w);
                                        ns++;
                                }
                        }
                        if (ns == 0) {
                                continue;
                        }
                        // buf[i,c*ns+n] = ao[c,i,idx[n]] * scale[n], i.e. A[k,nao] in Fortran order
                        k = ns * ncomp;
                        for (i = 0; i < nao; i++) {
                                pbuf = buf + i * (size_t)k;
                                for (c = 0; c < ncomp; c++) {
                                        pao = ao + (c * Nao + i) * Ngrids;
                                        for (n = 0; n < ns; n++) {
                                                pbuf[c*ns+n] = pao[idx[n]] * scale[n];
                                        }
                                }
                        }
                        dsyrk_(&UPLO, &TRANS_T, &nao, &k, (sign > 0 ? &D1 : &DM1),
                               buf, &k, &D1, vpriv, &nao);
                }
        }
        NPomp_dsum_reduce_inplace(vprivs, nn);
        double *vsum = vprivs[0];
#pragma omp for schedule(static)
        for (i = 0; i < nao; i++) {
                for (j = 0; j <= i; j++) {
                        vv[i*Nao+j] += vsum[i*Nao+j];
                }
                for (; j < nao; j++) {
                        vv[i*Nao+j] += vsum[j*Nao+i];
                }
        }
        free(vpriv);
        free(buf);
}
        free(vprivs);
}

// 'nip,np->ip'
void VXC_dscale_ao(double *aow, double *ao, double *wv,
                   int comp, int nao, int ngrids)
{
#pragma omp parallel
{
        size_t Ngrids = ngrids;
        size_t ao_size = nao * Ngrids;
        int i, j, ic;
        double *pao = ao;
#pragma omp for schedule(static)
        for (i = 0; i < nao; i++) {
                pao = ao + i * Ngrids;
                for (j = 0; j < Ngrids; j++) {
                        aow[i*Ngrids+j] = pao[j] * wv[j];
                }
                for (ic = 1; ic < comp; ic++) {
                for (j = 0; j < Ngrids; j++) {
                        aow[i*Ngrids+j] += pao[ic*ao_size+j] * wv[ic*Ngrids+j];
                } }
        }
}
}

// 'ip,ip->p'
void VXC_dcontract_rho(double *rho, double *bra, double *ket,
                       int nao, int ngrids)
{
#pragma omp parallel
{
        size_t Ngrids = ngrids;
        int nthread = omp_get_num_threads();
        int blksize = MAX((Ngrids+nthread-1) / nthread, 1);
        int ib, b0, b1, i, j;
#pragma omp for
        for (ib = 0; ib < nthread; ib++) {
                b0 = ib * blksize;
                b1 = MIN(b0 + blksize, ngrids);
                for (j = b0; j < b1; j++) {
                        rho[j] = bra[j] * ket[j];
                }
                for (i = 1; i < nao; i++) {
                for (j = b0; j < b1; j++) {
                        rho[j] += bra[i*Ngrids+j] * ket[i*Ngrids+j];
                } }
        }
}
}

#define BATCH_CHUNK 128
/*
 * rho[k,c,g] = sum_p ao[c,p,g] * bra[k,p,g] for real ao[ncomp,nao,ngrids] and
 * bra[nset,nao,ngrids]. Each AO value is read once for all nset sets, rather
 * than once per (set, component) as with VXC_dcontract_rho.
 */
void VXC_dcontract_rho_batch(double *rho, double *ao, double *bra,
                             int ncomp, int nset, int nao, int ngrids)
{
        const size_t Ngrids = ngrids;
        const size_t ao_size = (size_t)nao * ngrids;
        const int nchunk = (ngrids + BATCH_CHUNK - 1) / BATCH_CHUNK;
#pragma omp parallel
{
        int ichunk, g0, ng, k, c, p, g;
        double *prho, *pao, *pbra;
#pragma omp for schedule(static)
        for (ichunk = 0; ichunk < nchunk; ichunk++) {
                g0 = ichunk * BATCH_CHUNK;
                ng = MIN(ngrids - g0, BATCH_CHUNK);
                for (k = 0; k < nset * ncomp; k++) {
                        prho = rho + k * Ngrids + g0;
                        for (g = 0; g < ng; g++) {
                                prho[g] = 0;
                        }
                }
                for (p = 0; p < nao; p++) {
                for (k = 0; k < nset; k++) {
                        pbra = bra + k * ao_size + p * Ngrids + g0;
                        for (c = 0; c < ncomp; c++) {
                                pao = ao + c * ao_size + p * Ngrids + g0;
                                prho = rho + (k * ncomp + c) * Ngrids + g0;
                                for (g = 0; g < ng; g++) {
                                        prho[g] += pao[g] * pbra[g];
                                }
                        }
                } }
        }
}
}

/*
 * aow[k,p,g] = sum_c wv[k,c,g] * ao[c,p,g] for real ao[ncomp,nao,ngrids] and
 * wv[nset,ncomp,ngrids]. Each AO value is read once for all nset sets.
 */
void VXC_dscale_ao_batch(double *aow, double *ao, double *wv,
                         int ncomp, int nset, int nao, int ngrids)
{
        const size_t Ngrids = ngrids;
        const size_t ao_size = (size_t)nao * ngrids;
        const int nchunk = (ngrids + BATCH_CHUNK - 1) / BATCH_CHUNK;
#pragma omp parallel
{
        int ichunk, g0, ng, k, c, p, g;
        double *paow, *pao, *pwv;
#pragma omp for schedule(static)
        for (ichunk = 0; ichunk < nchunk; ichunk++) {
                g0 = ichunk * BATCH_CHUNK;
                ng = MIN(ngrids - g0, BATCH_CHUNK);
                for (p = 0; p < nao; p++) {
                for (k = 0; k < nset; k++) {
                        paow = aow + k * ao_size + p * Ngrids + g0;
                        pwv = wv + k * ncomp * Ngrids + g0;
                        pao = ao + p * Ngrids + g0;
                        for (g = 0; g < ng; g++) {
                                paow[g] = pwv[g] * pao[g];
                        }
                        for (c = 1; c < ncomp; c++) {
                                pwv = wv + (k * ncomp + c) * Ngrids + g0;
                                pao = ao + c * ao_size + p * Ngrids + g0;
                                for (g = 0; g < ng; g++) {
                                        paow[g] += pwv[g] * pao[g];
                                }
                        }
                } }
        }
}
}

/*
 * VV10 (Vydrov and Van Voorhis 2010): for each outer point i, sums over the inner points j of
 *     T_ij = RpW_j / (g gp gt),   g = R2 W0_i + K_i,  gp = R2 W0p_j + Kp_j,  gt = g + gp,  R2 = |r_i - r_j|^2:
 *     F_i = -1.5 sum_j T_ij,   U_i = sum_j T_ij (1/g + 1/gt),   W_i = sum_j T_ij (1/g + 1/gt) R2.
 * One division per pair: with D = 1/(g gp gt), T_ij = RpW_j D and 1/g + 1/gt = (g + gt) gp D.
 * The inner points are copied into padded arrays per coordinate, and each sum runs in VV10_LANES partial sums,
 * which the compiler can vectorize (it does not reorder a single floating-point sum); the partial sums are
 * added in a fixed order. Padding points have RpW = 0, W0 = 0 and K = 1, so they add exact zeros. The results
 * differ from a division per term in rounding only.
 */
#define VV10_LANES      8
#define VV10_BLK        128

typedef struct {
        double *x, *y, *z, *w0, *k, *rw;
        int n;  // padded length
} VV10Points;

static VV10Points vv10_points(double *coords, double *W0, double *K, double *RpW, int n, int pad_to)
{
        VV10Points p;
        int npad = (n + pad_to - 1) / pad_to * pad_to;
        double *buf = malloc(sizeof(double) * npad * 6 + 1);
        int i;
        p.n = npad;
        p.x = buf;
        p.y = p.x + npad;
        p.z = p.y + npad;
        p.w0 = p.z + npad;
        p.k = p.w0 + npad;
        p.rw = p.k + npad;
        for (i = 0; i < n; i++) {
                p.x[i] = coords[i*3+0];
                p.y[i] = coords[i*3+1];
                p.z[i] = coords[i*3+2];
                p.w0[i] = W0[i];
                p.k[i] = K[i];
                p.rw[i] = RpW == NULL ? 0 : RpW[i];
        }
        for (; i < npad; i++) {
                p.x[i] = 0;
                p.y[i] = 0;
                p.z[i] = 0;
                p.w0[i] = 0;
                p.k[i] = 1;
                p.rw[i] = 0;
        }
        return p;
}

void VXC_vv10nlc(double *Fvec, double *Uvec, double *Wvec,
                 double *vvcoords, double *coords,
                 double *W0p, double *W0, double *K, double *Kp, double *RpW,
                 int vvngrids, int ngrids)
{
        VV10Points q = vv10_points(vvcoords, W0p, Kp, RpW, vvngrids, VV10_LANES);
        double *restrict xj = q.x;
        double *restrict yj = q.y;
        double *restrict zj = q.z;
        double *restrict w0j = q.w0;
        double *restrict kj = q.k;
        double *restrict rwj = q.rw;
        const int nj = q.n;
#pragma omp parallel for schedule(static)
        for (int i = 0; i < ngrids; i++) {
                const double xi = coords[i*3+0];
                const double yi = coords[i*3+1];
                const double zi = coords[i*3+2];
                const double w0i = W0[i];
                const double ki = K[i];
                double f[VV10_LANES] = {0};
                double u[VV10_LANES] = {0};
                double w[VV10_LANES] = {0};
                for (int j0 = 0; j0 < nj; j0 += VV10_LANES) {
#pragma GCC ivdep
                        for (int l = 0; l < VV10_LANES; l++) {
                                int j = j0 + l;
                                double dx = xj[j] - xi;
                                double dy = yj[j] - yi;
                                double dz = zj[j] - zi;
                                double r2 = dx*dx + dy*dy + dz*dz;
                                double gp = r2 * w0j[j] + kj[j];
                                double g = r2 * w0i + ki;
                                double gt = g + gp;
                                double d = 1. / (g * gp * gt);
                                double t = rwj[j] * d;
                                f[l] += t;
                                t *= (g + gt) * gp * d;
                                u[l] += t;
                                w[l] += t * r2;
                        }
                }
                double F = 0, U = 0, W = 0;
                for (int l = 0; l < VV10_LANES; l++) {
                        F += f[l];
                        U += u[l];
                        W += w[l];
                }
                Fvec[i] = F * -1.5;
                Uvec[i] = U;
                Wvec[i] = W;
        }
        free(q.x);
}

/* the pairs of blocks a and b (a != b) of one point set, each pair once: T_ij and T_ji share D, so block a
 * gets the sums over j in b and block b those over i in a */
static void vv10_tile(VV10Points *p, double *restrict f, double *restrict u, double *restrict w, int a, int b)
{
        const int ia = a * VV10_BLK;
        const int jb = b * VV10_BLK;
        double *restrict xb = p->x + jb;
        double *restrict yb = p->y + jb;
        double *restrict zb = p->z + jb;
        double *restrict w0b = p->w0 + jb;
        double *restrict kb = p->k + jb;
        double *restrict rwb = p->rw + jb;
        double *restrict fb = f + jb;
        double *restrict ub = u + jb;
        double *restrict wb = w + jb;
        for (int i = ia; i < ia + VV10_BLK; i++) {
                const double xi = p->x[i];
                const double yi = p->y[i];
                const double zi = p->z[i];
                const double w0i = p->w0[i];
                const double ki = p->k[i];
                const double rwi = p->rw[i];
                double fi[VV10_LANES] = {0};
                double ui[VV10_LANES] = {0};
                double wi[VV10_LANES] = {0};
                for (int j0 = 0; j0 < VV10_BLK; j0 += VV10_LANES) {
#pragma GCC ivdep
                        for (int l = 0; l < VV10_LANES; l++) {
                                int j = j0 + l;
                                double dx = xb[j] - xi;
                                double dy = yb[j] - yi;
                                double dz = zb[j] - zi;
                                double r2 = dx*dx + dy*dy + dz*dz;
                                double gi = r2 * w0i + ki;
                                double gj = r2 * w0b[j] + kb[j];
                                double gt = gi + gj;
                                double d = 1. / (gi * gj * gt);
                                double ti = rwb[j] * d;
                                double tj = rwi * d;
                                fi[l] += ti;
                                fb[j] += tj;
                                ti *= (gi + gt) * gj * d;
                                tj *= (gj + gt) * gi * d;
                                ui[l] += ti;
                                ub[j] += tj;
                                wi[l] += ti * r2;
                                wb[j] += tj * r2;
                        }
                }
                double F = 0, U = 0, W = 0;
                for (int l = 0; l < VV10_LANES; l++) {
                        F += fi[l];
                        U += ui[l];
                        W += wi[l];
                }
                f[i] += F;
                u[i] += U;
                w[i] += W;
        }
}

/* the pairs within block a, as ordered pairs (the point itself included) */
static void vv10_diag(VV10Points *p, double *f, double *u, double *w, int a)
{
        const int i0 = a * VV10_BLK;
        double *restrict xb = p->x + i0;
        double *restrict yb = p->y + i0;
        double *restrict zb = p->z + i0;
        double *restrict w0b = p->w0 + i0;
        double *restrict kb = p->k + i0;
        double *restrict rwb = p->rw + i0;
        for (int i = i0; i < i0 + VV10_BLK; i++) {
                const double xi = p->x[i];
                const double yi = p->y[i];
                const double zi = p->z[i];
                const double w0i = p->w0[i];
                const double ki = p->k[i];
                double fi[VV10_LANES] = {0};
                double ui[VV10_LANES] = {0};
                double wi[VV10_LANES] = {0};
                for (int j0 = 0; j0 < VV10_BLK; j0 += VV10_LANES) {
#pragma GCC ivdep
                        for (int l = 0; l < VV10_LANES; l++) {
                                int j = j0 + l;
                                double dx = xb[j] - xi;
                                double dy = yb[j] - yi;
                                double dz = zb[j] - zi;
                                double r2 = dx*dx + dy*dy + dz*dz;
                                double gp = r2 * w0b[j] + kb[j];
                                double g = r2 * w0i + ki;
                                double gt = g + gp;
                                double d = 1. / (g * gp * gt);
                                double t = rwb[j] * d;
                                fi[l] += t;
                                t *= (g + gt) * gp * d;
                                ui[l] += t;
                                wi[l] += t * r2;
                        }
                }
                double F = 0, U = 0, W = 0;
                for (int l = 0; l < VV10_LANES; l++) {
                        F += fi[l];
                        U += ui[l];
                        W += wi[l];
                }
                f[i] += F;
                u[i] += U;
                w[i] += W;
        }
}

/*
 * VXC_vv10nlc for inner points that are the outer points (the SCF's and the gradient's NLC grid): each pair
 * of points once. The points are cut into blocks of VV10_BLK; the pairs of blocks are visited in the rounds of
 * a round-robin tournament, in which every block appears in one pair, so the threads of a round update
 * disjoint blocks, and every block's sums are added in the same order for any number of threads.
 */
void VXC_vv10nlc_sym(double *Fvec, double *Uvec, double *Wvec, double *coords,
                     double *W0, double *K, double *RpW, int ngrids)
{
        VV10Points p = vv10_points(coords, W0, K, RpW, ngrids, VV10_BLK);
        const int nb = p.n / VV10_BLK;
        const int m = nb + (nb & 1);  // with a dummy block for odd nb
        double *f = calloc(p.n * 3 + 1, sizeof(double));
        double *u = f + p.n;
        double *w = u + p.n;
#pragma omp parallel
{
#pragma omp for schedule(static)
        for (int a = 0; a < nb; a++) {
                vv10_diag(&p, f, u, w, a);
        }
        for (int r = 0; r < m - 1; r++) {
#pragma omp for schedule(static)
                for (int k = 0; k < m / 2; k++) {
                        int a, b;
                        if (k == 0) {
                                a = m - 1;
                                b = r;
                        } else {
                                a = (r + k) % (m - 1);
                                b = (r - k + m - 1) % (m - 1);
                        }
                        if (a < nb && b < nb) {
                                vv10_tile(&p, f, u, w, a, b);
                        }
                }
        }
}
        for (int i = 0; i < ngrids; i++) {
                Fvec[i] = f[i] * -1.5;
                Uvec[i] = u[i];
                Wvec[i] = w[i];
        }
        free(f);
        free(p.x);
}

/*
 * The VV10 gradient term (Vydrov and Van Voorhis 2010, eq. 25-26), with one division per pair as in
 * VXC_vv10nlc: Q = T (W0_i/g + W0p_j/gp + (W0_i + W0p_j)/gt) = RpW_j D^2 (W0_i gp gt + W0p_j g gt + (W0_i + W0p_j) g gp).
 */
void VXC_vv10nlc_grad(double *Fvec, double *vvcoords, double *coords,
                      double *W0p, double *W0, double *K, double *Kp, double *RpW,
                      int vvngrids, int ngrids)
{
        VV10Points q = vv10_points(vvcoords, W0p, Kp, RpW, vvngrids, VV10_LANES);
        double *restrict xj = q.x;
        double *restrict yj = q.y;
        double *restrict zj = q.z;
        double *restrict w0j = q.w0;
        double *restrict kj = q.k;
        double *restrict rwj = q.rw;
        const int nj = q.n;
#pragma omp parallel for schedule(static)
        for (int i = 0; i < ngrids; i++) {
                const double xi = coords[i*3+0];
                const double yi = coords[i*3+1];
                const double zi = coords[i*3+2];
                const double w0i = W0[i];
                const double ki = K[i];
                double fx[VV10_LANES] = {0};
                double fy[VV10_LANES] = {0};
                double fz[VV10_LANES] = {0};
                for (int j0 = 0; j0 < nj; j0 += VV10_LANES) {
#pragma GCC ivdep
                        for (int l = 0; l < VV10_LANES; l++) {
                                int j = j0 + l;
                                double dx = xj[j] - xi;
                                double dy = yj[j] - yi;
                                double dz = zj[j] - zi;
                                double r2 = dx*dx + dy*dy + dz*dz;
                                double gp = r2 * w0j[j] + kj[j];
                                double g = r2 * w0i + ki;
                                double gt = g + gp;
                                double d = 1. / (g * gp * gt);
                                double q = rwj[j] * d * d * (w0i * gp * gt + w0j[j] * g * gt + (w0i + w0j[j]) * g * gp);
                                fx[l] += q * dx;
                                fy[l] += q * dy;
                                fz[l] += q * dz;
                        }
                }
                double FX = 0, FY = 0, FZ = 0;
                for (int l = 0; l < VV10_LANES; l++) {
                        FX += fx[l];
                        FY += fy[l];
                        FZ += fz[l];
                }
                Fvec[i*3+0] = FX * -3;
                Fvec[i*3+1] = FY * -3;
                Fvec[i*3+2] = FZ * -3;
        }
        free(q.x);
}

void VXC_vv10nlc_hessian_eval_UWABCE(double* __restrict__ U, double* __restrict__ W, double* __restrict__ A, double* __restrict__ B, double* __restrict__ C, double* __restrict__ E,
                                     const double* __restrict__ grid_coord, const double* __restrict__ grid_weight,
                                     const double* __restrict__ rho, const double* __restrict__ omega, const double* __restrict__ kappa,
                                     const int ngrids)
{
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < ngrids; i++) {
        const double omega_i = omega[i];
        const double kappa_i = kappa[i];
        const double3 r_i = { grid_coord[i * 3 + 0], grid_coord[i * 3 + 1], grid_coord[i * 3 + 2] };

        double U_i = 0;
        double W_i = 0;
        double A_i = 0;
        double B_i = 0;
        double C_i = 0;
        double E_i = 0;

        for (int j = 0; j < ngrids; j++) {
            const double omega_j = omega[j];
            const double kappa_j = kappa[j];
            const double3 r_j = { grid_coord[j * 3 + 0], grid_coord[j * 3 + 1], grid_coord[j * 3 + 2] };
            const double weight_j = grid_weight[j];
            const double rho_j = rho[j];

            const double r_ij2 = (r_i.x - r_j.x) * (r_i.x - r_j.x) + (r_i.y - r_j.y) * (r_i.y - r_j.y) + (r_i.z - r_j.z) * (r_i.z - r_j.z);
            const double g_ij = omega_i * r_ij2 + kappa_i;
            const double g_ji = omega_j * r_ij2 + kappa_j;
            const double g_ij_1 = 1 / g_ij;
            const double g_sum_1 = 1 / (g_ij + g_ji);
            const double Phi_ij = -1.5 / g_ji * g_ij_1 * g_sum_1;

            const double E_ij = weight_j * rho_j * Phi_ij;
            const double U_ij = E_ij * (g_sum_1 + g_ij_1);
            const double W_ij = U_ij * r_ij2;
            const double A_ij = E_ij * (g_sum_1 * g_sum_1 + g_sum_1 * g_ij_1 + g_ij_1 * g_ij_1);
            const double B_ij = A_ij * r_ij2;
            const double C_ij = B_ij * r_ij2;

            U_i += U_ij;
            W_i += W_ij;
            A_i += A_ij;
            B_i += B_ij;
            C_i += C_ij;
            E_i += E_ij;
        }

        U[i] = -U_i;
        W[i] = -W_i;
        A[i] = 2 * A_i;
        B[i] = 2 * B_i;
        C[i] = 2 * C_i;
        E[i] = E_i;
    }
}

void VXC_vv10nlc_hessian_eval_omega_derivative(double* __restrict__ domega_drho, double* __restrict__ domega_dgamma,
                                               double* __restrict__ d2omega_drho2, double* __restrict__ d2omega_dgamma2, double* __restrict__ d2omega_drho_dgamma,
                                               const double* __restrict__ rho, const double* __restrict__ gamma, const double C_factor,
                                               const int ngrids)
{
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < ngrids; i++) {
        const double rho_i = rho[i];
        const double gamma_i = gamma[i];

        const double rho_1 = 1 / rho_i;
        const double rho_2 = rho_1 * rho_1;
        const double rho_3 = rho_1 * rho_2;
        const double rho_4 = rho_2 * rho_2;
        const double rho_5 = rho_1 * rho_4;
        const double gamma2 = gamma_i * gamma_i;
        const double four_pi_over_three = 4.0 / 3.0 * M_PI;
        const double omega2 = C_factor * gamma2 * rho_4 + four_pi_over_three * rho_i;
        const double omega = sqrt(omega2);
        const double omega_1 = 1 / omega;

        domega_drho[i] = 0.5 * (four_pi_over_three - 4 * C_factor * gamma2 * rho_5) * omega_1;
        domega_dgamma[i] = C_factor * gamma_i * rho_4 * omega_1;

        const double omega_3 = omega_1 / omega2;
        d2omega_drho2[i] = (-0.25 * four_pi_over_three * four_pi_over_three
                            + 12 * four_pi_over_three * C_factor * gamma2 * rho_5
                            + 6 * C_factor * C_factor * gamma2 * gamma2 * rho_5 * rho_5) * omega_3;
        d2omega_dgamma2[i] = four_pi_over_three * C_factor * rho_3 * omega_3;
        d2omega_drho_dgamma[i] = -C_factor * gamma_i * (4.5 * four_pi_over_three * rho_4
                                                        + 2 * C_factor * gamma2 * rho_4 * rho_5) * omega_3;
    }
}

/* The pair sums of eval_EUW_with_weight1 evaluate each ordered pair of grid points once, in blocks of
 * VV10_BI x VV10_BJ points, and apply a block to all the weight derivatives of the call in dgemm. Each thread owns
 * VV10_BI rows of the output. */
#define VV10_BI 128
#define VV10_BJ 256

/* The progress of the pair kernel in flight (eval_f_t, eval_f_t_one, eval_pair_motion, eval_EUW_with_weight1,
 * grid_response_sorted), for a caller's other thread: the work done and all of it, in points i or in the blocks
 * and pairs of blocks of VV10_ROUND_ROBIN (0, 0 before the first call). */
static volatile int _vv10_hess_done = 0;
static volatile int _vv10_hess_total = 0;

void VXC_vv10nlc_hessian_progress(int *done_total)
{
    done_total[0] = _vv10_hess_done;
    done_total[1] = _vv10_hess_total;
}

/* VXC_vv10nlc_hessian_eval_f_t for one trial density (the calls of the TDDFT gradients' VV10 terms), each pair once.
 * With g_ij = omega_i r_ij^2 + kappa_i, g_t = g_ij + g_ji and Phi_ij = -1.5 / (g_ij g_ji g_t), the pair kernels of
 * that function give
 *     f_rho_t,i   = X0_i + rho_i (domega_drho_i X2_i + dkappa_drho_i X1_i) + the local terms,
 *     f_gamma_t,i = rho_i domega_dgamma_i X2_i + the local terms,
 *     X0_i = sum_j Phi_ij (a_j - (r_ij^2 b_j + c_j) (1/g_ji + 1/g_t)),
 *     X1_i = sum_j Phi_ij (-a_j (1/g_ij + 1/g_t) + 2 (r_ij^2 b_j + c_j) (1/g_t^2 + 1/(g_ij g_ji))),
 *     X2_i = sum_j r_ij^2 Phi_ij (...the same...),
 * a_j = w_j rho_t,j, b_j = w_j rho_j (domega_drho_j rho_t,j + domega_dgamma_j gamma_t,j) and
 * c_j = w_j rho_j dkappa_drho_j rho_t,j. S = rho X0 (if not NULL) is the change of rho_i E_i (E of
 * VXC_vv10nlc_hessian_eval_UWABCE) with the trial density at the other point of each pair alone, which the grid
 * response of the TDDFT gradients takes. One point set, each pair once with one division (d = 1/(g_ij g_ji g_t)
 * gives all the inverses), in the blocks and round-robin rounds of VXC_vv10nlc_sym (the sums in the same order
 * for any number of threads). */
typedef struct {
        double *x, *y, *z, *om, *ka, *a, *b, *c;
        int n;  // padded length
} VV10TrialPoints;

static VV10TrialPoints vv10_trial_points(const double *coords, const double *omega, const double *kappa,
                                         const double *a, const double *b, const double *c, int n)
{
        VV10TrialPoints p;
        int npad = (n + VV10_BLK - 1) / VV10_BLK * VV10_BLK;
        double *buf = malloc(sizeof(double) * npad * 8 + 1);
        int i;
        p.n = npad;
        p.x = buf;
        p.y = p.x + npad;
        p.z = p.y + npad;
        p.om = p.z + npad;
        p.ka = p.om + npad;
        p.a = p.ka + npad;
        p.b = p.a + npad;
        p.c = p.b + npad;
        for (i = 0; i < n; i++) {
                p.x[i] = coords[i*3+0];
                p.y[i] = coords[i*3+1];
                p.z[i] = coords[i*3+2];
                p.om[i] = omega[i];
                p.ka[i] = kappa[i];
                p.a[i] = a[i];
                p.b[i] = b[i];
                p.c[i] = c[i];
        }
        for (; i < npad; i++) {
                p.x[i] = 0;
                p.y[i] = 0;
                p.z[i] = 0;
                p.om[i] = 0;
                p.ka[i] = 1;
                p.a[i] = 0;
                p.b[i] = 0;
                p.c[i] = 0;
        }
        return p;
}

/* the pairs of blocks A and B (A != B), each once: block A gets the sums over j in B and block B those over i
 * in A (as vv10_tile); X0, X1, X2 without the factor -1.5 of Phi */
static void vv10_f_t_tile(VV10TrialPoints *p, double *restrict x0, double *restrict x1, double *restrict x2,
                          int A, int B)
{
        const int ia = A * VV10_BLK;
        const int jb = B * VV10_BLK;
        double *restrict xb = p->x + jb;
        double *restrict yb = p->y + jb;
        double *restrict zb = p->z + jb;
        double *restrict omb = p->om + jb;
        double *restrict kab = p->ka + jb;
        double *restrict ab = p->a + jb;
        double *restrict bb = p->b + jb;
        double *restrict cb = p->c + jb;
        double *restrict x0b = x0 + jb;
        double *restrict x1b = x1 + jb;
        double *restrict x2b = x2 + jb;
        for (int i = ia; i < ia + VV10_BLK; i++) {
                const double xi = p->x[i];
                const double yi = p->y[i];
                const double zi = p->z[i];
                const double omi = p->om[i];
                const double kai = p->ka[i];
                const double ai = p->a[i];
                const double bi = p->b[i];
                const double ci = p->c[i];
                double s0[VV10_LANES] = {0};
                double s1[VV10_LANES] = {0};
                double s2[VV10_LANES] = {0};
                for (int j0 = 0; j0 < VV10_BLK; j0 += VV10_LANES) {
#pragma GCC ivdep
                        for (int l = 0; l < VV10_LANES; l++) {
                                int j = j0 + l;
                                double dx = xb[j] - xi;
                                double dy = yb[j] - yi;
                                double dz = zb[j] - zi;
                                double r2 = dx*dx + dy*dy + dz*dz;
                                double gi = r2 * omi + kai;
                                double gj = r2 * omb[j] + kab[j];
                                double gt = gi + gj;
                                double g2 = gi * gj;
                                double d = 1. / (g2 * gt);
                                double dd = d * d;
                                double f1 = g2 + gi * gt;  // (1/g_ji + 1/g_t) / d
                                double f2 = g2 + gj * gt;  // (1/g_ij + 1/g_t) / d
                                double e = 2 * dd * d * g2 * (g2 + gt * gt);
                                double dgj = r2 * bb[j] + cb[j];
                                double dgi = r2 * bi + ci;
                                double yi_ = dgj * e - ab[j] * dd * f2;
                                double yj_ = dgi * e - ai * dd * f1;
                                s0[l] += ab[j] * d - dgj * dd * f1;
                                s1[l] += yi_;
                                s2[l] += yi_ * r2;
                                x0b[j] += ai * d - dgi * dd * f2;
                                x1b[j] += yj_;
                                x2b[j] += yj_ * r2;
                        }
                }
                double S0 = 0, S1 = 0, S2 = 0;
                for (int l = 0; l < VV10_LANES; l++) {
                        S0 += s0[l];
                        S1 += s1[l];
                        S2 += s2[l];
                }
                x0[i] += S0;
                x1[i] += S1;
                x2[i] += S2;
        }
}

/* the pairs within block A, as ordered pairs (the point itself included) */
static void vv10_f_t_diag(VV10TrialPoints *p, double *x0, double *x1, double *x2, int A)
{
        const int i0 = A * VV10_BLK;
        double *restrict xb = p->x + i0;
        double *restrict yb = p->y + i0;
        double *restrict zb = p->z + i0;
        double *restrict omb = p->om + i0;
        double *restrict kab = p->ka + i0;
        double *restrict ab = p->a + i0;
        double *restrict bb = p->b + i0;
        double *restrict cb = p->c + i0;
        for (int i = i0; i < i0 + VV10_BLK; i++) {
                const double xi = p->x[i];
                const double yi = p->y[i];
                const double zi = p->z[i];
                const double omi = p->om[i];
                const double kai = p->ka[i];
                double s0[VV10_LANES] = {0};
                double s1[VV10_LANES] = {0};
                double s2[VV10_LANES] = {0};
                for (int j0 = 0; j0 < VV10_BLK; j0 += VV10_LANES) {
#pragma GCC ivdep
                        for (int l = 0; l < VV10_LANES; l++) {
                                int j = j0 + l;
                                double dx = xb[j] - xi;
                                double dy = yb[j] - yi;
                                double dz = zb[j] - zi;
                                double r2 = dx*dx + dy*dy + dz*dz;
                                double gi = r2 * omi + kai;
                                double gj = r2 * omb[j] + kab[j];
                                double gt = gi + gj;
                                double g2 = gi * gj;
                                double d = 1. / (g2 * gt);
                                double dd = d * d;
                                double e = 2 * dd * d * g2 * (g2 + gt * gt);
                                double dgj = r2 * bb[j] + cb[j];
                                double yi_ = dgj * e - ab[j] * dd * (g2 + gj * gt);
                                s0[l] += ab[j] * d - dgj * dd * (g2 + gi * gt);
                                s1[l] += yi_;
                                s2[l] += yi_ * r2;
                        }
                }
                double S0 = 0, S1 = 0, S2 = 0;
                for (int l = 0; l < VV10_LANES; l++) {
                        S0 += s0[l];
                        S1 += s1[l];
                        S2 += s2[l];
                }
                x0[i] += S0;
                x1[i] += S1;
                x2[i] += S2;
        }
}

/* the diagonal blocks, then the pairs of blocks in the rounds of a round-robin tournament (as VXC_vv10nlc_sym),
 * counted in the progress counter; tile(p, out, A, B) and diag(p, out, A) add to the sums of their blocks */
#define VV10_ROUND_ROBIN(nb, DIAG, TILE) \
{ \
        const int m_ = (nb) + ((nb) & 1);  /* with a dummy block for odd nb */ \
        _vv10_hess_done = 0; \
        _vv10_hess_total = (nb) + (nb) * ((nb) - 1) / 2; \
_Pragma("omp parallel") \
{ \
_Pragma("omp for schedule(static)") \
        for (int A = 0; A < (nb); A++) { \
                DIAG; \
_Pragma("omp atomic") \
                _vv10_hess_done += 1; \
        } \
        for (int r = 0; r < m_ - 1; r++) { \
_Pragma("omp for schedule(static)") \
                for (int k = 0; k < m_ / 2; k++) { \
                        int A, B; \
                        if (k == 0) { \
                                A = m_ - 1; \
                                B = r; \
                        } else { \
                                A = (r + k) % (m_ - 1); \
                                B = (r - k + m_ - 1) % (m_ - 1); \
                        } \
                        if (A < (nb) && B < (nb)) { \
                                TILE; \
_Pragma("omp atomic") \
                                _vv10_hess_done += 1; \
                        } \
                } \
        } \
} \
}

void VXC_vv10nlc_hessian_eval_f_t_one(double *f_rho_t, double *f_gamma_t, double *S,
                                      const double *grid_coord, const double *grid_weight,
                                      const double *rho, const double *omega, const double *kappa,
                                      const double *U, const double *W, const double *A_, const double *B_,
                                      const double *C_, const double *domega_drho, const double *domega_dgamma,
                                      const double *dkappa_drho, const double *d2omega_drho2,
                                      const double *d2omega_dgamma2, const double *d2omega_drho_dgamma,
                                      const double *d2kappa_drho2, const double *rho_t, const double *gamma_t,
                                      int ngrids)
{
        if (ngrids <= 0) {
                return;
        }
        double *abc = malloc(sizeof(double) * ngrids * 3 + 1);
        double *a = abc;
        double *b = a + ngrids;
        double *c = b + ngrids;
        for (int i = 0; i < ngrids; i++) {
                const double w_rho = grid_weight[i] * rho[i];
                a[i] = grid_weight[i] * rho_t[i];
                b[i] = w_rho * (domega_drho[i] * rho_t[i] + domega_dgamma[i] * gamma_t[i]);
                c[i] = w_rho * dkappa_drho[i] * rho_t[i];
        }
        VV10TrialPoints p = vv10_trial_points(grid_coord, omega, kappa, a, b, c, ngrids);
        free(abc);
        const int nb = p.n / VV10_BLK;
        double *x0 = calloc(p.n * 3 + 1, sizeof(double));
        double *x1 = x0 + p.n;
        double *x2 = x1 + p.n;
        VV10_ROUND_ROBIN(nb, vv10_f_t_diag(&p, x0, x1, x2, A), vv10_f_t_tile(&p, x0, x1, x2, A, B));
#pragma omp parallel for schedule(static)
        for (int i = 0; i < ngrids; i++) {
                const double X0 = -1.5 * x0[i];
                const double X1 = -1.5 * x1[i];
                const double X2 = -1.5 * x2[i];
                const double rho_i = rho[i];
                const double U_i = U[i];
                const double W_i = W[i];
                const double A_i = A_[i];
                const double B_i = B_[i];
                const double C_i = C_[i];
                const double domega_drho_i = domega_drho[i];
                const double domega_dgamma_i = domega_dgamma[i];
                const double dkappa_drho_i = dkappa_drho[i];
                // the local terms, as VXC_vv10nlc_hessian_eval_f_t
                const double f_rho_rho_ii = 2 * domega_drho_i * W_i + 2 * dkappa_drho_i * U_i
                                            + rho_i * (d2omega_drho2[i] * W_i + d2kappa_drho2[i] * U_i
                                                       + dkappa_drho_i * dkappa_drho_i * A_i
                                                       + domega_drho_i * domega_drho_i * C_i
                                                       + 2 * domega_drho_i * dkappa_drho_i * B_i);
                const double f_gamma_rho_ii = domega_dgamma_i * W_i
                                              + rho_i * (d2omega_drho_dgamma[i] * W_i
                                                         + domega_dgamma_i * (dkappa_drho_i * B_i + domega_drho_i * C_i));
                const double f_gamma_gamma_ii = rho_i * (d2omega_dgamma2[i] * W_i + domega_dgamma_i * domega_dgamma_i * C_i);
                f_rho_t[i] = X0 + rho_i * (domega_drho_i * X2 + dkappa_drho_i * X1)
                             + f_rho_rho_ii * rho_t[i] + f_gamma_rho_ii * gamma_t[i];
                f_gamma_t[i] = rho_i * domega_dgamma_i * X2 + f_gamma_rho_ii * rho_t[i] + f_gamma_gamma_ii * gamma_t[i];
                if (S != NULL) {
                        S[i] = rho_i * X0;
                }
        }
        free(x0);
        free(p.x);
}

/* f_rho_t[t,i] = sum_j w_j (f_rho_rho_ij rho_t[t,j] + f_rho_gamma_ij gamma_t[t,j]) + the local terms at i, and
 * f_gamma_t[t,i] alike (Liang, Feng, Liu, Head-Gordon, JCP 158, 204109 (2023)), for the ntrial trial densities
 * rho_t, gamma_t [ntrial,ngrids], each pair once. The pair kernels are -1.5 times (the factor of Phi)
 *     M_rr,ij = s_i (s_j e - h2) - s_j h1 + d,    M_rg,ij = t_j (s_i e - h1),
 *     M_gr,ij = t_i (s_j e - h2),                 M_gg,ij = t_i t_j e
 * (f_rho_rho_ij = -1.5 M_rr,ij, f_rho_gamma_ij = -1.5 M_rg,ij, f_gamma_rho_ij = -1.5 M_gr,ij, ...), with
 * g_ij = omega_i r_ij^2 + kappa_i, g_t = g_ij + g_ji, s = rho (r_ij^2 domega_drho + dkappa_drho),
 * t = rho domega_dgamma r_ij^2, d = 1/(g_ij g_ji g_t), h1 = d^2 (g_ij g_ji + g_ij g_t) = d (1/g_ji + 1/g_t),
 * h2 = d^2 (g_ij g_ji + g_ji g_t) = d (1/g_ij + 1/g_t) and e = 2 d^3 g_ij g_ji (g_ij g_ji + g_t^2)
 * = d (2/g_t^2 + 2/(g_ij g_ji)): one division per pair. They are symmetric, M_rr,ji = M_rr,ij and
 * M_rg,ji = M_gr,ij, so a pair of blocks A, B gives one matrix of the points of A by those of B,
 * M [2 VV10_BLK, 2 VV10_BLK] (rows: f_rho, then f_gamma, at i in A; columns: w rho_t, then w gamma_t, at j in B),
 * and the trial densities of both blocks go through it in dgemm, those of B to the sums of A and through its
 * transpose those of A to the sums of B: 8 multiply-adds per pair and trial density. The blocks and the
 * round-robin rounds of VXC_vv10nlc_sym (the sums in the same order for any number of threads); one trial density
 * goes to VXC_vv10nlc_hessian_eval_f_t_one. With single != 0 the products are sgemm's on the kernels and the
 * weighted trial densities rounded to single precision, each added to the sums in double precision (see
 * vv10_f_t_many_tile): a relative error of about 1e-7 of the sum of each pair of blocks, random in sign. */
#define VV10_LDM        (2 * VV10_BLK)

static void vv10_f_t_matrix(VV10TrialPoints *p, double *restrict M, int A, int B)
{
        const int ia = A * VV10_BLK;
        const int jb = B * VV10_BLK;
        double *restrict xa = p->x + ia;
        double *restrict ya = p->y + ia;
        double *restrict za = p->z + ia;
        double *restrict oma = p->om + ia;
        double *restrict kaa = p->ka + ia;
        double *restrict pa = p->a + ia;  // rho domega_drho
        double *restrict qa = p->b + ia;  // rho dkappa_drho
        double *restrict ua = p->c + ia;  // rho domega_dgamma
        for (int jj = 0; jj < VV10_BLK; jj++) {
                const int j = jb + jj;
                const double xj = p->x[j];
                const double yj = p->y[j];
                const double zj = p->z[j];
                const double omj = p->om[j];
                const double kaj = p->ka[j];
                const double pj = p->a[j];
                const double qj = p->b[j];
                const double uj = p->c[j];
                double *restrict mrr = M + (size_t)jj * VV10_LDM;
                double *restrict mgr = mrr + VV10_BLK;
                double *restrict mrg = M + (size_t)(VV10_BLK + jj) * VV10_LDM;
                double *restrict mgg = mrg + VV10_BLK;
#pragma GCC ivdep
                for (int ii = 0; ii < VV10_BLK; ii++) {
                        double dx = xa[ii] - xj;
                        double dy = ya[ii] - yj;
                        double dz = za[ii] - zj;
                        double r2 = dx*dx + dy*dy + dz*dz;
                        double gi = r2 * oma[ii] + kaa[ii];
                        double gj = r2 * omj + kaj;
                        double gt = gi + gj;
                        double g2 = gi * gj;
                        double d = 1. / (g2 * gt);
                        double dd = d * d;
                        double h1 = dd * (g2 + gi * gt);
                        double h2 = dd * (g2 + gj * gt);
                        double e = 2 * dd * d * g2 * (g2 + gt * gt);
                        double si = r2 * pa[ii] + qa[ii];
                        double sj = r2 * pj + qj;
                        double ti = r2 * ua[ii];
                        double tj = r2 * uj;
                        double u2 = sj * e - h2;
                        double u1 = si * e - h1;
                        mrr[ii] = si * u2 - sj * h1 + d;
                        mgr[ii] = ti * u2;
                        mrg[ii] = tj * u1;
                        mgg[ii] = ti * tj * e;
                }
        }
}

/* the weighted trial densities of block A in the columns of Wt [nt, VV10_LDM]: w rho_t, then w gamma_t, of its
 * points (0 beyond ngrids) */
static void vv10_f_t_weighted(double *restrict Wt, const double *rho_t, const double *gamma_t,
                              const double *weight, int A, int ngrids, int nt)
{
        const int i0 = A * VV10_BLK;
        const int n = MIN(VV10_BLK, ngrids - i0);
        for (int t = 0; t < nt; t++) {
                const double *rt = rho_t + (size_t)t * ngrids + i0;
                const double *gt = gamma_t + (size_t)t * ngrids + i0;
                double *restrict w0 = Wt + (size_t)t * VV10_LDM;
                double *restrict w1 = w0 + VV10_BLK;
                int ii;
                for (ii = 0; ii < n; ii++) {
                        w0[ii] = weight[i0 + ii] * rt[ii];
                        w1[ii] = weight[i0 + ii] * gt[ii];
                }
                for (; ii < VV10_BLK; ii++) {
                        w0[ii] = 0;
                        w1[ii] = 0;
                }
        }
}

/* C [VV10_BLK,nt] = op(M) W in single precision, added to f [nt,ngrids] in double precision (m rows) */
void sgemm_(const char*, const char*, const int*, const int*, const int*, const float*, const float*, const int*,
            const float*, const int*, const float*, float*, const int*);

static void vv10_f_t_sgemm(const char trans, int m, int nt, const float *M, const float *W, float *C,
                           double *f, int ngrids)
{
        const char TRANS_N = 'N';
        const float S1 = 1;
        const float S0 = 0;
        const int ldm = VV10_LDM;
        const int ldc = VV10_BLK;
        sgemm_(&trans, &TRANS_N, &m, &nt, &ldm, &S1, M, &ldm, W, &ldm, &S0, C, &ldc);
        for (int t = 0; t < nt; t++) {
                double *restrict ft = f + (size_t)t * ngrids;
                const float *restrict ct = C + (size_t)t * VV10_BLK;
                for (int i = 0; i < m; i++) {
                        ft[i] += ct[i];
                }
        }
}

/* x rounded to single precision; not 0 if a value is beyond VV10_SINGLE_MAX in size (or not a number): products
 * of 2 VV10_BLK such values would leave the range of single precision, so the caller then takes the products in
 * double precision. What rounds to 0 or loses digits below that range (1e-38) is, times a value within
 * VV10_SINGLE_MAX, below 1e-20. */
#define VV10_SINGLE_MAX 1e17

static int vv10_to_single(float *restrict out, const double *restrict x, size_t n)
{
        int beyond = 0;
        for (size_t i = 0; i < n; i++) {
                out[i] = (float)x[i];
                beyond |= !(fabs(x[i]) < VV10_SINGLE_MAX);
        }
        return beyond;
}

/* the pairs of blocks A and B (A != B), each once: the sums of A over the trial densities of B through M, those
 * of B over the trial densities of A through its transpose; buf: M, then the weighted trial densities of A and B.
 * With sbuf (not NULL; M, the weighted trial densities of A and B, and VV10_BLK nt more), the products are made
 * in single precision: M, computed in double precision, and the weighted trial densities are rounded to single,
 * and each product, the sums of one block over the 2 VV10_BLK columns of the other, is added to f_rho_t and
 * f_gamma_t in double precision. A pair of blocks with a value beyond VV10_SINGLE_MAX stays in double precision. */
static void vv10_f_t_many_tile(VV10TrialPoints *p, double *buf, float *sbuf, double *f_rho_t, double *f_gamma_t,
                               const double *rho_t, const double *gamma_t, const double *weight,
                               int ngrids, int nt, int A, int B)
{
        const char TRANS_N = 'N';
        const char TRANS_T = 'T';
        const double D1 = 1;
        const int ldm = VV10_LDM;
        const int ma = MIN(VV10_BLK, ngrids - A * VV10_BLK);
        const int mb = MIN(VV10_BLK, ngrids - B * VV10_BLK);
        double *M = buf;
        double *WA = M + (size_t)VV10_LDM * VV10_LDM;
        double *WB = WA + (size_t)VV10_LDM * nt;
        vv10_f_t_matrix(p, M, A, B);
        vv10_f_t_weighted(WA, rho_t, gamma_t, weight, A, ngrids, nt);
        vv10_f_t_weighted(WB, rho_t, gamma_t, weight, B, ngrids, nt);
        if (sbuf != NULL) {
                float *Ms = sbuf;
                float *WAs = Ms + (size_t)VV10_LDM * VV10_LDM;
                float *WBs = WAs + (size_t)VV10_LDM * nt;
                float *Cs = WBs + (size_t)VV10_LDM * nt;
                int beyond = vv10_to_single(Ms, M, (size_t)VV10_LDM * VV10_LDM);
                beyond |= vv10_to_single(WAs, WA, (size_t)VV10_LDM * nt);
                beyond |= vv10_to_single(WBs, WB, (size_t)VV10_LDM * nt);
                if (!beyond) {
                        vv10_f_t_sgemm(TRANS_N, ma, nt, Ms, WBs, Cs, f_rho_t + A * VV10_BLK, ngrids);
                        vv10_f_t_sgemm(TRANS_N, ma, nt, Ms + VV10_BLK, WBs, Cs, f_gamma_t + A * VV10_BLK, ngrids);
                        vv10_f_t_sgemm(TRANS_T, mb, nt, Ms, WAs, Cs, f_rho_t + B * VV10_BLK, ngrids);
                        vv10_f_t_sgemm(TRANS_T, mb, nt, Ms + (size_t)VV10_BLK * VV10_LDM, WAs, Cs,
                                       f_gamma_t + B * VV10_BLK, ngrids);
                        return;
                }
        }
        dgemm_(&TRANS_N, &TRANS_N, &ma, &nt, &ldm, &D1, M, &ldm, WB, &ldm,
               &D1, f_rho_t + A * VV10_BLK, &ngrids);
        dgemm_(&TRANS_N, &TRANS_N, &ma, &nt, &ldm, &D1, M + VV10_BLK, &ldm, WB, &ldm,
               &D1, f_gamma_t + A * VV10_BLK, &ngrids);
        dgemm_(&TRANS_T, &TRANS_N, &mb, &nt, &ldm, &D1, M, &ldm, WA, &ldm,
               &D1, f_rho_t + B * VV10_BLK, &ngrids);
        dgemm_(&TRANS_T, &TRANS_N, &mb, &nt, &ldm, &D1, M + (size_t)VV10_BLK * VV10_LDM, &ldm, WA, &ldm,
               &D1, f_gamma_t + B * VV10_BLK, &ngrids);
}

/* the pairs within block A, as ordered pairs (the point itself included) */
static void vv10_f_t_many_diag(VV10TrialPoints *p, double *buf, float *sbuf, double *f_rho_t, double *f_gamma_t,
                               const double *rho_t, const double *gamma_t, const double *weight,
                               int ngrids, int nt, int A)
{
        const char TRANS_N = 'N';
        const double D1 = 1;
        const int ldm = VV10_LDM;
        const int ma = MIN(VV10_BLK, ngrids - A * VV10_BLK);
        double *M = buf;
        double *WA = M + (size_t)VV10_LDM * VV10_LDM;
        vv10_f_t_matrix(p, M, A, A);
        vv10_f_t_weighted(WA, rho_t, gamma_t, weight, A, ngrids, nt);
        if (sbuf != NULL) {
                float *Ms = sbuf;
                float *WAs = Ms + (size_t)VV10_LDM * VV10_LDM;
                float *Cs = WAs + (size_t)VV10_LDM * nt * 2;
                int beyond = vv10_to_single(Ms, M, (size_t)VV10_LDM * VV10_LDM);
                beyond |= vv10_to_single(WAs, WA, (size_t)VV10_LDM * nt);
                if (!beyond) {
                        vv10_f_t_sgemm(TRANS_N, ma, nt, Ms, WAs, Cs, f_rho_t + A * VV10_BLK, ngrids);
                        vv10_f_t_sgemm(TRANS_N, ma, nt, Ms + VV10_BLK, WAs, Cs, f_gamma_t + A * VV10_BLK, ngrids);
                        return;
                }
        }
        dgemm_(&TRANS_N, &TRANS_N, &ma, &nt, &ldm, &D1, M, &ldm, WA, &ldm,
               &D1, f_rho_t + A * VV10_BLK, &ngrids);
        dgemm_(&TRANS_N, &TRANS_N, &ma, &nt, &ldm, &D1, M + VV10_BLK, &ldm, WA, &ldm,
               &D1, f_gamma_t + A * VV10_BLK, &ngrids);
}

void VXC_vv10nlc_hessian_eval_f_t(double *f_rho_t, double *f_gamma_t,
                                  const double *grid_coord, const double *grid_weight,
                                  const double *rho, const double *omega, const double *kappa,
                                  const double *U, const double *W, const double *A_, const double *B_,
                                  const double *C_, const double *domega_drho, const double *domega_dgamma,
                                  const double *dkappa_drho, const double *d2omega_drho2,
                                  const double *d2omega_dgamma2, const double *d2omega_drho_dgamma,
                                  const double *d2kappa_drho2, const double *rho_t, const double *gamma_t,
                                  int ngrids, int ntrial, int single)
{
        if (ngrids <= 0 || ntrial <= 0) {
                return;
        }
        if (ntrial == 1) {
                VXC_vv10nlc_hessian_eval_f_t_one(f_rho_t, f_gamma_t, NULL, grid_coord, grid_weight, rho, omega,
                                                 kappa, U, W, A_, B_, C_, domega_drho, domega_dgamma,
                                                 dkappa_drho, d2omega_drho2, d2omega_dgamma2,
                                                 d2omega_drho_dgamma, d2kappa_drho2, rho_t, gamma_t, ngrids);
                return;
        }
        const int nt = ntrial;
        double *pqu = malloc(sizeof(double) * ngrids * 3 + 1);
        double *pp = pqu;
        double *qq = pp + ngrids;
        double *uu = qq + ngrids;
        for (int i = 0; i < ngrids; i++) {
                pp[i] = rho[i] * domega_drho[i];
                qq[i] = rho[i] * dkappa_drho[i];
                uu[i] = rho[i] * domega_dgamma[i];
        }
        VV10TrialPoints p = vv10_trial_points(grid_coord, omega, kappa, pp, qq, uu, ngrids);
        free(pqu);
        const int nb = p.n / VV10_BLK;
#pragma omp parallel for schedule(static)
        for (int t = 0; t < nt; t++) {
                for (int i = 0; i < ngrids; i++) {
                        f_rho_t[(size_t)t * ngrids + i] = 0;
                        f_gamma_t[(size_t)t * ngrids + i] = 0;
                }
        }
        const size_t bufsize = (size_t)VV10_LDM * VV10_LDM + (size_t)VV10_LDM * nt * 2;
        double *bufs = malloc(sizeof(double) * bufsize * omp_get_max_threads());
        // single: the products of the pair kernels with the trial densities in single precision
        const size_t sbufsize = bufsize + (size_t)VV10_BLK * nt;
        float *sbufs = single ? malloc(sizeof(float) * sbufsize * omp_get_max_threads()) : NULL;
        VV10_ROUND_ROBIN(nb,
                vv10_f_t_many_diag(&p, bufs + bufsize * omp_get_thread_num(),
                                   single ? sbufs + sbufsize * omp_get_thread_num() : NULL, f_rho_t, f_gamma_t,
                                   rho_t, gamma_t, grid_weight, ngrids, nt, A),
                vv10_f_t_many_tile(&p, bufs + bufsize * omp_get_thread_num(),
                                   single ? sbufs + sbufsize * omp_get_thread_num() : NULL, f_rho_t, f_gamma_t,
                                   rho_t, gamma_t, grid_weight, ngrids, nt, A, B));
        free(bufs);
        if (sbufs != NULL) {
                free(sbufs);
        }
        free(p.x);

        // the local terms, as VXC_vv10nlc_hessian_eval_f_t_one, and the factor -1.5 of Phi
        double *loc = malloc(sizeof(double) * ngrids * 3 + 1);
        double *l_rr = loc;
        double *l_gr = l_rr + ngrids;
        double *l_gg = l_gr + ngrids;
#pragma omp parallel for schedule(static)
        for (int i = 0; i < ngrids; i++) {
                const double rho_i = rho[i];
                const double U_i = U[i];
                const double W_i = W[i];
                const double domega_drho_i = domega_drho[i];
                const double domega_dgamma_i = domega_dgamma[i];
                const double dkappa_drho_i = dkappa_drho[i];
                l_rr[i] = 2 * domega_drho_i * W_i + 2 * dkappa_drho_i * U_i
                          + rho_i * (d2omega_drho2[i] * W_i + d2kappa_drho2[i] * U_i
                                     + dkappa_drho_i * dkappa_drho_i * A_[i]
                                     + domega_drho_i * domega_drho_i * C_[i]
                                     + 2 * domega_drho_i * dkappa_drho_i * B_[i]);
                l_gr[i] = domega_dgamma_i * W_i
                          + rho_i * (d2omega_drho_dgamma[i] * W_i
                                     + domega_dgamma_i * (dkappa_drho_i * B_[i] + domega_drho_i * C_[i]));
                l_gg[i] = rho_i * (d2omega_dgamma2[i] * W_i + domega_dgamma_i * domega_dgamma_i * C_[i]);
        }
#pragma omp parallel for schedule(static)
        for (int t = 0; t < nt; t++) {
                double *fr = f_rho_t + (size_t)t * ngrids;
                double *fg = f_gamma_t + (size_t)t * ngrids;
                const double *rt = rho_t + (size_t)t * ngrids;
                const double *gt = gamma_t + (size_t)t * ngrids;
                for (int i = 0; i < ngrids; i++) {
                        fr[i] = -1.5 * fr[i] + l_rr[i] * rt[i] + l_gr[i] * gt[i];
                        fg[i] = -1.5 * fg[i] + l_gr[i] * rt[i] + l_gg[i] * gt[i];
                }
        }
        free(loc);
}

/* The motion of the points in the pair sums of the grid response of the TDDFT gradients' VV10 terms, contracted
 * with their coefficients there: for each point p (on atom(p); padding and points without an atom have rw = 0
 * and an atom of their own, -1),
 *     V_p = sum_{q: atom(q) != atom(p)} K_pq (r_p - r_q),
 *     K_pq = -3 d^2 rw_p rw_q (-(al_p + al_q) o + d ((dk_p + r^2 dw_p) h_p + (dk_q + r^2 dw_q) h_q)
 *                              - (dw_p f_p + dw_q f_q)),
 * d = 1/(g_pq g_qp g_t), o = omega_p g_qp g_t + omega_q g_pq g_t + (omega_p + omega_q) g_pq g_qp (o d = dPhi/dr^2
 * over -Phi), f_p = g_pq g_qp + g_qp g_t (f_p d = 1/g_pq + 1/g_t), h_p = o f_p + omega_p (g_qp g_t)^2 +
 * (omega_p + omega_q) (g_pq g_qp)^2, so that sum_{p of atom B} V_p = sum_i (cE_i dE_i/dR_B + cU_i dU_i/dR_B +
 * cW_i dW_i/dR_B) for E, U, W of VXC_vv10nlc_hessian_eval_UWABCE and cE = rw al, cU = rw dk, cW = rw dw: the
 * motion of the other point of each pair and of the point itself (VXC_vv10nlc_hessian_grid_response_sorted
 * contracted with them), each pair once. V [3,ngrids]. */
typedef struct {
        double *x, *y, *z, *om, *ka, *rw, *al, *dk, *dw, *at;
        int n;  // padded length
} VV10MotionPoints;

static VV10MotionPoints vv10_motion_points(const double *coords, const double *omega, const double *kappa,
                                           const double *rw, const double *al, const double *dk,
                                           const double *dw, const int *atm_idx, int n)
{
        VV10MotionPoints p;
        int npad = (n + VV10_BLK - 1) / VV10_BLK * VV10_BLK;
        double *buf = malloc(sizeof(double) * npad * 10 + 1);
        int i;
        p.n = npad;
        p.x = buf;
        p.y = p.x + npad;
        p.z = p.y + npad;
        p.om = p.z + npad;
        p.ka = p.om + npad;
        p.rw = p.ka + npad;
        p.al = p.rw + npad;
        p.dk = p.al + npad;
        p.dw = p.dk + npad;
        p.at = p.dw + npad;
        for (i = 0; i < n; i++) {
                const int valid = atm_idx[i] >= 0;
                p.x[i] = coords[i*3+0];
                p.y[i] = coords[i*3+1];
                p.z[i] = coords[i*3+2];
                p.om[i] = omega[i];
                p.ka[i] = kappa[i];
                p.rw[i] = valid ? rw[i] : 0;
                p.al[i] = valid ? al[i] : 0;
                p.dk[i] = valid ? dk[i] : 0;
                p.dw[i] = valid ? dw[i] : 0;
                p.at[i] = valid ? atm_idx[i] : -1;
        }
        for (; i < npad; i++) {
                p.x[i] = 0;
                p.y[i] = 0;
                p.z[i] = 0;
                p.om[i] = 0;
                p.ka[i] = 1;
                p.rw[i] = 0;
                p.al[i] = 0;
                p.dk[i] = 0;
                p.dw[i] = 0;
                p.at[i] = -1;
        }
        return p;
}

/* d^2 times the bracket of K_pq for the pair of points i, j with r^2, the g's and d */
#define VV10_MOTION_BRACKET(kb) \
{ \
        double g2 = gi * gj; \
        double ugi = gi * gt; \
        double ugj = gj * gt; \
        double f_i = g2 + ugj; \
        double f_j = g2 + ugi; \
        double oi = omi * ugj; \
        double oj = omb[j] * ugi; \
        double os = (omi + omb[j]) * g2; \
        double o = oi + oj + os; \
        double t = os * g2; \
        double h_i = o * f_i + oi * ugj + t; \
        double h_j = o * f_j + oj * ugi + t; \
        double br = d * ((dki + r2 * dwi) * h_i + (dkb[j] + r2 * dwb[j]) * h_j) \
                    - (ali + alb[j]) * o - (dwi * f_i + dwb[j] * f_j); \
        /* the atoms as doubles: min(|atom_i - atom_j|, 1) is 0 for one atom and 1 for two (as a min, which */ \
        /* vectorizes where a test of equality does not) */ \
        double da = fabs(ati - atb[j]); \
        kb = d * d * br * (da < 1. ? da : 1.); \
}

/* the pairs of blocks A and B (A != B), each once; v without the factor -3 rw_p */
static void vv10_motion_tile(VV10MotionPoints *p, double *restrict vx, double *restrict vy, double *restrict vz,
                             int A, int B)
{
        const int ia = A * VV10_BLK;
        const int jb = B * VV10_BLK;
        double *restrict xb = p->x + jb;
        double *restrict yb = p->y + jb;
        double *restrict zb = p->z + jb;
        double *restrict omb = p->om + jb;
        double *restrict kab = p->ka + jb;
        double *restrict rwb = p->rw + jb;
        double *restrict alb = p->al + jb;
        double *restrict dkb = p->dk + jb;
        double *restrict dwb = p->dw + jb;
        double *restrict atb = p->at + jb;
        double *restrict vxb = vx + jb;
        double *restrict vyb = vy + jb;
        double *restrict vzb = vz + jb;
        for (int i = ia; i < ia + VV10_BLK; i++) {
                const double xi = p->x[i];
                const double yi = p->y[i];
                const double zi = p->z[i];
                const double omi = p->om[i];
                const double kai = p->ka[i];
                const double rwi = p->rw[i];
                const double ali = p->al[i];
                const double dki = p->dk[i];
                const double dwi = p->dw[i];
                const double ati = p->at[i];
                double sx[VV10_LANES] = {0};
                double sy[VV10_LANES] = {0};
                double sz[VV10_LANES] = {0};
                for (int j0 = 0; j0 < VV10_BLK; j0 += VV10_LANES) {
#pragma GCC ivdep
                        for (int l = 0; l < VV10_LANES; l++) {
                                int j = j0 + l;
                                double dx = xb[j] - xi;
                                double dy = yb[j] - yi;
                                double dz = zb[j] - zi;
                                double r2 = dx*dx + dy*dy + dz*dz;
                                double gi = r2 * omi + kai;
                                double gj = r2 * omb[j] + kab[j];
                                double gt = gi + gj;
                                double d = 1. / (gi * gj * gt);
                                double kb;
                                VV10_MOTION_BRACKET(kb);
                                double ki = rwb[j] * kb;
                                double kj = rwi * kb;
                                // V_i += K (r_i - r_j), V_j += K (r_j - r_i)
                                sx[l] -= ki * dx;
                                sy[l] -= ki * dy;
                                sz[l] -= ki * dz;
                                vxb[j] += kj * dx;
                                vyb[j] += kj * dy;
                                vzb[j] += kj * dz;
                        }
                }
                double SX = 0, SY = 0, SZ = 0;
                for (int l = 0; l < VV10_LANES; l++) {
                        SX += sx[l];
                        SY += sy[l];
                        SZ += sz[l];
                }
                vx[i] += SX;
                vy[i] += SY;
                vz[i] += SZ;
        }
}

/* the pairs within block A, as ordered pairs (K is symmetric: each point gets its whole sum) */
static void vv10_motion_diag(VV10MotionPoints *p, double *vx, double *vy, double *vz, int A)
{
        const int i0 = A * VV10_BLK;
        double *restrict xb = p->x + i0;
        double *restrict yb = p->y + i0;
        double *restrict zb = p->z + i0;
        double *restrict omb = p->om + i0;
        double *restrict kab = p->ka + i0;
        double *restrict rwb = p->rw + i0;
        double *restrict alb = p->al + i0;
        double *restrict dkb = p->dk + i0;
        double *restrict dwb = p->dw + i0;
        double *restrict atb = p->at + i0;
        for (int i = i0; i < i0 + VV10_BLK; i++) {
                const double xi = p->x[i];
                const double yi = p->y[i];
                const double zi = p->z[i];
                const double omi = p->om[i];
                const double kai = p->ka[i];
                const double ali = p->al[i];
                const double dki = p->dk[i];
                const double dwi = p->dw[i];
                const double ati = p->at[i];
                double sx[VV10_LANES] = {0};
                double sy[VV10_LANES] = {0};
                double sz[VV10_LANES] = {0};
                for (int j0 = 0; j0 < VV10_BLK; j0 += VV10_LANES) {
#pragma GCC ivdep
                        for (int l = 0; l < VV10_LANES; l++) {
                                int j = j0 + l;
                                double dx = xb[j] - xi;
                                double dy = yb[j] - yi;
                                double dz = zb[j] - zi;
                                double r2 = dx*dx + dy*dy + dz*dz;
                                double gi = r2 * omi + kai;
                                double gj = r2 * omb[j] + kab[j];
                                double gt = gi + gj;
                                double d = 1. / (gi * gj * gt);
                                double kb;
                                VV10_MOTION_BRACKET(kb);
                                double ki = rwb[j] * kb;
                                sx[l] -= ki * dx;
                                sy[l] -= ki * dy;
                                sz[l] -= ki * dz;
                        }
                }
                double SX = 0, SY = 0, SZ = 0;
                for (int l = 0; l < VV10_LANES; l++) {
                        SX += sx[l];
                        SY += sy[l];
                        SZ += sz[l];
                }
                vx[i] += SX;
                vy[i] += SY;
                vz[i] += SZ;
        }
}

void VXC_vv10nlc_hessian_eval_pair_motion(double *V, const double *grid_coord, const double *omega,
                                          const double *kappa, const double *rw, const double *al,
                                          const double *dk, const double *dw, const int *atm_idx, int ngrids)
{
        if (ngrids <= 0) {
                return;
        }
        VV10MotionPoints p = vv10_motion_points(grid_coord, omega, kappa, rw, al, dk, dw, atm_idx, ngrids);
        const int nb = p.n / VV10_BLK;
        double *vx = calloc(p.n * 3 + 1, sizeof(double));
        double *vy = vx + p.n;
        double *vz = vy + p.n;
        VV10_ROUND_ROBIN(nb, vv10_motion_diag(&p, vx, vy, vz, A), vv10_motion_tile(&p, vx, vy, vz, A, B));
        for (int i = 0; i < ngrids; i++) {
                const double f = -3 * p.rw[i];
                V[i] = f * vx[i];
                V[ngrids + i] = f * vy[i];
                V[ngrids * 2 + i] = f * vz[i];
        }
        free(vx);
        free(p.x);
}
#undef VV10_MOTION_BRACKET
#undef VV10_ROUND_ROBIN

/* The grid response of E, U and W: for each point i and atom B, the sum over the points j of the pairs with
 * one point on B. One pass over j per i: each pair adds to its atoms' sums (acc[atom of j]); for the atom of i
 * the sum is over all points outside it. */
void VXC_vv10nlc_hessian_eval_EUW_grid_response(double* __restrict__ Egr, double* __restrict__ Ugr, double* __restrict__ Wgr,
                                                const double* __restrict__ grid_coord, const double* __restrict__ grid_weight,
                                                const double* __restrict__ rho, const double* __restrict__ omega, const double* __restrict__ kappa,
                                                const int* __restrict__ grid_associated_atom,
                                                const int ngrids, const int natoms)
{
    if (ngrids <= 0 || natoms <= 0) {
        return;
    }
    const size_t ng = ngrids;
#pragma omp parallel
{
    double *acc = malloc(sizeof(double) * 9 * natoms);
#pragma omp for schedule(dynamic, 64)
    for (int i = 0; i < ngrids; i++) {
        const int i_associated_atom = grid_associated_atom[i];
        if (i_associated_atom < 0) {
            for (int B_atom = 0; B_atom < natoms; B_atom++) {
                for (int x = 0; x < 3; x++) {
                    Egr[(B_atom * 3 + x) * ng + i] = 0;
                    Ugr[(B_atom * 3 + x) * ng + i] = 0;
                    Wgr[(B_atom * 3 + x) * ng + i] = 0;
                }
            }
            continue;
        }
        for (int k = 0; k < 9 * natoms; k++) {
            acc[k] = 0;
        }

        const double omega_i = omega[i];
        const double kappa_i = kappa[i];
        const double3 r_i = { grid_coord[i * 3 + 0], grid_coord[i * 3 + 1], grid_coord[i * 3 + 2] };

        for (int j = 0; j < ngrids; j++) {
            const int j_associated_atom = grid_associated_atom[j];
            if (j_associated_atom < 0 || j_associated_atom == i_associated_atom)
                continue;

            const double omega_j = omega[j];
            const double kappa_j = kappa[j];
            const double3 r_j = { grid_coord[j * 3 + 0], grid_coord[j * 3 + 1], grid_coord[j * 3 + 2] };
            const double weight_j = grid_weight[j];
            const double rho_j = rho[j];

            const double3 r_ji = { r_j.x - r_i.x, r_j.y - r_i.y, r_j.z - r_i.z };
            const double r_ij2 = r_ji.x * r_ji.x + r_ji.y * r_ji.y + r_ji.z * r_ji.z;
            const double g_ij = omega_i * r_ij2 + kappa_i;
            const double g_ji = omega_j * r_ij2 + kappa_j;
            const double g_ij_1 = 1 / g_ij;
            const double g_ji_1 = 1 / g_ji;
            const double g_sum_1 = 1 / (g_ij + g_ji);
            const double Phi_ij = -1.5 * g_ij_1 * g_ji_1 * g_sum_1;

            const double E_ij = weight_j * rho_j * Phi_ij;
            const double dPhi_drj_over_Phi = omega_i * g_ij_1 + omega_j * g_ji_1 + (omega_i + omega_j) * g_sum_1;
            const double d2Phi_dgij_drj_over_Phi = omega_i * g_ij_1 * g_ij_1 + (omega_i + omega_j) * g_sum_1 * g_sum_1;
            const double dPhi_dgij_over_Phi = g_sum_1 + g_ij_1;

            const double Egr_ij = E_ij * dPhi_drj_over_Phi;
            const double Ugr_ij = E_ij * (dPhi_drj_over_Phi * dPhi_dgij_over_Phi + d2Phi_dgij_drj_over_Phi);
            const double Wgr_ij = E_ij * (r_ij2 * (dPhi_drj_over_Phi * dPhi_dgij_over_Phi + d2Phi_dgij_drj_over_Phi) - dPhi_dgij_over_Phi);

            double *a = acc + j_associated_atom * 9;
            a[0] += Egr_ij * r_ji.x;
            a[1] += Egr_ij * r_ji.y;
            a[2] += Egr_ij * r_ji.z;
            a[3] += Ugr_ij * r_ji.x;
            a[4] += Ugr_ij * r_ji.y;
            a[5] += Ugr_ij * r_ji.z;
            a[6] += Wgr_ij * r_ji.x;
            a[7] += Wgr_ij * r_ji.y;
            a[8] += Wgr_ij * r_ji.z;
        }

        // acc[i_associated_atom] stays zero: its entries become minus the sum over the other atoms
        double *own = acc + i_associated_atom * 9;
        for (int B_atom = 0; B_atom < natoms; B_atom++) {
            if (B_atom != i_associated_atom) {
                for (int k = 0; k < 9; k++) {
                    own[k] -= acc[B_atom * 9 + k];
                }
            }
        }
        for (int B_atom = 0; B_atom < natoms; B_atom++) {
            const double *a = acc + B_atom * 9;
            for (int x = 0; x < 3; x++) {
                Egr[(B_atom * 3 + x) * ng + i] = -2 * a[x];
                Ugr[(B_atom * 3 + x) * ng + i] =  2 * a[3 + x];
                Wgr[(B_atom * 3 + x) * ng + i] =  2 * a[6 + x];
            }
        }
    }
    free(acc);
}
}

/* Ew[d,i] = sum_j w1[d,j] E_ij, Uw[d,i] = -sum_j w1[d,j] U_ij, Ww[d,i] = -sum_j w1[d,j] W_ij for the weight
 * derivatives w1 [nderivative,ngrids]: the three pair kernels of a block to K[3][bj][bi], then dgemm. With
 * single != 0 the products are sgemm's on the kernels (computed in double precision) and the weight derivatives
 * of the block rounded to single precision, each added to the sums in double precision; a block with a value
 * beyond VV10_SINGLE_MAX (vv10_to_single) stays in double precision. */
void VXC_vv10nlc_hessian_eval_EUW_with_weight1(double* __restrict__ Ew, double* __restrict__ Uw, double* __restrict__ Ww,
                                               const double* __restrict__ grid_coord, const double* __restrict__ grid_weight1,
                                               const double* __restrict__ rho, const double* __restrict__ omega, const double* __restrict__ kappa,
                                               const int ngrids, const int nderivative, const int single)
{
    if (ngrids <= 0 || nderivative <= 0) {
        return;
    }
    const char TRANS_N = 'N';
    const double D1 = 1;
    const double DM1 = -1;
    const int ld = ngrids;
    const int nd = nderivative;
    const size_t nblk = VV10_BI * VV10_BJ;
    _vv10_hess_done = 0;
    _vv10_hess_total = ngrids;

#pragma omp parallel
{
    double *K = malloc(sizeof(double) * (3 * nblk + 5 * VV10_BI));
    double *KE = K;
    double *KU = KE + nblk;
    double *KW = KU + nblk;
    double *xi = KW + nblk;
    double *yi = xi + VV10_BI;
    double *zi = yi + VV10_BI;
    double *omega_i = zi + VV10_BI;
    double *kappa_i = omega_i + VV10_BI;
    // single: the kernels of a block, the weight derivatives of its j [bj,nd] and a product [bi,nd]
    float *Ks = single ? malloc(sizeof(float) * (3 * nblk + (size_t)(VV10_BJ + VV10_BI) * nd)) : NULL;
    float *Ws = single ? Ks + 3 * nblk : NULL;
    float *Cs = single ? Ws + (size_t)VV10_BJ * nd : NULL;

#pragma omp for schedule(dynamic, 1)
    for (int i0 = 0; i0 < ngrids; i0 += VV10_BI) {
        const int bi = MIN(VV10_BI, ngrids - i0);
        for (int ii = 0; ii < bi; ii++) {
            const int i = i0 + ii;
            xi[ii] = grid_coord[i * 3 + 0];
            yi[ii] = grid_coord[i * 3 + 1];
            zi[ii] = grid_coord[i * 3 + 2];
            omega_i[ii] = omega[i];
            kappa_i[ii] = kappa[i];
        }
        for (int d = 0; d < nd; d++) {
            for (int ii = 0; ii < bi; ii++) {
                Ew[(size_t)d * ld + i0 + ii] = 0;
                Uw[(size_t)d * ld + i0 + ii] = 0;
                Ww[(size_t)d * ld + i0 + ii] = 0;
            }
        }

        for (int j0 = 0; j0 < ngrids; j0 += VV10_BJ) {
            const int bj = MIN(VV10_BJ, ngrids - j0);
            for (int jj = 0; jj < bj; jj++) {
                const int j = j0 + jj;
                const double xj = grid_coord[j * 3 + 0];
                const double yj = grid_coord[j * 3 + 1];
                const double zj = grid_coord[j * 3 + 2];
                const double omega_j = omega[j];
                const double kappa_j = kappa[j];
                const double rho_j = rho[j];
                double *kE = KE + jj * bi;
                double *kU = KU + jj * bi;
                double *kW = KW + jj * bi;
#pragma omp simd
                for (int ii = 0; ii < bi; ii++) {
                    const double dx = xi[ii] - xj;
                    const double dy = yi[ii] - yj;
                    const double dz = zi[ii] - zj;
                    const double r_ij2 = dx * dx + dy * dy + dz * dz;
                    const double g_ij = omega_i[ii] * r_ij2 + kappa_i[ii];
                    const double g_ji = omega_j * r_ij2 + kappa_j;
                    const double g_ij_1 = 1 / g_ij;
                    const double g_sum_1 = 1 / (g_ij + g_ji);
                    const double Phi_ij = -1.5 / g_ji * g_ij_1 * g_sum_1;

                    const double E_ij = rho_j * Phi_ij;
                    const double U_ij = E_ij * (g_sum_1 + g_ij_1);
                    kE[ii] = E_ij;
                    kU[ii] = U_ij;
                    kW[ii] = U_ij * r_ij2;
                }
            }
            int beyond = !single;
            if (single) {
                for (int d = 0; d < nd; d++) {
                    beyond |= vv10_to_single(Ws + (size_t)d * bj, grid_weight1 + (size_t)d * ld + j0, bj);
                }
                for (int k = 0; k < 3; k++) {
                    beyond |= vv10_to_single(Ks + k * nblk, K + k * nblk, (size_t)bi * bj);
                }
            }
            if (beyond) {
                dgemm_(&TRANS_N, &TRANS_N, &bi, &nd, &bj, &D1 , KE, &bi, grid_weight1 + j0, &ld, &D1, Ew + i0, &ld);
                dgemm_(&TRANS_N, &TRANS_N, &bi, &nd, &bj, &DM1, KU, &bi, grid_weight1 + j0, &ld, &D1, Uw + i0, &ld);
                dgemm_(&TRANS_N, &TRANS_N, &bi, &nd, &bj, &DM1, KW, &bi, grid_weight1 + j0, &ld, &D1, Ww + i0, &ld);
                continue;
            }
            const float S1 = 1;
            const float S0 = 0;
            double *sums[3] = {Ew, Uw, Ww};
            const double sign[3] = {1, -1, -1};
            for (int k = 0; k < 3; k++) {
                const float *Kk = Ks + k * nblk;
                sgemm_(&TRANS_N, &TRANS_N, &bi, &nd, &bj, &S1, Kk, &bi, Ws, &bj, &S0, Cs, &bi);
                for (int d = 0; d < nd; d++) {
                    double *out = sums[k] + (size_t)d * ld + i0;
                    const float *cs = Cs + (size_t)d * bi;
                    for (int ii = 0; ii < bi; ii++) {
                        out[ii] += sign[k] * cs[ii];
                    }
                }
            }
        }
#pragma omp atomic
        _vv10_hess_done += bi;
    }
    free(K);
    if (Ks != NULL) {
        free(Ks);
    }
}
}

/* VXC_vv10nlc_hessian_eval_EUW_grid_response and, in the same pass over the pairs, the VV10 pair kernel's second
 * derivative with the motion of both points of each pair (E_gr,gr of Liang, Feng, Liu, Head-Gordon, JCP 158, 204109
 * (2023), Eq. 36; gpu4pyscf's D_B kernel): for the points i of atom G and the atoms B != G,
 *     D_B[i] = -3 sum_{j of atom B} E_ij (2 (O^2 + (w_i/g_ij)^2 + (w_j/g_ji)^2 + ((w_i+w_j)/(g_ij+g_ji))^2) r_ji r_ji^T
 *                                          - O 1),   O = w_i/g_ij + w_j/g_ji + (w_i+w_j)/(g_ij+g_ji),
 * E_ij = rho_weight_j Phi_ij / 1.5, D_G[i] = -sum_{B != G} D_B[i], and d2e[G,B] += sum_i rho_weight_i D_B[i]. For
 * points sorted by atom (the points of atom A are atom_offsets[A]:atom_offsets[A+1]): the inner
 * loops over the points of each other atom are contiguous and without branches. Egr, Ugr, Wgr
 * [natoms*3,ngrids] (in the sorted order) are overwritten; d2e [natoms,natoms,3,3] is added to, or NULL. */
void VXC_vv10nlc_hessian_grid_response_sorted(double *Egr, double *Ugr, double *Wgr, double *d2e,
                                              const double *grid_coord, const double *grid_weight,
                                              const double *rho, const double *omega, const double *kappa,
                                              const int *atom_offsets, const int ngrids, const int natoms)
{
    if (ngrids <= 0 || natoms <= 0) {
        return;
    }
    const size_t ng = ngrids;
    const size_t nd = (size_t)natoms * natoms * 9;
    double *rw = malloc(sizeof(double) * ngrids);
    double *xs = malloc(sizeof(double) * ngrids * 3);
    double *ys = xs + ngrids;
    double *zs = ys + ngrids;
    for (int j = 0; j < ngrids; j++) {
        rw[j] = grid_weight[j] * rho[j];
        xs[j] = grid_coord[j*3+0];
        ys[j] = grid_coord[j*3+1];
        zs[j] = grid_coord[j*3+2];
    }
    _vv10_hess_done = 0;
    _vv10_hess_total = ngrids;
#pragma omp parallel
{
    double *acc = malloc(sizeof(double) * natoms * 16);
    double *dacc = (d2e != NULL) ? calloc(nd, sizeof(double)) : NULL;
#pragma omp for schedule(dynamic, 32)
    for (int i = 0; i < ngrids; i++) {
        int G = 0;
        while (atom_offsets[G+1] <= i) {
            G++;
        }
        const double omega_i = omega[i];
        const double kappa_i = kappa[i];
        const double xi = xs[i], yi = ys[i], zi = zs[i];
        for (int B = 0; B < natoms; B++) {
            double *a = acc + B * 16;
            for (int k = 0; k < 16; k++) {
                a[k] = 0;
            }
            if (B == G) {
                continue;
            }
            double ex = 0, ey = 0, ez = 0, ux = 0, uy = 0, uz = 0, wx = 0, wy = 0, wz = 0;
            double dxx = 0, dxy = 0, dxz = 0, dyy = 0, dyz = 0, dzz = 0, did = 0;
            const int j0 = atom_offsets[B];
            const int j1 = atom_offsets[B+1];
#pragma omp simd reduction(+:ex,ey,ez,ux,uy,uz,wx,wy,wz,dxx,dxy,dxz,dyy,dyz,dzz,did)
            for (int j = j0; j < j1; j++) {
                const double rx = xs[j] - xi;
                const double ry = ys[j] - yi;
                const double rz = zs[j] - zi;
                const double r2 = rx * rx + ry * ry + rz * rz;
                const double g_ij = omega_i * r2 + kappa_i;
                const double g_ji = omega[j] * r2 + kappa[j];
                const double g_sum = g_ij + g_ji;
                const double inv = 1 / (g_ij * g_ji * g_sum);  // one division for the three inverses
                const double g_ij_1 = g_ji * g_sum * inv;
                const double g_ji_1 = g_ij * g_sum * inv;
                const double g_sum_1 = g_ij * g_ji * inv;
                const double Ep = -rw[j] * inv;  // E_ij / 1.5
                const double oi = omega_i * g_ij_1;
                const double oj = omega[j] * g_ji_1;
                const double os = (omega_i + omega[j]) * g_sum_1;
                const double O = oi + oj + os;
                const double P = g_sum_1 + g_ij_1;
                const double Q2 = oi * g_ij_1 + os * g_sum_1;
                const double E = 1.5 * Ep * O;
                const double U = 1.5 * Ep * (O * P + Q2);
                const double W = 1.5 * Ep * (r2 * (O * P + Q2) - P);
                ex += E * rx; ey += E * ry; ez += E * rz;
                ux += U * rx; uy += U * ry; uz += U * rz;
                wx += W * rx; wy += W * ry; wz += W * rz;
                const double outer = 2 * Ep * (O * O + oi * oi + oj * oj + os * os);
                dxx += outer * rx * rx; dxy += outer * rx * ry; dxz += outer * rx * rz;
                dyy += outer * ry * ry; dyz += outer * ry * rz; dzz += outer * rz * rz;
                did -= Ep * O;
            }
            a[0] = ex; a[1] = ey; a[2] = ez; a[3] = ux; a[4] = uy; a[5] = uz; a[6] = wx; a[7] = wy; a[8] = wz;
            a[9] = dxx; a[10] = dxy; a[11] = dxz; a[12] = dyy; a[13] = dyz; a[14] = dzz; a[15] = did;
        }
        double *own = acc + G * 16;
        for (int B = 0; B < natoms; B++) {
            if (B != G) {
                for (int k = 0; k < 16; k++) {
                    own[k] -= acc[B*16+k];
                }
            }
        }
        for (int B = 0; B < natoms; B++) {
            const double *a = acc + B * 16;
            for (int x = 0; x < 3; x++) {
                Egr[(B*3+x) * ng + i] = -2 * a[x];
                Ugr[(B*3+x) * ng + i] =  2 * a[3+x];
                Wgr[(B*3+x) * ng + i] =  2 * a[6+x];
            }
            if (dacc != NULL) {
                const double fac = -3 * rw[i];
                double *d = dacc + ((size_t)G * natoms + B) * 9;
                d[0] += fac * (a[9] + a[15]);  d[1] += fac * a[10];           d[2] += fac * a[11];
                d[3] += fac * a[10];           d[4] += fac * (a[12] + a[15]); d[5] += fac * a[13];
                d[6] += fac * a[11];           d[7] += fac * a[13];           d[8] += fac * (a[14] + a[15]);
            }
        }
#pragma omp atomic
        _vv10_hess_done += 1;
    }
    if (dacc != NULL) {
#pragma omp critical
        for (size_t k = 0; k < nd; k++) {
            d2e[k] += dacc[k];
        }
        free(dacc);
    }
    free(acc);
}
    free(rw);
    free(xs);
}
