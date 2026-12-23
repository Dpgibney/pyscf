/* Copyright 2026 The PySCF Developers. All Rights Reserved.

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
 * The seminumerical exchange of a Hessian's terms at fixed orbitals
 * (sgx/sgx_hess.py): with (pq|rs) ~ sum_g w_g X_p(g) X_q(g) A_rs(g),
 * A_rs(g) = (r s | 1/|r-g|), the nuclear derivatives are taken on the analytic
 * pair r, s, where the quadrature sees smooth functions only. For a batch of
 * grid points and F_s[l,g] = sum_k X_k(g) D_s[k,l] of each density s:
 *
 *      H_s[3a+x,n,g] = sum_{l in a} (d_x l n|g) F_s[l,g]
 *                      + [n in a] sum_l (d_x n l|g) F_s[l,g]
 *
 * the derivative of G = A F for the functions of atom a (d = nabla of the
 * electron, the nuclear derivative is its negative), which gives the derivative
 * of the K matrix and the second derivatives of the exchange energy with one
 * derivative in each charge distribution, and
 *
 *      T2[a,b,x,y] = sum_s sum_g w_g sum_{i in a, j in b} F_s[i,g] (d_x i d_y j|g) F_s[j,g]
 *
 * for a != b, its second derivatives with both in one distribution (the blocks
 * a == b follow from translational invariance).
 * The integrals of a shell pair on a batch of points are evaluated once for all
 * densities; the batches are screened as in SGXnr_direct_k_drv. H is not kept:
 * the rows of an atom on a batch are contracted where they are made, with the
 * orbitals and the basis functions that do not vanish on the batch, and only
 * the rows of the shells that had integrals.
 */

#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "config.h"
#include "cint.h"
#include "gto/gto.h"
#include "nr_sgx_direct.h"
#include "fblas.h"

#define MAX(I,J)        ((I) > (J) ? (I) : (J))
#define MIN(I,J)        ((I) < (J) ? (I) : (J))

size_t _max_cache_size_sgx(int (*intor)(), int *shls_slice, int ncenter,
                           int *atm, int natm, int *bas, int nbas, double *env,
                           int blksize);

/*
 * What the contractions of H need of a batch of points: the basis functions
 * that do not vanish on it and their values there.
 */
typedef struct {
        int nc;         // the functions that do not vanish on the batch
        int *cols;      // [nc] their indices, ascending
        int *catm;      // [natm+1] cols[catm[b]:catm[b+1]] are those of atom b
        double *ao0;    // [dg,nc] their values
        double *ao1;    // [3,nc,dg] their gradients (for the second derivatives)
        double *ccol;   // [nc,nocc] of each density in turn: their rows of the orbitals (for the second derivatives)
} SGXHessBatch;

/*
 * The exchange terms of a block of grid points, added to the outputs.
 *
 * F    (nf,nao,ngrids): F of nf sets of functions. The first nset_t2 of them
 *      are those of T2; the set s of the nset densities is the set s for
 *      M34 and the set kf + s for the derivative of K (kf > 0: the overlap-
 *      fitted functions after the plain ones).
 * T2   (natm,natm,3,3), both triangles; with intor_ipvip.
 * M34  (3natm,3natm) or NULL:
 *      M34[3b+y,3a+x] = sum_s sum_g w_g sum_{p in b} d_y X_p(g) sum_n D_s[p,n] H_s[3a+x,n,g]
 * P1   [s] (3natm,nocc[s],nao) or NULL: sum_g sum_n C_s[n,i] w_g H_s[3a+x,n,g] X_m(g)
 * P2   [s] (3natm,nao,nocc[s]) or NULL: sum_g w_g H_s[3a+x,n,g] phi_s[i](g)
 * PAO  [s] (3natm,nao,nao) or NULL:     sum_g w_g H_s[3a+x,n,g] X_m(g)
 * mo   [s] (nao,nocc[s]): the occupied orbitals C_s.
 * ao   (1 or 4,ngrids,nao): the basis functions at the points, and their
 *      gradients when M34 is asked for.
 * phi  [s] (ngrids,nocc[s]): the occupied orbitals at the points (for P2).
 *
 * The points are env[PTR_GRIDS:], env[NGRIDS] of them, with sgxopt->wt and the
 * other data of the block set by SGXData.set_block. blksize is SGX_BLKSIZE,
 * the points of a batch of sgxopt's data.
 * intor_ip: int1e_grids_ip, intor_ipvip: int1e_grids_ipvip (NULL: no T2), s1,
 * the shells of all atoms.
 *
 * The threads share the pairs (batch, atom): the atoms of a molecule differ
 * too much in their work, and are too few, to be shared batch by batch. A row
 * of an output belongs to an atom, which two threads may have for different
 * batches: the additions are made under the atom's lock.
 */
void SGXnr_hess_k_drv(int (*intor_ip)(), int (*intor_ipvip)(), double *F,
                      double *T2, double *M34, double **P1, double **P2, double **PAO,
                      double **mo, double *ao, double **phi, int *nocc,
                      int nset, int nf, int nset_t2, int kf, int blksize, int *ao_loc,
                      CINTOpt *opt_ip, CINTOpt *opt_ipvip, CSGXOpt *sgxopt,
                      int *atm, int natm, int *bas, int nbas, double *env)
{
        const char TRANS_N = 'N';
        const char TRANS_T = 'T';
        const double D0 = 0;
        const double D1 = 1;
        const int I1 = 1;
        const int nao = ao_loc[nbas];
        const int tot_ngrids = (int) env[NGRIDS];
        const size_t Ng = tot_ngrids;
        const int nbatch = (tot_ngrids + blksize - 1) / blksize;
        const int n3 = 3 * natm;
        const int do_k = P1 != NULL || P2 != NULL || PAO != NULL;
        const int do_e = M34 != NULL;
        // the plain sets serve both the derivative of K and M34
        const int shared = do_k && do_e && kf == 0;
        int shls_slice[4] = {0, nbas, 0, nbas};
        const int di_max = GTOmax_shell_dim(ao_loc, shls_slice, 2);
        size_t cache_size = _max_cache_size_sgx(intor_ip, shls_slice, 2, atm, natm,
                                                bas, nbas, env, blksize);
        if (intor_ipvip != NULL) {
                size_t n = _max_cache_size_sgx(intor_ipvip, shls_slice, 2, atm, natm,
                                               bas, nbas, env, blksize);
                cache_size = MAX(cache_size, n);
        }
        const int ncomp_max = intor_ipvip != NULL ? 9 : 3;
        int ish, ia, is;
        int nocc_max = 1;
        size_t nocc_sum = 0;
        for (is = 0; is < nset; is++) {
                nocc_max = MAX(nocc_max, nocc[is]);
                nocc_sum += nocc[is];
        }
        // the shells of each atom
        int *atom_ptr = calloc(natm + 2, sizeof(int));
        int *atom_shls = malloc(sizeof(int) * (nbas + 1));
        int *shl_atom = malloc(sizeof(int) * (nbas + 1));
        int *ao_atom = malloc(sizeof(int) * (nao + 1));
        for (ish = 0; ish < nbas; ish++) {
                shl_atom[ish] = bas[ATOM_OF + ish * BAS_SLOTS];
                atom_ptr[shl_atom[ish] + 2]++;
                int n;
                for (n = ao_loc[ish]; n < ao_loc[ish+1]; n++) {
                        ao_atom[n] = shl_atom[ish];
                }
        }
        for (ia = 0; ia < natm; ia++) {
                atom_ptr[ia + 2] += atom_ptr[ia + 1];
        }
        for (ish = 0; ish < nbas; ish++) {
                atom_shls[atom_ptr[shl_atom[ish] + 1]++] = ish;
        }
        // atom_ptr[ia] .. atom_ptr[ia+1] now delimit the shells of atom ia
        const size_t info_size = sgxopt->shl_info_size_bytes + 8;
        char *shl_infos = malloc(info_size * nbatch);
        SGXHessBatch *batches = calloc(nbatch, sizeof(SGXHessBatch));
#ifdef _OPENMP
        omp_lock_t *locks = malloc(sizeof(omp_lock_t) * natm);
        for (ia = 0; ia < natm; ia++) {
                omp_init_lock(locks + ia);
        }
#endif

#pragma omp parallel
{
        double *buf = malloc(sizeof(double) * ncomp_max * di_max * di_max * blksize);
        double *cache = malloc(sizeof(double) * (cache_size + 1));
        double *acc = calloc((size_t)nf * 3 * nao * blksize, sizeof(double));
        double *v = malloc(sizeof(double) * blksize);
        double *t2 = calloc((size_t)natm * natm * 9 + 1, sizeof(double));
        char *touched = calloc(nbas + 1, sizeof(char));
        char *nonzero = malloc(nao + 1);
        int *sj_shells = malloc(sizeof(int) * (nbas + 1));
        void *screen_buf = malloc(sgxopt->buf_size_bytes + 8);
        int *rows = malloc(sizeof(int) * (nao + 1));
        double *hbuf = malloc(sizeof(double) * (size_t)nao * blksize);
        double *cr = malloc(sizeof(double) * (size_t)nao * nocc_max);
        double *hc = malloc(sizeof(double) * (size_t)nocc_max * blksize);
        double *q1 = P1 != NULL ? malloc(sizeof(double) * (size_t)nocc_max * nao) : NULL;
        double *q2 = P2 != NULL ? malloc(sizeof(double) * (size_t)nao * nocc_max) : NULL;
        double *qa = PAO != NULL ? malloc(sizeof(double) * (size_t)nao * nao) : NULL;
        double *z = do_e ? malloc(sizeof(double) * (size_t)nao * blksize) : NULL;
        double *mcol = do_e ? malloc(sizeof(double) * (n3 + 1)) : NULL;
        int ibatch, iu, a, b1, m, q, jsh, isp, x, y, c, ii, jj, g, n, s, r, i;
        int shls[4];

        // the screening data of every batch, and the functions on it
#pragma omp for schedule(dynamic, 1)
        for (ibatch = 0; ibatch < nbatch; ibatch++) {
                const int ig0 = ibatch * blksize;
                const int dg = MIN(ig0 + blksize, tot_ngrids) - ig0;
                sgxopt->fscreen_grid(sgxopt, F + ig0, ibatch, nf, nbas,
                                     shl_infos + info_size * ibatch, screen_buf);
                if (!do_k && !do_e) {
                        continue;
                }
                SGXHessBatch *bt = batches + ibatch;
                const int ncomp = do_e ? 4 : 1;
                memset(nonzero, 0, nao);
                for (c = 0; c < ncomp; c++) {
                for (g = 0; g < dg; g++) {
                        const double *row = ao + ((size_t)c * Ng + ig0 + g) * nao;
                        for (n = 0; n < nao; n++) {
                                nonzero[n] |= (row[n] != 0);
                        }
                } }
                int nc = 0;
                for (n = 0; n < nao; n++) {
                        nc += nonzero[n];
                }
                bt->nc = nc;
                bt->cols = malloc(sizeof(int) * (nc + 1));
                bt->catm = malloc(sizeof(int) * (natm + 1));
                bt->ao0 = malloc(sizeof(double) * ((size_t)dg * nc + 1));
                nc = 0;
                a = 0;
                bt->catm[0] = 0;
                for (n = 0; n < nao; n++) {
                        while (a < ao_atom[n]) {
                                a++;
                                bt->catm[a] = nc;
                        }
                        if (nonzero[n]) {
                                bt->cols[nc++] = n;
                        }
                }
                while (a < natm) {
                        a++;
                        bt->catm[a] = nc;
                }
                for (g = 0; g < dg; g++) {
                        const double *row = ao + ((size_t)ig0 + g) * nao;
                        double *out = bt->ao0 + (size_t)g * nc;
                        for (c = 0; c < nc; c++) {
                                out[c] = row[bt->cols[c]];
                        }
                }
                if (do_e) {
                        bt->ao1 = malloc(sizeof(double) * ((size_t)3 * nc * dg + 1));
                        for (x = 0; x < 3; x++) {
                        for (g = 0; g < dg; g++) {
                                const double *row = ao + ((size_t)(1 + x) * Ng + ig0 + g) * nao;
                                double *out = bt->ao1 + (size_t)x * nc * dg + g;
                                for (c = 0; c < nc; c++) {
                                        out[(size_t)c * dg] = row[bt->cols[c]];
                                }
                        } }
                        bt->ccol = malloc(sizeof(double) * ((size_t)nc * nocc_sum + 1));
                        double *out = bt->ccol;
                        for (s = 0; s < nset; s++) {
                                for (c = 0; c < nc; c++) {
                                        memcpy(out + (size_t)c * nocc[s],
                                               mo[s] + (size_t)bt->cols[c] * nocc[s],
                                               sizeof(double) * nocc[s]);
                                }
                                out += (size_t)nc * nocc[s];
                        }
                }
        }

#pragma omp for schedule(dynamic, 1)
        for (iu = 0; iu < nbatch * natm; iu++) {
                ibatch = iu / natm;
                a = iu % natm;
                const int ig0 = ibatch * blksize;
                const int dg = MIN(ig0 + blksize, tot_ngrids) - ig0;
                const double *wt = sgxopt->wt + ig0;
                void *shl_info = shl_infos + info_size * ibatch;
                int ntouched = 0;
                for (m = atom_ptr[a]; m < atom_ptr[a+1]; m++) {
                        isp = atom_shls[m];
                        const int i0 = ao_loc[isp];
                        const int di = ao_loc[isp+1] - i0;
                        const int nj = sgxopt->fscreen_shl(
                                sgxopt, nbas, isp, nbas, 0, 0,
                                shl_info, screen_buf, sj_shells);
                        for (q = 0; q < nj; q++) {
                                jsh = sj_shells[q];
                                const int j0 = ao_loc[jsh];
                                const int dj = ao_loc[jsh+1] - j0;
                                int dims[3] = {di, dj, dg};
                                shls[0] = isp;
                                shls[1] = jsh;
                                shls[2] = ig0;
                                shls[3] = ig0 + dg;
                                (*intor_ip)(buf, dims, shls, atm, natm, bas, nbas,
                                            env, opt_ip, cache);
                                touched[isp] = 1;
                                touched[jsh] = 1;
                                ntouched++;
                                for (s = 0; s < nf; s++) {
                                        const double *Fs = F + (size_t)s * nao * Ng + ig0;
                                        double *accs = acc + (size_t)s * 3 * nao * blksize;
                                        for (x = 0; x < 3; x++) {
                                        for (jj = 0; jj < dj; jj++) {
                                                const double *fj = Fs + (size_t)(j0 + jj) * Ng;
                                                double *aj = accs + ((size_t)x * nao + j0 + jj) * blksize;
                                                for (ii = 0; ii < di; ii++) {
                                                        const double *e = buf + (((size_t)x * dj + jj) * di + ii) * dg;
                                                        const double *fi = Fs + (size_t)(i0 + ii) * Ng;
                                                        double *ai = accs + ((size_t)x * nao + i0 + ii) * blksize;
                                                        if (ai == aj) {
                                                                // the diagonal of a shell with itself: both terms in one row
#pragma omp simd
                                                                for (g = 0; g < dg; g++) {
                                                                        aj[g] += 2 * e[g] * fi[g];
                                                                }
                                                        } else {
#pragma omp simd
                                                                for (g = 0; g < dg; g++) {
                                                                        aj[g] += e[g] * fi[g];
                                                                        ai[g] += e[g] * fj[g];
                                                                }
                                                        }
                                                }
                                        } }
                                }
                                if (intor_ipvip == NULL || jsh >= isp || shl_atom[jsh] == a) {
                                        continue;
                                }
                                (*intor_ipvip)(buf, dims, shls, atm, natm, bas, nbas,
                                               env, opt_ipvip, cache);
                                double t[9] = {0};
                                for (jj = 0; jj < dj; jj++) {
                                for (ii = 0; ii < di; ii++) {
                                        for (g = 0; g < dg; g++) {
                                                v[g] = 0;
                                        }
                                        for (s = 0; s < nset_t2; s++) {
                                                const double *Fs = F + (size_t)s * nao * Ng + ig0;
                                                const double *fi = Fs + (size_t)(i0 + ii) * Ng;
                                                const double *fj = Fs + (size_t)(j0 + jj) * Ng;
#pragma omp simd
                                                for (g = 0; g < dg; g++) {
                                                        v[g] += fi[g] * fj[g];
                                                }
                                        }
#pragma omp simd
                                        for (g = 0; g < dg; g++) {
                                                v[g] *= wt[g];
                                        }
                                        for (c = 0; c < 9; c++) {
                                                const double *e = buf + (((size_t)c * dj + jj) * di + ii) * dg;
                                                double tc = 0;
#pragma omp simd reduction(+:tc)
                                                for (g = 0; g < dg; g++) {
                                                        tc += e[g] * v[g];
                                                }
                                                t[c] += tc;
                                        }
                                } }
                                const int b = shl_atom[jsh];
                                double *tab = t2 + ((size_t)a * natm + b) * 9;
                                double *tba = t2 + ((size_t)b * natm + a) * 9;
                                for (x = 0; x < 3; x++) {
                                for (c = 0; c < 3; c++) {
                                        // component 3x+c: d_x on the first function, d_c on the second
                                        tab[x*3+c] += t[x*3+c];
                                        tba[c*3+x] += t[x*3+c];
                                } }
                        }
                }
                if (ntouched == 0) {
                        continue;
                }

                // the rows of this atom's H on the batch: those of the shells that had integrals
                int nr = 0;
                for (jsh = 0; jsh < nbas; jsh++) {
                        if (touched[jsh]) {
                                for (n = ao_loc[jsh]; n < ao_loc[jsh+1]; n++) {
                                        rows[nr++] = n;
                                }
                        }
                }
                const SGXHessBatch *bt = batches + ibatch;
                const int nc = bt->nc;
                const double *ccol = bt->ccol;
                for (s = 0; s < nset && (do_k || do_e) && nc > 0; s++) {
                        const int no = nocc[s];
                        if (no == 0) {
                                // no occupied orbital of this spin
                                continue;
                        }
                        for (r = 0; r < nr; r++) {
                                memcpy(cr + (size_t)r * no, mo[s] + (size_t)rows[r] * no,
                                       sizeof(double) * no);
                        }
                        for (x = 0; x < 3; x++) {
                                const int ix = 3 * a + x;
                                if (do_k) {
                                        // w H of the set of the derivative of K
                                        const double *accs = acc + ((size_t)(kf + s) * 3 + x) * nao * blksize;
                                        for (r = 0; r < nr; r++) {
                                                const double *in = accs + (size_t)rows[r] * blksize;
                                                double *out = hbuf + (size_t)r * dg;
#pragma omp simd
                                                for (g = 0; g < dg; g++) {
                                                        out[g] = in[g] * wt[g];
                                                }
                                        }
                                        if (P2 != NULL) {
                                                // q2 [nr,no] = hbuf [nr,dg] phi [dg,no]
                                                dgemm_(&TRANS_N, &TRANS_N, &no, &nr, &dg, &D1,
                                                       phi[s] + (size_t)ig0 * no, &no, hbuf, &dg,
                                                       &D0, q2, &no);
                                        }
                                        if (P1 != NULL || shared) {
                                                // hc [no,dg] = cr^T [no,nr] hbuf [nr,dg]
                                                dgemm_(&TRANS_N, &TRANS_T, &dg, &no, &nr, &D1,
                                                       hbuf, &dg, cr, &no, &D0, hc, &dg);
                                        }
                                        if (P1 != NULL) {
                                                // q1 [no,nc] = hc [no,dg] ao0 [dg,nc]
                                                dgemm_(&TRANS_N, &TRANS_N, &nc, &no, &dg, &D1,
                                                       bt->ao0, &nc, hc, &dg, &D0, q1, &nc);
                                        }
                                        if (PAO != NULL) {
                                                // qa [nr,nc] = hbuf [nr,dg] ao0 [dg,nc]
                                                dgemm_(&TRANS_N, &TRANS_N, &nc, &nr, &dg, &D1,
                                                       bt->ao0, &nc, hbuf, &dg, &D0, qa, &nc);
                                        }
#ifdef _OPENMP
                                        omp_set_lock(locks + a);
#endif
                                        if (P1 != NULL) {
                                                double *p1 = P1[s] + (size_t)ix * no * nao;
                                                for (i = 0; i < no; i++) {
                                                        double *out = p1 + (size_t)i * nao;
                                                        const double *in = q1 + (size_t)i * nc;
                                                        for (c = 0; c < nc; c++) {
                                                                out[bt->cols[c]] += in[c];
                                                        }
                                                }
                                        }
                                        if (P2 != NULL) {
                                                double *p2 = P2[s] + (size_t)ix * nao * no;
                                                for (r = 0; r < nr; r++) {
                                                        double *out = p2 + (size_t)rows[r] * no;
                                                        const double *in = q2 + (size_t)r * no;
#pragma omp simd
                                                        for (i = 0; i < no; i++) {
                                                                out[i] += in[i];
                                                        }
                                                }
                                        }
                                        if (PAO != NULL) {
                                                double *pa = PAO[s] + (size_t)ix * nao * nao;
                                                for (r = 0; r < nr; r++) {
                                                        double *out = pa + (size_t)rows[r] * nao;
                                                        const double *in = qa + (size_t)r * nc;
                                                        for (c = 0; c < nc; c++) {
                                                                out[bt->cols[c]] += in[c];
                                                        }
                                                }
                                        }
#ifdef _OPENMP
                                        omp_unset_lock(locks + a);
#endif
                                }
                                if (do_e) {
                                        if (!shared) {
                                                // w H of the plain set, and its product with the orbitals
                                                const double *accs = acc + ((size_t)s * 3 + x) * nao * blksize;
                                                for (r = 0; r < nr; r++) {
                                                        const double *in = accs + (size_t)rows[r] * blksize;
                                                        double *out = hbuf + (size_t)r * dg;
#pragma omp simd
                                                        for (g = 0; g < dg; g++) {
                                                                out[g] = in[g] * wt[g];
                                                        }
                                                }
                                                dgemm_(&TRANS_N, &TRANS_T, &dg, &no, &nr, &D1,
                                                       hbuf, &dg, cr, &no, &D0, hc, &dg);
                                        }
                                        // z [nc,dg] = ccol [nc,no] hc [no,dg]: D w H for the functions on the batch
                                        dgemm_(&TRANS_N, &TRANS_N, &dg, &nc, &no, &D1,
                                               hc, &dg, ccol, &no, &D0, z, &dg);
                                        for (b1 = 0; b1 < natm; b1++) {
                                                const int c0 = bt->catm[b1];
                                                const int len = (bt->catm[b1+1] - c0) * dg;
                                                for (y = 0; y < 3; y++) {
                                                        mcol[3*b1+y] = len == 0 ? 0 : ddot_(
                                                                &len, bt->ao1 + ((size_t)y * nc + c0) * dg, &I1,
                                                                z + (size_t)c0 * dg, &I1);
                                                }
                                        }
#ifdef _OPENMP
                                        omp_set_lock(locks + a);
#endif
                                        for (n = 0; n < n3; n++) {
                                                M34[(size_t)n * n3 + ix] += mcol[n];
                                        }
#ifdef _OPENMP
                                        omp_unset_lock(locks + a);
#endif
                                }
                        }
                        if (do_e) {
                                ccol += (size_t)nc * no;
                        }
                }

                // the accumulators emptied
                for (s = 0; s < nf * 3; s++) {
                        double *accs = acc + (size_t)s * nao * blksize;
                        for (r = 0; r < nr; r++) {
                                memset(accs + (size_t)rows[r] * blksize, 0, sizeof(double) * dg);
                        }
                }
                memset(touched, 0, nbas);
        }
        if (intor_ipvip != NULL) {
#pragma omp critical
{
                size_t k;
                for (k = 0; k < (size_t)natm * natm * 9; k++) {
                        T2[k] += t2[k];
                }
}
        }
        free(buf);
        free(cache);
        free(acc);
        free(v);
        free(t2);
        free(touched);
        free(nonzero);
        free(sj_shells);
        free(screen_buf);
        free(rows);
        free(hbuf);
        free(cr);
        free(hc);
        free(q1);
        free(q2);
        free(qa);
        free(z);
        free(mcol);
}
        int ib;
        for (ib = 0; ib < nbatch; ib++) {
                free(batches[ib].cols);
                free(batches[ib].catm);
                free(batches[ib].ao0);
                free(batches[ib].ao1);
                free(batches[ib].ccol);
        }
        free(batches);
#ifdef _OPENMP
        for (ia = 0; ia < natm; ia++) {
                omp_destroy_lock(locks + ia);
        }
        free(locks);
#endif
        free(atom_ptr);
        free(atom_shls);
        free(shl_atom);
        free(ao_atom);
        free(shl_infos);
}
