/* Copyright 2014-2026 The PySCF Developers. All Rights Reserved.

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
 * The sums over the AOs of the XC energy's second derivatives at fixed orbitals (hessian.rks._get_exc_deriv2:
 * the terms of the AOs' motion, VXCgrid_d2_diag, VXCgrid_d2_pair and VXCgrid_fxc_dot, and the grid response)
 * and of the grid response of the VV10 energy's (_vv10_grid_response_terms), for one block of grid points:
 *   ao [ncomp_ao,nao,ngrids]   the AO values and their derivatives (PySCF's order of the components), in the
 *                              layout eval_gto writes them: the points of an AO are contiguous
 *   X [nX,nao,ngrids]          X[c] = dm ao[c], the first nX components (4: to first derivatives, 10: to second)
 * The AOs are those that reach the block, sorted by atom: run s (the AOs seg_loc[s]:seg_loc[s+1]) is the AOs
 * of one atom, nseg runs. Every loop over the points is a unit-stride loop over GRID_BLK of them for one AO,
 * and the blocks of points are shared out to the threads in order (the sums of a point do not depend on the
 * number of threads; those over the points are added up thread by thread).
 */

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include "config.h"
#include "vhf/fblas.h"

#define GRID_BLK        256
// VXCgrid_d2_pair: the points of a chunk, and the bytes of the matrices of a chunk for a batch of orbitals
#define PAIR_GRID       16
#define PAIR_BYTES      (1 << 20)

// the AO components d_x d_y (XX, XY, XZ, YY, YZ, ZZ: 4..9) and d_x d_y d_z (10..19)
static const int D2IDX[3][3] = {{4, 5, 6}, {5, 7, 8}, {6, 8, 9}};
static const int D3IDX[3][3][3] = {
        {{10, 11, 12}, {11, 13, 14}, {12, 14, 15}},
        {{11, 13, 14}, {13, 16, 17}, {14, 17, 18}},
        {{12, 14, 15}, {14, 17, 18}, {15, 18, 19}}};

/* out [ncomp,nidx,ngrids] = ao[:,idx] for ao [ncomp,nao,ngrids] */
void VXCgrid_take_ao(double *out, const double *ao, const int *idx,
                     const int ncomp, const int nao, const int nidx, const int ngrids)
{
        const size_t Ng = ngrids;
#pragma omp parallel for schedule(static) collapse(2)
        for (int c = 0; c < ncomp; c++) {
        for (int k = 0; k < nidx; k++) {
                memcpy(out + ((size_t)c * nidx + k) * Ng, ao + ((size_t)c * nao + idx[k]) * Ng,
                       sizeof(double) * Ng);
        } }
}

/*
 * The density and its orbital response (the AOs of an atom move with it), from X[c] = dm ao[c]:
 *   out [natm,3,ncomp,ngrids]: d rho_k / d R_A,D (rho; nabla rho for a GGA; tau for a meta-GGA),
 *       rho:        -2 sum_{mu in A} d_D mu X0
 *       nabla_x rho: -2 sum_{mu in A} (d_D d_x mu X0 + d_D mu X_x)
 *       tau:         -sum_{mu in A} sum_x d_D d_x mu X_x
 *     zero for the atoms without AOs here (seg_atm [nseg]: the atom of each run)
 *   rho [ncomp,ngrids] (or NULL): sum_mu mu X0, 2 sum_mu d_x mu X0, 1/2 sum_mu sum_x d_x mu X_x
 * xctype 0 LDA (ncomp 1; ao to first derivatives, X0 alone), 1 GGA (4; ao to second derivatives, X0 and X_x),
 * 2 meta-GGA (5).
 */
void VXCgrid_orbital_response(double *out, double *rho, const double *ao, const double *X,
                              const int *seg_loc, const int *seg_atm, const int nseg, const int natm,
                              const int xctype, const int ngrids, const int nao)
{
        const size_t Ng = ngrids;
        const size_t stride = Ng * nao;
        const int ncomp = (xctype == 0) ? 1 : ((xctype == 1) ? 4 : 5);
        int *run = malloc(sizeof(int) * (natm > 0 ? natm : 1));
        for (int a = 0; a < natm; a++) {
                run[a] = -1;
        }
        for (int s = 0; s < nseg; s++) {
                run[seg_atm[s]] = s;
        }
#pragma omp parallel for schedule(static)
        for (int g0 = 0; g0 < ngrids; g0 += GRID_BLK) {
                const int n = (g0 + GRID_BLK < ngrids) ? GRID_BLK : ngrids - g0;
                // of the block: rho, sum_mu d_D mu X0 [3], sum_mu sum_x d_x mu X_x
                double r0[GRID_BLK];
                double rx[3][GRID_BLK];
                double rt[GRID_BLK];
                // of an atom: sum_mu d_D mu X0, sum_mu (d_D d_x mu X0 + d_D mu X_x), sum_mu sum_x d_D d_x mu X_x
                double o0[GRID_BLK];
                double og[3][GRID_BLK];
                double ot[GRID_BLK];
                memset(r0, 0, sizeof(double) * n);
                memset(rx, 0, sizeof(rx));
                memset(rt, 0, sizeof(double) * n);
                for (int a = 0; a < natm; a++) {
                        double *o = out + (size_t)a * 3 * ncomp * Ng + g0;  // o[(D*ncomp+k)*Ng + g]
                        const int s = run[a];
                        if (s < 0) {
                                for (int k = 0; k < 3 * ncomp; k++) {
                                        memset(o + k * Ng, 0, sizeof(double) * n);
                                }
                                continue;
                        }
                        const int m0 = seg_loc[s];
                        const int m1 = seg_loc[s+1];
                        for (int m = m0; m < m1; m++) {
                                const double *restrict a0 = ao + (size_t)m * Ng + g0;
                                const double *restrict x0 = X + (size_t)m * Ng + g0;
#pragma omp simd
                                for (int g = 0; g < n; g++) {
                                        r0[g] += a0[g] * x0[g];
                                }
                        }
                        for (int D = 0; D < 3; D++) {
                                memset(o0, 0, sizeof(double) * n);
                                if (xctype == 0) {
                                        for (int m = m0; m < m1; m++) {
                                                const double *restrict aD = ao + (1+D) * stride + (size_t)m * Ng + g0;
                                                const double *restrict x0 = X + (size_t)m * Ng + g0;
#pragma omp simd
                                                for (int g = 0; g < n; g++) {
                                                        o0[g] += aD[g] * x0[g];
                                                }
                                        }
                                } else {
                                        memset(og, 0, sizeof(og));
                                        memset(ot, 0, sizeof(double) * n);
                                        double *restrict og0 = og[0];
                                        double *restrict og1 = og[1];
                                        double *restrict og2 = og[2];
                                        for (int m = m0; m < m1; m++) {
                                                const size_t off = (size_t)m * Ng + g0;
                                                const double *restrict aD = ao + (1+D) * stride + off;
                                                const double *restrict aDx = ao + D2IDX[D][0] * stride + off;
                                                const double *restrict aDy = ao + D2IDX[D][1] * stride + off;
                                                const double *restrict aDz = ao + D2IDX[D][2] * stride + off;
                                                const double *restrict x0 = X + off;
                                                const double *restrict xx = X + stride + off;
                                                const double *restrict xy = X + 2 * stride + off;
                                                const double *restrict xz = X + 3 * stride + off;
#pragma omp simd
                                                for (int g = 0; g < n; g++) {
                                                        o0[g] += aD[g] * x0[g];
                                                        og0[g] += aDx[g] * x0[g] + aD[g] * xx[g];
                                                        og1[g] += aDy[g] * x0[g] + aD[g] * xy[g];
                                                        og2[g] += aDz[g] * x0[g] + aD[g] * xz[g];
                                                        ot[g] += aDx[g] * xx[g] + aDy[g] * xy[g] + aDz[g] * xz[g];
                                                }
                                                if (xctype == 2) {
                                                        const double *restrict xD = X + (1+D) * stride + off;
#pragma omp simd
                                                        for (int g = 0; g < n; g++) {
                                                                rt[g] += aD[g] * xD[g];
                                                        }
                                                }
                                        }
                                }
                                double *restrict oD = o + (size_t)D * ncomp * Ng;
                                double *restrict rD = rx[D];
#pragma omp simd
                                for (int g = 0; g < n; g++) {
                                        oD[g] = -2 * o0[g];
                                        rD[g] += 2 * o0[g];
                                }
                                if (xctype == 0) {
                                        continue;
                                }
                                for (int x = 0; x < 3; x++) {
                                        double *restrict oDx = oD + (size_t)(1+x) * Ng;
                                        const double *restrict t = og[x];
#pragma omp simd
                                        for (int g = 0; g < n; g++) {
                                                oDx[g] = -2 * t[g];
                                        }
                                }
                                if (xctype == 2) {
                                        double *restrict oDt = oD + 4 * Ng;
#pragma omp simd
                                        for (int g = 0; g < n; g++) {
                                                oDt[g] = -ot[g];
                                        }
                                }
                        }
                }
                if (rho != NULL) {
                        memcpy(rho + g0, r0, sizeof(double) * n);
                        if (xctype > 0) {
                                memcpy(rho + Ng + g0, rx[0], sizeof(double) * n);
                                memcpy(rho + 2 * Ng + g0, rx[1], sizeof(double) * n);
                                memcpy(rho + 3 * Ng + g0, rx[2], sizeof(double) * n);
                        }
                        if (xctype == 2) {
                                double *restrict tau = rho + 4 * Ng + g0;
#pragma omp simd
                                for (int g = 0; g < n; g++) {
                                        tau[g] = .5 * rt[g];
                                }
                        }
                }
        }
        free(run);
}

/*
 * The potential u times the motion of the points applied to the orbital response of the density (the d2rho
 * terms of the grid response), summed over the points of each owner and the AOs of each run: for the points g
 * with owner[g] = G (0 <= G < nown; other points are skipped),
 *   out[G,s,D,d] += sum_g sum_{mu in run s} 2 (d_dD mu Vg + d_D mu W_d + Phi3_dD X0 + Phi2_D X_d)
 *                                         + u_tau sum_x (d_dDx mu X_x + d_Dx mu X_dx)        (meta-GGA)
 * with Vg = u0 X0 + sum_x u_x X_x, W_d = u0 X_d + sum_x u_x X_dx, Phi2_D = sum_x u_x d_Dx mu,
 * Phi3_dD = sum_x u_x d_dDx mu; for LDA the summand is 2 u0 (d_dD mu X0 + d_D mu X_d). Minus this is
 * sum_g sum_k u[k,g] d/dr_d (d rho_k / d R_B,D) for the atom B of run s.
 *   ao to third derivatives (to second for LDA), X [10,nao,ngrids] (4 for LDA), u [ncomp,ngrids],
 *   xctype 0 LDA, 1 GGA, 2 meta-GGA; out [nown,nseg,3,3] is added to.
 */
void VXCgrid_d2rho_dot_owner(double *out, const double *ao, const double *X, const double *u,
                             const int *owner, const int nown, const int *seg_loc, const int nseg,
                             const int xctype, const int ngrids, const int nao)
{
        if (ngrids <= 0 || nao <= 0 || nown <= 0 || nseg <= 0) {
                return;
        }
        const size_t Ng = ngrids;
        const size_t stride = Ng * nao;
        const size_t nq = (size_t)nown * nseg * 9;
        const int nthreads = omp_get_max_threads();
        double *qts = calloc(nq * nthreads, sizeof(double));
#pragma omp parallel
{
        double *qt = qts + nq * omp_get_thread_num();
        // of an AO on a block of points: Vg, W_d, Phi2_D, Phi3_dD (the pairs of D2IDX); of a run: the summand
        double vg[GRID_BLK];
        double w[3][GRID_BLK];
        double p2[3][GRID_BLK];
        double p3[6][GRID_BLK];
        double z[9][GRID_BLK];
#pragma omp for schedule(static)
        for (int g0 = 0; g0 < ngrids; g0 += GRID_BLK) {
                const int n = (g0 + GRID_BLK < ngrids) ? GRID_BLK : ngrids - g0;
                // u has ncomp rows: those it lacks are not read
                const double *u0 = u + g0;
                const double *ux = (xctype > 0) ? u + Ng + g0 : u0;
                const double *uy = (xctype > 0) ? u + 2 * Ng + g0 : u0;
                const double *uz = (xctype > 0) ? u + 3 * Ng + g0 : u0;
                const double *ut = (xctype == 2) ? u + 4 * Ng + g0 : u0;
                int skip = 1;
                for (int g = 0; g < n && skip; g++) {
                        if (owner[g0+g] < 0 || owner[g0+g] >= nown) {
                                continue;
                        }
                        skip = u0[g] == 0;
                        if (xctype > 0) {
                                skip = skip && ux[g] == 0 && uy[g] == 0 && uz[g] == 0;
                        }
                        if (xctype == 2) {
                                skip = skip && ut[g] == 0;
                        }
                }
                if (skip) {
                        continue;
                }
                for (int s = 0; s < nseg; s++) {
                        memset(z, 0, sizeof(z));
                        for (int m = seg_loc[s]; m < seg_loc[s+1]; m++) {
                                const size_t off = (size_t)m * Ng + g0;
                                const double *restrict x0 = X + off;
                                if (xctype == 0) {
                                        for (int D = 0; D < 3; D++) {
                                        for (int d = 0; d < 3; d++) {
                                                const double *restrict aD = ao + (1+D) * stride + off;
                                                const double *restrict adD = ao + D2IDX[d][D] * stride + off;
                                                const double *restrict xd = X + (1+d) * stride + off;
                                                double *restrict zz = z[D*3+d];
#pragma omp simd
                                                for (int g = 0; g < n; g++) {
                                                        zz[g] += 2 * u0[g] * (adD[g] * x0[g] + aD[g] * xd[g]);
                                                }
                                        } }
                                        continue;
                                }
                                const double *restrict xx = X + stride + off;
                                const double *restrict xy = X + 2 * stride + off;
                                const double *restrict xz = X + 3 * stride + off;
#pragma omp simd
                                for (int g = 0; g < n; g++) {
                                        vg[g] = u0[g] * x0[g] + ux[g] * xx[g] + uy[g] * xy[g] + uz[g] * xz[g];
                                }
                                for (int d = 0; d < 3; d++) {
                                        const double *restrict xd = X + (1+d) * stride + off;
                                        const double *restrict xdx = X + D2IDX[d][0] * stride + off;
                                        const double *restrict xdy = X + D2IDX[d][1] * stride + off;
                                        const double *restrict xdz = X + D2IDX[d][2] * stride + off;
                                        const double *restrict adx = ao + D2IDX[d][0] * stride + off;
                                        const double *restrict ady = ao + D2IDX[d][1] * stride + off;
                                        const double *restrict adz = ao + D2IDX[d][2] * stride + off;
                                        double *restrict wd = w[d];
                                        double *restrict pd = p2[d];
#pragma omp simd
                                        for (int g = 0; g < n; g++) {
                                                wd[g] = u0[g] * xd[g] + ux[g] * xdx[g] + uy[g] * xdy[g] + uz[g] * xdz[g];
                                                pd[g] = ux[g] * adx[g] + uy[g] * ady[g] + uz[g] * adz[g];
                                        }
                                        for (int D = d; D < 3; D++) {
                                                const double *restrict bx = ao + D3IDX[d][D][0] * stride + off;
                                                const double *restrict by = ao + D3IDX[d][D][1] * stride + off;
                                                const double *restrict bz = ao + D3IDX[d][D][2] * stride + off;
                                                double *restrict pp = p3[D2IDX[d][D]-4];
#pragma omp simd
                                                for (int g = 0; g < n; g++) {
                                                        pp[g] = ux[g] * bx[g] + uy[g] * by[g] + uz[g] * bz[g];
                                                }
                                        }
                                }
                                for (int D = 0; D < 3; D++) {
                                for (int d = 0; d < 3; d++) {
                                        const double *restrict aD = ao + (1+D) * stride + off;
                                        const double *restrict adD = ao + D2IDX[d][D] * stride + off;
                                        const double *restrict xd = X + (1+d) * stride + off;
                                        const double *restrict wd = w[d];
                                        const double *restrict pD = p2[D];
                                        const double *restrict pdD = p3[D2IDX[d][D]-4];
                                        double *restrict zz = z[D*3+d];
#pragma omp simd
                                        for (int g = 0; g < n; g++) {
                                                zz[g] += 2 * (adD[g] * vg[g] + aD[g] * wd[g]
                                                              + pdD[g] * x0[g] + pD[g] * xd[g]);
                                        }
                                        if (xctype != 2) {
                                                continue;
                                        }
                                        const double *restrict cx = ao + D3IDX[d][D][0] * stride + off;
                                        const double *restrict cy = ao + D3IDX[d][D][1] * stride + off;
                                        const double *restrict cz = ao + D3IDX[d][D][2] * stride + off;
                                        const double *restrict aDx = ao + D2IDX[D][0] * stride + off;
                                        const double *restrict aDy = ao + D2IDX[D][1] * stride + off;
                                        const double *restrict aDz = ao + D2IDX[D][2] * stride + off;
                                        const double *restrict xdx = X + D2IDX[d][0] * stride + off;
                                        const double *restrict xdy = X + D2IDX[d][1] * stride + off;
                                        const double *restrict xdz = X + D2IDX[d][2] * stride + off;
#pragma omp simd
                                        for (int g = 0; g < n; g++) {
                                                zz[g] += ut[g] * (cx[g] * xx[g] + cy[g] * xy[g] + cz[g] * xz[g]
                                                                  + aDx[g] * xdx[g] + aDy[g] * xdy[g]
                                                                  + aDz[g] * xdz[g]);
                                        }
                                } }
                        }
                        for (int g = 0; g < n; g++) {
                                const int G = owner[g0+g];
                                if (G < 0 || G >= nown) {
                                        continue;
                                }
                                double *qg = qt + ((size_t)G * nseg + s) * 9;
                                for (int j = 0; j < 9; j++) {
                                        qg[j] += z[j][g];
                                }
                        }
                }
        }
}
        for (int t = 0; t < nthreads; t++) {
                const double *qt = qts + nq * t;
                for (size_t k = 0; k < nq; k++) {
                        out[k] += qt[k];
                }
        }
        free(qts);
}

/*
 * Y[t,a,l,g] = sum_{s,k} O[s,a,k,g] f[s,k,t,l,g]: the kernel f [nspin,ncomp,nspin,ncomp,ngrids] (times the
 * weights) applied to the density responses O [nspin,nrow,ncomp,ngrids] of nrow perturbations; Y as O.
 */
void VXCgrid_fxc_dot(double *Y, const double *O, const double *f,
                     const int nspin, const int nrow, const int ncomp, const int ngrids)
{
        const size_t Ng = ngrids;
        const int nc = nspin * ncomp;
#pragma omp parallel for schedule(static)
        for (int g0 = 0; g0 < ngrids; g0 += GRID_BLK) {
                const int n = (g0 + GRID_BLK < ngrids) ? GRID_BLK : ngrids - g0;
                double y[GRID_BLK];
                for (int a = 0; a < nrow; a++) {
                for (int t = 0; t < nspin; t++) {
                for (int l = 0; l < ncomp; l++) {
                        memset(y, 0, sizeof(double) * n);
                        for (int s = 0; s < nspin; s++) {
                        for (int k = 0; k < ncomp; k++) {
                                const double *restrict o = O + (((size_t)s * nrow + a) * ncomp + k) * Ng + g0;
                                const double *restrict fk = f + ((size_t)(s * ncomp + k) * nc + t * ncomp + l) * Ng + g0;
#pragma omp simd
                                for (int g = 0; g < n; g++) {
                                        y[g] += o[g] * fk[g];
                                }
                        } }
                        memcpy(Y + (((size_t)t * nrow + a) * ncomp + l) * Ng + g0, y, sizeof(double) * n);
                } } }
        }
}

/*
 * The second derivatives of the AOs of one atom in the XC energy's second derivative at fixed orbitals (the
 * "diagonal" terms of hessian.rks): for X[c] = dm ao[c] (c = 0: the values, 1..3: the first derivatives) and
 * the potential u [ncomp,ngrids] (the weights times vxc: of rho; of nabla rho; of tau),
 *   out[s,j] += sum_g sum_{mu in run s} d_xy mu Vg + Phi3_xy X0 + 1/2 u_tau sum_c d_cxy mu X_c
 * with Vg = u0 X0 + sum_c u_c X_c and Phi3_xy = sum_c u_c d_cxy mu, for the pairs j of x, y: XX, XY, XZ, YY,
 * YZ, ZZ (LDA: sum d_xy mu u0 X0). Twice this is sum_g sum_k u_k d2 rho_k / dR_A,x dR_A,y, of the terms with
 * both derivatives on one AO.
 *   ao to third derivatives (to second for LDA), X [4,nao,ngrids] (1 for LDA); out [nseg,6] is added to.
 */
void VXCgrid_d2_diag(double *out, const double *ao, const double *X, const double *u,
                     const int *seg_loc, const int nseg, const int xctype, const int ngrids, const int nao)
{
        if (ngrids <= 0 || nao <= 0 || nseg <= 0) {
                return;
        }
        static const int PAIR[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
        const size_t Ng = ngrids;
        const size_t stride = Ng * nao;
        const size_t nq = (size_t)nseg * 6;
        const int nthreads = omp_get_max_threads();
        double *qts = calloc(nq * nthreads, sizeof(double));
#pragma omp parallel
{
        double *qt = qts + nq * omp_get_thread_num();
        double vg[GRID_BLK];
        double z[6][GRID_BLK];
#pragma omp for schedule(static)
        for (int g0 = 0; g0 < ngrids; g0 += GRID_BLK) {
                const int n = (g0 + GRID_BLK < ngrids) ? GRID_BLK : ngrids - g0;
                // u has ncomp rows: those it lacks are not read
                const double *u0 = u + g0;
                const double *ux = (xctype > 0) ? u + Ng + g0 : u0;
                const double *uy = (xctype > 0) ? u + 2 * Ng + g0 : u0;
                const double *uz = (xctype > 0) ? u + 3 * Ng + g0 : u0;
                const double *ut = (xctype == 2) ? u + 4 * Ng + g0 : u0;
                for (int s = 0; s < nseg; s++) {
                        memset(z, 0, sizeof(z));
                        for (int m = seg_loc[s]; m < seg_loc[s+1]; m++) {
                                const size_t off = (size_t)m * Ng + g0;
                                const double *restrict x0 = X + off;
                                if (xctype == 0) {
#pragma omp simd
                                        for (int g = 0; g < n; g++) {
                                                vg[g] = u0[g] * x0[g];
                                        }
                                        for (int j = 0; j < 6; j++) {
                                                const double *restrict a2 = ao + (4+j) * stride + off;
                                                double *restrict zz = z[j];
#pragma omp simd
                                                for (int g = 0; g < n; g++) {
                                                        zz[g] += a2[g] * vg[g];
                                                }
                                        }
                                        continue;
                                }
                                const double *restrict xx = X + stride + off;
                                const double *restrict xy = X + 2 * stride + off;
                                const double *restrict xz = X + 3 * stride + off;
#pragma omp simd
                                for (int g = 0; g < n; g++) {
                                        vg[g] = u0[g] * x0[g] + ux[g] * xx[g] + uy[g] * xy[g] + uz[g] * xz[g];
                                }
                                for (int j = 0; j < 6; j++) {
                                        const int *d3 = D3IDX[PAIR[j][0]][PAIR[j][1]];
                                        const double *restrict a2 = ao + (4+j) * stride + off;
                                        const double *restrict bx = ao + d3[0] * stride + off;
                                        const double *restrict by = ao + d3[1] * stride + off;
                                        const double *restrict bz = ao + d3[2] * stride + off;
                                        double *restrict zz = z[j];
                                        if (xctype == 1) {
#pragma omp simd
                                                for (int g = 0; g < n; g++) {
                                                        zz[g] += a2[g] * vg[g]
                                                                + (ux[g] * bx[g] + uy[g] * by[g] + uz[g] * bz[g]) * x0[g];
                                                }
                                        } else {
#pragma omp simd
                                                for (int g = 0; g < n; g++) {
                                                        zz[g] += a2[g] * vg[g]
                                                                + (ux[g] * bx[g] + uy[g] * by[g] + uz[g] * bz[g]) * x0[g]
                                                                + .5 * ut[g] * (bx[g] * xx[g] + by[g] * xy[g] + bz[g] * xz[g]);
                                                }
                                        }
                                }
                        }
                        for (int j = 0; j < 6; j++) {
                                double sum = 0;
                                for (int g = 0; g < n; g++) {
                                        sum += z[j][g];
                                }
                                qt[s*6+j] += sum;
                        }
                }
        }
}
        for (int t = 0; t < nthreads; t++) {
                const double *qt = qts + nq * t;
                for (size_t k = 0; k < nq; k++) {
                        out[k] += qt[k];
                }
        }
        free(qts);
}

/*
 * The symmetric 2x2 matrix ((a, b), (b, c)) as rt1 (cs, sn)(cs, sn)^T + rt2 (-sn, cs)(-sn, cs)^T, with the
 * eigenvectors to a few ulps for any a, b, c (the steps of LAPACK's dlaev2)
 */
static void sym2_eigen(const double a, const double b, const double c,
                       double *rt1, double *rt2, double *cs1, double *sn1)
{
        const double sm = a + c;
        const double df = a - c;
        const double adf = fabs(df);
        const double tb = b + b;
        const double ab = fabs(tb);
        const double acmx = (fabs(a) > fabs(c)) ? a : c;
        const double acmn = (fabs(a) > fabs(c)) ? c : a;
        double rt;
        if (adf > ab) {
                rt = adf * sqrt(1 + (ab / adf) * (ab / adf));
        } else if (adf < ab) {
                rt = ab * sqrt(1 + (adf / ab) * (adf / ab));
        } else {
                rt = ab * sqrt(2.);
        }
        int sgn1;
        if (sm < 0) {
                *rt1 = .5 * (sm - rt);
                sgn1 = -1;
                *rt2 = (acmx / *rt1) * acmn - (b / *rt1) * b;
        } else if (sm > 0) {
                *rt1 = .5 * (sm + rt);
                sgn1 = 1;
                *rt2 = (acmx / *rt1) * acmn - (b / *rt1) * b;
        } else {
                *rt1 = .5 * rt;
                *rt2 = -.5 * rt;
                sgn1 = 1;
        }
        int sgn2;
        double cs;
        if (df >= 0) {
                cs = df + rt;
                sgn2 = 1;
        } else {
                cs = df - rt;
                sgn2 = -1;
        }
        if (fabs(cs) > ab) {
                const double ct = -tb / cs;
                *sn1 = 1 / sqrt(1 + ct * ct);
                *cs1 = ct * *sn1;
        } else if (ab == 0) {
                *cs1 = 1;
                *sn1 = 0;
        } else {
                const double tn = -cs / tb;
                *cs1 = 1 / sqrt(1 + tn * tn);
                *sn1 = tn * *cs1;
        }
        if (sgn1 == sgn2) {
                const double tn = *cs1;
                *cs1 = -*sn1;
                *sn1 = tn;
        }
}

/*
 * The quadratic form of a point of VXCgrid_d2_pair in v = (G, H_x, H_y, H_z),
 *   2 u0 G G' + 2 sum_c u_c (G H'_c + H_c G') + u_tau sum_c H_c H'_c,
 * as sum_k sign[k] (t[k].v)(t[k].v'): nrow rows t (LDA 1: G alone; GGA 2: without u_tau; meta-GGA 4). With
 * e the direction of (u_x, u_y, u_z): the two eigenvectors of ((2 u0, 2 |u_c|), (2 |u_c|, u_tau)) in
 * (G, e.H), and u_tau on the two directions of H orthogonal to e.
 */
static void d2_pair_rows(double t[4][4], int sign[4], const double u0, const double ux, const double uy,
                         const double uz, const double ut, const int xctype)
{
        const double a = 2 * u0;
        if (xctype == 0) {
                t[0][0] = sqrt(fabs(a));
                t[0][1] = t[0][2] = t[0][3] = 0;
                sign[0] = (a < 0) ? -1 : 1;
                return;
        }
        const double d = (xctype == 2) ? ut : 0;
        const double b = 2 * sqrt(ux * ux + uy * uy + uz * uz);
        double ex = 1, ey = 0, ez = 0;
        if (b > 0) {
                ex = 2 * ux / b;
                ey = 2 * uy / b;
                ez = 2 * uz / b;
        }
        double rt1, rt2, cs, sn;
        sym2_eigen(a, b, d, &rt1, &rt2, &cs, &sn);
        const double s1 = sqrt(fabs(rt1));
        const double s2 = sqrt(fabs(rt2));
        t[0][0] = s1 * cs;
        t[0][1] = s1 * sn * ex;
        t[0][2] = s1 * sn * ey;
        t[0][3] = s1 * sn * ez;
        sign[0] = (rt1 < 0) ? -1 : 1;
        t[1][0] = -s2 * sn;
        t[1][1] = s2 * cs * ex;
        t[1][2] = s2 * cs * ey;
        t[1][3] = s2 * cs * ez;
        sign[1] = (rt2 < 0) ? -1 : 1;
        if (xctype != 2) {
                return;
        }
        // two unit vectors orthogonal to e and to each other
        const double sg = (ez < 0) ? -1. : 1.;
        const double p = -1 / (sg + ez);
        const double q = ex * ey * p;
        const double sd = sqrt(fabs(d));
        t[2][0] = 0;
        t[2][1] = sd * (1 + sg * ex * ex * p);
        t[2][2] = sd * sg * q;
        t[2][3] = -sd * sg * ex;
        sign[2] = (d < 0) ? -1 : 1;
        t[3][0] = 0;
        t[3][1] = sd * q;
        t[3][2] = sd * (sg + ey * ey * p);
        t[3][3] = -sd * ey;
        sign[3] = sign[2];
}

/*
 * The first derivatives of the AOs of two atoms in the XC energy's second derivative at fixed orbitals (the
 * "pair" terms of hessian.rks with the potential), as sums over the occupied orbitals: for C [nao,nocc], the
 * orbitals times the square roots of their occupations on the AOs of ao (dm = C C^T), and
 *   G^s_x,i(g) = sum_{mu in run s} d_x mu(g) C_mu,i,    H^s_cx,i(g) = sum_{mu in run s} d_c d_x mu(g) C_mu,i,
 *   out[s,x,t,y] += sum_g sum_i 2 u0 G^s_x G^t_y + 2 sum_c u_c (G^s_x H^t_cy + H^s_cx G^t_y)
 *                                + u_tau sum_c H^s_cx H^t_cy
 * = sum_g sum_k u_k d2 rho_k / dR_A,x dR_B,y of the terms with a derivative on each AO of a pair (LDA: the
 * first term; GGA: without the last). The quadratic form of a point is a sum of signed squares (d2_pair_rows),
 * so the sum over the points and orbitals is two rank-k updates (dsyrk) of out for each chunk of PAIR_GRID
 * points and batch of orbitals, whose matrices [3 nseg, rows] stay within PAIR_BYTES.
 *   ao to second derivatives (to first for LDA), u [ncomp,ngrids]; out [nseg,3,nseg,3] is added to.
 */
void VXCgrid_d2_pair(double *out, const double *ao, const double *C, const double *u,
                     const int *seg_loc, const int nseg, const int xctype,
                     const int ngrids, const int nao, const int nocc)
{
        if (ngrids <= 0 || nao <= 0 || nseg <= 0 || nocc <= 0) {
                return;
        }
        const char TRANS_N = 'N';
        const char TRANS_T = 'T';
        const char UPLO_U = 'U';
        const double D0 = 0;
        const double D1 = 1;
        const double DM1 = -1;
        const size_t Ng = ngrids;
        const size_t stride = Ng * nao;
        const int n3 = nseg * 3;
        const int nrow = (xctype == 0) ? 1 : ((xctype == 1) ? 2 : 4);
        const int ncao = (xctype == 0) ? 3 : 9;  // the AO components d_x (1..3) and d_x d_y (4..9)
        int nb = PAIR_BYTES / ((size_t)nrow * n3 * PAIR_GRID * sizeof(double));
        nb = (nb < 4) ? 4 : nb;
        nb = (nb > nocc) ? nocc : nb;
        const size_t kmax = (size_t)nrow * nb * PAIR_GRID;
        const size_t nq = (size_t)n3 * n3;
        const int nthreads = omp_get_max_threads();
        double *qts = calloc(nq * nthreads, sizeof(double));
#pragma omp parallel
{
        double *qt = qts + nq * omp_get_thread_num();
        // the rows of the positive and of the negative squares, [3 nseg, rows]; G and H of a run, [ncao,n,ni]
        double *ap = malloc(sizeof(double) * kmax * n3);
        double *am = malloc(sizeof(double) * kmax * n3);
        double *gs = malloc(sizeof(double) * ncao * nb * PAIR_GRID);
        double tr[PAIR_GRID][4][4];
        // of a row of a point: its place among the positive rows, or -1 - that among the negative
        int dst[PAIR_GRID][4];
        int sign[4];
#pragma omp for schedule(static)
        for (int g0 = 0; g0 < ngrids; g0 += PAIR_GRID) {
                const int n = (g0 + PAIR_GRID < ngrids) ? PAIR_GRID : ngrids - g0;
                int kp = 0;
                int km = 0;
                for (int g = 0; g < n; g++) {
                        const size_t p = g0 + g;
                        d2_pair_rows(tr[g], sign, u[p], (xctype > 0) ? u[Ng+p] : 0, (xctype > 0) ? u[2*Ng+p] : 0,
                                     (xctype > 0) ? u[3*Ng+p] : 0, (xctype == 2) ? u[4*Ng+p] : 0, xctype);
                        for (int k = 0; k < nrow; k++) {
                                if (sign[k] > 0) {
                                        dst[g][k] = kp++;
                                } else {
                                        dst[g][k] = -1 - km++;
                                }
                        }
                }
                for (int i0 = 0; i0 < nocc; i0 += nb) {
                        const int ni = (i0 + nb < nocc) ? nb : nocc - i0;
                        const int Kp = kp * ni;
                        const int Km = km * ni;
                        const size_t gstride = (size_t)n * ni;
                        for (int s = 0; s < nseg; s++) {
                                const int m0 = seg_loc[s];
                                const int nm = seg_loc[s+1] - m0;
                                // gs[c,g,i] = sum_mu C[mu,i0+i] ao[1+c,mu,g0+g]
                                for (int c = 0; c < ncao; c++) {
                                        dgemm_(&TRANS_N, &TRANS_T, &ni, &n, &nm, &D1,
                                               C + (size_t)m0 * nocc + i0, &nocc,
                                               ao + (1+c) * stride + (size_t)m0 * Ng + g0, &ngrids,
                                               &D0, gs + c * gstride, &ni);
                                }
                                for (int x = 0; x < 3; x++) {
                                        double *cp = ap + (size_t)(s*3+x) * Kp;
                                        double *cm = am + (size_t)(s*3+x) * Km;
                                        const double *G = gs + x * gstride;
                                        const double *H0 = (xctype > 0) ? gs + (D2IDX[0][x]-1) * gstride : G;
                                        const double *H1 = (xctype > 0) ? gs + (D2IDX[1][x]-1) * gstride : G;
                                        const double *H2 = (xctype > 0) ? gs + (D2IDX[2][x]-1) * gstride : G;
                                        for (int g = 0; g < n; g++) {
                                        for (int k = 0; k < nrow; k++) {
                                                const int d = dst[g][k];
                                                double *restrict o = (d >= 0) ? cp + (size_t)d * ni
                                                                              : cm + (size_t)(-1 - d) * ni;
                                                const double t0 = tr[g][k][0];
                                                const double *restrict gg = G + (size_t)g * ni;
                                                if (xctype == 0) {
#pragma omp simd
                                                        for (int i = 0; i < ni; i++) {
                                                                o[i] = t0 * gg[i];
                                                        }
                                                        continue;
                                                }
                                                const double t1 = tr[g][k][1];
                                                const double t2 = tr[g][k][2];
                                                const double t3 = tr[g][k][3];
                                                const double *restrict h0 = H0 + (size_t)g * ni;
                                                const double *restrict h1 = H1 + (size_t)g * ni;
                                                const double *restrict h2 = H2 + (size_t)g * ni;
#pragma omp simd
                                                for (int i = 0; i < ni; i++) {
                                                        o[i] = t0 * gg[i] + t1 * h0[i] + t2 * h1[i] + t3 * h2[i];
                                                }
                                        } }
                                }
                        }
                        if (Kp > 0) {
                                dsyrk_(&UPLO_U, &TRANS_T, &n3, &Kp, &D1, ap, &Kp, &D1, qt, &n3);
                        }
                        if (Km > 0) {
                                dsyrk_(&UPLO_U, &TRANS_T, &n3, &Km, &DM1, am, &Km, &D1, qt, &n3);
                        }
                }
        }
        free(ap);
        free(am);
        free(gs);
}
        // the triangle dsyrk writes, to both
        for (int t = 0; t < nthreads; t++) {
                const double *qt = qts + nq * t;
                for (int j = 0; j < n3; j++) {
                        for (int i = 0; i < j; i++) {
                                out[(size_t)i * n3 + j] += qt[(size_t)j * n3 + i];
                                out[(size_t)j * n3 + i] += qt[(size_t)j * n3 + i];
                        }
                        out[(size_t)j * n3 + j] += qt[(size_t)j * n3 + j];
                }
        }
        free(qts);
}
