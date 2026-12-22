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
 * The sums over the AOs of the grid response of the XC and VV10 energies' second derivatives
 * (hessian.rks._get_exc_deriv2_grid_response, _vv10_grid_response_terms), for one block of grid points:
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
#include <omp.h>
#include "config.h"

#define GRID_BLK        256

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
