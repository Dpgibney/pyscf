#!/usr/bin/env python
# Copyright 2026 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

'''
Seminumerical exchange for the terms of a Hessian at fixed orbitals: the second
derivatives of the exchange energy and the derivatives of the K matrix, the
orbitals being those of an SCF with any exchange (hessian.rhf.HessianBase
.sgx_deriv). They approximate the derivative integrals of the exact exchange;
they are not the derivatives of the SGX energy, so there are no terms from the
weights and the positions of the grid or from the overlap fitting.

With (pq|rs) ~ sum_g w_g X_p(g) X_q(g) A_rs(g), A_rs(g) = (r s|1/|r-g|), the
exchange energy of a density D = C C^T (the orbitals of one spin) is

    E[D] = sum_pqrs (pq|rs) D_pr D_qs ~ sum_g w_g F_g^T A(g) F_g,   F_rg = sum_p X_pg D_pr

The nuclear derivatives are taken on the analytic pair r, s wherever the term
allows it: A and its derivatives are smooth on the grid, the derivatives of the
basis functions at the points are not (the second derivatives with both on
one charge distribution are 3 to 5 times less accurate with the derivatives on
the grid pair). With d = nabla of the electron, the negative of the nuclear
derivative,

    H[3a+x,n,g] = sum_{l in a} (d_x l n|g) F_lg + [n in a] sum_l (d_x n l|g) F_lg

is the derivative of G = A F for the functions of atom a, and

    dK/dR_ax = -(K' + K'^T),    K'_mn = sum_g w_g X_mg H[3a+x,n,g]

The second derivatives for two atoms a != b, by where the derivatives sit:
    both in one charge distribution (on two functions):
        T2[ax,by]  = sum_g w_g sum_{r in a, s in b} F_rg (d_x r d_y s|g) F_sg
    one in each: the first can only be on the grid pair,
        M34[ax,by] = sum_g w_g sum_r FA_rg[x] H[3b+y,r,g],
        FA_rg[x] = sum_{p in a} d_x X_pg D_pr
    d2 E / dR_ax dR_by = 4 T2 + 2 (M34 + M34^T)
The blocks a == b follow from translational invariance, as in
hessian.rhf.hess_jk_energy. Not using it and taking both derivatives of one
function on the grid loses three orders of magnitude in accuracy: the
quadrature errors of the one-centre terms are large and cancel in the sum rule.

The overlap fitting of SGX (fit_ovlp) is applied to the derivative of K, on the
function of the grid pair that is contracted with the density: X S_n^-1 S in
place of X in F, S_n the overlap matrix on the grid. Its derivative is not
taken, as the fitted functions stand for the exact ones. The second
derivatives of the energy are evaluated with the plain functions, which is no
less accurate there.

Hessians with these terms on grid level 2 against those with the exact
exchange (def2-TZVPD): frequencies within 0.07 cm^-1 for three small
molecules, within 0.14 cm^-1 (rms 0.02 to 0.04) for a 16-atom radical and two
saddle points, nearly all of it from the second derivatives of the energy. The
error is that of the quadrature: 0.13, 0.016 and 0.001 cm^-1 on levels 3, 4
and 5 for one of the saddle points, and 3.3 cm^-1 on level 1, which is too
coarse.

The kernel (lib/vhf/nr_sgx_hess.c) evaluates the integrals of the shell pairs
of an atom on a batch of points once for all densities and contracts H where
it is made, so H is never held for more than one atom and one batch.
'''

import ctypes
import numpy
from pyscf import lib
from pyscf import gto
from pyscf import __config__
from pyscf.lib import logger
from pyscf.scf import _vhf
from pyscf.dft.gen_grid import BLKSIZE
from pyscf.sgx import sgx_jk
from pyscf.sgx.sgx_jk import SGX_BLKSIZE

# The overlap fitting for the derivative of K where the SGX object has it
# (fit_ovlp). It matters in a basis with diffuse functions, for the elements
# between occupied and virtual orbitals: a 16-atom radical with def2-TZVPD
# (smallest eigenvalue of the overlap matrix 6e-7) on grid level 2: errors up
# to 6.5e-4 without it, 1.9e-5 with it (1.0e-4 on level 3 without it).
OVLP_FIT = True
# The most batches of SGX_BLKSIZE points in a block of the driver, and the
# memory (MB) of a block of more than one batch
BLOCK_BATCHES = 32
BLOCK_MEMORY = 400


def _k_deriv(sgx, mos_occ, direct_scf_tol, with_ek, with_kocc, with_ao, max_memory, log):
    '''get_k_deriv for the operator of sgx.mol'''
    mol = sgx.mol
    grids = sgx.grids
    natm = mol.natm
    nao = mol.nao
    n3 = 3 * natm
    nset = len(mos_occ)
    mos_occ = [numpy.asarray(c, order='C') for c in mos_occ]
    nocc = [c.shape[1] for c in mos_occ]

    sgx_jk._require_pjs(sgx, direct_scf_tol)
    sgxdat = sgx._pjs_data
    screen_index = sgxdat.get_loop_data(nset=nset, with_pair_mask=False, grad=True)[1]
    ao_loc = numpy.asarray(mol.ao_loc_nr(), dtype=numpy.int32)
    ngrids = grids.weights.size
    # The shell pairs of a batch of points are screened as those of SGX's K of
    # these densities, with sgx's thresholds
    if sgxdat._pair_tol is not None:
        sgxdat._this.etol = sgxdat._pair_tol
    # The overlap fitting of SGX (fit_ovlp), here for one function of the grid
    # pair, the one contracted with the density: X S_n^-1 S in place of X, whose
    # overlaps on the grid with all the basis functions are the analytic ones
    mos_grid = mos_occ
    if sgxdat.fit_ovlp and OVLP_FIT:
        proj = sgxdat._overlap_correction_matrix
        if sgxdat.sym_ovlp:
            # SGX's symmetric fit keeps 1/2 (S_n^-1 S + 1)
            proj = 2 * proj - numpy.eye(nao)
        mos_grid = [numpy.asarray(proj.dot(c), order='C') for c in mos_occ]
        proj = None

    # The sets of F the kernel takes: those of the plain functions for the second
    # derivatives, then those of the fitted ones for the derivative of K
    fit = mos_grid is not mos_occ
    with_k = with_kocc or with_ao
    nf_plain = nset if (with_ek or not fit) else 0
    nf = nf_plain + (nset if (fit and with_k) else 0)
    # the first set of the derivative of K
    kf = nf - nset

    # points per block, whole batches of SGX_BLKSIZE: F, the basis functions at the
    # points (with their gradients for the second derivatives), their copies in
    # eval_gto and in the driver, the orbitals. The driver shares the pairs of
    # a batch and an atom among the threads, so a block should hold several
    # batches; its threads take 24 nf nao SGX_BLKSIZE bytes each besides.
    ncomp = 4 if with_ek else 1
    mem = (sgx.max_memory if max_memory is None else max_memory) - lib.current_memory()[0]
    mem = min(BLOCK_MEMORY, max(0, .5 * mem))
    per_point = 8e-6 * ((nf + 3 * ncomp) * nao + sum(nocc) * (1 + nao / SGX_BLKSIZE))
    blksize = int(min(mem / per_point, BLOCK_BATCHES * SGX_BLKSIZE))
    blksize = min(ngrids, max(1, blksize // SGX_BLKSIZE) * SGX_BLKSIZE)

    intor_ip = mol._add_suffix('int1e_grids_ip')
    intor_ipvip = mol._add_suffix('int1e_grids_ipvip')
    opt_ip = _vhf.make_cintopt(mol._atm, mol._bas, mol._env, intor_ip)
    opt_ipvip = _vhf.make_cintopt(mol._atm, mol._bas, mol._env, intor_ipvip) if with_ek else lib.c_null_ptr()
    f_ip = _vhf._fpointer(intor_ip)
    f_ipvip = _vhf._fpointer(intor_ipvip) if with_ek else lib.c_null_ptr()
    drv = _vhf.libcvhf.SGXnr_hess_k_drv
    drv.restype = None
    atm, bas = mol._atm, mol._bas
    deriv = 'GTOval_cart' if mol.cart else 'GTOval_sph'
    if with_ek:
        deriv += '_deriv1'

    def pointers(arrays):
        if arrays is None:
            return None
        return (ctypes.c_void_p * nset)(*[a.ctypes.data for a in arrays])

    t2 = numpy.zeros((natm, natm, 3, 3))
    m34 = numpy.zeros((n3, n3))
    p1 = p2 = pao = None
    if with_kocc:
        # [3natm,nocc,nao] and [3natm,nao,nocc]
        p1 = [numpy.zeros((n3 * no, nao)) for no in nocc]
        p2 = [numpy.zeros((n3 * nao, no)) for no in nocc]
    if with_ao:
        pao = [numpy.zeros((n3 * nao, nao)) for no in nocc]
    c_nocc = (ctypes.c_int * nset)(*nocc)
    t_ao = t_drv = 0
    prog = logger.Progress(sgx, 'seminumerical exchange derivatives', ngrids)
    for i0, i1 in prog.ranges(lib.prange(0, ngrids, blksize)):
        t0 = logger.perf_counter()
        ng = i1 - i0
        coords = grids.coords[i0:i1]
        weights = numpy.ascontiguousarray(grids.weights[i0:i1])
        mask = screen_index[i0 // BLKSIZE:]
        ao = numpy.asarray(mol.eval_gto(deriv, coords, non0tab=mask), order='C').reshape(ncomp, ng, nao)
        # the occupied orbitals at the points, and F of the plain and of the fitted functions
        phi = [numpy.asarray(lib.dot(ao[0], c), order='C') for c in mos_occ]
        fg = numpy.empty((nf, nao, ng))
        for s in range(nset):
            if nf_plain:
                lib.dot(mos_occ[s], phi[s].T, c=fg[s])
            if nf > nf_plain:
                lib.dot(mos_occ[s], lib.dot(ao[0], mos_grid[s]).T, c=fg[nf_plain+s])
        env = numpy.append(mol._env, coords.ravel())
        env[gto.NGRIDS] = ng
        env[gto.PTR_GRIDS] = mol._env.size
        t1 = logger.perf_counter()
        sgxdat.set_block(i0 // SGX_BLKSIZE, weights, None)
        try:
            drv(f_ip, f_ipvip, fg.ctypes.data_as(ctypes.c_void_p),
                t2.ctypes.data_as(ctypes.c_void_p),
                m34.ctypes.data_as(ctypes.c_void_p) if with_ek else None,
                pointers(p1), pointers(p2), pointers(pao), pointers(mos_occ),
                ao.ctypes.data_as(ctypes.c_void_p), pointers(phi), c_nocc,
                ctypes.c_int(nset), ctypes.c_int(nf), ctypes.c_int(nf_plain), ctypes.c_int(kf),
                ctypes.c_int(SGX_BLKSIZE),
                ao_loc.ctypes.data_as(ctypes.c_void_p), opt_ip, opt_ipvip,
                ctypes.byref(sgxdat._this),
                atm.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(natm),
                bas.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(mol.nbas),
                env.ctypes.data_as(ctypes.c_void_p))
        finally:
            sgxdat.unset_block()
        fg = ao = phi = None
        t2_ = logger.perf_counter()
        t_ao += t1 - t0
        t_drv += t2_ - t1
    log.debug1('seminumerical exchange derivatives on %d points (wall): AO values and F %.2f s, '
               'integrals and their contractions %.2f s', ngrids, t_ao, t_drv)

    ek = None
    if with_ek:
        m = m34.reshape(natm, 3, natm, 3).transpose(0, 2, 1, 3)
        ek = 2 * t2 + m + m.transpose(1, 0, 3, 2)
        for ia in range(natm):
            # translational invariance; the antisymmetric part of the sum is quadrature error
            ek[ia, ia] = 0
            d = -ek[ia].sum(axis=0)
            ek[ia, ia] = (d + d.T) * .5
    kocc = None
    if with_kocc:
        kocc = [-(p1[s].reshape(natm, 3, nocc[s], nao).transpose(0, 1, 3, 2)
                  + p2[s].reshape(natm, 3, nao, nocc[s])) for s in range(nset)]
    kao = None
    if with_ao:
        kao = []
        for s in range(nset):
            # pao[n,nu,mu] = sum_g X_mu w H[n,nu]: K' transposed
            k = pao[s].reshape(natm, 3, nao, nao)
            kao.append(-(k + k.transpose(0, 1, 3, 2)))
    return ek, kocc, kao


def get_k_deriv(sgx, mos_occ, omega=None, mix=None,
                direct_scf_tol=getattr(__config__, 'scf_hf_SCF_direct_scf_tol', 1e-13),
                with_ek=True, with_kocc=True, with_ao=False, max_memory=None, verbose=None):
    '''The exchange terms of a Hessian at fixed orbitals on the grid of the SGX
    object sgx, for the densities D_s = C_s C_s^T of the occupied orbitals
    mos_occ = [C_s] of each spin (one array for the two equal spins of a
    restricted calculation, whose results below are those of one spin):

    ek [natm,natm,3,3]: sum_s 1/2 d2 E[D_s] / dR_a dR_b at fixed D_s, E[D] =
        sum_pqrs (pq|rs) D_pr D_qs: the ek of hessian.rhf.hess_jk_energy with
        k_fac = 2 and the spin densities (twice this value for a restricted
        calculation given one spin).
    kocc: for each spin [natm,3,nao,nocc], (dK[D_s]/dR_a) C_s of K[D]_mn =
        sum_kl (mk|nl) D_kl.
    kao (with_ao): for each spin [natm,3,nao,nao], dK[D_s]/dR_a.

    With mix = (c_full, c_lr) and omega: for the operator c_full/r12 + c_lr
    erf(omega r12)/r12, from one evaluation of the mixed-range integrals where
    the integral library has them, else from two. With omega alone: for
    erf(omega r12)/r12. Returns (ek, kocc, kao), None for what was not asked.
    '''
    log = logger.new_logger(sgx, verbose)
    t0 = (logger.process_clock(), logger.perf_counter())
    args = (direct_scf_tol, with_ek, with_kocc, with_ao, max_memory, log)
    if omega is None or omega == 0:
        assert mix is None
        out = _k_deriv(sgx, mos_occ, *args)
    elif mix is None:
        with sgx._with_rsh_df(omega) as rsh_df:
            out = _k_deriv(rsh_df, mos_occ, *args)
    elif sgx_jk.mixed_range_supported():
        with sgx._with_rsh_df(omega, mix) as rsh_df:
            out = _k_deriv(rsh_df, mos_occ, *args)
    else:
        out = None
        for c, om in ((mix[0], None), (mix[1], omega)):
            if c == 0:
                continue
            part = get_k_deriv(sgx, mos_occ, om, None, *args[:-1], verbose=log)
            part = [None if v is None else
                    (v * c if isinstance(v, numpy.ndarray) else [u * c for u in v]) for v in part]
            if out is None:
                out = part
            else:
                out = [a if b is None else
                       (a + b if isinstance(a, numpy.ndarray) else [u + w for u, w in zip(a, b)])
                       for a, b in zip(out, part)]
        out = tuple(out)
    log.timer('seminumerical exchange derivatives', *t0)
    return out
