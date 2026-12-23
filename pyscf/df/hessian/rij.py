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
The Coulomb terms of a Hessian at fixed orbitals with the density fitted
(RI-J), integral-direct, by the J-engine of df_jk (lib/vhf/rij_engine.c):
the second derivatives of the Coulomb energy and the derivatives of the J
matrix, for the orbitals of an SCF with any J (hessian.rhf.HessianBase
.sgx_deriv_auxbasis).

With gam_P = sum_ij D_ij (ij|P), V_PQ = (P|Q), c = V^-1 gam:

    E_J = 1/2 gam^T V^-1 gam,           J_ij = sum_P (ij|P) c_P

and, for the nuclear coordinates x, y at fixed D, with r^x = gam^x - V^x c,

    J^x_ij   = sum_P (ij|P)^x c_P + sum_P (ij|P) (V^-1 r^x)_P
    E_J^xy   = c.gam^xy - 1/2 c^T V^xy c + r^x^T V^-1 r^y

The engine has no derivative integrals: the derivative of an AO is a
combination of the functions of two shells, of l+1 and l-1, and that of an
auxiliary function a function with Hermite components of order l+1
(df.grad.rhf._get_j_engine), so every term is a pass of the engine over
pairs of such shells, without an (ij|P) array. The blocks of the second
derivatives of one atom with itself follow from translational invariance,
which leaves only the terms with the two derivatives on different
functions: no second derivatives of a function are needed.

The last term of E_J^xy is the Coulomb energy of the fitted derivative of the
density, so the auxiliary basis has to fit that derivative as well as the
density: aug_etb_deriv below.
'''

import ctypes
import numpy
import scipy.linalg
from pyscf import gto
from pyscf import lib
from pyscf.lib import logger
from pyscf.df import addons
from pyscf.df import df_jk
from pyscf.df.grad import rhf as df_grad_rhf

# The memory (MB) the Cartesian matrices of one chunk of fitted densities may take
MANY_MEMORY = 400


def _drv_many(npass, out, dms, cfit, pairs, qpair, cutoff, ao_loc, atm, bas, env,
              auxatm, auxbas, auxenv, aux_loc, qaux, c2s, c2s_off):
    '''RIJdrv_many of rij_engine.c for the given shells and pairs: pass 1,
    out[nset,naux] of the blocks [ish,jsh] of dms[nset,nao,nao] (twice those of
    ish != jsh), or pass 2, out[nset,nao,nao] of cfit[nset,naux], both
    triangles of the pairs.'''
    from pyscf.scf import _vhf
    order = numpy.asarray(numpy.argsort(-qaux, kind='stable'), dtype=numpy.int32)
    qaux = numpy.ascontiguousarray(qaux)
    pairs = numpy.asarray(pairs, dtype=numpy.int32, order='C')
    qpair = numpy.ascontiguousarray(qpair)
    nset = len(out)
    fn = _vhf.libcvhf.RIJdrv_many
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_int(npass), out.ctypes.data_as(ctypes.c_void_p),
        dms.ctypes.data_as(ctypes.c_void_p) if dms is not None else None,
        cfit.ctypes.data_as(ctypes.c_void_p) if cfit is not None else None,
        ctypes.c_int(nset),
        pairs.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(pairs.shape[0]),
        qpair.ctypes.data_as(ctypes.c_void_p), ctypes.c_double(cutoff),
        ao_loc.ctypes.data_as(ctypes.c_void_p),
        atm.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(atm.shape[0]),
        bas.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(bas.shape[0]),
        env.ctypes.data_as(ctypes.c_void_p),
        auxatm.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(auxatm.shape[0]),
        auxbas.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(auxbas.shape[0]),
        auxenv.ctypes.data_as(ctypes.c_void_p),
        aux_loc.ctypes.data_as(ctypes.c_void_p),
        qaux.ctypes.data_as(ctypes.c_void_p), order.ctypes.data_as(ctypes.c_void_p),
        c2s.ctypes.data_as(ctypes.c_void_p), c2s_off.ctypes.data_as(ctypes.c_void_p))
    if err != 0:
        raise NotImplementedError('angular momentum beyond the J-engine')
    return out


def aug_etb_deriv(mol, beta=None):
    '''The even-tempered auxiliary basis of df.aug_etb(mol, beta) (beta None:
    its default) with the functions that the derivative of the density takes.

    df.aug_etb gives the angular momentum L of an element the exponents of the
    products of two of its AOs that reach L. The nuclear derivative of such a
    product has components of L+1 with the same exponents, and the second
    derivatives of E_J hold the Coulomb energy of the fitted derivative,
    r^x^T V^-1 r^y: what the basis misses of the derivative lowers the
    Hessian by the self-repulsion of that residual. So here each L has the
    exponents of L-1 as well, and there is one more L, with those of the
    highest: 1.7 to 1.8 times the functions of a molecule with heavy atoms,
    2.2 to 2.3 times those of hydrogen.

    It matters most where an atom has no neighbour with more functions. A
    molecule of hydrogen atoms alone, H + H2 at its saddle point with
    def2-TZVP (wB97M-V): the bending mode 1.20 cm^-1 low with df.aug_etb as
    the fitting basis of the Coulomb terms, 0.002 cm^-1 off with this one
    (0.22 with the exponents but not the higher L, 1.12 with the higher L
    alone); with def2-TZVPD 0.17 and 0.003. Water dimer, formamide and PClH2
    with def2-TZVPD: 0.06, 0.10 and 0.04 cm^-1 with df.aug_etb, 0.014, 0.04
    and 0.002 with this one. A 16-atom radical with def2-TZVPD: 3611
    functions for 2066, the two calls of get_j_deriv for a Hessian in 13.5 s
    for 7.6 s on 8 cores, their largest errors 2.6e-6 for 1.2e-5 (second
    derivatives) and 2.0e-6 for 1.1e-5 (derivative of J between occupied and
    virtual orbitals).
    '''
    if beta is None:
        beta = addons.aug_etb.__defaults__[0]
    log_beta = numpy.log(beta)
    basis = {}
    for symb in {a[0] for a in mol._atom}:
        if symb in mol._basis:
            ao_basis = mol._basis[symb]
        else:
            ao_basis = mol._basis[addons._rm_digit(symb)]
        etb = addons._aug_etb_element(gto.charge(symb), ao_basis, beta)
        if not etb:
            raise RuntimeError(f'Failed to generate even-tempered auxbasis for {symb}')
        emin = {l: e for l, n, e, _ in etb}
        emax = {l: e * beta**(n - 1) for l, n, e, _ in etb}
        wide = []
        for l in range(max(emin) + 2):
            ls = [k for k in (l - 1, l) if k in emin]
            if ls:
                e0 = min(emin[k] for k in ls)
                e1 = max(emax[k] for k in ls)
                # the exponents e0 beta^i up to e1 or the first beyond it
                n = int(numpy.ceil(numpy.log(e1 / e0) / log_beta - 1e-8)) + 1
                wide.append((l, n, e0, beta))
        basis[symb] = gto.expand_etbs(wide)
    return basis


def _deriv_rows(v, idx_up, idx_down, fac_down, x):
    '''The rows of the derivative along x of each Cartesian function from the
    rows v[m] of the functions of the derivative shells'''
    out = v[idx_up[:,x]]
    out += fac_down[:,x,None] * v[idx_down[:,x]]
    return out


def _solve(data, b):
    '''V^-1 b for the columns of b'''
    if data.j2c_type == 'cd':
        return scipy.linalg.cho_solve(data.j2c, b)
    return scipy.linalg.solve(data.j2c, b)


def get_j_deriv(mol, auxmol, dm, direct_scf_tol=1e-13, with_ej=True, with_vj=True,
                vj_out=None, verbose=None):
    '''The RI-J Coulomb terms of a Hessian at the fixed density matrix dm (the
    total density, real and symmetric) in the auxiliary basis of auxmol:

    ej [natm,natm,3,3]: the second derivatives of E_J = 1/2 tr(D J[D]) with
        the nuclear coordinates at fixed D (hessian.rhf._partial_hess_2e's).
    vj [natm,3,nao,nao]: the derivatives of J[D] with those of each atom. With
        vj_out, a list of arrays or of lists of the matrices [3,nao,nao] of
        each atom, they are added to each of those instead (vj is None).

    Returns (ej, vj), None for what was not asked. NotImplementedError for
    Cartesian functions and shells beyond the engine.
    '''
    from pyscf.scf import _vhf
    log = logger.new_logger(mol, verbose)
    t0 = t1 = (logger.process_clock(), logger.perf_counter())
    if mol.cart or auxmol.cart or mol.omega != 0 or not hasattr(_vhf.libcvhf, 'RIJdrv_many'):
        raise NotImplementedError('the J-engine takes spherical functions and the Coulomb operator')
    data = df_jk._RIJEngineData(mol, auxmol, direct_scf_tol)
    cutoff = data.direct_scf_tol
    natm = mol.natm
    nao = mol.nao
    naux = auxmol.nao
    c2s = data.c2s_ao
    nc = data.ao_loc[-1]
    nb = len(data.bas)
    aux_loc = data.aux_loc
    naux_shl = len(data.auxbas)
    aux_args = (data.auxatm, data.auxbas, data.auxenv, aux_loc)

    d = numpy.asarray(dm)
    assert d.ndim == 2
    d = (d + d.T) * .5
    dc = numpy.ascontiguousarray(lib.ddot(c2s, lib.ddot(d, c2s.T)))

    # the atoms of the Cartesian AOs and of the auxiliary functions
    ao_atom = numpy.repeat(data.bas[:,gto.ATOM_OF], data.ao_loc[1:] - data.ao_loc[:-1])
    ao_slices = [numpy.nonzero(ao_atom == ia)[0] for ia in range(natm)]
    aux_shl_atom = data.auxbas[:,gto.ATOM_OF]
    aux_atom = numpy.repeat(aux_shl_atom, aux_loc[1:] - aux_loc[:-1])
    aux_slices = [numpy.nonzero(aux_atom == ia)[0] for ia in range(natm)]

    # the fitted density
    gam = data.drv(1, numpy.empty(naux), dc, None, data.qaux)
    cfit = numpy.ascontiguousarray(_solve(data, gam))
    cmax = numpy.array([abs(cfit[i0:i1]).max() for i0, i1 in zip(aux_loc[:-1], aux_loc[1:])])
    qaux_c = data.qaux * cmax

    # the shells of the derivatives of the AOs: bas, then l+1, then l-1
    bas1, env1, idx_up, idx_down, fac_down = df_grad_rhf._rij_deriv_ao_shells(data.bas, data.env)
    loc1 = gto.moleintor.make_loc(bas1, 'cart').astype(numpy.int32)
    n1 = loc1[-1]
    nb1 = len(bas1)
    mol1 = mol.copy()
    mol1._bas = bas1
    mol1._env = env1
    mol1.cart = True
    opt = _vhf._VHFOpt(mol1, 'int2e', 'CVHFnrs8_prescreen', direct_scf_tol=cutoff)
    opt.init_cvhf_direct(mol1, 'int2e', 'CVHFnr_int2e_q_cond')
    q1 = numpy.asarray(opt.q_cond).reshape(nb1, nb1)
    opt = None
    shl_atom1 = bas1[:,gto.ATOM_OF]
    ao1_args = (loc1, data.atm, bas1, env1)
    # the pairs of a derivative shell with a shell of mol
    qmax = data.qaux.max()
    ish, jsh = numpy.nonzero(q1[nb:,:nb] * qmax > cutoff)
    pairs_d = numpy.vstack((ish + nb, jsh)).T
    qpair_d = q1[ish+nb,jsh]

    # the auxiliary shells of the derivatives with the centers of the functions
    auxbas1, auxenv1, tables = df_grad_rhf._rij_deriv_aux_shells(data.auxbas, data.auxenv,
                                                                 data.c2s, data.c2s_off)
    aux_loc1 = gto.moleintor.make_loc(auxbas1, 'sph').astype(numpy.int32)
    naux1 = aux_loc1[-1]
    aux_idx = numpy.hstack([numpy.arange(p0, p0 + (i1 - i0))
                            for p0, i0, i1 in zip(aux_loc1[:-1], aux_loc[:-1], aux_loc[1:])])
    aux1_args = (data.auxatm, auxbas1, auxenv1, aux_loc1)

    # dm1[x,m,j] = sum_k T_x[m,k] D[k,j]: the density between the functions m of the derivative
    # shells and the AOs j, so that sum_mj dm1[x,m,j] (mj|P) = sum_kj D[k,j] (d_x k j|P)
    dm1 = numpy.zeros((3, n1, n1))
    for x in range(3):
        numpy.add.at(dm1[x], idx_up[:,x], numpy.pad(dc, ((0, 0), (0, n1 - nc))))
        numpy.add.at(dm1[x], idx_down[:,x], numpy.pad(dc * fac_down[:,x,None], ((0, 0), (0, n1 - nc))))

    # g1[A,x,P] = 2 sum_{k in A} sum_j D_kj (d_x k j|P), gp[A,x,y,P] the same with d/dC_y P
    g1 = numpy.empty((natm, 3, naux))
    gp = numpy.empty((natm, 3, 3, naux)) if with_ej else None
    for ia in range(natm):
        on_a = shl_atom1[pairs_d[:,0]] == ia
        pa = pairs_d[on_a]
        qa = qpair_d[on_a]
        _drv_many(1, g1[ia], dm1, None, pa, qa, cutoff, *ao1_args, *aux_args,
                  data.qaux, data.c2s, data.c2s_off)
        if with_ej:
            for y in range(3):
                g = _drv_many(1, numpy.empty((3, naux1)), dm1, None, pa, qa, cutoff, *ao1_args,
                              *aux1_args, data.qaux, *tables[y])
                gp[ia,:,y] = g[:,aux_idx]
    dm1 = None
    t1 = log.timer_debug1('RI-J derivatives: fitted densities of the AO derivatives', *t1)

    # dgam[x,P] = sum_ij D_ij (ij|d/dC_x P)
    dgam = numpy.empty((3, naux))
    for x in range(3):
        g = df_jk._rij_drv(1, numpy.empty(naux1), dc, None, data.pairs, data.qpair, cutoff,
                           data.ao_loc, data.atm, data.bas, data.env, *aux1_args, data.qaux,
                           *tables[x])
        dgam[x] = g[aux_idx]

    # r[A,x] = gam^x - V^x c for the nuclear coordinates of atom A: with drho[x,P] = (d_x P|Q) c_Q
    # and u[A,x,P] = sum_{Q in A} (d_x Q|P) c_Q,
    #       r[A,x,P] = - g1[A,x,P] + [P in A] (dgam + drho)[x,P] + u[A,x,P]
    r = -g1
    g1 = None
    auxslices = auxmol.aoslice_by_atom()
    ev2 = numpy.zeros((natm, natm, 3, 3))
    for ia in range(natm):
        s0, s1, p0, p1 = auxslices[ia]
        if p1 == p0:
            continue
        int2c = auxmol.intor('int2c2e_ip1', shls_slice=(s0, s1, 0, auxmol.nbas))
        r[ia,:,p0:p1] += dgam[:,p0:p1] + lib.einsum('xpq,q->xp', int2c, cfit)
        r[ia] += lib.einsum('xqp,q->xp', int2c, cfit[p0:p1])
        int2c = None
        if with_ej:
            # - sum_{P in A, Q in B} c_P (d_x P|d_y Q) c_Q
            int2c = auxmol.intor('int2c2e_ip1ip2', shls_slice=(s0, s1, 0, auxmol.nbas))
            t = lib.einsum('p,zpq->zq', cfit[p0:p1], int2c) * cfit
            int2c = None
            for ja in range(natm):
                q0, q1_ = auxslices[ja][2:]
                ev2[ia,ja] -= t[:,q0:q1_].sum(axis=1).reshape(3, 3)
    t1 = log.timer_debug1('RI-J derivatives: two-center terms', *t1)

    # V^-1 r
    r = r.reshape(natm * 3, naux)
    cr = numpy.ascontiguousarray(_solve(data, r.T).T)

    ej = None
    if with_ej:
        # (d_x k d_y j|rho) on the pairs of derivative shells of different atoms
        i, j = numpy.tril_indices(nb1 - nb, -1)
        i += nb
        j += nb
        keep = (shl_atom1[i] != shl_atom1[j]) & (q1[i,j] * qaux_c.max() > cutoff)
        pairs = numpy.vstack((i[keep], j[keep])).T
        v2 = df_jk._rij_drv(2, numpy.empty((n1, n1)), None, cfit, numpy.asarray(pairs, dtype=numpy.int32, order='C'),
                            numpy.ascontiguousarray(q1[i[keep],j[keep]]), cutoff, *ao1_args, *aux_args,
                            qaux_c, data.c2s, data.c2s_off)
        e = numpy.zeros((natm, 3, natm, 3))
        for x in range(3):
            v2x = _deriv_rows(v2, idx_up, idx_down, fac_down, x)
            for y in range(3):
                z = _deriv_rows(v2x.T, idx_up, idx_down, fac_down, y).T
                z *= dc
                # 2 sum_{k in A, j in B} D_kj (d_x k d_y j|rho)
                for ia in range(natm):
                    za = z[ao_slices[ia]]
                    for ja in range(natm):
                        e[ia,x,ja,y] += 2 * za[:,ao_slices[ja]].sum()
        v2 = v2x = z = None
        # - sum_{P in B} c_P gp[A,x,y,P], and the same for B, A
        g = numpy.empty((natm, 3, natm, 3))
        for ja in range(natm):
            g[:,:,ja,:] = lib.einsum('axyp,p->axy', gp[:,:,:,aux_slices[ja]], cfit[aux_slices[ja]])
        e -= g + g.transpose(2, 3, 0, 1)
        gp = g = None
        e = e.transpose(0, 2, 1, 3) + ev2
        # r^x V^-1 r^y
        e += lib.ddot(r, cr.T).reshape(natm, 3, natm, 3).transpose(0, 2, 1, 3)
        ej = e
        for ia in range(natm):
            # translational invariance; the antisymmetric part of the sum is zero but for the thresholds
            ej[ia,ia] = 0
            s = -ej[ia].sum(axis=0)
            ej[ia,ia] = (s + s.T) * .5
        t1 = log.timer_debug1('RI-J derivatives: second derivatives of the energy', *t1)
    r = None

    vj = None
    if with_vj:
        if vj_out is None:
            vj = numpy.empty((natm, 3, nao, nao))
        # W1[x][k,j] = (d_x k j|rho)
        v = df_jk._rij_drv(2, numpy.empty((n1, n1)), None, cfit,
                           numpy.asarray(pairs_d, dtype=numpy.int32, order='C'),
                           numpy.ascontiguousarray(qpair_d), cutoff, *ao1_args, *aux_args,
                           qaux_c, data.c2s, data.c2s_off)
        w1 = numpy.empty((3, nc, nc))
        for x in range(3):
            w1[x] = _deriv_rows(v, idx_up, idx_down, fac_down, x)[:,:nc]
        v = None
        # the atoms of a chunk: W2[A,x] = sum_{P in A} (kj|d/dC_x P) c_P and J of V^-1 r[A,x]
        chunk = max(1, min(natm, int(MANY_MEMORY * 1e6 / (8 * 4 * nc**2))))
        loc = aux_loc
        for a0, a1 in lib.prange(0, natm, chunk):
            na = a1 - a0
            rho = numpy.ascontiguousarray(cr[a0*3:a1*3])
            cm = numpy.array([abs(rho[:,i0:i1]).max() for i0, i1 in zip(loc[:-1], loc[1:])])
            vc = data.drv_many(2, numpy.empty((na * 3, nc, nc)), None, rho, data.qaux * cm)
            vc = vc.reshape(na, 3, nc, nc)
            # the fitted density of each atom's own auxiliary functions
            c1 = numpy.zeros((na, naux1))
            cm = numpy.zeros(naux_shl)
            for k, ia in enumerate(range(a0, a1)):
                c1[k,aux_idx[aux_slices[ia]]] = cfit[aux_slices[ia]]
                on_a = aux_shl_atom == ia
                cm[on_a] = cmax[on_a]
            for x in range(3):
                w2 = _drv_many(2, numpy.empty((na, nc, nc)), None, c1, data.pairs, data.qpair,
                               cutoff, data.ao_loc, data.atm, data.bas, data.env, *aux1_args,
                               data.qaux * cm, *tables[x])
                vc[:,x] += w2
            w2 = None
            for k, ia in enumerate(range(a0, a1)):
                idx = ao_slices[ia]
                vc[k,:,idx,:] -= w1[:,idx,:].transpose(1, 0, 2)
                vc[k,:,:,idx] -= w1[:,idx,:].transpose(1, 0, 2)
                for x in range(3):
                    v = lib.ddot(c2s.T, lib.ddot(vc[k,x], c2s))
                    if vj_out is None:
                        vj[ia,x] = v
                    else:
                        for out in vj_out:
                            out[ia][x] += v
            vc = v = None
        t1 = log.timer_debug1('RI-J derivatives: derivatives of the J matrix', *t1)
    log.timer('RI-J derivative terms', *t0)
    return ej, vj
