#!/usr/bin/env python
# Copyright 2014-2019 The PySCF Developers. All Rights Reserved.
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
#
# Author: Qiming Sun <osirpt.sun@gmail.com>
#

'''
Non-relativistic RHF analytical Hessian
'''

import contextlib
import weakref
from functools import reduce
import ctypes

import numpy
from pyscf import lib
from pyscf import gto
from pyscf.lib import logger
from pyscf.scf import _vhf, hf
from pyscf.scf import cphf
from pyscf import __config__

# import _response_functions to load gen_response methods in SCF class
from pyscf.scf import _response_functions
# import pyscf.grad.rhf to activate nuc_grad_method method
from pyscf.grad import rhf

# _partial_hess_2e takes the two-electron blocks from hess_jk_energy when atmlst holds every atom
JK_ENERGY = getattr(__config__, 'hessian_rhf_jk_energy', True)
# The screening threshold of hess_jk_energy (that of the _VHFOpt of _make_vhfopt). 0 computes every shell
# quartet whose densities are not zero, as the loops of _partial_hess_2e do: _make_vhfopt finds no int2e_ip1ip2
# etc. in libcvhf (they are int2e_ip1ip2_sph etc.), so their integrals are not screened. With the bound of
# JK_ENERGY_DD_SCREEN, on a 57-atom doublet (1198 functions, def2-TZVP; J and full-range K, 10 threads): 1e-13
# 943 s and blocks within 7e-10 of those of the bound with one density element at 1e-14 (1856 s); 1e-12 767 s
# and 1.1e-8 (the Coulomb part: its neglected terms add up; the exchange part 8e-10).
JK_ENERGY_TOL = getattr(__config__, 'hessian_rhf_jk_energy_tol', 1e-13)
# The memory (MB) hess_jk_energy's chunk buffers may take; fixed, so that the results do not depend on the memory
# available
JK_ENERGY_BUF = 128
# hess_jk_energy's batched integrals contracted with the densities inside qcint's kernels where it offers that
# (int2e_*_sph_batch_dot); False keeps the contraction in hess_jk_energy
JK_ENERGY_DOT = getattr(__config__, 'hessian_rhf_jk_energy_dot', True)
# hess_jk_energy screens a shell quartet by its integral bound times the two density elements each of its
# integrals is contracted with, 2 D_ij D_kl for the Coulomb and D_ik D_jl, D_il D_jk for the exchange energy:
# what the quartet adds to the energy's second derivative. False: the bound with one density element, that of
# the J and K matrices of the loops of _partial_hess_2e, which for a large molecule computes about twice the
# quartets at the same threshold (the exchange of a pair of shells with a distant pair needs two elements of
# the density between them).
JK_ENERGY_DD_SCREEN = getattr(__config__, 'hessian_rhf_jk_energy_dd_screen', True)
# The screening threshold of make_h1's int2e_ip1 J/K (_make_h1_vhfopt); 0 computes every quartet, as without a
# vhfopt. 1e-12 against 1e-14 on a 57-atom doublet (1198 functions, def2-TZVP): 20% less time, the matrices
# within 1.3e-10; the Hessians of 16 and 17 atoms with both thresholds of this module at 1e-12 within 1.5e-11.
MAKE_H1_TOL = getattr(__config__, 'hessian_rhf_make_h1_tol', 1e-12)
# cphf.solve_residual's tol under HessianBase.sgx_response when cphf_residual_tol is None. cphf.solve is not used with
# SGX's K: its Krylov vectors shrink below what SGX's absolute thresholds resolve (propane: 42 response calls instead
# of 5, or stopping short)
SGX_RESPONSE_RESIDUAL_TOL = 1e-4


def _cphf_residual_tol(hessobj):
    '''The tol of cphf.solve_residual for a Hessian object, or None for cphf.solve: its cphf_residual_tol, and
    SGX_RESPONSE_RESIDUAL_TOL if that is None under sgx_response'''
    tol = hessobj.cphf_residual_tol
    if tol is None and hessobj.sgx_response:
        tol = SGX_RESPONSE_RESIDUAL_TOL
    mf = hessobj.base
    if tol is not None and getattr(mf, 'conv_tol_cpscf', None) != getattr(type(mf), 'conv_tol_cpscf', None):
        logger.warn(hessobj, 'conv_tol_cpscf = %g of the SCF object is not used: the CPHF equations are solved '
                    'until their residuals are below cphf_residual_tol = %g of the Hessian object. '
                    'cphf_residual_tol = None restores cphf.solve and conv_tol_cpscf.',
                    mf.conv_tol_cpscf, tol)
    return tol


def hess_elec(hessobj, mo_energy=None, mo_coeff=None, mo_occ=None,
              mo1=None, mo_e1=None, h1ao=None,
              atmlst=None, max_memory=None, verbose=None):
    log = logger.new_logger(hessobj, verbose)
    time0 = t1 = (logger.process_clock(), logger.perf_counter())

    mol = hessobj.mol
    mf = hessobj.base
    # the limit of the process for the CPHF equations (solve_mo1), and that of the other terms
    cphf_memory = mf.max_memory if max_memory is None else max_memory
    if max_memory is None: max_memory = 4000
    if mo_energy is None: mo_energy = mf.mo_energy
    if mo_occ is None:    mo_occ = mf.mo_occ
    if mo_coeff is None:  mo_coeff = mf.mo_coeff
    if atmlst is None: atmlst = range(mol.natm)

    de2 = hessobj.partial_hess_elec(mo_energy, mo_coeff, mo_occ, atmlst,
                                    max_memory, log)

    # h1occ: a part of H1 kept as its products with the occupied orbitals, where the
    # make_h1 of hessobj has such a form (_MAKE_H1_SPLIT); H1 mocc = h1ao mocc + h1occ
    h1occ = None
    if h1ao is None:
        split = _MAKE_H1_SPLIT.get(getattr(hessobj.make_h1, '__func__', None))
        if split is None:
            h1ao = hessobj.make_h1(mo_coeff, mo_occ, None, atmlst, log)
        else:
            h1ao, h1occ = split(hessobj, mo_coeff, mo_occ, None, atmlst, log)
        h1ao = _h1ao_out_of_core(h1ao, mf.max_memory, log)
        t1 = log.timer_debug1('making H1', *time0)
    if mo1 is None or mo_e1 is None:
        if h1occ is None:
            mo1, mo_e1 = hessobj.solve_mo1(mo_energy, mo_coeff, mo_occ, h1ao,
                                           None, atmlst, cphf_memory, log)
        else:
            mo1, mo_e1 = hessobj.solve_mo1(mo_energy, mo_coeff, mo_occ, h1ao,
                                           None, atmlst, cphf_memory, log, h1occ=h1occ)
        t1 = log.timer_debug1('solving MO1', *t1)
    # what takes the terms of these orbitals to second order in the residuals of the CPHF
    # equations, where the solve_mo1 of hessobj made them
    de2_second_order = _take_second_order(hessobj, mo1)

    mocc = mo_coeff[:,mo_occ>0]
    # *2 for double occupancy, *2 for +c.c.
    de2_mo1 = _hess_elec_mo1(mol, atmlst, h1ao, mo1, mo_e1, mocc,
                             mo_energy[mo_occ>0], max_memory=max_memory, h1occ=h1occ) * 4
    if de2_second_order is not None:
        de2_mo1 += de2_second_order
    for i0 in range(len(atmlst)):
        de2[i0,:i0+1] += de2_mo1[i0,:i0+1]
        for j0 in range(i0):
            de2[j0,i0] = de2[i0,j0].T

    log.timer('RHF hessian', *time0)
    return de2

# make_h1 functions of the Hessian classes -> functions with their arguments that return
# (h1ao, h1occ) for hess_elec: a part of the Fock derivatives as products with the occupied
# orbitals, h1occ [natm,3,nao,nocc] or None (hessian.rks._make_h1_split)
_MAKE_H1_SPLIT = {}

class _H1aoFile:
    '''The matrices of make_h1 in a temporary file, h1ao[ia] reads an atom's'''
    def __init__(self, h1ao):
        self.file = lib.H5TmpFile()
        for ia, h in enumerate(h1ao):
            if h is not None:
                self.file[str(ia)] = h

    def __getitem__(self, ia):
        return self.file[str(ia)][()]

def _h1ao_out_of_core(h1ao, max_memory, log, nspin=1):
    '''h1ao (of one of nspin spins), or _H1aoFile(h1ao) when the CPHF equations
    of all atoms would not fit beside it: they take 3 to 5 times the memory of
    the h1ao of all spins (_cphf_memory), and solving them in more blocks takes
    longer than the file. It is read only twice, once for the CPHF and once for
    the contraction after it.'''
    size = sum(h.nbytes for h in h1ao if h is not None) / 1e6
    if lib.current_memory()[0] + 5 * size * nspin < max_memory:
        return h1ao
    log.debug('H1 of %d MB in a temporary file', size)
    return _H1aoFile(h1ao)

def _hess_elec_mo1(mol, atmlst, h1ao, mo1, mo_e1, mocc, mo_eocc, s1a=None,
                   max_memory=4000, h1occ=None):
    '''tr(h1ao[A] dm1[B]) - tr(s1ao[A] dme1[B]) - tr(s1oo[A] mo_e1[B])/2 for all pairs of atoms
    A, B of atmlst, as [natm,natm,3,3]. Here dm1[B] = mo1[B] C^T and dme1[B] = mo1[B] e C^T, where
    C holds the occupied orbitals and e their energies; s1ao[A] is the overlap derivative for
    atom A and s1oo[A] = C^T s1ao[A] C. The factors of A and of B are formed once per atom, and
    the pair sums are GEMMs.
    '''
    if s1a is None:
        s1a = -mol.intor('int1e_ipovlp', comp=3)
    nao, nocc = mocc.shape
    natm = len(atmlst)
    aoslices = mol.aoslice_by_atom()
    mocc_e = mocc * mo_eocc
    mo1 = numpy.asarray([mo1[ja] for ja in atmlst]).reshape(natm*3, nao*nocc)
    mo_e1 = numpy.asarray([mo_e1[ja] for ja in atmlst]).reshape(natm*3, nocc*nocc)
    out = numpy.empty((natm*3, natm*3))
    blksize = max(1, int(max_memory*.2e6/8 / (3*nao*nocc + 3*nocc**2)))
    for a0, a1 in lib.prange(0, natm, blksize):
        # h1ao[A] C - s1ao[A] C e and s1oo[A], where s1ao[A] is s1a[:,p0:p1] in the rows of A
        # plus its transpose
        h1mo = numpy.empty((a1-a0, 3, nao, nocc))
        s1oo = numpy.empty((a1-a0, 3, nocc, nocc))
        for k, ia in enumerate(atmlst[a0:a1]):
            p0, p1 = aoslices[ia][2:]
            s1c = lib.einsum('xpq,qi->xpi', s1a[:,p0:p1], mocc)
            s1oo_k = lib.einsum('pi,xpj->xij', mocc[p0:p1], s1c)
            s1oo[k] = s1oo_k + s1oo_k.transpose(0,2,1)
            h1mo[k] = lib.einsum('xpq,qi->xpi', h1ao[ia], mocc)
            if h1occ is not None:
                # the part of H1 made as products with the occupied orbitals
                h1mo[k] += h1occ[ia]
            h1mo[k,:,p0:p1] -= lib.einsum('xpq,qi->xpi', s1a[:,p0:p1], mocc_e)
            h1mo[k] -= lib.einsum('xqp,qi->xpi', s1a[:,p0:p1], mocc_e[p0:p1])
        out[a0*3:a1*3] = lib.dot(h1mo.reshape(-1,nao*nocc), mo1.T)
        out[a0*3:a1*3] -= lib.dot(s1oo.reshape(-1,nocc*nocc), mo_e1.T, .5)
    return out.reshape(natm,3,natm,3).transpose(0,2,1,3)

def partial_hess_elec(hessobj, mo_energy=None, mo_coeff=None, mo_occ=None,
                      atmlst=None, max_memory=4000, verbose=None):
    '''Partial derivative
    '''
    _check_sgx_deriv(hessobj)
    e1, ej, ek = _partial_hess_ejk(hessobj, mo_energy, mo_coeff, mo_occ,
                                   atmlst, max_memory, verbose, True)
    return e1 + ej - ek  # (A,B,dR_A,dR_B)

def _partial_hess_ejk(hessobj, mo_energy=None, mo_coeff=None, mo_occ=None,
                      atmlst=None, max_memory=4000, verbose=None, with_k=True, with_j=True):
    log = logger.new_logger(hessobj, verbose)
    time0 = t1 = (logger.process_clock(), logger.perf_counter())

    mol = hessobj.mol
    mf = hessobj.base
    if mo_energy is None: mo_energy = mf.mo_energy
    if mo_occ is None:    mo_occ = mf.mo_occ
    if mo_coeff is None:  mo_coeff = mf.mo_coeff
    if atmlst is None: atmlst = range(mol.natm)

    mocc = mo_coeff[:,mo_occ>0]
    dm0 = numpy.dot(mocc, mocc.T) * 2
    # Energy weighted density matrix
    dme0 = numpy.einsum('pi,qi,i->pq', mocc, mocc, mo_energy[mo_occ>0]) * 2

    s1aa, s1ab, s1a = get_ovlp(mol)

    # Skip the K-type contractions when no exact exchange is needed (with_k=False), and the
    # J-type ones when the caller has the Coulomb term (with_j=False): the blocks are then zero
    ej, ek = _partial_hess_2e(mol, dm0, [dm0], 1, atmlst, with_j=with_j, with_k=with_k,
                              verbose=log)
    t1 = log.timer_debug1('two-electron terms', *t1)

    aoslices = mol.aoslice_by_atom()
    natm = len(atmlst)
    e1 = numpy.zeros((natm, natm, 3, 3))
    # the core Hamiltonian's second derivatives with dm0, from the blocks of each pair of atoms
    hcore_deriv = None
    if not _hcore_deriv2_dm_(e1, hessobj, mol, dm0, atmlst):
        hcore_deriv = hessobj.hcore_generator(mol)
    for i0, ia in enumerate(atmlst):
        shl0, shl1, p0, p1 = aoslices[ia]
        e1[i0, i0] -= numpy.einsum('xypq,pq->xy', s1aa[:,:,p0:p1], dme0[p0:p1])*2

        for j0, ja in enumerate(atmlst[:i0+1]):
            q0, q1 = aoslices[ja][2:]
            e1[i0, j0] -= numpy.einsum('xypq,pq->xy', s1ab[:,:,p0:p1,q0:q1], dme0[p0:p1,q0:q1])*2

            if hcore_deriv is not None:
                h1ao = hcore_deriv(ia, ja)
                e1[i0, j0] += numpy.einsum('xypq,pq->xy', h1ao, dm0)

        for j0 in range(i0):
            e1[j0, i0] = e1[i0, j0].T

    t1 = log.timer_debug1('one-electron terms', *t1)
    log.timer('RHF partial hessian', *time0)
    return e1, ej, ek

def _hcore_deriv2_dm_(e1, hessobj, mol, dm0, atmlst):
    '''e1[i0,j0] += einsum('xypq,pq->xy', hcore_deriv(ia, ja), dm0) for the atoms ja = atmlst[j0],
    j0 <= i0, of HessianBase.hcore_generator's second derivatives of the core Hamiltonian and a real
    symmetric dm0: from the blocks of the derivative integrals of each pair of atoms that are not zero
    (the rows of the two atoms), not from a [3,3,nao,nao] matrix per pair, which is natm^2 nao^2 work.
    Returns False, e1 untouched, where the generator is not HessianBase's own, with x2c or with ECPs.'''
    if (getattr(type(hessobj), 'hcore_generator', None) is not HessianBase.hcore_generator or
            getattr(hessobj.base, 'with_x2c', None) or mol.has_ecp()):
        return False
    aoslices = mol.aoslice_by_atom()
    nbas = mol.nbas
    nao = mol.nao_nr()
    h1aa, h1ab = hessobj.get_hcore(mol)
    dm0 = numpy.asarray(dm0, order='C')

    def rinv2(iatm, shls_slice=None):
        # z_i times the second derivatives of 1/|r - R_i|: ip ip rinv, ip rinv ip
        with mol.with_rinv_at_nucleus(iatm):
            aa = mol.intor('int1e_ipiprinv', comp=9, shls_slice=shls_slice)
            ab = mol.intor('int1e_iprinvip', comp=9, shls_slice=shls_slice)
        zi = mol.atom_charge(iatm)
        n = aa.shape[-2]
        return (aa * zi).reshape(3,3,n,nao), (ab * zi).reshape(3,3,n,nao)

    for i0, ia in enumerate(atmlst):
        ish0, ish1, p0, p1 = aoslices[ia]
        for j0, ja in enumerate(atmlst[:i0+1]):
            jsh0, jsh1, q0, q1 = aoslices[ja]
            if ia == ja:
                aa, ab = rinv2(ia)
                e = -numpy.einsum('xypq,pq->xy', aa, dm0)
                e -= numpy.einsum('xypq,pq->xy', ab, dm0)
                e += numpy.einsum('xypq,pq->xy', h1aa[:,:,p0:p1], dm0[p0:p1])
                # the rows of the atom, and their transposes in its columns
                e += numpy.einsum('xypq,pq->xy', aa[:,:,p0:p1], dm0[p0:p1]) * 2
                e += numpy.einsum('xypq,pq->xy', ab[:,:,p0:p1], dm0[p0:p1])
                e += numpy.einsum('xypq,pq->xy', ab[:,:,:,p0:p1], dm0[:,p0:p1])
                e += numpy.einsum('xypq,pq->xy', h1ab[:,:,p0:p1,p0:p1], dm0[p0:p1,p0:p1])
            else:
                e = numpy.einsum('xypq,pq->xy', h1ab[:,:,p0:p1,q0:q1], dm0[p0:p1,q0:q1])
                aa, ab = rinv2(ia, (jsh0, jsh1, 0, nbas))
                e += numpy.einsum('xypq,pq->xy', aa, dm0[q0:q1])
                e += numpy.einsum('yxpq,pq->xy', ab, dm0[q0:q1])
                aa, ab = rinv2(ja, (ish0, ish1, 0, nbas))
                e += numpy.einsum('xypq,pq->xy', aa, dm0[p0:p1])
                e += numpy.einsum('xypq,pq->xy', ab, dm0[p0:p1])
            # hcore + its transpose, with the symmetric dm0
            e1[i0,j0] += e * 2
    return True

def _partial_hess_2e(mol, dm_j, dms_k, k_fac, atmlst, with_j=True, with_k=True,
                     omega=None, verbose=None):
    '''The two-electron blocks ej, ek of _partial_hess_ejk: the second derivatives of the
    Coulomb energy of dm_j and of the exchange energies of dms_k at fixed densities, each exchange
    term weighted by k_fac (1 for the RHF dm0, 2 for the UHF spin densities). omega selects the
    range-separated Coulomb operator.

    The atom-pair loop reads, for atom A of atmlst, only the rows of the int2e_ip1ip2 and
    int2e_ipvip1 contractions that belong to the atoms before A in atmlst, so only those rows are
    computed. When atmlst holds every atom, the diagonal blocks follow from translational
    invariance, sum_B d2E/dR_A dR_B = 0, without int2e_ipip1. Otherwise ipip1 gives them and the
    rows of A itself are computed as well.
    '''
    log = logger.new_logger(mol, verbose)
    t1 = (logger.process_clock(), logger.perf_counter())
    atmlst = list(atmlst)
    natm = len(atmlst)
    nao = mol.nao
    nbas = mol.nbas
    ej = numpy.zeros((natm, natm, 3, 3))
    ek = numpy.zeros((natm, natm, 3, 3))
    if not with_k:
        dms_k = []
    nset = len(dms_k)
    if not with_j and nset == 0:
        return ej, ek
    by_ti = sorted(atmlst) == list(range(mol.natm))
    if JK_ENERGY and by_ti:
        with mol.with_range_coulomb(omega):
            ej, ek = hess_jk_energy(mol, dm_j if with_j else None, dms_k, k_fac, verbose=log)
        log.timer_debug1('two-electron blocks (hess_jk_energy)', *t1)
        return ej[atmlst][:,atmlst], ek[atmlst][:,atmlst]
    nj = int(with_j)
    if omega is None:
        ipip1_opt = _make_vhfopt(mol, dm_j, 'ipip1', 'int2e_ipip1ipip2')
        ip1ip2_opt = _make_vhfopt(mol, dm_j, 'ip1ip2', 'int2e_ip1ip2')
        ipvip1_opt = _make_vhfopt(mol, dm_j, 'ipvip1', 'int2e_ipvip1ipvip2')
    else:
        ipip1_opt = ip1ip2_opt = ipvip1_opt = None
    aoslices = mol.aoslice_by_atom()

    with mol.with_range_coulomb(omega):
        if not by_ti:
            jk_diag = []
            if with_j:
                jk_diag += ['lk->s1ij', dm_j]     # vj1
            for dm in dms_k:
                jk_diag += ['jk->s1il', dm]       # vk1
            vjk1_diag = _get_jk(mol, 'int2e_ipip1', 9, 's2kl', jk_diag, vhfopt=ipip1_opt)
            vjk1_diag = [v.reshape(3,3,nao,nao) for v in vjk1_diag]
            t1 = log.timer_debug1('contracting int2e_ipip1', *t1)

        for i0, ia in enumerate(atmlst):
            shl0, shl1, p0, p1 = aoslices[ia]
            if by_ti:
                atms_b = atmlst[:i0]
            else:
                if with_j:
                    ej[i0, i0] += numpy.einsum('xypq,pq->xy', vjk1_diag[0][:,:,p0:p1], dm_j[p0:p1])*2
                for v, dm in zip(vjk1_diag[nj:], dms_k):
                    ek[i0, i0] += numpy.einsum('xypq,pq->xy', v[:,:,p0:p1], dm[p0:p1]) * k_fac
                atms_b = atmlst[:i0+1]
            if not atms_b:
                continue
            # Rows of the shells up to the last of atms_b (more than atms_b if atmlst is not ordered)
            ksh1 = max(aoslices[ja][1] for ja in atms_b)
            nk = max(aoslices[ja][3] for ja in atms_b)

            jk1 = []
            if with_j:
                jk1 += ['ji->s1kl', dm_j[:,p0:p1]]    # vj1
            for dm in dms_k:
                jk1 += ['li->s1kj', dm[:,p0:p1]]      # vk1
            for dm in dms_k:
                jk1 += ['lj->s1ki', dm]               # vk2
            vjk1 = _get_jk(mol, 'int2e_ip1ip2', 9, 's1', jk1, vhfopt=ip1ip2_opt,
                           shls_slice=(shl0, shl1, 0, nbas, 0, ksh1, 0, nbas))
            t1 = log.timer_debug1('contracting int2e_ip1ip2 for atom %d'%ia, *t1)
            jk2 = []
            if with_j:
                jk2 += ['lk->s1ij', dm_j]             # vj1
            for dm in dms_k:
                jk2 += ['li->s1kj', dm[:,p0:p1]]      # vk1
            vjk2 = _get_jk(mol, 'int2e_ipvip1', 9, 's2kl', jk2, vhfopt=ipvip1_opt,
                           shls_slice=(shl0, shl1, 0, ksh1, 0, nbas, 0, nbas))
            t1 = log.timer_debug1('contracting int2e_ipvip1 for atom %d'%ia, *t1)

            if with_j:
                vj1 = vjk1[0]
                vj1[:,:,p0:p1] += vjk2[0].transpose(0,2,1) * .5
                vj1 = vj1.reshape(3,3,nk,nao)
            vk1 = []
            for s in range(nset):
                vk = vjk1[nj+s]
                vk[:,:,p0:p1] += vjk1[nj+nset+s]
                vk += vjk2[nj+s].transpose(0,2,1)
                vk1.append(vk.reshape(3,3,nk,nao))

            for j0, ja in enumerate(atms_b):
                q0, q1 = aoslices[ja][2:]
                # *2 for +c.c.
                if with_j:
                    ej[i0, j0] += numpy.einsum('xypq,pq->xy', vj1[:,:,q0:q1], dm_j[q0:q1])*4
                for vk, dm in zip(vk1, dms_k):
                    ek[i0, j0] += numpy.einsum('xypq,pq->xy', vk[:,:,q0:q1], dm[q0:q1]) * k_fac

            for j0 in range(i0):
                ej[j0, i0] = ej[i0, j0].T
                ek[j0, i0] = ek[i0, j0].T

    if by_ti:
        for i0 in range(natm):
            ej[i0, i0] = -ej[i0].sum(axis=0)
            ek[i0, i0] = -ek[i0].sum(axis=0)
    return ej, ek

def hess_jk_energy(mol, dm_j, dms_k, k_fac, tol=None, stats=None, verbose=None):
    '''The ej, ek of _partial_hess_2e for every atom [natm,natm,3,3]: the second derivatives of
        E_J = 1/2 sum_pqrs (pq|rs) Dj_pq Dj_rs,   E_K = k_fac/4 sum_n sum_pqrs (pq|rs) Dk[n]_pr Dk[n]_qs
    at fixed densities, contracted with the densities inside the integral loop: no J/K matrices are
    built, each s8 orbit of shell quartets is visited once, and translational invariance spares
    integrals of the orbits whose centres share atoms (lib/vhf/hess_jk_energy.c). dm_j None: no E_J;
    dms_k empty: no E_K. The densities must be symmetric. The operator is the current one of mol
    (mol.with_range_coulomb).

    tol: the screening threshold (JK_ENERGY_TOL); every shell quartet of the integrals of
    CVHFip1ip2_prescreen and CVHFipvip1_prescreen at this threshold is computed. stats, a list, receives
    the counts of the orbits computed, of their integral evaluations, of the cross-atom centre pairs the
    loops of _partial_hess_2e would evaluate for them, and of the orbits through qcint's batched
    integrals.
    '''
    log = logger.new_logger(mol, verbose)
    if tol is None:
        tol = JK_ENERGY_TOL
    libcvhf = _vhf.libcvhf
    natm = mol.natm
    nbas = mol.nbas
    ej = numpy.zeros((natm, natm, 3, 3))
    ek = numpy.zeros((natm, natm, 3, 3))
    dms = [] if dm_j is None else [dm_j]
    dms = numpy.asarray(dms + list(dms_k), order='C', dtype=numpy.double)
    if len(dms) == 0:
        return ej, ek
    dmj = dms[0] if dm_j is not None else None
    dmk = dms[len(dms)-len(dms_k):]
    nk = len(dmk)

    ao_loc = mol.ao_loc_nr()
    c_atm = mol._atm.ctypes
    c_bas = mol._bas.ctypes
    c_env = mol._env.ctypes
    q_cond = numpy.empty((3, nbas, nbas))
    with mol.with_integral_screen(max(tol, 1e-150)**2):
        for q, fqcond, intor in ((q_cond[0], 'CVHFnr_int2e_pp_q_cond', 'int2e_ip1ip2'),
                                 (q_cond[1], 'CVHFnr_int2e_pppp_q_cond', 'int2e_ipvip1ipvip2'),
                                 (q_cond[2], 'CVHFnr_int2e_q_cond', 'int2e')):
            getattr(libcvhf, fqcond)(
                getattr(libcvhf, mol._add_suffix(intor)), lib.c_null_ptr(), q.ctypes,
                ao_loc.ctypes, c_atm, ctypes.c_int(natm), c_bas, ctypes.c_int(nbas), c_env)
    dm_cond = numpy.empty((nbas, nbas))
    libcvhf.CVHFnr_dm_cond1(dm_cond.ctypes, dms.ctypes, ctypes.c_int(len(dms)), ao_loc.ctypes,
                            c_atm, ctypes.c_int(natm), c_bas, ctypes.c_int(nbas), c_env)

    intors = [mol._add_suffix('int2e_'+key) for key in ('ipip1', 'ipvip1', 'ip1ip2')]
    cintopts = [_vhf.make_cintopt(mol._atm, mol._bas, mol._env, intor) for intor in intors]
    c_intors = (ctypes.c_void_p*3)(*[ctypes.cast(getattr(libcvhf, intor), ctypes.c_void_p).value
                                     for intor in intors])
    c_cintopts = (ctypes.c_void_p*3)(*[opt.value for opt in cintopts])
    c_stats = numpy.zeros(4)
    label = 'two-electron second derivatives, %s%s' % (
        ' and '.join(x for x, f in (('J', dmj is not None), ('K', nk)) if f),
        ' (long range)' if mol.omega else '')
    with _vhf.oe_progress(log, label):
        libcvhf.CVHFhess_jk_energy(
            ej.ctypes if dmj is not None else lib.c_null_ptr(), ek.ctypes if nk else lib.c_null_ptr(),
            c_intors, c_cintopts, q_cond.ctypes, dm_cond.ctypes, ctypes.c_double(tol),
            lib.c_null_ptr() if dmj is None else dmj.ctypes, dmk.ctypes, ctypes.c_int(nk),
            ctypes.c_double(k_fac), ctypes.c_size_t(int(JK_ENERGY_BUF * 1e6 / 8)), c_stats.ctypes,
            ctypes.c_int(((1 if JK_ENERGY_DOT else 2) if _vhf.INT2E_BATCH else 0)
                         + (0 if JK_ENERGY_DD_SCREEN else 4)), ao_loc.ctypes,
            c_atm, ctypes.c_int(natm), c_bas, ctypes.c_int(nbas), c_env)
    log.debug1('hess_jk_energy: %d shell quartet orbits, %d integral evaluations '
               '(%d cross-atom centre pairs), %d orbits batched', *c_stats)
    if stats is not None:
        stats.extend(c_stats)
    return ej, ek

def _make_vhfopt(mol, dms, key, vhf_intor):
    libcvhf = _vhf.libcvhf
    if not hasattr(libcvhf, vhf_intor):
        return None

    vhfopt = _vhf._VHFOpt(mol, 'int2e_'+key, 'CVHF'+key+'_prescreen',
                          dmcondname='CVHFnr_dm_cond1')
    ao_loc = mol.ao_loc_nr()
    nbas = mol.nbas
    q_cond = numpy.empty((2, nbas, nbas))
    with mol.with_integral_screen(vhfopt.direct_scf_tol**2):
        if vhf_intor == 'int2e_ip1ip2':
            fqcond = libcvhf.CVHFnr_int2e_pp_q_cond
        elif vhf_intor in ('int2e_ipip1ipip2', 'int2e_ipvip1ipvip2'):
            fqcond = libcvhf.CVHFnr_int2e_pppp_q_cond
        else:
            raise NotImplementedError(vhf_intor)
        fqcond(
            getattr(libcvhf, mol._add_suffix(vhf_intor)),
            lib.c_null_ptr(), q_cond[0].ctypes,
            ao_loc.ctypes, mol._atm.ctypes, ctypes.c_int(mol.natm),
            mol._bas.ctypes, ctypes.c_int(nbas), mol._env.ctypes)
        libcvhf.CVHFnr_int2e_q_cond(
            getattr(libcvhf, mol._add_suffix('int2e')),
            lib.c_null_ptr(), q_cond[1].ctypes,
            ao_loc.ctypes, mol._atm.ctypes, ctypes.c_int(mol.natm),
            mol._bas.ctypes, ctypes.c_int(nbas), mol._env.ctypes)
    vhfopt.q_cond = q_cond
    return vhfopt


def make_h1(hessobj, mo_coeff, mo_occ, chkfile=None, atmlst=None, verbose=None):
    mol = hessobj.mol
    if atmlst is None:
        atmlst = range(mol.natm)

    nao, nmo = mo_coeff.shape
    mocc = mo_coeff[:,mo_occ>0]
    dm0 = numpy.dot(mocc, mocc.T) * 2
    hcore_deriv = hessobj.base.nuc_grad_method().hcore_generator(mol)
    _check_sgx_deriv(hessobj)
    vhfopt = _make_h1_vhfopt(mol, dm0, 'jk')

    aoslices = mol.aoslice_by_atom()
    h1ao = [None] * mol.natm
    prog = logger.Progress(hessobj, 'J and K Fock matrix derivatives', len(atmlst), 'atoms')
    for i0, ia in enumerate(prog.items(atmlst)):
        shl0, shl1, p0, p1 = aoslices[ia]
        shls_slice = (shl0, shl1) + (0, mol.nbas)*3
        vj1, vj2, vk1, vk2 = _get_jk(mol, 'int2e_ip1', 3, 's2kl',
                                     ['ji->s2kl', -dm0[:,p0:p1],  # vj1
                                      'lk->s1ij', -dm0         ,  # vj2
                                      'li->s1kj', -dm0[:,p0:p1],  # vk1
                                      'jk->s1il', -dm0         ], # vk2
                                     shls_slice=shls_slice, vhfopt=vhfopt)
        vhf = vj1 - vk1*.5
        vhf[:,p0:p1] += vj2 - vk2*.5
        h1 = vhf + vhf.transpose(0,2,1)
        h1 += hcore_deriv(ia)
        h1ao[ia] = h1
    return h1ao

def _make_h1_vhfopt(mol, dms, screen='jk'):
    '''The screening of make_h1's int2e_ip1 J/K (_get_jk over s2kl, the scripts ji->s2kl and lk->s1ij
    for J, li->s1kj and jk->s1il for K): CVHFip1_h1_<screen>_prescreen at MAKE_H1_TOL, with the pair
    bounds of the gradients (grad.rhf._calc_q_cond) and the largest elements of dms, the full densities
    the scripts take or take slices of. Within mol.with_range_coulomb for range-separated K. None
    (no screening) when MAKE_H1_TOL is 0.
    '''
    if MAKE_H1_TOL == 0:
        return None
    vhfopt = _vhf._VHFOpt(mol, 'int2e_ip1', 'CVHFip1_h1_%s_prescreen' % screen,
                          direct_scf_tol=MAKE_H1_TOL)
    vhfopt.q_cond = rhf._calc_q_cond(mol, vhfopt)
    nao = mol.nao
    nbas = mol.nbas
    dms = numpy.asarray(dms, order='C', dtype=numpy.double).reshape(-1,nao,nao)
    dm_cond = numpy.empty((nbas, nbas))
    ao_loc = mol.ao_loc_nr()
    _vhf.libcvhf.CVHFnr_dm_cond1(
        dm_cond.ctypes, dms.ctypes, ctypes.c_int(len(dms)), ao_loc.ctypes, mol._atm.ctypes,
        ctypes.c_int(mol.natm), mol._bas.ctypes, ctypes.c_int(nbas), mol._env.ctypes)
    # Set here: direct_bindm's set_dm does nothing without a dmcondname (the scripts' slices cannot be
    # stacked)
    vhfopt.dm_cond = dm_cond
    return vhfopt

def get_hcore(mol):
    '''Part of the second derivatives of core Hamiltonian'''
    h1aa = mol.intor('int1e_ipipkin', comp=9)
    h1ab = mol.intor('int1e_ipkinip', comp=9)
    if mol._pseudo:
        raise NotImplementedError('Nuclear hessian for GTH PP')
    else:
        h1aa+= mol.intor('int1e_ipipnuc', comp=9)
        h1ab+= mol.intor('int1e_ipnucip', comp=9)
    if mol.has_ecp():
        h1aa += mol.intor('ECPscalar_ipipnuc', comp=9)
        h1ab += mol.intor('ECPscalar_ipnucip', comp=9)
    nao = h1aa.shape[-1]
    return h1aa.reshape(3,3,nao,nao), h1ab.reshape(3,3,nao,nao)

def get_ovlp(mol):
    s1a =-mol.intor('int1e_ipovlp', comp=3)
    nao = s1a.shape[-1]
    s1aa = mol.intor('int1e_ipipovlp', comp=9).reshape(3,3,nao,nao)
    s1ab = mol.intor('int1e_ipovlpip', comp=9).reshape(3,3,nao,nao)
    return s1aa, s1ab, s1a

def _get_jk(mol, intor, comp, aosym, script_dms,
            shls_slice=None, cintopt=None, vhfopt=None):
    intor = mol._add_suffix(intor)
    scripts = script_dms[::2]
    dms = script_dms[1::2]
    vs = _vhf.direct_bindm(intor, aosym, scripts, dms, comp,
                           mol._atm, mol._bas, mol._env, vhfopt=vhfopt,
                           cintopt=cintopt, shls_slice=shls_slice)
    for k, script in enumerate(scripts):
        if 's2' in script:
            hermi = 1
        elif 'a2' in script:
            hermi = 2
        else:
            continue

        shape = vs[k].shape
        if shape[-2] == shape[-1]:
            if comp > 1:
                for i in range(comp):
                    lib.hermi_triu(vs[k][i], hermi=hermi, inplace=True)
            else:
                lib.hermi_triu(vs[k], hermi=hermi, inplace=True)
    return vs

# The fewest atoms whose CPHF equations solve_mo1 solves together, also where their arrays do not fit under
# max_memory: smaller blocks take more trial vectors per perturbation and more time for each, and save little
# (_cphf_memory of a radical of 57 atoms: 3.7 GB for 8 atoms at a time, 3.0 GB for 4)
CPHF_MIN_ATOMS = 8
# The share of max_memory that the estimate of solve_mo1 may reach. It leaves out what the first evaluation of
# a response function keeps, and freed memory that the process does not return.
CPHF_MEMORY_SHARE = .95

def _cphf_memory(nset, nsolved, nao, nmos, noccs, tol, fx):
    '''MB that solve_mo1 adds to the process for the CPHF equations of nset perturbations, solved after those of
    nsolved others, for nmos[s] orbitals of spin s of which noccs[s] are occupied and the response function fx.

    A perturbation of the block takes, in the solver, five arrays [nmo,nocc] (H1, S1, H1 - S1 e, the orbitals
    and their response), the residuals of the start and of the solution [nvir,nocc], and for each trial vector
    that and the product of the operator with it [nvir,nocc] and the occupied rows of its response. There are
    1 - log10(tol) trial vectors per perturbation, about: 3.8 to 5.4 at tol 1e-4 and 5.7 to 7.9 at 1e-6 for 24
    perturbations or more, or all of a small molecule. Beside them a response has its argument twice, the
    products of that with the orbitals and the result, [nmo,nocc] each, and what its terms take: fx.memory(nset),
    or without that attribute the AO matrices of the densities, of J, K and their sums. A perturbation of the
    others keeps its orbitals and energies and two arrays [nvir,nocc] (second_order of solve_mo1).'''
    full = sum(nmo * nocc for nmo, nocc in zip(nmos, noccs))
    vir = sum((nmo - nocc) * nocc for nmo, nocc in zip(nmos, noccs))
    occ = sum(nocc**2 for nocc in noccs)
    nvec = 1 - numpy.log10(tol)
    memory = nset * (9 * full + 2 * vir + nvec * (2 * vir + occ)) + nsolved * (full + occ + 2 * vir)
    fx_memory = getattr(fx, 'memory', None)
    if fx_memory is None:
        return (memory + 5 * nset * len(nmos) * nao**2) * 8e-6
    return memory * 8e-6 + fx_memory(nset)

def _cphf_block_atoms(natm, nao, nmos, noccs, tol, fx, max_memory, log):
    '''How many of the natm atoms solve_mo1 takes at a time: those of the fewest blocks, as even as they can be,
    with which the process stays within max_memory MB (_cphf_memory)'''
    if natm <= CPHF_MIN_ATOMS:
        return CPHF_MIN_ATOMS
    now = lib.current_memory()[0]
    whole = None
    for nblock in range(1, natm+1):
        n = -(-natm // nblock)
        memory = _cphf_memory(3*n, 3*(natm-n), nao, nmos, noccs, tol, fx)
        whole = whole or memory
        if n <= CPHF_MIN_ATOMS or now + memory <= max_memory * CPHF_MEMORY_SHARE:
            break
    nblock = -(-natm // n)
    line = 'about %d MB beside the %d MB resident, max_memory %d MB'
    if nblock == 1:
        log.info('CPHF equations of all %d atoms together: ' + line, natm, memory, now, max_memory)
    else:
        log.info('CPHF equations of %d atoms in %d blocks of up to %d: ' + line + ' (all together from %d MB)',
                 natm, nblock, n, memory, now, max_memory, (now + whole) / CPHF_MEMORY_SHARE)
    return n

def solve_mo1(mf, mo_energy, mo_coeff, mo_occ, h1ao,
              fx=None, atmlst=None, max_memory=None, verbose=None,
              max_cycle=50, level_shift=0, residual_tol=None, scale_trials=False,
              h1occ=None, two_level=None, second_order=None):
    '''Solve the first order equation

    Kwargs:
        fx : function(dm_mo) => v1_mo
            A function to generate the induced potential.
            See also the function gen_vind.
        max_memory : float
            The limit of the process in MB, by default mf.max_memory. The
            equations of as many atoms are solved together as fit under it
            (_cphf_block_atoms); the fewer the blocks the less time they take
        residual_tol : float
            If set, solve with cphf.solve_residual to this tolerance, otherwise
            with cphf.solve to mf.conv_tol_cpscf. Hessian objects pass their
            cphf_residual_tol (1e-4 by default)
        scale_trials : bool
            scale_trials of cphf.solve_residual
        h1occ : array [natm,3,nao,nocc]
            A part of H1 as its products with the occupied orbitals, added to
            those of h1ao
        two_level : (function, function)
            (fx_cheap, fx_diff), with residual_tol: the induced potential of a
            cheaper model and what fx adds to it. The equations of the cheap
            model are solved first and fx_diff is evaluated for their
            solution (cphf.solve_two_level); fx itself only if that leaves
            residuals above residual_tol. The solution is that of fx to
            residual_tol.
        second_order : dict
            Gets 'de2' [natm,natm,3,3] (with residual_tol): what hess_elec
            adds to the terms it takes from these orbitals, so that they are
            right to second order in the residuals of the equations. With x
            the solution before its last update, x0 the uncoupled one and r
            the residual, the terms of the perturbations A and B are off by
            4 (x_A - x0_A) r_B at first order: nothing for the plain solver on
            one block of atoms (r is orthogonal to the trial vectors that
            x - x0 is made of), but not for the solution of a cheaper model,
            nor between two blocks.
    '''
    mol = mf.mol
    log = logger.new_logger(mf, verbose)
    if atmlst is None: atmlst = range(mol.natm)

    nao, nmo = mo_coeff.shape
    mocc = mo_coeff[:,mo_occ>0]
    nocc = mocc.shape[1]

    if fx is None:
        fx = gen_vind(mf, mo_coeff, mo_occ)
    s1a = -mol.intor('int1e_ipovlp', comp=3)

    def _ao2mo(mat):
        return numpy.asarray([reduce(numpy.dot, (mo_coeff.T, x, mocc)) for x in mat])

    blksize = _cphf_block_atoms(len(atmlst), nao, [nmo], [nocc], residual_tol or mf.conv_tol_cpscf,
                                fx if two_level is None else two_level[0],
                                mf.max_memory if max_memory is None else max_memory, log)
    mo1s = [None] * mol.natm
    e1s = [None] * mol.natm
    aoslices = mol.aoslice_by_atom()
    kept = [] if second_order is not None and residual_tol is not None else None
    for ia0, ia1 in lib.prange(0, len(atmlst), blksize):
        s1vo = []
        h1vo = []
        for i0 in range(ia0, ia1):
            ia = atmlst[i0]
            shl0, shl1, p0, p1 = aoslices[ia]
            s1ao = numpy.zeros((3,nao,nao))
            s1ao[:,p0:p1] += s1a[:,p0:p1]
            s1ao[:,:,p0:p1] += s1a[:,p0:p1].transpose(0,2,1)
            s1vo.append(_ao2mo(s1ao))
            h1 = _ao2mo(h1ao[ia])
            if h1occ is not None:
                h1 += lib.einsum('pq,xpi->xqi', mo_coeff, h1occ[ia])
            h1vo.append(h1)

        h1vo = numpy.vstack(h1vo)
        s1vo = numpy.vstack(s1vo)
        if residual_tol is None:
            tol = mf.conv_tol_cpscf * (ia1 - ia0)
            mo1, e1 = cphf.solve(fx, mo_energy, mo_occ, h1vo, s1vo,
                                 max_cycle=max_cycle, level_shift=level_shift, tol=tol,
                                 verbose=log)
        elif two_level is None:
            mo1, e1 = cphf.solve_residual(fx, mo_energy, mo_occ, h1vo, s1vo,
                                          max_cycle=max_cycle, tol=residual_tol,
                                          verbose=log, level_shift=level_shift,
                                          scale_trials=scale_trials, second_order=kept)
        else:
            mo1, e1 = cphf.solve_two_level(fx, two_level[0], two_level[1], mo_energy, mo_occ,
                                           h1vo, s1vo, max_cycle=max_cycle, tol=residual_tol,
                                           verbose=log, level_shift=level_shift,
                                           scale_trials=scale_trials, second_order=kept,
                                           cheap_tol=_two_level_cheap_tol(residual_tol))
        mo1 = numpy.einsum('pq,xqi->xpi', mo_coeff, mo1).reshape(-1,3,nao,nocc)
        e1 = e1.reshape(-1,3,nocc,nocc)

        for k in range(ia1-ia0):
            ia = atmlst[k+ia0]
            mo1s[ia] = mo1[k]
            e1s[ia] = e1[k].reshape(3,nocc,nocc)
        mo1 = e1 = None
    if kept:
        second_order['de2'] = _second_order_term(kept, len(atmlst), 4.)
    return mo1s, e1s

# HessianBase.cphf_xc_single applies with a cphf_residual_tol of at least this: the rounding errors of the
# single-precision products, which the solver does not see in its residuals, are then below 1/100 of what it
# leaves (they are to the equations what a residual of about 1e-7 is).
CPHF_XC_SINGLE_MIN_TOL = 1e-5

# The tolerance of the cheap model's equations in the two-level CPHF, as a fraction of the tolerance of the
# model's own (cphf.solve_two_level): the residuals of the model are the cheap model's plus the difference
# of the two responses of the solution, which this leaves room for. Above tolerance they cost a cycle with the
# model's own response for the perturbations concerned.
TWO_LEVEL_CHEAP_TOL = .9
# ... of a tolerance no tighter than this. The two responses differ by about as much in the solver's measure
# (up to 9e-5 for the VV10 response on grids of level 0 against level 1, wB97M-V/def2-TZVPD), and what the
# cheap model's equations are solved beyond it, the model's own cycles do again from a new set of trial
# vectors: with it a tighter cphf_residual_tol costs no more than with the plain solver.
TWO_LEVEL_CHEAP_TOL_FLOOR = 1e-4

def _two_level_cheap_tol(residual_tol):
    return max(residual_tol, TWO_LEVEL_CHEAP_TOL_FLOOR) * TWO_LEVEL_CHEAP_TOL

def _second_order_term(kept, natm, factor):
    '''-factor (x_A - x0_A) r_B as [natm,natm,3,3], from the pairs (x - x0, r) of the blocks of
    perturbations (second_order of cphf.solve_residual): see solve_mo1'''
    n = sum(len(d) for d, r in kept)
    assert n == natm * 3
    w = numpy.empty((n,n))
    p0 = 0
    for d, _ in kept:
        p1 = p0 + len(d)
        q0 = 0
        for _, r in kept:
            q1 = q0 + len(r)
            w[p0:p1,q0:q1] = lib.dot(d, r.T)
            q0 = q1
        p0 = p1
    w *= -factor
    return w.reshape(natm,3,natm,3).transpose(0,2,1,3)

def _first_array(mo1):
    '''The first array of the first order orbitals that solve_mo1 returns: a list over the atoms,
    or one such list per spin'''
    while mo1 is not None and not isinstance(mo1, numpy.ndarray):
        mo1 = next((x for x in mo1 if x is not None), None)
    return mo1

def _keep_second_order(hessobj, mo1, de2):
    '''Keeps de2, the 'de2' of solve_mo1's second_order, on hessobj for the hess_elec that gets
    the first order orbitals mo1 it belongs to (_take_second_order). The orbitals are known by a
    weak reference to their first array: nothing keeps them alive.'''
    first = None if de2 is None else _first_array(mo1)
    hessobj._cphf_second_order = None if first is None else (weakref.ref(first), de2)

def _take_second_order(hessobj, mo1):
    '''The term kept for the first order orbitals mo1, where they are the arrays that the
    solve_mo1 of hessobj returned last; otherwise None'''
    kept = getattr(hessobj, '_cphf_second_order', None)
    if kept is not None:
        first = kept[0]()
        if first is not None and first is _first_array(mo1):
            return kept[1]

class _SumVind:
    '''The response function of a model as that of a cheaper one plus what the model adds to it
    (fx_cheap and fx_diff of the two-level CPHF): a response function made for the model would keep
    a second XC kernel'''
    def __init__(self, fx_cheap, fx_diff):
        self.fx_cheap = fx_cheap
        self.fx_diff = fx_diff

    def __call__(self, mo1):
        v1 = self.fx_cheap(mo1)
        v1 += self.fx_diff(mo1).reshape(v1.shape)
        return v1

def gen_vind(mf, mo_coeff, mo_occ, xc_single=False):
    '''The response function of the CPHF equations. xc_single: the matrix
    products of the XC response of DFT in single precision, where the response
    function has that (vind_mo of scf._response_functions).'''
    nao, nmo = mo_coeff.shape
    mocc = mo_coeff[:,mo_occ>0]
    nocc = mocc.shape[1]
    vresp = mf.gen_response(mo_coeff, mo_occ, hermi=1)
    # The XC response from the factors of dm1 where the response function offers it
    vind_mo = getattr(vresp, 'vind_mo', None)
    kwargs = {'xc_single': True} if xc_single else {}
    def fx(mo1):
        mo1 = mo1.reshape(-1,nmo,nocc)
        if vind_mo is not None:
            return vind_mo(None, mo1*2, **kwargs) # *2 for double occupancy
        nset = len(mo1)
        dm1 = numpy.empty((nset,nao,nao))
        for i, x in enumerate(mo1):
            dm = reduce(numpy.dot, (mo_coeff, x*2, mocc.T)) # *2 for double occupancy
            dm1[i] = dm + dm.T
        v1 = vresp(dm1)
        v1vo = numpy.empty_like(mo1)
        for i, x in enumerate(v1):
            v1vo[i] = reduce(numpy.dot, (mo_coeff.T, x, mocc))
        return v1vo
    if vind_mo is not None:
        fx.memory = vind_mo.memory
    return fx

def hess_nuc(mol, atmlst=None):
    h = numpy.zeros((mol.natm,mol.natm,3,3))
    qs = numpy.asarray([mol.atom_charge(i) for i in range(mol.natm)])
    rs = numpy.asarray([mol.atom_coord(i) for i in range(mol.natm)])
    for i in range(mol.natm):
        r12 = rs[i] - rs
        s12 = numpy.sqrt(numpy.einsum('ki,ki->k', r12, r12))
        s12[i] = 1e60
        tmp1 = qs[i] * qs / s12**3
        tmp2 = numpy.einsum('k, ki,kj->kij',-3*qs[i]*qs/s12**5, r12, r12)

        h[i,i,0,0] = h[i,i,1,1] = h[i,i,2,2] = -tmp1.sum()
        h[i,i] -= numpy.einsum('kij->ij', tmp2)

        h[i,:,0,0] += tmp1
        h[i,:,1,1] += tmp1
        h[i,:,2,2] += tmp1
        h[i,:] += tmp2

    if atmlst is not None:
        h = h[atmlst][:,atmlst]
    return h


def gen_hop(hobj, mo_energy=None, mo_coeff=None, mo_occ=None, verbose=None):
    log = logger.new_logger(hobj, verbose)
    mol = hobj.mol
    mf = hobj.base

    if mo_energy is None: mo_energy = mf.mo_energy
    if mo_occ is None:    mo_occ = mf.mo_occ
    if mo_coeff is None:  mo_coeff = mf.mo_coeff

    natm = mol.natm
    nao, nmo = mo_coeff.shape
    mocc = mo_coeff[:,mo_occ>0]
    nocc = mocc.shape[1]

    atmlst = range(natm)
    max_memory = max(2000, hobj.max_memory - lib.current_memory()[0])
    de2 = hobj.partial_hess_elec(mo_energy, mo_coeff, mo_occ, atmlst,
                                 max_memory, log)
    de2 += hobj.hess_nuc()

    h1ao_cache = hobj.make_h1(mo_coeff, mo_occ, None, atmlst, log)

    aoslices = mol.aoslice_by_atom()
    s1a = -mol.intor('int1e_ipovlp', comp=3)

    fvind = gen_vind(mf, mo_coeff, mo_occ)
    def h_op(x):
        x = x.reshape(natm,3)
        hx = numpy.einsum('abxy,ax->by', de2, x)
        h1ao = 0
        s1ao = 0
        for ia in range(natm):
            shl0, shl1, p0, p1 = aoslices[ia]
            h1ao += numpy.einsum('x,xij->ij', x[ia], h1ao_cache[ia])
            s1ao_i = numpy.zeros((3,nao,nao))
            s1ao_i[:,p0:p1] += s1a[:,p0:p1]
            s1ao_i[:,:,p0:p1] += s1a[:,p0:p1].transpose(0,2,1)
            s1ao += numpy.einsum('x,xij->ij', x[ia], s1ao_i)

        s1vo = reduce(numpy.dot, (mo_coeff.T, s1ao, mocc))
        h1vo = reduce(numpy.dot, (mo_coeff.T, h1ao, mocc))
        mo1, mo_e1 = cphf.solve(fvind, mo_energy, mo_occ, h1vo, s1vo, verbose=log)
        mo1 = numpy.dot(mo_coeff, mo1)
        mo_e1 = mo_e1.reshape(nocc,nocc)
        dm1 = numpy.einsum('pi,qi->pq', mo1, mocc)
        dme1 = numpy.einsum('pi,qi,i->pq', mo1, mocc, mo_energy[mo_occ>0])
        dme1 = dme1 + dme1.T + reduce(numpy.dot, (mocc, mo_e1.T, mocc.T))

        for ja in range(natm):
            q0, q1 = aoslices[ja][2:]
            hx[ja] += numpy.einsum('xpq,pq->x', h1ao_cache[ja], dm1) * 4
            hx[ja] -= numpy.einsum('xpq,pq->x', s1a[:,q0:q1], dme1[q0:q1]) * 2
            hx[ja] -= numpy.einsum('xpq,qp->x', s1a[:,q0:q1], dme1[:,q0:q1]) * 2
        return hx.ravel()

    hdiag = numpy.einsum('aaxx->ax', de2).ravel()
    return h_op, hdiag


def _aug_etb(mol):
    '''df.aug_etb(mol), without its lines on the exponents of each element'''
    from pyscf.df import addons
    with lib.temporary_env(mol, verbose=min(mol.verbose, logger.NOTE)):
        return addons.aug_etb(mol)

def _sgx_response_scf(mf, level, auxbasis=None, log_label='CPHF response'):
    '''A copy of the SCF object mf whose J and K, and so those of its response
    function, are direct SCF's J (auxbasis None) or RI-J in the fitting basis
    auxbasis ('aug_etb': df.aug_etb(mol)), and SGX's K on grid level level, the
    shell pairs of K screened by batch as in mf.RIJCOSX(). The orbitals, the XC
    grids and everything else are mf's.'''
    if getattr(mf, 'with_df', None) is not None:
        raise NotImplementedError('sgx_response with a density-fitted SCF')
    from pyscf.sgx.sgx import rijcosx
    if auxbasis is None:
        mf_sgx = rijcosx(mf)
    else:
        if isinstance(auxbasis, str) and auxbasis.lower().replace('-', '_') == 'aug_etb':
            auxbasis = _aug_etb(mf.mol)
        mf_sgx = rijcosx(mf, auxbasis=auxbasis)
    sgx = mf_sgx.with_df
    if auxbasis is None:
        sgx.dfj = False
        sgx.direct_j = True
    sgx.grids_level_i = sgx.grids_level_f = level
    sgx.build(level=level)
    # the state of an SCF that this copy does not run
    mf_sgx._nsteps_direct = 0
    mf_sgx._in_scf = False
    if log_label is not None:
        logger.info(mf, '%s with %s and SGX K on grid level %d, %d points', log_label,
                    'direct J' if auxbasis is None else 'RI-J', level, sgx.grids.weights.size)
    return mf_sgx

def _cphf_response(hessobj, gen_vind, fx, mo_coeff, mo_occ, residual_tol, verbose=None):
    '''(fx, two_level) for the solve_mo1 of a Hessian object: the response function of its CPHF
    equations (None: that of hessobj.base, which solve_mo1 makes) and, for the two-level CPHF,
    (fx_cheap, fx_diff) of hessobj.gen_vind_two_level, or None. A response function given as fx is
    used as it is. gen_vind: that of the module of hessobj (restricted or unrestricted).'''
    if fx is not None:
        return fx, None
    mf = hessobj.base
    if hessobj.sgx_response:
        mf = _sgx_response_scf(mf, hessobj.sgx_response_level, hessobj.sgx_response_auxbasis)
    xc_single = _cphf_xc_single(hessobj, residual_tol)
    two_level = None
    gen_two_level = getattr(hessobj, 'gen_vind_two_level', None)
    if hessobj.cphf_two_level and residual_tol is not None and gen_two_level is not None:
        two_level = gen_two_level(mf, mo_coeff, mo_occ, verbose, xc_single=xc_single)
    if two_level is not None:
        fx = _SumVind(*two_level)
    elif hessobj.sgx_response or xc_single:
        fx = gen_vind(mf, mo_coeff, mo_occ, xc_single)
    return fx, two_level

def _cphf_xc_single(hessobj, residual_tol):
    '''Whether the CPHF of a Hessian object takes the XC response of its trial
    vectors with matrix products in single precision: HessianBase.cphf_xc_single
    with the residual solver at a tolerance of CPHF_XC_SINGLE_MIN_TOL or more,
    for a DFT object.'''
    return bool(getattr(hessobj, 'cphf_xc_single', False) and residual_tol is not None
                and residual_tol >= CPHF_XC_SINGLE_MIN_TOL
                and isinstance(hessobj.base, hf.KohnShamDFT))

def _sgx_deriv_k(hessobj, mos_occ, omega, alpha, hyb, with_ek=True, with_ao=False):
    '''The exchange terms of HessianBase.sgx_deriv for the occupied orbitals mos_occ of each spin
    (one array for a restricted reference): (ek, kocc, kao) of sgx.sgx_hess.get_k_deriv on the SGX
    grid of level hessobj.sgx_deriv_level, for the exchange hyb/r12 + (alpha - hyb) erf(omega r12)/r12
    of a hybrid functional in one evaluation, for all atoms.

    partial_hess_elec takes ek and make_h1 the products kocc with the occupied orbitals, which one
    pass over the integrals makes together: the kocc of a call with ek are kept on hessobj for the
    next call without ek for the same orbitals, grid level and exchange (hess_elec calls
    partial_hess_elec, then make_h1). With with_ao: kao, the AO matrices, in place of kocc.'''
    from pyscf.sgx import sgx_hess
    mf = hessobj.base
    level = hessobj.sgx_deriv_level
    key = (level, omega, alpha, hyb) + tuple(c.shape for c in mos_occ)
    kept = hessobj.__dict__.pop('_sgx_deriv_kept', None)
    if (not with_ek and not with_ao and kept is not None and kept[0] == key
            and all(numpy.array_equal(a, b) for a, b in zip(kept[1], mos_occ))):
        return None, kept[2], None
    kept = None
    sgx = _sgx_response_scf(mf, level, log_label=None).with_df
    logger.info(hessobj, 'Exchange derivative terms at fixed orbitals by SGX on grid level %d, %d points',
                level, sgx.grids.weights.size)
    kwargs = dict(with_ek=with_ek, with_kocc=not with_ao, with_ao=with_ao,
                  max_memory=mf.max_memory, verbose=hessobj.verbose)
    if omega == 0 or alpha == hyb:
        # one operator, hyb / r12
        out = sgx_hess.get_k_deriv(sgx, mos_occ, **kwargs)
        ek, kocc, kao = [None if v is None else
                         (v * hyb if isinstance(v, numpy.ndarray) else [u * hyb for u in v])
                         for v in out]
    else:
        ek, kocc, kao = sgx_hess.get_k_deriv(sgx, mos_occ, omega, (hyb, alpha - hyb), **kwargs)
    if with_ek and kocc is not None:
        hessobj._sgx_deriv_kept = (key, [numpy.array(c) for c in mos_occ], kocc)
    return ek, kocc, kao

def _rij_deriv_j(hessobj, dm, with_ej=True, with_vj=True, vj_out=None):
    '''The Coulomb terms of HessianBase.sgx_deriv_auxbasis for the total density dm: (ej, vj) of
    df.hessian.rij.get_j_deriv in that fitting basis ('aug_etb': rij.aug_etb_deriv(mol)), for all
    atoms. None, with a warning, where the J-engine does not take the molecule (Cartesian
    functions, very high angular momenta): the caller then computes the exact terms.'''
    from pyscf.df import addons
    from pyscf.df.hessian import rij
    mol = hessobj.mol
    auxbasis = hessobj.sgx_deriv_auxbasis
    if isinstance(auxbasis, str) and auxbasis.lower().replace('-', '_') == 'aug_etb':
        # the even-tempered basis with the functions of the density's derivative
        auxbasis = rij.aug_etb_deriv(mol)
    try:
        auxmol = addons.make_auxmol(mol, auxbasis)
        out = rij.get_j_deriv(mol, auxmol, dm, getattr(hessobj.base, 'direct_scf_tol', 1e-13),
                              with_ej, with_vj, vj_out, hessobj.verbose)
    except NotImplementedError as e:
        logger.warn(hessobj, 'sgx_deriv_auxbasis is not used, the Coulomb derivative terms are '
                    'the exact ones: %s', e)
        return None
    logger.info(hessobj, 'Coulomb derivative terms at fixed orbitals by RI-J, %d auxiliary functions',
                auxmol.nao)
    return out

def _check_sgx_deriv(hessobj):
    '''HessianBase.sgx_deriv is implemented for RKS and UKS with the four-index integrals'''
    if hessobj.sgx_deriv:
        raise NotImplementedError('sgx_deriv for the Hessian of %s: it is implemented for RKS and '
                                  'UKS without density fitting' % hessobj.base.__class__.__name__)

# The least that the XC terms of a DFT Hessian take, MB: the blocks of
# partial_hess_elec and make_h1 (hessian.rks, hessian.uks) are given 2000 MB
# where less is left under max_memory, and the arrays beside a block's AO
# values came to 20-30% more (2.4 and 2.6 GB over 11 GB of semi-direct ERIs:
# UKS, a meta-GGA, 16 atoms with def2-TZVPD)
XC_MIN_MEMORY = 2600

@contextlib.contextmanager
def _without_semi_direct(mf, nset):
    '''Release the semi-direct ERIs of the SCF's J/K (SCF.semi_direct), and
    keep get_jk from storing them again for the duration, if what the Hessian
    takes does not fit under mf.max_memory beside them: the arrays of nset
    perturbations that it keeps (H1 and the CPHF's density matrices and
    responses, about five matrices each) and, for DFT, the XC_MIN_MEMORY that
    its XC terms take whatever is left. Its derivative integrals are other
    ones, and the many-density J/K of the CPHF (_vhf._direct_s8_batch) does not
    read them; only its calls for few dms do. The next SCF stores them again.'''
    nao = mf.mol.nao
    need = 5 * nset * nao**2 * 8e-6
    if isinstance(mf, hf.KohnShamDFT):
        need += XC_MIN_MEMORY
    now = lib.current_memory()[0]
    if not getattr(mf, 'semi_direct', False) or now + need <= mf.max_memory:
        yield
        return
    held = 0
    for vhfopt in getattr(mf, '_opt', {}).values():
        if vhfopt is not None:
            sd = vhfopt.__dict__.pop('semi_direct_eri', None)
            if sd is not None:
                held += sd.nbytes
            sd = None
    if held:
        logger.info(mf, 'The semi-direct ERIs of the SCF (%d MB) are released for the Hessian, which '
                    'takes %d MB or more: %d MB resident, max_memory %d MB',
                    held / 1e6, need, now, mf.max_memory)
    with lib.temporary_env(mf, semi_direct=False):
        yield

class HessianBase(lib.StreamObject):
    '''Non-relativistic restricted Hartree-Fock hessian'''

    # Max. number of iterations for Krylov solver
    max_cycle = 50
    # Shift virtual orbitals to slightly improve the convergence speed of Krylov solver
    # A small level_shift ~ 0.1 is often helpful to decrease 2 - 3 iterations
    # while the error of cphf solver may be increased by one magnitude.
    level_shift = 0
    # Approximate the J and K of the CPHF response, only those: direct SCF's J and
    # SGX's K on grid level sgx_response_level. The SCF, the derivative integrals
    # and the XC and VV10 responses stay exact. Restricted references without
    # density fitting only. Level 1 moved the harmonic frequencies of
    # wB97M-V/def2-TZVPD Hessians (water dimer, H2PO4-, glycine) by at most 0.03
    # cm^-1; level 0, whose K costs half as much, by 0.1 to 1.2 cm^-1 with these
    # diffuse functions (0.03 to 0.5 cm^-1 with def2-SVP and def2-TZVP).
    sgx_response = False
    sgx_response_level = 1
    # The J of the response under sgx_response: None for direct SCF's (exact), or
    # the fitting basis of RI-J, whose many-density J-engine costs a small
    # fraction of it. 'aug_etb' is the even-tempered basis of df.aug_etb(mol);
    # the Coulomb-fitting sets of the SCF (def2-universal-jfit) miss the core
    # region of the response densities of the nuclei and cost a few tenths of a
    # cm^-1.
    sgx_response_auxbasis = None
    # The CPHF equations are solved by cphf.solve_residual until the true
    # (preconditioned) residual of every perturbation is below this. The error
    # of the Hessian goes as its square: about 1e-8 for 1e-4. None: PySCF's
    # Krylov solver, cphf.solve, to mf.conv_tol_cpscf (SGX_RESPONSE_RESIDUAL_TOL
    # under sgx_response). That one stops on the size of its Krylov vectors,
    # for DFT well short of a converged solution at the default conv_tol_cpscf:
    # 0.003 to 0.05 cm^-1 in the frequencies of RKS Hessians, 1.2 cm^-1 (2e-4 in
    # the Hessian) for a UKS/B3LYP radical, for the same number of response
    # calls. Quantities linear in the CPHF solution need a tighter tol than
    # the Hessian does (pyscf.eph keeps cphf.solve).
    cphf_residual_tol = 1e-4
    # Two-level CPHF (with cphf_residual_tol; functionals with a VV10 term, RKS
    # and UKS): the cycles of trial vectors take the VV10 response on grids of
    # level cphf_two_level_nlcgrids_level (a Grids object is used as it is),
    # where its sum over all pairs of points is a small fraction of the one on
    # the grids of the VV10 response (mf.second_nlcgrids if set, otherwise
    # mf.nlcgrids). On these it is evaluated once, for the solution, and the
    # residuals are those of the model itself: where they are above
    # cphf_residual_tol the solver goes on with the model's own response
    # (cphf.solve_two_level). The Hessian is the model's to second order in
    # the residuals, as with the plain solver. False, or the level None: the
    # plain solver.
    cphf_two_level = getattr(__config__, 'hessian_rhf_cphf_two_level', True)
    cphf_two_level_nlcgrids_level = getattr(__config__, 'hessian_rhf_cphf_two_level_nlcgrids_level', 0)
    # The XC-kernel response of the CPHF's trial vectors with matrix products in
    # single precision (DFT with cphf_residual_tol of CPHF_XC_SINGLE_MIN_TOL or
    # more; NumInt's rks_fxc_mo and uks_fxc_mo with single): about 9/10 of that
    # response is matrix products, which take half the time. The densities of
    # the trial vectors and their potentials are summed in double precision
    # from rounded factors, and the products of the potentials with the AOs
    # and the occupied orbitals are rounded for all AOs but those with large
    # coefficients in the orbitals (numint.single_precision_rows), whose
    # rounding errors the transformation to the orbitals would multiply: the
    # diffuse functions of a basis that has them. A trial vector whose own AO
    # coefficients are too large for rounded factors, next to its orbital
    # coefficients, goes through the kernel in double precision
    # (numint.single_precision_sets: a few vectors of a CPHF). The rounding
    # errors are to the equations what a residual of 1e-7 is (7e-8 and 6e-8
    # for a 16-atom radical and a 24-atom molecule at wB97M-V/def2-TZVPD),
    # next to the solver's 1e-4, and the results are reproducible to that and
    # no longer to the last digits: the rounding makes of a change in the
    # last digit of a trial vector one of 1e-7 of its response. False: double
    # precision.
    cphf_xc_single = getattr(__config__, 'hessian_rhf_cphf_xc_single', True)
    # Seminumerical exchange for the exchange terms at fixed orbitals of a hybrid
    # functional's Hessian: the second derivatives of the exchange energy and
    # the exchange part of the Fock matrix derivatives, in place of the
    # derivatives of the four-index integrals (sgx.sgx_hess), on SGX's grid of
    # level sgx_deriv_level. The SCF and its orbitals are untouched; RKS and UKS
    # without density fitting. Independent of sgx_response, which approximates
    # the response of the CPHF. The error is that of the quadrature and falls
    # with the level: at def2-TZVPD on level 2, frequencies within 0.14 cm^-1
    # (rms 0.02 to 0.04) for a 16-atom radical and two saddle points; for one
    # of these 0.13, 0.016 and 0.001 cm^-1 on levels 3, 4 and 5. Level 1 is too
    # coarse (3.3 cm^-1 for a torsion at 55 cm^-1). A level costs about twice
    # the one below it.
    sgx_deriv = False
    sgx_deriv_level = 2
    # The Coulomb terms at fixed orbitals under sgx_deriv: None for the exact
    # ones, or the fitting basis of RI-J (df.hessian.rij). 'aug_etb' is
    # df.hessian.rij.aug_etb_deriv(mol): the even-tempered basis of df.aug_etb
    # with the functions that the derivative of the density takes, which the
    # second derivatives need. The terms then cost a small fraction of the
    # exact ones (the same radical: 14 s for 117 s). The error is that of the
    # fit: 0.002 to 0.04 cm^-1 on four small molecules with 'aug_etb'. Not
    # df.aug_etb(mol) itself (0.04 to 0.10 cm^-1 on three of them, and 1.2 on
    # H + H2 with def2-TZVP, whose atoms have no neighbour with more
    # functions), and not a small universal J-fitting basis
    # (def2-universal-jfit: 1.3 to 4.9 cm^-1). With 'aug_etb' and level 2 the
    # frequencies of the radical, of caffeine and of two saddle points
    # (def2-TZVPD, SMD water) stay within 0.15 cm^-1 of those of the Hessian
    # with the exact terms (rms 0.02 to 0.04).
    sgx_deriv_auxbasis = None

    _keys = {
        'mol', 'base', 'atmlst', 'de', 'max_cycle', 'level_shift',
        'sgx_response', 'sgx_response_level', 'sgx_response_auxbasis', 'cphf_residual_tol',
        'cphf_two_level', 'cphf_two_level_nlcgrids_level',
        'sgx_deriv', 'sgx_deriv_level', 'sgx_deriv_auxbasis',
    }

    def __init__(self, scf_method):
        self.verbose = scf_method.verbose
        self.stdout = scf_method.stdout
        self.mol = scf_method.mol
        self.base = scf_method
        self.max_memory = self.mol.max_memory
        self.atmlst = range(self.mol.natm)
        self.de = numpy.zeros((0,0,3,3))  # (A,B,dR_A,dR_B)

    def hess_elec(self, *args, **kwargs):
        raise NotImplementedError

    def make_h1(self, *args, **kwargs):
        raise NotImplementedError

    def get_hcore(self, mol=None):
        if mol is None: mol = self.mol
        return get_hcore(mol)

    def hcore_generator(self, mol=None):
        if mol is None: mol = self.mol
        with_x2c = getattr(self.base, 'with_x2c', None)
        if with_x2c:
            return with_x2c.hcore_deriv_generator(deriv=2)

        with_ecp = mol.has_ecp()
        if with_ecp:
            ecp_atoms = set(mol._ecpbas[:,gto.ATOM_OF])
        else:
            ecp_atoms = ()
        aoslices = mol.aoslice_by_atom()
        nbas = mol.nbas
        nao = mol.nao_nr()
        h1aa, h1ab = self.get_hcore(mol)
        def get_hcore(iatm, jatm):
            ish0, ish1, i0, i1 = aoslices[iatm]
            jsh0, jsh1, j0, j1 = aoslices[jatm]
            zi = mol.atom_charge(iatm)
            zj = mol.atom_charge(jatm)
            if iatm == jatm:
                with mol.with_rinv_at_nucleus(iatm):
                    rinv2aa = mol.intor('int1e_ipiprinv', comp=9)
                    rinv2ab = mol.intor('int1e_iprinvip', comp=9)
                    rinv2aa *= zi
                    rinv2ab *= zi
                    if with_ecp and iatm in ecp_atoms:
                        rinv2aa -= mol.intor('ECPscalar_ipiprinv', comp=9)
                        rinv2ab -= mol.intor('ECPscalar_iprinvip', comp=9)
                rinv2aa = rinv2aa.reshape(3,3,nao,nao)
                rinv2ab = rinv2ab.reshape(3,3,nao,nao)
                hcore = -rinv2aa - rinv2ab
                hcore[:,:,i0:i1] += h1aa[:,:,i0:i1]
                hcore[:,:,i0:i1] += rinv2aa[:,:,i0:i1]
                hcore[:,:,i0:i1] += rinv2ab[:,:,i0:i1]
                hcore[:,:,:,i0:i1] += rinv2aa[:,:,i0:i1].transpose(0,1,3,2)
                hcore[:,:,:,i0:i1] += rinv2ab[:,:,:,i0:i1]
                hcore[:,:,i0:i1,i0:i1] += h1ab[:,:,i0:i1,i0:i1]

            else:
                hcore = numpy.zeros((3,3,nao,nao))
                hcore[:,:,i0:i1,j0:j1] += h1ab[:,:,i0:i1,j0:j1]
                with mol.with_rinv_at_nucleus(iatm):
                    shls_slice = (jsh0, jsh1, 0, nbas)
                    rinv2aa = mol.intor('int1e_ipiprinv', comp=9, shls_slice=shls_slice)
                    rinv2ab = mol.intor('int1e_iprinvip', comp=9, shls_slice=shls_slice)
                    rinv2aa *= zi
                    rinv2ab *= zi
                    if with_ecp and iatm in ecp_atoms:
                        rinv2aa -= mol.intor('ECPscalar_ipiprinv', comp=9, shls_slice=shls_slice)
                        rinv2ab -= mol.intor('ECPscalar_iprinvip', comp=9, shls_slice=shls_slice)
                    hcore[:,:,j0:j1] += rinv2aa.reshape(3,3,j1-j0,nao)
                    hcore[:,:,j0:j1] += rinv2ab.reshape(3,3,j1-j0,nao).transpose(1,0,2,3)

                with mol.with_rinv_at_nucleus(jatm):
                    shls_slice = (ish0, ish1, 0, nbas)
                    rinv2aa = mol.intor('int1e_ipiprinv', comp=9, shls_slice=shls_slice)
                    rinv2ab = mol.intor('int1e_iprinvip', comp=9, shls_slice=shls_slice)
                    rinv2aa *= zj
                    rinv2ab *= zj
                    if with_ecp and jatm in ecp_atoms:
                        rinv2aa -= mol.intor('ECPscalar_ipiprinv', comp=9, shls_slice=shls_slice)
                        rinv2ab -= mol.intor('ECPscalar_iprinvip', comp=9, shls_slice=shls_slice)
                    hcore[:,:,i0:i1] += rinv2aa.reshape(3,3,i1-i0,nao)
                    hcore[:,:,i0:i1] += rinv2ab.reshape(3,3,i1-i0,nao)
            return hcore + hcore.conj().transpose(0,1,3,2)
        return get_hcore

    def solve_mo1(self, mo_energy, mo_coeff, mo_occ, h1ao,
                  fx=None, atmlst=None, max_memory=None, verbose=None, h1occ=None):
        residual_tol = _cphf_residual_tol(self)
        # Direct SCF's integrals skip more for the smaller trial vectors of the
        # later cycles. SGX's K, with its absolute thresholds, needs them at
        # unit size, and density fitting has no such screening to gain from.
        scale_trials = (fx is None and not self.sgx_response
                        and not getattr(self.base, 'with_df', None))
        fx, two_level = _cphf_response(self, gen_vind, fx, mo_coeff, mo_occ, residual_tol,
                                       verbose)
        second_order = {}
        out = solve_mo1(self.base, mo_energy, mo_coeff, mo_occ, h1ao,
                        fx, atmlst, max_memory, verbose,
                        max_cycle=self.max_cycle, level_shift=self.level_shift,
                        residual_tol=residual_tol, scale_trials=scale_trials, h1occ=h1occ,
                        two_level=two_level, second_order=second_order)
        # for the hess_elec that gets these orbitals
        _keep_second_order(self, out[0], second_order.get('de2'))
        return out

    def hess_nuc(self, mol=None, atmlst=None):
        if mol is None: mol = self.mol
        return hess_nuc(mol, atmlst)

    def kernel(self, mo_energy=None, mo_coeff=None, mo_occ=None, atmlst=None):
        if mo_energy is None:
            if self.base.mo_energy is None:
                self.base.run()
            mo_energy = self.base.mo_energy
        if mo_coeff is None: mo_coeff = self.base.mo_coeff
        if mo_occ is None: mo_occ = self.base.mo_occ
        if atmlst is None:
            atmlst = self.atmlst
        else:
            self.atmlst = atmlst

        # 3 perturbations of each atom, for each spin of UHF
        nset = 3 * len(atmlst) * (2 if numpy.ndim(mo_occ) == 2 else 1)
        with _without_semi_direct(self.base, nset):
            de = self.hess_elec(mo_energy, mo_coeff, mo_occ, atmlst=atmlst)
        self.de = de + self.hess_nuc(self.mol, atmlst=atmlst)
        if self.base.do_disp():
            self.de += self.get_dispersion()
        return self.de
    hess = kernel

    gen_hop = gen_hop

    # to_gpu can be reused only when __init__ still takes mf
    to_gpu = lib.to_gpu

class Hessian(HessianBase):

    partial_hess_elec = partial_hess_elec
    hess_elec = hess_elec
    make_h1 = make_h1

# Inject to RHF class
from pyscf import scf
scf.hf.RHF.Hessian = lib.class_as_method(Hessian)
scf.rohf.ROHF.Hessian = lib.invalid_method('Hessian')
