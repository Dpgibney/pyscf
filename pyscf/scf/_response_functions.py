#!/usr/bin/env python
# Copyright 2014-2021 The PySCF Developers. All Rights Reserved.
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
Generate SCF response functions
'''

import warnings
import numpy
from functools import reduce
from pyscf import lib
from pyscf.lib import logger
from pyscf.scf import hf, rohf, uhf, ghf, dhf, _vhf

class _Terms:
    '''Lines for the terms of one response of many densities (vind_mo, of the
    CPHF equations of a Hessian), with Logger.info and in the form of
    lib.logger.Progress: done(what) for a term that has just ended, written if
    it took PROGRESS_AFTER seconds or more; progress(what) is the Progress of a
    term made for chunks of the densities.'''
    def __init__(self, mf, nset):
        self.mf = mf
        self.nset = nset
        self.t0 = logger.perf_counter()

    def label(self, what):
        return 'response of %d densities, %s' % (self.nset, what)

    def done(self, what=None):
        t1 = logger.perf_counter()
        if what is not None and t1 - self.t0 >= logger.PROGRESS_AFTER:
            logger.info(self.mf, '    %s: done in %d s', self.label(what), t1 - self.t0)
        self.t0 = t1

    def progress(self, what):
        self.t0 = logger.perf_counter()
        return logger.Progress(self.mf, self.label(what), self.nset, 'densities')

def _log_xc_single(mf, xc_rows, sets):
    '''One line, at the first response of a vind_mo that takes its XC part in
    single precision: xc_rows['rows'] of numint.single_precision_rows and how
    many densities numint.single_precision_sets (sets) admitted; and one
    (debug) for a later response with densities that it left in double
    precision'''
    ndouble = sets.size - numpy.count_nonzero(sets)
    if 'logged' not in xc_rows:
        xc_rows['logged'] = True
        rows = xc_rows['rows']
        logger.info(mf, '    XC response from the factors with matrix products in single precision '
                    '(%d of %d AO rows of the last one in double precision), here for %d of %d '
                    'densities', rows.sum(), rows.size, sets.size - ndouble, sets.size)
    elif ndouble:
        logger.debug(mf, '    XC response: %d of %d densities in double precision (the AO coefficients '
                     'of their factors)', ndouble, sets.size)

def _cphf_chunk(mf, nset, nao, with_j, with_k, direct=None):
    '''The dms that a CPHF response holds at a time for a J/K call (with_j,
    with_k) of direct SCF: as many whole batches of that call as their dms and
    AO matrices (4 per dm) fit in half of the memory left under max_memory, at
    least one, so that a chunk costs no extra pass over the integrals, and 16
    dms for its many-dm kernels. The call sizes its batch with the chunk's dms
    in RSS. direct: whether the call is made by such passes, by default if mf
    is neither density-fitted nor SGX. Otherwise all dms at once.'''
    if direct is None:
        direct = not getattr(mf, 'with_df', None)
    if not direct:
        return nset
    left = (mf.max_memory - lib.current_memory()[0]) * .5e6
    n = int(left / (4 * 8 * nao**2))
    batch = _vhf._direct_jk_batch(nset, nao, with_j, with_k, True)
    nbatch = max(1, n // batch)
    batch = _vhf._direct_jk_batch(nset, nao, with_j, with_k, True,
                                  nbatch * batch * 8 * nao**2 / 1e6)
    return min(nset, max(nbatch * batch, 16))

def _vind_mo_memory(mf, nset, noccs, fused, max_memory, hybrid, with_nlc):
    '''MB that vind_mo takes for nset densities beside its argument, the
    products of that with the orbitals and its result: the largest of its
    terms, which come one after another and release their arrays, each with
    the least that it can do with where it goes by the memory left. noccs: the
    occupied orbitals of each spin; fused, max_memory: those of the XC and VV10
    responses, which go by the memory that was left when they were made.'''
    mol = mf.mol
    with_df = getattr(mf, 'with_df', None)
    sgx_k = hasattr(with_df, 'get_k_mo')
    # The terms that take the AO matrices of the densities, 4 per density: of
    # a chunk of 16 (_cphf_chunk; the sums of the direct J/K call are as many
    # again), or of all of them with a density-fitted SCF
    ndm = nset * len(noccs)
    if with_df is None:
        ndm = min(ndm, 16) * 2
    elif sgx_k:
        ndm = min(ndm, 16)
    memory = [ndm * 4 * mol.nao**2 * 8e-6, fused.mo_memory(nset, sum(noccs))]
    if hybrid and sgx_k:
        from pyscf.sgx.sgx_jk import k_mo_memory
        memory.append(k_mo_memory(mol, nset, noccs, mf.direct_scf_tol))
    if with_nlc and mf.do_nlc():
        # Cannot import at top due to circular dependency
        from pyscf.hessian.rks import vnlc_resp_mo_memory
        memory.append(vnlc_resp_mo_memory(mf, nset, sum(noccs), max_memory))
    return max(memory)

def _gen_rhf_response(mf, mo_coeff=None, mo_occ=None, *, dm0=None,
                      singlet=None, hermi=0, max_memory=None, with_nlc=True,
                      grids=None):
    '''Generate a function to compute the product of RHF response function and
    RHF density matrices.

    Kwargs:
        singlet (None or boolean) : If singlet is None, response function for
            orbital hessian or CPHF will be generated. If singlet is boolean,
            it is used in TDDFT response kernel.
        with_nlc (boolean) : NLC contribution is typically very small. This flag
        allows to skip NLC contribution.
        grids (Grids object) : Grids for the XC response kernel of DFT
            functionals. If not specified, the secondary grid
            ``mf.second_grids`` is used if available, otherwise ``mf.grids``.
    '''
    assert isinstance(mf, hf.RHF) and not isinstance(mf, (uhf.UHF, rohf.ROHF))

    if dm0 is None:
        if mo_coeff is None: mo_coeff = mf.mo_coeff
        if mo_occ is None: mo_occ = mf.mo_occ
    mol = mf.mol
    if isinstance(mf, hf.KohnShamDFT):
        ni = mf._numint
        if grids is None:
            grids = getattr(mf, 'second_grids', None)
        if grids is None:
            grids = mf.grids
        if grids.coords is None:
            grids.build(with_non0tab=True)
        ni.libxc.test_deriv_order(mf.xc, 2, raise_error=True)
        omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, mol.spin)
        hybrid = ni.libxc.is_hybrid_xc(mf.xc)

        if singlet is None: # for ground state orbital hessian
            spin = 0
        else:
            spin = 1
        if mo_coeff is not None and mo_occ is not None:
            rho0, vxc, fxc = ni.cache_xc_kernel(mol, grids, mf.xc,
                                                mo_coeff, mo_occ, spin)
        else:
            rho0, vxc, fxc = ni.cache_xc_kernel1(mol, grids, mf.xc,
                                                 dm0, spin)

        if max_memory is None:
            mem_now = lib.current_memory()[0]
            max_memory = max(2000, mf.max_memory*.8-mem_now)

        if not with_nlc and mf.do_nlc():
            logger.warn(mf, "NLC contribution in gen_response is NOT included")

        triplet = singlet is not None and not singlet

        def acc(v1, v, own=True):
            '''v1 + v, in place in v1; for v1=None, v itself if own (no other
            result shares its memory), else a copy'''
            if v1 is None:
                return v if own else v.copy()
            v1 += v
            return v1

        if not triplet:
            # full-range J and K in one call (and long-range K in another one)
            jk_together = hybrid and (omega == 0 or (alpha != 0 and hyb != 0))
            # J/K calls of the K alone
            k_alone = hybrid and (not jk_together or
                                  (omega != 0 and alpha != 0 and hyb != 0))

            def vind_j(dm1, v1=None):
                '''The response of the J/K call with J, the exchange of that call
                included, added to v1, or in the memory of J for v1=None'''
                if jk_together:
                    vj, vk = mf.get_jk(mol, dm1, hermi)
                    vk *= -.5 * hyb
                    own = not numpy.may_share_memory(vj, vk)
                    if hermi != 2:
                        v1 = acc(v1, vj, own)
                    vj = None
                    v1 = acc(v1, vk, own)
                elif hermi != 2:
                    v1 = acc(v1, mf.get_j(mol, dm1, hermi=hermi))
                return v1

            def vind_k(dm1, v1=None):
                '''The response of the J/K calls of the K alone added to v1'''
                if hybrid and not jk_together:
                    if alpha == 0: # LR=0, only SR exchange
                        vk = mf.get_k(mol, dm1, hermi, omega=-omega)
                        vk *= -.5 * hyb
                    else: # SR=0, only LR exchange
                        vk = mf.get_k(mol, dm1, hermi, omega=omega)
                        vk *= -.5 * alpha
                    v1 = acc(v1, vk)
                    vk = None
                if hybrid and omega != 0 and alpha != 0 and hyb != 0:
                    # SR and LR exchange with different ratios
                    vk = mf.get_k(mol, dm1, hermi, omega=omega)
                    vk *= -.5 * (alpha-hyb)
                    v1 = acc(v1, vk)
                return v1

            def vind_jk(dm1, v1=None):
                '''The Coulomb and exchange response of dm1 added to v1, or in
                the memory of J for v1=None. Each J or K stack is scaled in place
                and added before the next one is made, so that at most two are
                alive beside dm1 and v1.'''
                v1 = vind_k(dm1, vind_j(dm1, v1))
                if v1 is None:
                    v1 = numpy.zeros_like(dm1)
                return v1

            def k_mo_from_factors(a, mocc):
                '''The exchange response in the MO basis, mo_coeff^T v_k mocc, of the
                dms a[x] mocc^T + mocc a[x]^T, from SGX's K of many densities
                (SGX.get_k_mo), which needs no AO matrix of any of them; None
                if there is no such path for these dms.'''
                with_df = getattr(mf, 'with_df', None)
                if not hybrid or hermi != 1 or not hasattr(with_df, 'get_k_mo'):
                    return None
                # as vind_j and vind_k: (range parameter, coefficient)
                if omega == 0:
                    terms = ((None, -.5 * hyb),)
                elif alpha == 0: # LR=0, only SR exchange
                    terms = ((-omega, -.5 * hyb),)
                elif hyb == 0: # SR=0, only LR exchange
                    terms = ((omega, -.5 * alpha),)
                else: # SR and LR exchange with different ratios
                    # both from one evaluation of the mixed-range integrals where
                    # the SGX object has them
                    if getattr(with_df, 'mixed_range_ok', lambda: False)():
                        v = with_df.get_k_mo(a, mocc, mo_coeff, mf.direct_scf_tol, omega,
                                             mix=(hyb, alpha-hyb))
                        if v is not None:
                            v *= -.5
                            return v
                    terms = ((None, -.5 * hyb), (omega, -.5 * (alpha-hyb)))
                vk = 0
                for om, coeff in terms:
                    v = with_df.get_k_mo(a, mocc, mo_coeff, mf.direct_scf_tol, om)
                    if v is None:
                        return None
                    v *= coeff
                    vk = vk + v
                return vk
        else:
            def vind_jk(dm1, v1=None):
                '''The exchange response of dm1 (triplets have no Coulomb
                response) added to v1, or in the memory of K for v1=None, each K
                stack added before the next one is made'''
                if hybrid:
                    if omega == 0:
                        vk = mf.get_k(mol, dm1, hermi)
                        vk *= -.5 * hyb
                    elif alpha == 0: # LR=0, only SR exchange
                        vk = mf.get_k(mol, dm1, hermi, omega=-omega)
                        vk *= -.5 * hyb
                    elif hyb == 0: # SR=0, only LR exchange
                        vk = mf.get_k(mol, dm1, hermi, omega=omega)
                        vk *= -.5 * alpha
                    else: # SR and LR exchange with different ratios
                        vk = mf.get_k(mol, dm1, hermi)
                        vk *= -.5 * hyb
                    v1 = acc(v1, vk)
                    vk = None
                    if omega != 0 and alpha != 0 and hyb != 0:
                        vk = mf.get_k(mol, dm1, hermi, omega=omega)
                        vk *= -.5 * (alpha-hyb)
                        v1 = acc(v1, vk)
                if v1 is None:
                    v1 = numpy.zeros_like(dm1)
                return v1

        def vind_nlc(dm1, v1):
            # The NLC fxc of triplets is 0
            if with_nlc and mf.do_nlc() and not triplet:
                # Cannot import at top due to circular dependency
                from pyscf.hessian.rks import get_vnlc_resp, get_vnlc_resp1
                if mo_coeff is not None and mo_occ is not None:
                    v1 = get_vnlc_resp(mf, mol, mo_coeff, mo_occ, dm1, max_memory, out=v1)
                else:
                    v1 = get_vnlc_resp1(mf, mol, dm0, dm1, max_memory, out=v1)
            return v1

        if singlet is None:
            # Without specify singlet, used in ground state orbital hessian
            def vind_xc(dm1):
                return ni.nr_rks_fxc(mol, grids, mf.xc, dm0, dm1, 0, hermi,
                                     rho0, vxc, fxc, max_memory=max_memory)
        else:
            fxc *= .5
            def vind_xc(dm1):
                # nr_rks_fxc_st requires alpha of dm1, dm1*.5 should be scaled
                return ni.nr_rks_fxc_st(mol, grids, mf.xc, dm0, dm1, hermi, not triplet,
                                        rho0, vxc, fxc, max_memory=max_memory)

        def vind(dm1):
            if hermi == 2:
                return vind_jk(dm1)
            # J and K first, in memory of their own that the XC and VV10
            # responses are then added to
            v1 = vind_nlc(dm1, vind_jk(dm1))
            v1 += vind_xc(dm1)
            return v1

        # The XC response of dms whose symmetric parts are a[k] Q^T + Q a[k]^T,
        # as in CPHF (a = mo_coeff x, Q = mocc) and TDDFT (TDA: a = orbv z^T,
        # Q = orbo), can take the factors instead of the dms, with fewer flops
        # where Q has few columns next to the AOs of a grid group.
        # vind.vind_lowrank(dm1, a, P, Q) returns (v1, w) with vind(dm1) = v1 +
        # v_xc, the XC response, and w[k] = P^T v_xc[k] Q where that path is
        # cheaper for len(a) dms; otherwise (vind(dm1), 0).
        fused = None
        if hermi != 2:
            from pyscf.dft import numint
            xctype = ni._xc_type(mf.xc)
            fused = numint._fused_xc_mo(ni, mol, grids, xctype, max_memory)
        if fused is not None:
            fxc_mo = None
            def xc_lowrank(a, P, Q, progress=None, single=None, single_sets=None):
                '''w[k] = P^T v_xc[k] Q for the XC responses of the dms whose
                symmetric parts are a[k] Q^T + Q a[k]^T, None where this path
                is not the cheaper one. single, single_sets: those of NumInt's
                rks_fxc_mo (matrix products in single precision).'''
                nonlocal fxc_mo
                if not (a.dtype == P.dtype == Q.dtype == numpy.double and
                        fused.lowrank_cheaper(xctype, a.shape[2], Q.shape[1], len(a))):
                    return None
                if fxc_mo is None:
                    # the kernel that vind_xc contracts with
                    if singlet is None:
                        fxc_mo = fxc
                    elif not triplet:
                        fxc_mo = fxc[0,:,0] + fxc[0,:,1]
                    else:
                        fxc_mo = fxc[0,:,0] - fxc[0,:,1]
                w = numpy.zeros((len(a), P.shape[1], Q.shape[1]))
                fused.rks_fxc_mo(ni, xctype, fxc_mo, a, Q, P, Q, w, progress=progress,
                                 single=single, single_sets=single_sets)
                return w

            def vind_lowrank(dm1, a, P, Q):
                '''(v1, w): vind(dm1) = v1 + v_xc, w[k] = P^T v_xc[k] Q or 0, for
                dms dm1 whose symmetric parts are a[k] Q^T + Q a[k]^T'''
                a = numpy.asarray(a)
                w = xc_lowrank(a, P, Q)
                if w is None:
                    return vind(dm1), numpy.zeros((len(a), P.shape[1], Q.shape[1]))
                return vind_nlc(dm1, vind_jk(dm1)), w
            vind.vind_lowrank = vind_lowrank

            # vind.vind_mo(dm1, x) returns mo_coeff^T vind(dm1) mocc for CPHF's
            # dms dm1 = mo_coeff x mocc^T + h.c.
            if singlet is None and mo_coeff is not None and mo_occ is not None:
                mocc = mo_coeff[:,mo_occ>0]
                nmo, nocc = mo_coeff.shape[1], mocc.shape[1]
                xc_rows = {}
                def vind_mo(dm1, x, xc_single=False):
                    '''mo_coeff^T vind(dm1) mocc for the symmetric dms
                    dm1 = mo_coeff x mocc^T + h.c., x[nset,nmo,nocc], made from x
                    for dm1=None. xc_single: the matrix products of the XC
                    response from the factors in single precision, but for the
                    AO rows that numint.single_precision_rows(mo_coeff) keeps
                    in double precision and for the dms that
                    numint.single_precision_sets leaves to the kernel in
                    double precision: for the trial vectors of a solver
                    whose tolerance is well above the rounding errors that
                    leaves. The AO matrices of the dms and of their J and K
                    responses exist for a chunk of the dms at a time: the J/K
                    call with J by chunks of its own, then the K-only calls by
                    chunks of the larger K-only batches, so that no J/K call
                    makes more passes over the integrals. The XC and VV10
                    responses from the factors need none of them, nor does
                    SGX's K of many densities, whose integrals would be
                    repeated for each chunk of its densities. Without the
                    fused kernels for the VV10 grids, VV10 goes with the K-only
                    chunks.'''
                    x = numpy.asarray(x).reshape(-1,nmo,nocc)
                    nset = len(x)
                    nao = mo_coeff.shape[0]
                    a = lib.einsum('pa,kai->kpi', mo_coeff, x)
                    terms = _Terms(mf, nset)
                    single = sets = None
                    if xc_single:
                        if 'rows' not in xc_rows:
                            xc_rows['rows'] = numint.single_precision_rows(mo_coeff)
                        single = xc_rows['rows']
                        sets = numint.single_precision_sets(a, x)
                    v1mo = xc_lowrank(a, mo_coeff, mocc, terms.progress('XC'), single=single,
                                      single_sets=sets)
                    with_xc = v1mo is None
                    if single is not None and not with_xc:
                        _log_xc_single(mf, xc_rows, sets)
                    if with_xc:
                        v1mo = numpy.zeros((nset,nmo,nocc))

                    def by_chunks(chunk, response, what):
                        for p0, p1 in terms.progress(what).ranges(lib.prange(0, nset, chunk)):
                            if dm1 is None:
                                d = numpy.matmul(a[p0:p1], mocc.T)
                                d = d + d.transpose(0,2,1)
                            else:
                                d = dm1[p0:p1]
                            v1 = response(d)
                            d = None
                            if v1 is not None:
                                v1mo[p0:p1] += numpy.matmul(mo_coeff.T, numpy.matmul(v1, mocc))
                            v1 = None

                    terms.done()
                    vk_mo = k_mo_from_factors(a, mocc)
                    k_done = vk_mo is not None
                    if k_done:
                        v1mo += vk_mo
                        vk_mo = None
                        terms.done('exchange')

                    nlc_done = False
                    if with_nlc and mf.do_nlc() and a.dtype == numpy.double:
                        from pyscf.hessian.rks import get_vnlc_resp_mo
                        nlc_done = get_vnlc_resp_mo(mf, mol, mo_coeff, mo_occ, a, max_memory,
                                                    v1mo) is not None
                        terms.done('VV10' if nlc_done else None)

                    def k_nlc_xc(d):
                        v1 = None if k_done else vind_k(d)
                        if not nlc_done:
                            v1 = vind_nlc(d, v1)
                        if with_xc:
                            vx = vind_xc(d)
                            v1 = vx if v1 is None else v1 + vx
                        return v1

                    if k_done:
                        sgx = mf.with_df
                        if sgx.direct_j and not sgx.dfj:
                            chunk = _cphf_chunk(mf, nset, nao, True, False, True)
                        else:
                            # RI-J: the J-engine takes its own chunks of the dms in each
                            # pass, so chunks here cost no integrals either
                            left = (mf.max_memory - lib.current_memory()[0]) * .5e6
                            chunk = min(nset, max(16, int(left / (4 * 8 * nao**2))))
                        by_chunks(chunk, lambda d: mf.get_j(mol, d, hermi=hermi), 'Coulomb')
                    else:
                        by_chunks(_cphf_chunk(mf, nset, nao, True, jk_together), vind_j,
                                  'Coulomb and exchange' if jk_together else 'Coulomb')
                    if (k_alone and not k_done) or with_xc or (
                            with_nlc and mf.do_nlc() and not nlc_done):
                        by_chunks(_cphf_chunk(mf, nset, nao, False, True, k_done or None),
                                  k_nlc_xc, 'the terms from the density matrices')
                    return v1mo
                vind_mo.memory = lambda nset: _vind_mo_memory(
                    mf, nset, [nocc], fused, max_memory, hybrid, with_nlc)
                vind.vind_mo = vind_mo

    else:  # HF
        if (singlet is None or singlet) and hermi != 2:
            def vind(dm1):
                vj, vk = mf.get_jk(mol, dm1, hermi=hermi)
                if numpy.may_share_memory(vj, vk):
                    return vj - .5 * vk
                # vj - .5 * vk in the memory of vj
                vk *= -.5
                vj += vk
                return vj
        else:
            def vind(dm1):
                vk = mf.get_k(mol, dm1, hermi=hermi)
                vk *= -.5
                return vk

    return vind


def _gen_uhf_response(mf, mo_coeff=None, mo_occ=None, *, dm0=None,
                      with_j=True, hermi=0, max_memory=None, with_nlc=True,
                      grids=None):
    '''Generate a function to compute the product of UHF response function and
    UHF density matrices.

    Kwargs:
        grids (Grids object) : Grids for the XC response kernel of DFT
            functionals. If not specified, the secondary grid
            ``mf.second_grids`` is used if available, otherwise ``mf.grids``.
    '''
    assert isinstance(mf, (uhf.UHF, rohf.ROHF))
    if dm0 is None:
        if mo_coeff is None: mo_coeff = mf.mo_coeff
        if mo_occ is None: mo_occ = mf.mo_occ
    mol = mf.mol
    if isinstance(mf, hf.KohnShamDFT):
        ni = mf._numint
        if grids is None:
            grids = getattr(mf, 'second_grids', None)
        if grids is None:
            grids = mf.grids
        if grids.coords is None:
            grids.build(with_non0tab=True)
        ni.libxc.test_deriv_order(mf.xc, 2, raise_error=True)
        omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, mol.spin)
        hybrid = ni.libxc.is_hybrid_xc(mf.xc)

        if mo_coeff is not None and mo_occ is not None:
            rho0, vxc, fxc = ni.cache_xc_kernel(mol, grids, mf.xc, mo_coeff, mo_occ, 1)
        else:
            rho0, vxc, fxc = ni.cache_xc_kernel1(mol, grids, mf.xc, dm0, 1)

        if max_memory is None:
            mem_now = lib.current_memory()[0]
            max_memory = max(2000, mf.max_memory*.8-mem_now)

        if not with_nlc and mf.do_nlc():
            logger.warn(mf, "NLC contribution in gen_response is NOT included")

        def vind_jk(dm1, v1):
            '''v1 += the Coulomb and exchange response of dm1'''
            if not hybrid:
                if with_j:
                    # J depends on the total density only
                    v1 += mf.get_j(mol, dm1[0] + dm1[1], hermi=hermi)
            else:
                if omega == 0:
                    vj, vk = mf.get_jk(mol, dm1, hermi, with_j=with_j)
                    vk *= hyb
                elif alpha == 0: # LR=0, only SR exchange
                    if with_j:
                        vj = mf.get_j(mol, dm1, hermi)
                    vk = mf.get_k(mol, dm1, hermi, omega=-omega)
                    vk *= hyb
                elif hyb == 0: # SR=0, only LR exchange
                    if with_j:
                        vj = mf.get_j(mol, dm1, hermi)
                    vk = mf.get_k(mol, dm1, hermi, omega=omega)
                    vk *= alpha
                else: # SR and LR exchange with different ratios
                    vj, vk = mf.get_jk(mol, dm1, hermi, with_j=with_j)
                    vk *= hyb
                    vk += mf.get_k(mol, dm1, hermi, omega=omega) * (alpha-hyb)
                if with_j:
                    v1 += vj[0] + vj[1] - vk
                else:
                    v1 -= vk
            return v1

        def vind_nlc(dm1, v1):
            if with_nlc and mf.do_nlc():
                # Cannot import at top due to circular dependency
                from pyscf.hessian.rks import get_vnlc_resp, get_vnlc_resp1
                if mo_coeff is not None and mo_occ is not None:
                    v1 += get_vnlc_resp(mf, mol, mo_coeff, mo_occ, dm1[0] + dm1[1], max_memory)
                else:
                    v1 += get_vnlc_resp1(mf, mol, dm0[0] + dm0[1], dm1[0] + dm1[1], max_memory)
            return v1

        def vind(dm1):
            if hermi == 2:
                v1 = numpy.zeros_like(dm1)
            else:
                v1 = ni.nr_uks_fxc(mol, grids, mf.xc, dm0, dm1, 0, hermi,
                                   rho0, vxc, fxc, max_memory=max_memory)
                v1 = vind_nlc(dm1, v1)
            return vind_jk(dm1, v1)

        # As in _gen_rhf_response, the XC response of spin dms whose symmetric
        # parts are a[s][k] Q[s]^T + Q[s] a[s][k]^T (s = alpha, beta), as in
        # CPHF (a = mo_coeff x, Q = mocc) and TDDFT (TDA: a = orbv z^T / 2,
        # Q = orbo), can take the factors instead of the dms.
        # vind.vind_lowrank(dm1, a, P, Q) returns (v1, w) with vind(dm1) = v1 +
        # v_xc, the XC response, and w[s][k] = P[s]^T v_xc[s][k] Q[s] where that
        # path is cheaper for len(a[0]) dms of each spin; otherwise
        # (vind(dm1), 0).
        fused = None
        if hermi != 2:
            from pyscf.dft import numint
            xctype = ni._xc_type(mf.xc)
            fused = numint._fused_xc_mo(ni, mol, grids, xctype, max_memory, spin=1)
        if fused is not None:
            def vind_lowrank(dm1, a, P, Q):
                '''(v1, w): vind(dm1) = v1 + v_xc, w[s][k] = P[s]^T v_xc[s][k] Q[s]
                or 0, for spin dms dm1 whose symmetric parts are
                a[s][k] Q[s]^T + Q[s] a[s][k]^T'''
                a = [numpy.asarray(x) for x in a]
                nset = len(a[0])
                w = [numpy.zeros((nset, P[s].shape[1], Q[s].shape[1])) for s in range(2)]
                if (all(x.dtype == numpy.double for x in (*a, *P, *Q)) and
                        fused.lowrank_cheaper(xctype, a[0].shape[2] + a[1].shape[2],
                                              Q[0].shape[1] + Q[1].shape[1], nset, nspin=2)):
                    fused.uks_fxc_mo(ni, xctype, fxc, a, Q, P, Q, w)
                    v1 = vind_jk(dm1, vind_nlc(dm1, numpy.zeros_like(dm1)))
                else:
                    v1 = vind(dm1)
                return v1, w
            vind.vind_lowrank = vind_lowrank

            # vind.vind_mo(dm1, x) returns (mo_coeff[s]^T vind(dm1)[s] mocc[s])
            # for CPHF's dms dm1[s] = mo_coeff[s] x[s] mocc[s]^T + h.c., given
            # the orbitals of each spin (not ROHF's mo_coeff and mo_occ)
            if (mo_coeff is not None and mo_occ is not None and
                    numpy.ndim(mo_occ[0]) == 1):
                mocc = [mo_coeff[s][:,mo_occ[s]>0] for s in range(2)]
                shapes = [(mo_coeff[s].shape[1], mocc[s].shape[1]) for s in range(2)]
                # the spin whose x tells the number of sets (the other may have
                # no occupied orbitals)
                s0 = int(numpy.prod(shapes[1]) > numpy.prod(shapes[0]))

                def xc_from_factors(a, v1mo, progress=None, single=None, single_sets=None):
                    """v1mo[s] += the XC response from the factors, where that path
                    is the cheaper one; whether it was. single, single_sets: those
                    of NumInt's uks_fxc_mo (matrix products in single precision)."""
                    nset = len(a[0])
                    if not (all(x.dtype == numpy.double for x in (*a, *mo_coeff, *mocc)) and
                            fused.lowrank_cheaper(xctype, a[0].shape[2] + a[1].shape[2],
                                                  mocc[0].shape[1] + mocc[1].shape[1], nset,
                                                  nspin=2)):
                        return False
                    fused.uks_fxc_mo(ni, xctype, fxc, a, mocc, mo_coeff, mocc, v1mo,
                                     progress=progress, single=single, single_sets=single_sets)
                    return True

                def k_from_factors(a, v1mo):
                    """v1mo[s] -= the exchange response of spin s in the MO basis,
                    from SGX's K of many densities (SGX.get_k_mo): the integrals
                    of the grid once for the densities of both spins, and no AO
                    matrix of a density or of K. Whether there is such a path."""
                    with_df = getattr(mf, 'with_df', None)
                    if not hybrid or hermi != 1 or not hasattr(with_df, 'get_k_mo'):
                        return False
                    # the spins that have occupied orbitals
                    on = [s for s in range(2) if shapes[s][1] > 0]
                    a_on = [a[s] for s in on]
                    q_on = [mocc[s] for s in on]
                    c_on = [mo_coeff[s] for s in on]
                    tol = mf.direct_scf_tol
                    # as vind_jk: (range parameter, coefficient)
                    if omega == 0:
                        terms = ((None, hyb),)
                    elif alpha == 0: # LR=0, only SR exchange
                        terms = ((-omega, hyb),)
                    elif hyb == 0: # SR=0, only LR exchange
                        terms = ((omega, alpha),)
                    else: # SR and LR exchange with different ratios
                        # both from one evaluation of the mixed-range integrals where
                        # the SGX object has them
                        if getattr(with_df, 'mixed_range_ok', lambda: False)():
                            v = with_df.get_k_mo(a_on, q_on, c_on, tol, omega,
                                                 mix=(hyb, alpha-hyb))
                            if v is not None:
                                for s, vs in zip(on, v):
                                    v1mo[s] -= vs
                                return True
                        terms = ((None, hyb), (omega, alpha-hyb))
                    vk = [0] * len(on)
                    for om, coeff in terms:
                        v = with_df.get_k_mo(a_on, q_on, c_on, tol, om)
                        if v is None:
                            return False
                        for i, vs in enumerate(v):
                            vs *= coeff
                            vk[i] = vk[i] + vs
                    for s, vs in zip(on, vk):
                        v1mo[s] -= vs
                    return True

                def nlc_from_factors(a, v1mo):
                    """v1mo[s] += the VV10 response, the same potential for both
                    spins, of the total density from the factors of both spins
                    (hessian.rks.get_vnlc_resp_mo with the occupied orbitals of
                    both spins as one set); whether there is such a path"""
                    if not (with_nlc and mf.do_nlc() and
                            all(x.dtype == numpy.double for x in a)):
                        return False
                    from pyscf.hessian.rks import get_vnlc_resp_mo
                    nset, nao = a[0].shape[:2]
                    nocc = [shapes[s][1] for s in range(2)]
                    # dm0 = Q Q^T and dm1 = A Q^T + Q A^T for Q, A of both spins
                    q_all = numpy.hstack(mocc)
                    a_all = numpy.concatenate(a, axis=2)
                    vq = numpy.zeros((nset, nao, sum(nocc)))
                    if get_vnlc_resp_mo(mf, mol, q_all, numpy.ones(sum(nocc)), a_all,
                                        max_memory, vq, ao_out=True) is None:
                        return False
                    v1mo[0] += lib.einsum('pa,kpi->kai', mo_coeff[0], vq[:,:,:nocc[0]])
                    v1mo[1] += lib.einsum('pa,kpi->kai', mo_coeff[1], vq[:,:,nocc[0]:])
                    return True

                xc_rows = {}
                def vind_mo(dm1, x, xc_single=False):
                    '''(mo_coeff[s]^T vind(dm1)[s] mocc[s]) for s = alpha, beta, for
                    the symmetric spin dms dm1[s] = mo_coeff[s] x[s] mocc[s]^T + h.c.,
                    x[s][nset,nmo_s,nocc_s], made from x for dm1=None; xc_single
                    as that of _gen_rhf_response's vind_mo. As
                    _gen_rhf_response's vind_mo: the XC and VV10 responses and
                    SGX's K of many densities come from the factors of the dms,
                    and the AO matrices of the dms and of their responses exist
                    for a chunk of the sets at a time, for the Coulomb response
                    of the total density (one J per set, not one per spin) and
                    for what has no path from the factors.'''
                    x = [numpy.asarray(xs) for xs in x]
                    nset = x[s0].size // numpy.prod(shapes[s0])
                    nao = mo_coeff[0].shape[0]
                    a = [lib.einsum('pa,kai->kpi', mo_coeff[s], x[s].reshape(nset, *shapes[s]))
                         for s in range(2)]
                    v1mo = [numpy.zeros((nset, *shapes[s])) for s in range(2)]
                    terms = _Terms(mf, nset)
                    single = sets = None
                    if xc_single:
                        if 'rows' not in xc_rows:
                            xc_rows['rows'] = numint.single_precision_rows(list(mo_coeff))
                        single = xc_rows['rows']
                        sets = numint.single_precision_sets(a, [xs.reshape(nset, -1) for xs in x])
                    with_xc = not xc_from_factors(a, v1mo, terms.progress('XC'), single=single,
                                                  single_sets=sets)
                    if single is not None and not with_xc:
                        _log_xc_single(mf, xc_rows, sets)
                    terms.done()
                    k_done = k_from_factors(a, v1mo)
                    terms.done('exchange' if k_done else None)
                    nlc_done = not (with_nlc and mf.do_nlc())
                    if not nlc_done:
                        nlc_done = nlc_from_factors(a, v1mo)
                        terms.done('VV10' if nlc_done else None)

                    def spin_dms(p0, p1):
                        if dm1 is not None:
                            return numpy.asarray(dm1)[:,p0:p1]
                        d = numpy.empty((2, p1-p0, nao, nao))
                        for s in range(2):
                            ds = numpy.matmul(a[s][p0:p1], mocc[s].T)
                            d[s] = ds + ds.transpose(0,2,1)
                        return d

                    def total_dms(p0, p1):
                        if dm1 is not None:
                            return numpy.asarray(dm1[0][p0:p1]) + numpy.asarray(dm1[1][p0:p1])
                        d = numpy.matmul(a[0][p0:p1], mocc[0].T)
                        d += numpy.matmul(a[1][p0:p1], mocc[1].T)
                        return d + d.transpose(0,2,1)

                    def add(p0, p1, v1):
                        # v1 [n,nao,nao] for both spins, or [2,n,nao,nao]
                        for s in range(2):
                            vs = v1 if v1.ndim == 3 else v1[s]
                            v1mo[s][p0:p1] += numpy.matmul(mo_coeff[s].T,
                                                           numpy.matmul(vs, mocc[s]))

                    left = (mf.max_memory - lib.current_memory()[0]) * .5e6
                    if k_done or not hybrid:
                        # J of the total density
                        if with_j and hermi != 2:
                            sgx = getattr(mf, 'with_df', None)
                            if sgx is None or (getattr(sgx, 'direct_j', False)
                                               and not getattr(sgx, 'dfj', False)):
                                chunk = _cphf_chunk(mf, nset, nao, True, False, True)
                            else:
                                # RI-J: chunks cost no integrals
                                chunk = min(nset, max(16, int(left / (4 * 8 * nao**2))))
                            prog = terms.progress('Coulomb')
                            for p0, p1 in prog.ranges(lib.prange(0, nset, chunk)):
                                add(p0, p1, mf.get_j(mol, total_dms(p0, p1), hermi=hermi))
                        rest = with_xc or not nlc_done
                    else:
                        rest = True
                    if rest:
                        # the spin dms of a chunk: 2 dms and their responses per set
                        if k_done or not hybrid:
                            chunk = min(nset, max(8, int(left / (6 * 8 * nao**2))))
                        else:
                            chunk = max(1, _cphf_chunk(mf, 2*nset, nao, with_j, True) // 2)
                        prog = terms.progress('the terms from the density matrices')
                        for p0, p1 in prog.ranges(lib.prange(0, nset, chunk)):
                            d = spin_dms(p0, p1)
                            v1 = numpy.zeros_like(d)
                            if with_xc:
                                v1 += ni.nr_uks_fxc(mol, grids, mf.xc, dm0, d, 0, hermi,
                                                    rho0, vxc, fxc, max_memory=max_memory)
                            if not nlc_done:
                                v1 = vind_nlc(d, v1)
                            if hybrid and not k_done:
                                v1 = vind_jk(d, v1)
                            add(p0, p1, v1)
                            d = v1 = None
                    return v1mo
                vind_mo.memory = lambda nset: _vind_mo_memory(
                    mf, nset, [s[1] for s in shapes], fused, max_memory, hybrid, with_nlc)
                vind.vind_mo = vind_mo

    elif with_j:
        def vind(dm1):
            vj, vk = mf.get_jk(mol, dm1, hermi=hermi)
            v1 = vj[0] + vj[1] - vk
            return v1

    else:
        def vind(dm1):
            return -mf.get_k(mol, dm1, hermi=hermi)

    return vind


def _gen_ghf_response(mf, mo_coeff=None, mo_occ=None, *, dm0=None,
                      with_j=True, hermi=0, max_memory=None, with_nlc=True,
                      grids=None):
    '''Generate a function to compute the product of GHF response function and
    GHF density matrices.

    Kwargs:
        grids (Grids object) : Grids for the XC response kernel of DFT
            functionals. If not specified, the secondary grid
            ``mf.second_grids`` is used if available, otherwise ``mf.grids``.
    '''
    if dm0 is None:
        if mo_coeff is None: mo_coeff = mf.mo_coeff
        if mo_occ is None: mo_occ = mf.mo_occ
    mol = mf.mol
    if isinstance(mf, hf.KohnShamDFT):
        from pyscf.dft import numint2c, r_numint
        ni = mf._numint
        assert isinstance(ni, (numint2c.NumInt2C, r_numint.RNumInt))
        if grids is None:
            grids = getattr(mf, 'second_grids', None)
        if grids is None:
            grids = mf.grids
        if grids.coords is None:
            grids.build(with_non0tab=True)
        ni.libxc.test_deriv_order(mf.xc, 2, raise_error=True)
        omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, mol.spin)
        hybrid = ni.libxc.is_hybrid_xc(mf.xc)

        if mo_coeff is not None and mo_occ is not None:
            rho0, vxc, fxc = ni.cache_xc_kernel(mol, grids, mf.xc, mo_coeff, mo_occ, 1)
        else:
            rho0, vxc, fxc = ni.cache_xc_kernel1(mol, grids, mf.xc, dm0, 1)

        if max_memory is None:
            mem_now = lib.current_memory()[0]
            max_memory = max(2000, mf.max_memory*.8-mem_now)

        if not with_nlc and mf.do_nlc():
            logger.warn(mf, "NLC contribution in gen_response is NOT included")

        def vind(dm1):
            if hermi == 2:
                v1 = numpy.zeros_like(dm1)
            else:
                v1 = ni.get_fxc(mol, grids, mf.xc, dm0, dm1, 0, 0, hermi,
                                rho0, vxc, fxc, max_memory=max_memory)
                if with_nlc and mf.do_nlc():
                    from pyscf.hessian.rks import get_vnlc_resp, get_vnlc_resp1
                    # The get_vnlc_resp/get_vnlc_resp1 functions use mf._numint
                    # and explicitly call the NumInt functions for mf._numint
                    ni1c = mf._numint._to_numint1c()
                    if mo_coeff is not None and mo_occ is not None:
                        nao = mo_coeff.shape[0] // 2
                        dm1_sf = dm1[...,:nao,:nao] + dm1[...,nao:,nao:]
                        mo_uks = [mo_coeff[:nao], mo_coeff[nao:]]
                        mo_occ_uks = [mo_occ, mo_occ]
                        with lib.temporary_env(mf, _numint=ni1c):
                            vxc_nlc = get_vnlc_resp(mf, mol, mo_uks, mo_occ_uks,
                                                    dm1_sf.real, max_memory)
                    else:
                        nao = dm0.shape[0] // 2
                        dm1_sf = dm1[...,:nao,:nao] + dm1[...,nao:,nao:]
                        dm0_sf = dm0[:nao,:nao] + dm0[nao:,nao:]
                        with lib.temporary_env(mf, _numint=ni1c):
                            vxc_nlc = get_vnlc_resp1(mf, mol, dm0_sf,
                                                     dm1_sf.real, max_memory)
                    v1[...,:nao,:nao] += vxc_nlc
                    v1[...,nao:,nao:] += vxc_nlc
            if not hybrid:
                if with_j:
                    vj = mf.get_j(mol, dm1, hermi=hermi)
                    v1 += vj
            else:
                if omega == 0:
                    vj, vk = mf.get_jk(mol, dm1, hermi, with_j=with_j)
                    vk *= hyb
                elif alpha == 0: # LR=0, only SR exchange
                    if with_j:
                        vj = mf.get_j(mol, dm1, hermi)
                    vk = mf.get_k(mol, dm1, hermi, omega=-omega)
                    vk *= hyb
                elif hyb == 0: # SR=0, only LR exchange
                    if with_j:
                        vj = mf.get_j(mol, dm1, hermi)
                    vk = mf.get_k(mol, dm1, hermi, omega=omega)
                    vk *= alpha
                else: # SR and LR exchange with different ratios
                    vj, vk = mf.get_jk(mol, dm1, hermi, with_j=with_j)
                    vk *= hyb
                    vk += mf.get_k(mol, dm1, hermi, omega=omega) * (alpha-hyb)
                if with_j:
                    v1 += vj - vk
                else:
                    v1 -= vk
            return v1

    elif with_j:
        def vind(dm1):
            vj, vk = mf.get_jk(mol, dm1, hermi=hermi)
            return vj - vk

    else:
        def vind(dm1):
            return -mf.get_k(mol, dm1, hermi=hermi)

    return vind


def _gen_dhf_response(mf, mo_coeff=None, mo_occ=None, *, dm0=None,
                      with_j=True, hermi=0, max_memory=None, with_nlc=True,
                      grids=None):
    '''Generate a function to compute the product of DHF response function and
    DHF density matrices.
    '''
    return _gen_ghf_response(mf, mo_coeff, mo_occ, dm0=dm0, with_j=with_j,
                             hermi=hermi, max_memory=max_memory,
                             with_nlc=with_nlc, grids=grids)


hf.RHF.gen_response = _gen_rhf_response
uhf.UHF.gen_response = _gen_uhf_response
ghf.GHF.gen_response = _gen_ghf_response
# Use UHF response function for ROHF because in second order solver uhf
# response function is called to compute ROHF orbital hessian
rohf.ROHF.gen_response = _gen_uhf_response
dhf.DHF.gen_response = _gen_dhf_response
