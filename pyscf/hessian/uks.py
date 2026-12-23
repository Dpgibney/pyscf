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
Non-relativistic UKS analytical Hessian
'''


import numpy
from pyscf import lib
from pyscf.lib import logger
from pyscf.grad import rks as rks_grad
from pyscf.hessian import rhf as rhf_hess
from pyscf.hessian import uhf as uhf_hess
from pyscf.hessian import rks as rks_hess
from pyscf.dft import numint
_get_jk = rhf_hess._get_jk


def partial_hess_elec(hessobj, mo_energy=None, mo_coeff=None, mo_occ=None,
                      atmlst=None, max_memory=4000, verbose=None):
    log = logger.new_logger(hessobj, verbose)
    time0 = t1 = (logger.process_clock(), logger.perf_counter())

    mol = hessobj.mol
    mf = hessobj.base
    ni = mf._numint

    if mo_energy is None: mo_energy = mf.mo_energy
    if mo_occ is None:    mo_occ = mf.mo_occ
    if mo_coeff is None:  mo_coeff = mf.mo_coeff
    if atmlst is None: atmlst = range(mol.natm)

    nao, nmo = mo_coeff[0].shape
    mocca = mo_coeff[0][:,mo_occ[0]>0]
    moccb = mo_coeff[1][:,mo_occ[1]>0]
    dm0a = numpy.dot(mocca, mocca.T)
    dm0b = numpy.dot(moccb, moccb.T)

    # Energy weighted density matrix
    mo_ea = mo_energy[0][mo_occ[0]>0]
    mo_eb = mo_energy[1][mo_occ[1]>0]
    dme0 = numpy.einsum('pi,qi,i->pq', mocca, mocca, mo_ea)
    dme0+= numpy.einsum('pi,qi,i->pq', moccb, moccb, mo_eb)

    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, spin=mol.spin)
    hybrid = ni.libxc.is_hybrid_xc(mf.xc)
    # the exchange terms by seminumerical exchange (HessianBase.sgx_deriv), the Coulomb term by
    # RI-J (sgx_deriv_auxbasis)
    sgx_deriv = hybrid and hessobj.sgx_deriv
    ej_rij = None
    if hessobj.sgx_deriv and hessobj.sgx_deriv_auxbasis is not None:
        ej_rij = rhf_hess._rij_deriv_j(hessobj, dm0a + dm0b, with_vj=False)
        t1 = log.timer_debug1('RI-J Coulomb term', *t1)
    de2, ej, ek = uhf_hess._partial_hess_ejk(hessobj, mo_energy, mo_coeff, mo_occ,
                                             atmlst, max_memory, verbose,
                                             with_k=hybrid and not sgx_deriv,
                                             with_j=ej_rij is None)
    if ej_rij is not None:
        ej = ej_rij[0][numpy.ix_(atmlst, atmlst)]
    if sgx_deriv:
        t1 = (logger.process_clock(), logger.perf_counter())
        ek = rhf_hess._sgx_deriv_k(hessobj, [mocca, moccb], omega, alpha, hyb)[0]
        de2 += ej - ek[numpy.ix_(atmlst, atmlst)]
        t1 = log.timer_debug1('seminumerical exchange terms', *t1)
    else:
        de2 += ej - hyb * ek  # (A,B,dR_A,dR_B)
    if hybrid and omega != 0 and not sgx_deriv:
        ek_lr = rhf_hess._partial_hess_2e(mol, None, [dm0a, dm0b], 2, atmlst, with_j=False,
                                          omega=omega, verbose=log)[1]
        de2 -= (alpha - hyb) * ek_lr
        t1 = log.timer_debug1('range-separated exchange', *t1)

    mem_now = lib.current_memory()[0]
    max_memory = max(2000, mf.max_memory*.9-mem_now)
    veffa_diag, veffb_diag = _get_vxc_diag(hessobj, mo_coeff, mo_occ, max_memory)

    aoslices = mol.aoslice_by_atom()
    vxc_dma, vxc_dmb = _get_vxc_deriv2_dm(hessobj, mo_coeff, mo_occ, max_memory)
    for i0, ia in enumerate(atmlst):
        shl0, shl1, p0, p1 = aoslices[ia]
        de2[i0,i0] += numpy.einsum('xypq,pq->xy', veffa_diag[:,:,p0:p1], dm0a[p0:p1])*2
        de2[i0,i0] += numpy.einsum('xypq,pq->xy', veffb_diag[:,:,p0:p1], dm0b[p0:p1])*2
        for j0, ja in enumerate(atmlst[:i0+1]):
            de2[i0,j0] += (vxc_dma[ia,ja] + vxc_dmb[ia,ja]) * 2

        for j0 in range(i0):
            de2[j0,i0] = de2[i0,j0].T

    if hessobj.grid_response:
        de2 += rks_hess._get_exc_deriv2_grid_response(hessobj, mo_coeff, mo_occ, max_memory,
                                                      dms=(dm0a, dm0b))[numpy.ix_(atmlst, atmlst)]
        t1 = log.timer_debug1('grid response of the XC energy', *t1)

    if mf.do_nlc():
        mo_sf, occ_sf = _total_density_orbitals(mo_coeff, mo_occ)
        de2 += rks_hess._get_enlc_deriv2(hessobj, mo_sf, occ_sf, max_memory)

    log.timer('UKS partial hessian', *time0)
    return de2

def _total_density_orbitals(mo_coeff, mo_occ):
    '''Orbitals and occupations whose closed-shell density, 2 C C^T, is the
    total density of the alpha and beta orbitals: VV10 is a functional of the
    total density, so its terms of the UKS Hessian are those of hessian.rks
    for these.'''
    mocc = numpy.hstack([mo_coeff[0][:,mo_occ[0]>0], mo_coeff[1][:,mo_occ[1]>0]]) * .5**.5
    return mocc, numpy.full(mocc.shape[1], 2.)

def _make_h1_split(hessobj, mo_coeff, mo_occ, chkfile=None, atmlst=None, verbose=None):
    '''make_h1 for hess_elec, as hessian.rks._make_h1_split: ((h1aoa, h1aob), (h1occa, h1occb)) with
    h1ao[s][ia] mocc[s] + h1occ[s][ia] = the Fock derivative of spin s times its occupied orbitals.
    h1occ[s] [natm,3,nao,nocc_s] holds the potential matrices of the 3*natm density derivatives of
    the XC and VV10 kernels, made as such products.'''
    if not rks_hess.H1_OCC:
        return make_h1(hessobj, mo_coeff, mo_occ, chkfile, atmlst, verbose), None
    return make_h1(hessobj, mo_coeff, mo_occ, chkfile, atmlst, verbose, _split=True)

def make_h1(hessobj, mo_coeff, mo_occ, chkfile=None, atmlst=None, verbose=None, _split=False):
    mol = hessobj.mol
    if atmlst is None:
        atmlst = range(mol.natm)

    nao, nmo = mo_coeff[0].shape
    mocca = mo_coeff[0][:,mo_occ[0]>0]
    moccb = mo_coeff[1][:,mo_occ[1]>0]
    dm0a = numpy.dot(mocca, mocca.T)
    dm0b = numpy.dot(moccb, moccb.T)
    # J depends on the total density only
    dm0 = dm0a + dm0b
    hcore_deriv = hessobj.base.nuc_grad_method().hcore_generator(mol)

    mf = hessobj.base
    ni = mf._numint
    ni.libxc.test_deriv_order(mf.xc, 2, raise_error=True)
    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, spin=mol.spin)
    hybrid = ni.libxc.is_hybrid_xc(mf.xc)

    mem_now = lib.current_memory()[0]
    max_memory = max(2000, mf.max_memory*.9-mem_now)
    h1occ = None
    if _split:
        h1occ = (numpy.zeros((mol.natm, 3, nao, mocca.shape[1])),
                 numpy.zeros((mol.natm, 3, nao, moccb.shape[1])))
    h1aoa, h1aob = _get_vxc_deriv1(hessobj, mo_coeff, mo_occ, max_memory, occ_out=h1occ)
    if mf.do_nlc():
        # the same potential for both spins
        mo_sf, occ_sf = _total_density_orbitals(mo_coeff, mo_occ)
        occ_sf_out = None
        if _split:
            occ_sf_out = numpy.zeros((mol.natm, 3, nao, mo_sf.shape[1]))
        vnlc = rks_hess._get_vnlc_deriv1(hessobj, mo_sf, occ_sf, max_memory, occ_out=occ_sf_out)
        for ia in range(mol.natm):
            h1aoa[ia] += vnlc[ia]
            h1aob[ia] += vnlc[ia]
        vnlc = None
        if _split:
            # the products with mo_sf = (mocca, moccb) / sqrt(2)
            na = mocca.shape[1]
            h1occ[0][:] += occ_sf_out[:,:,:,:na] * 2**.5
            h1occ[1][:] += occ_sf_out[:,:,:,na:] * 2**.5
            occ_sf_out = None
    aoslices = mol.aoslice_by_atom()
    # the exchange part by seminumerical exchange (HessianBase.sgx_deriv), the Coulomb part by
    # RI-J (sgx_deriv_auxbasis)
    sgx_deriv = hybrid and hessobj.sgx_deriv
    exact_k = hybrid and not sgx_deriv
    exact_j = True
    if hessobj.sgx_deriv and hessobj.sgx_deriv_auxbasis is not None:
        exact_j = rhf_hess._rij_deriv_j(hessobj, dm0, with_ej=False,
                                        vj_out=[h1aoa, h1aob]) is None
    if exact_k:
        vhfopt = rhf_hess._make_h1_vhfopt(mol, [dm0, dm0a, dm0b], 'jk')
        if omega != 0:
            with mol.with_range_coulomb(omega):
                vhfopt_lr = rhf_hess._make_h1_vhfopt(mol, [dm0a, dm0b], 'k')
    elif exact_j:
        vhfopt = rhf_hess._make_h1_vhfopt(mol, dm0, 'j')
    prog = logger.Progress(hessobj, 'J and K Fock matrix derivatives' if exact_k else
                           'J Fock matrix derivatives' if exact_j else
                           'core Hamiltonian derivatives', len(atmlst), 'atoms')
    for i0, ia in enumerate(prog.items(atmlst)):
        if not exact_j:
            h1 = hcore_deriv(ia)
            h1aoa[ia] += h1
            h1aob[ia] += h1
            continue
        shl0, shl1, p0, p1 = aoslices[ia]
        shls_slice = (shl0, shl1) + (0, mol.nbas)*3
        if exact_k:
            vj1, vj2, vk1a, vk1b, vk2a, vk2b = \
                    _get_jk(mol, 'int2e_ip1', 3, 's2kl',
                            ['ji->s2kl', -dm0[:,p0:p1],
                             'lk->s1ij', -dm0         ,
                             'li->s1kj', -dm0a[:,p0:p1], 'li->s1kj', -dm0b[:,p0:p1],
                             'jk->s1il', -dm0a         , 'jk->s1il', -dm0b         ],
                            shls_slice=shls_slice, vhfopt=vhfopt)
            veffa = vj1 - hyb * vk1a
            veffb = vj1 - hyb * vk1b
            veffa[:,p0:p1] += vj2 - hyb * vk2a
            veffb[:,p0:p1] += vj2 - hyb * vk2b
            if omega != 0:
                with mol.with_range_coulomb(omega):
                    vk1a, vk1b, vk2a, vk2b = \
                            _get_jk(mol, 'int2e_ip1', 3, 's2kl',
                                    ['li->s1kj', -dm0a[:,p0:p1],
                                     'li->s1kj', -dm0b[:,p0:p1],
                                     'jk->s1il', -dm0a         ,
                                     'jk->s1il', -dm0b         ],
                                    shls_slice=shls_slice, vhfopt=vhfopt_lr)
                veffa -= (alpha-hyb) * vk1a
                veffb -= (alpha-hyb) * vk1b
                veffa[:,p0:p1] -= (alpha-hyb) * vk2a
                veffb[:,p0:p1] -= (alpha-hyb) * vk2b
        else:
            vj1, vj2 = _get_jk(mol, 'int2e_ip1', 3, 's2kl',
                               ['ji->s2kl', -dm0[:,p0:p1], 'lk->s1ij', -dm0],
                               shls_slice=shls_slice, vhfopt=vhfopt)
            veffa = vj1
            veffb = vj1.copy()
            veffa[:,p0:p1] += vj2
            veffb[:,p0:p1] += vj2
        h1 = hcore_deriv(ia)
        h1aoa[ia] += h1 + veffa + veffa.transpose(0,2,1)
        h1aob[ia] += h1 + veffb + veffb.transpose(0,2,1)

    if sgx_deriv:
        _, kocc, kao = rhf_hess._sgx_deriv_k(hessobj, [mocca, moccb], omega, alpha, hyb,
                                             with_ek=False, with_ao=not _split)
        for ia in atmlst:
            if _split:
                h1occ[0][ia] -= kocc[0][ia]
                h1occ[1][ia] -= kocc[1][ia]
            else:
                h1aoa[ia] -= kao[0][ia]
                h1aob[ia] -= kao[1][ia]
        kocc = kao = None

    if _split:
        return (h1aoa, h1aob), h1occ
    return h1aoa, h1aob

rhf_hess._MAKE_H1_SPLIT[make_h1] = _make_h1_split

XX, XY, XZ = 4, 5, 6
YX, YY, YZ = 5, 7, 8
ZX, ZY, ZZ = 6, 8, 9
XXX, XXY, XXZ, XYY, XYZ, XZZ = 10, 11, 12, 13, 14, 15
YYY, YYZ, YZZ, ZZZ = 16, 17, 18, 19

def _get_vxc_diag(hessobj, mo_coeff, mo_occ, max_memory):
    mol = hessobj.mol
    mf = hessobj.base
    if hessobj.grids is not None:
        grids = hessobj.grids
    else:
        grids = mf.grids
    if grids.coords is None:
        grids.build(with_non0tab=True)

    nao, nmo = mo_coeff[0].shape
    ni = mf._numint
    xctype = ni._xc_type(mf.xc)
    shls_slice = (0, mol.nbas)
    ao_loc = mol.ao_loc_nr()
    prog = logger.Progress(hessobj, 'XC second derivatives, diagonal terms', grids.weights.size)

    vmat = numpy.zeros((2,6,nao,nao))
    vmata, vmatb = vmat
    fused = numint._fused_xc(ni, mol, grids, nao, xctype, max_memory, (mo_coeff,))
    make_rho = None
    if fused is not None:
        make_rho = fused.rho_mo_evaluator(mo_coeff, mo_occ, xctype)
    if make_rho is not None:
        # The AO values of the products computed in the kernels (numint._FusedXC)
        terms = numint._xc_hess_diag_terms(xctype)
        for ip0, ip1 in prog.ranges(fused.blocks):
            weight = grids.weights[ip0:ip1]
            rhoa, rhob = make_rho(ip0, ip1)
            wv = weight * ni.eval_xc_eff(mf.xc, (rhoa, rhob), 1, xctype=xctype)[1]
            if xctype == 'MGGA':
                wv[:,4] *= .5  # for the factor 1/2 in tau
            fused.dot_terms(ip0, ip1, wv, terms, vmat)

    elif xctype == 'LDA':
        ao_deriv = 2
        for ao, mask, weight, coords \
                in prog.blocks(ni.block_loop(mol, grids, nao, ao_deriv, max_memory)):
            rhoa = ni.eval_rho2(mol, ao[0], mo_coeff[0], mo_occ[0], mask, xctype)
            rhob = ni.eval_rho2(mol, ao[0], mo_coeff[1], mo_occ[1], mask, xctype)
            vxc = ni.eval_xc_eff(mf.xc, (rhoa, rhob), 1, xctype=xctype)[1]
            wv = weight * vxc[:,0]
            aowa = numint._scale_ao(ao[0], wv[0])
            aowb = numint._scale_ao(ao[0], wv[1])
            for i in range(6):
                vmata[i] += numint._dot_ao_ao(mol, ao[i+4], aowa, mask, shls_slice, ao_loc)
                vmatb[i] += numint._dot_ao_ao(mol, ao[i+4], aowb, mask, shls_slice, ao_loc)
            aowa = aowb = None

    elif xctype == 'GGA':
        def contract_(mat, ao, aoidx, wv, mask):
            aow = numint._scale_ao(ao[aoidx[0]], wv[1])
            aow+= numint._scale_ao(ao[aoidx[1]], wv[2])
            aow+= numint._scale_ao(ao[aoidx[2]], wv[3])
            mat += numint._dot_ao_ao(mol, aow, ao[0], mask, shls_slice, ao_loc)

        ao_deriv = 3
        for ao, mask, weight, coords \
                in prog.blocks(ni.block_loop(mol, grids, nao, ao_deriv, max_memory)):
            rhoa = ni.eval_rho2(mol, ao[:4], mo_coeff[0], mo_occ[0], mask, xctype)
            rhob = ni.eval_rho2(mol, ao[:4], mo_coeff[1], mo_occ[1], mask, xctype)
            vxc = ni.eval_xc_eff(mf.xc, (rhoa, rhob), 1, xctype=xctype)[1]
            wv = weight * vxc
            aowa = numint._scale_ao(ao[:4], wv[0,:4])
            aowb = numint._scale_ao(ao[:4], wv[1,:4])
            for i in range(6):
                vmata[i] += numint._dot_ao_ao(mol, ao[i+4], aowa, mask, shls_slice, ao_loc)
                vmatb[i] += numint._dot_ao_ao(mol, ao[i+4], aowb, mask, shls_slice, ao_loc)
            contract_(vmata[0], ao, [XXX,XXY,XXZ], wv[0], mask)
            contract_(vmata[1], ao, [XXY,XYY,XYZ], wv[0], mask)
            contract_(vmata[2], ao, [XXZ,XYZ,XZZ], wv[0], mask)
            contract_(vmata[3], ao, [XYY,YYY,YYZ], wv[0], mask)
            contract_(vmata[4], ao, [XYZ,YYZ,YZZ], wv[0], mask)
            contract_(vmata[5], ao, [XZZ,YZZ,ZZZ], wv[0], mask)
            contract_(vmatb[0], ao, [XXX,XXY,XXZ], wv[1], mask)
            contract_(vmatb[1], ao, [XXY,XYY,XYZ], wv[1], mask)
            contract_(vmatb[2], ao, [XXZ,XYZ,XZZ], wv[1], mask)
            contract_(vmatb[3], ao, [XYY,YYY,YYZ], wv[1], mask)
            contract_(vmatb[4], ao, [XYZ,YYZ,YZZ], wv[1], mask)
            contract_(vmatb[5], ao, [XZZ,YZZ,ZZZ], wv[1], mask)
            vxc = aowa = aowb = None

    elif xctype == 'MGGA':
        def contract_(mat, ao, aoidx, wv, mask):
            aow = numint._scale_ao(ao[aoidx[0]], wv[1])
            aow+= numint._scale_ao(ao[aoidx[1]], wv[2])
            aow+= numint._scale_ao(ao[aoidx[2]], wv[3])
            mat += numint._dot_ao_ao(mol, aow, ao[0], mask, shls_slice, ao_loc)

        ao_deriv = 3
        for ao, mask, weight, coords \
                in prog.blocks(ni.block_loop(mol, grids, nao, ao_deriv, max_memory)):
            rhoa = ni.eval_rho2(mol, ao[:10], mo_coeff[0], mo_occ[0], mask, xctype)
            rhob = ni.eval_rho2(mol, ao[:10], mo_coeff[1], mo_occ[1], mask, xctype)
            vxc = ni.eval_xc_eff(mf.xc, (rhoa, rhob), 1, xctype=xctype)[1]
            wv = weight * vxc
            wv[:,4] *= .5  # for the factor 1/2 in tau
            aowa = numint._scale_ao(ao[:4], wv[0,:4])
            aowb = numint._scale_ao(ao[:4], wv[1,:4])
            for i in range(6):
                vmata[i] += numint._dot_ao_ao(mol, ao[i+4], aowa, mask, shls_slice, ao_loc)
                vmatb[i] += numint._dot_ao_ao(mol, ao[i+4], aowb, mask, shls_slice, ao_loc)
            contract_(vmata[0], ao, [XXX,XXY,XXZ], wv[0], mask)
            contract_(vmata[1], ao, [XXY,XYY,XYZ], wv[0], mask)
            contract_(vmata[2], ao, [XXZ,XYZ,XZZ], wv[0], mask)
            contract_(vmata[3], ao, [XYY,YYY,YYZ], wv[0], mask)
            contract_(vmata[4], ao, [XYZ,YYZ,YZZ], wv[0], mask)
            contract_(vmata[5], ao, [XZZ,YZZ,ZZZ], wv[0], mask)
            contract_(vmatb[0], ao, [XXX,XXY,XXZ], wv[1], mask)
            contract_(vmatb[1], ao, [XXY,XYY,XYZ], wv[1], mask)
            contract_(vmatb[2], ao, [XXZ,XYZ,XZZ], wv[1], mask)
            contract_(vmatb[3], ao, [XYY,YYY,YYZ], wv[1], mask)
            contract_(vmatb[4], ao, [XYZ,YYZ,YZZ], wv[1], mask)
            contract_(vmatb[5], ao, [XZZ,YZZ,ZZZ], wv[1], mask)

            aowa = [numint._scale_ao(ao[i], wv[0,4]) for i in range(1, 4)]
            aowb = [numint._scale_ao(ao[i], wv[1,4]) for i in range(1, 4)]
            for i, j in enumerate([XXX, XXY, XXZ, XYY, XYZ, XZZ]):
                vmata[i] += numint._dot_ao_ao(mol, ao[j], aowa[0], mask, shls_slice, ao_loc)
                vmatb[i] += numint._dot_ao_ao(mol, ao[j], aowb[0], mask, shls_slice, ao_loc)
            for i, j in enumerate([XXY, XYY, XYZ, YYY, YYZ, YZZ]):
                vmata[i] += numint._dot_ao_ao(mol, ao[j], aowa[1], mask, shls_slice, ao_loc)
                vmatb[i] += numint._dot_ao_ao(mol, ao[j], aowb[1], mask, shls_slice, ao_loc)
            for i, j in enumerate([XXZ, XYZ, XZZ, YYZ, YZZ, ZZZ]):
                vmata[i] += numint._dot_ao_ao(mol, ao[j], aowa[2], mask, shls_slice, ao_loc)
                vmatb[i] += numint._dot_ao_ao(mol, ao[j], aowb[2], mask, shls_slice, ao_loc)

    vmata = vmata[[0,1,2, 1,3,4, 2,4,5]].reshape(3,3,nao,nao)
    vmatb = vmatb[[0,1,2, 1,3,4, 2,4,5]].reshape(3,3,nao,nao)
    return vmata, vmatb

def _get_vxc_deriv2(hessobj, mo_coeff, mo_occ, max_memory):
    mol = hessobj.mol
    mf = hessobj.base
    if hessobj.grids is not None:
        grids = hessobj.grids
    else:
        grids = mf.grids
    if grids.coords is None:
        grids.build(with_non0tab=True)

    nao, nmo = mo_coeff[0].shape
    ni = mf._numint
    xctype = ni._xc_type(mf.xc)
    aoslices = mol.aoslice_by_atom()
    shls_slice = (0, mol.nbas)
    ao_loc = mol.ao_loc_nr()
    dm0a, dm0b = mf.make_rdm1(mo_coeff, mo_occ)

    vmata = numpy.zeros((mol.natm,3,3,nao,nao))
    vmatb = numpy.zeros((mol.natm,3,3,nao,nao))
    ipipa = numpy.zeros((3,3,nao,nao))
    ipipb = numpy.zeros((3,3,nao,nao))
    if xctype == 'LDA':
        ao_deriv = 1
        for ao, mask, weight, coords \
                in ni.block_loop(mol, grids, nao, ao_deriv, max_memory):
            rhoa = ni.eval_rho2(mol, ao[0], mo_coeff[0], mo_occ[0], mask, xctype)
            rhob = ni.eval_rho2(mol, ao[0], mo_coeff[1], mo_occ[1], mask, xctype)
            vxc, fxc = ni.eval_xc_eff(mf.xc, (rhoa, rhob), 2, xctype=xctype)[1:3]
            wv = weight * vxc[:,0]
            aow = numpy.einsum('xpi,p->xpi', ao[1:4], wv[0])
            rks_hess._d1d2_dot_(ipipa, mol, aow, ao[1:4], mask, ao_loc, False)
            aow = numpy.einsum('xpi,p->xpi', ao[1:4], wv[1])
            rks_hess._d1d2_dot_(ipipb, mol, aow, ao[1:4], mask, ao_loc, False)

            ao_dm0a = numint._dot_ao_dm(mol, ao[0], dm0a, mask, shls_slice, ao_loc)
            ao_dm0b = numint._dot_ao_dm(mol, ao[0], dm0b, mask, shls_slice, ao_loc)
            wf = weight * fxc[:,0,:,0]
            for ia in range(mol.natm):
                p0, p1 = aoslices[ia][2:]
                # *2 for \nabla|ket> in rho1
                rho1a = numpy.einsum('xpi,pi->xp', ao[1:,:,p0:p1], ao_dm0a[:,p0:p1]) * 2
                rho1b = numpy.einsum('xpi,pi->xp', ao[1:,:,p0:p1], ao_dm0b[:,p0:p1]) * 2
                wv  = wf[0,:,None] * rho1a
                wv += wf[1,:,None] * rho1b
                # aow ~ rho1 ~ d/dR1
                aow = numpy.einsum('pi,xp->xpi', ao[0], wv[0])
                rks_hess._d1d2_dot_(vmata[ia], mol, ao[1:4], aow, mask, ao_loc, False)
                aow = numpy.einsum('pi,xp->xpi', ao[0], wv[1])
                rks_hess._d1d2_dot_(vmatb[ia], mol, ao[1:4], aow, mask, ao_loc, False)
            ao_dm0a = ao_dm0b = aow = None

        for ia in range(mol.natm):
            p0, p1 = aoslices[ia][2:]
            vmata[ia,:,:,:,p0:p1] += ipipa[:,:,:,p0:p1]
            vmatb[ia,:,:,:,p0:p1] += ipipb[:,:,:,p0:p1]

    elif xctype == 'GGA':
        ao_deriv = 2
        for ao, mask, weight, coords \
                in ni.block_loop(mol, grids, nao, ao_deriv, max_memory):
            rhoa = ni.eval_rho2(mol, ao[:4], mo_coeff[0], mo_occ[0], mask, xctype)
            rhob = ni.eval_rho2(mol, ao[:4], mo_coeff[1], mo_occ[1], mask, xctype)
            vxc, fxc = ni.eval_xc_eff(mf.xc, (rhoa, rhob), 2, xctype=xctype)[1:3]
            wv = weight * vxc
            wv[:,0] *= .5
            aow = rks_grad._make_dR_dao_w(ao, wv[0])
            rks_hess._d1d2_dot_(ipipa, mol, aow, ao[1:4], mask, ao_loc, False)
            aow = rks_grad._make_dR_dao_w(ao, wv[1])
            rks_hess._d1d2_dot_(ipipb, mol, aow, ao[1:4], mask, ao_loc, False)

            ao_dm0a = [numint._dot_ao_dm(mol, ao[i], dm0a, mask, shls_slice, ao_loc) for i in range(4)]
            ao_dm0b = [numint._dot_ao_dm(mol, ao[i], dm0b, mask, shls_slice, ao_loc) for i in range(4)]
            wf = weight * fxc
            for ia in range(mol.natm):
                dR_rho1a = rks_hess._make_dR_rho1(ao, ao_dm0a, ia, aoslices, xctype)
                dR_rho1b = rks_hess._make_dR_rho1(ao, ao_dm0b, ia, aoslices, xctype)
                wv  = numpy.einsum('xbyg,sxg->bsyg', wf[0], dR_rho1a)
                wv += numpy.einsum('xbyg,sxg->bsyg', wf[1], dR_rho1b)
                wv[:,:,0] *= .5
                wva, wvb = wv

                aow = rks_grad._make_dR_dao_w(ao, wva[0])
                rks_grad._d1_dot_(vmata[ia,0], mol, aow, ao[0], mask, ao_loc, True)
                aow = rks_grad._make_dR_dao_w(ao, wva[1])
                rks_grad._d1_dot_(vmata[ia,1], mol, aow, ao[0], mask, ao_loc, True)
                aow = rks_grad._make_dR_dao_w(ao, wva[2])
                rks_grad._d1_dot_(vmata[ia,2], mol, aow, ao[0], mask, ao_loc, True)
                aow = [numint._scale_ao(ao[:4], wva[i,:4]) for i in range(3)]
                rks_hess._d1d2_dot_(vmata[ia], mol, ao[1:4], aow, mask, ao_loc, False)

                aow = rks_grad._make_dR_dao_w(ao, wvb[0])
                rks_grad._d1_dot_(vmatb[ia,0], mol, aow, ao[0], mask, ao_loc, True)
                aow = rks_grad._make_dR_dao_w(ao, wvb[1])
                rks_grad._d1_dot_(vmatb[ia,1], mol, aow, ao[0], mask, ao_loc, True)
                aow = rks_grad._make_dR_dao_w(ao, wvb[2])
                rks_grad._d1_dot_(vmatb[ia,2], mol, aow, ao[0], mask, ao_loc, True)
                aow = [numint._scale_ao(ao[:4], wvb[i,:4]) for i in range(3)]
                rks_hess._d1d2_dot_(vmatb[ia], mol, ao[1:4], aow, mask, ao_loc, False)
            ao_dm0a = ao_dm0b = aow = None

        for ia in range(mol.natm):
            p0, p1 = aoslices[ia][2:]
            vmata[ia,:,:,:,p0:p1] += ipipa[:,:,:,p0:p1]
            vmata[ia,:,:,:,p0:p1] += ipipa[:,:,p0:p1].transpose(1,0,3,2)
            vmatb[ia,:,:,:,p0:p1] += ipipb[:,:,:,p0:p1]
            vmatb[ia,:,:,:,p0:p1] += ipipb[:,:,p0:p1].transpose(1,0,3,2)

    elif xctype == 'MGGA':
        XX, XY, XZ = 4, 5, 6
        YX, YY, YZ = 5, 7, 8
        ZX, ZY, ZZ = 6, 8, 9
        ao_deriv = 2
        for ao, mask, weight, coords \
                in ni.block_loop(mol, grids, nao, ao_deriv, max_memory):
            rhoa = ni.eval_rho2(mol, ao[:10], mo_coeff[0], mo_occ[0], mask, xctype)
            rhob = ni.eval_rho2(mol, ao[:10], mo_coeff[1], mo_occ[1], mask, xctype)
            vxc, fxc = ni.eval_xc_eff(mf.xc, (rhoa, rhob), 2, xctype=xctype)[1:3]
            wv = weight * vxc
            wv[:,0] *= .5
            wv[:,4] *= .25
            aow = rks_grad._make_dR_dao_w(ao, wv[0])
            rks_hess._d1d2_dot_(ipipa, mol, aow, ao[1:4], mask, ao_loc, False)
            aow = rks_grad._make_dR_dao_w(ao, wv[1])
            rks_hess._d1d2_dot_(ipipb, mol, aow, ao[1:4], mask, ao_loc, False)

            aow = [numint._scale_ao(ao[i], wv[0,4]) for i in range(4, 10)]
            rks_hess._d1d2_dot_(ipipa, mol, [aow[0], aow[1], aow[2]], [ao[XX], ao[XY], ao[XZ]], mask, ao_loc, False)
            rks_hess._d1d2_dot_(ipipa, mol, [aow[1], aow[3], aow[4]], [ao[YX], ao[YY], ao[YZ]], mask, ao_loc, False)
            rks_hess._d1d2_dot_(ipipa, mol, [aow[2], aow[4], aow[5]], [ao[ZX], ao[ZY], ao[ZZ]], mask, ao_loc, False)
            aow = [numint._scale_ao(ao[i], wv[1,4]) for i in range(4, 10)]
            rks_hess._d1d2_dot_(ipipb, mol, [aow[0], aow[1], aow[2]], [ao[XX], ao[XY], ao[XZ]], mask, ao_loc, False)
            rks_hess._d1d2_dot_(ipipb, mol, [aow[1], aow[3], aow[4]], [ao[YX], ao[YY], ao[YZ]], mask, ao_loc, False)
            rks_hess._d1d2_dot_(ipipb, mol, [aow[2], aow[4], aow[5]], [ao[ZX], ao[ZY], ao[ZZ]], mask, ao_loc, False)

            ao_dm0a = [numint._dot_ao_dm(mol, ao[i], dm0a, mask, shls_slice, ao_loc) for i in range(4)]
            ao_dm0b = [numint._dot_ao_dm(mol, ao[i], dm0b, mask, shls_slice, ao_loc) for i in range(4)]
            wf = weight * fxc
            for ia in range(mol.natm):
                dR_rho1a = rks_hess._make_dR_rho1(ao, ao_dm0a, ia, aoslices, xctype)
                dR_rho1b = rks_hess._make_dR_rho1(ao, ao_dm0b, ia, aoslices, xctype)
                wv  = numpy.einsum('xbyg,sxg->bsyg', wf[0], dR_rho1a)
                wv += numpy.einsum('xbyg,sxg->bsyg', wf[1], dR_rho1b)
                wv[:,:,0] *= .5
                wv[:,:,4] *= .5
                wva, wvb = wv

                aow = rks_grad._make_dR_dao_w(ao, wva[0])
                rks_grad._d1_dot_(vmata[ia,0], mol, aow, ao[0], mask, ao_loc, True)
                aow = rks_grad._make_dR_dao_w(ao, wva[1])
                rks_grad._d1_dot_(vmata[ia,1], mol, aow, ao[0], mask, ao_loc, True)
                aow = rks_grad._make_dR_dao_w(ao, wva[2])
                rks_grad._d1_dot_(vmata[ia,2], mol, aow, ao[0], mask, ao_loc, True)
                aow = [numint._scale_ao(ao[:4], wva[i,:4]) for i in range(3)]
                rks_hess._d1d2_dot_(vmata[ia], mol, ao[1:4], aow, mask, ao_loc, False)

                aow = rks_grad._make_dR_dao_w(ao, wvb[0])
                rks_grad._d1_dot_(vmatb[ia,0], mol, aow, ao[0], mask, ao_loc, True)
                aow = rks_grad._make_dR_dao_w(ao, wvb[1])
                rks_grad._d1_dot_(vmatb[ia,1], mol, aow, ao[0], mask, ao_loc, True)
                aow = rks_grad._make_dR_dao_w(ao, wvb[2])
                rks_grad._d1_dot_(vmatb[ia,2], mol, aow, ao[0], mask, ao_loc, True)
                aow = [numint._scale_ao(ao[:4], wvb[i,:4]) for i in range(3)]
                rks_hess._d1d2_dot_(vmatb[ia], mol, ao[1:4], aow, mask, ao_loc, False)

                aow = [numint._scale_ao(ao[1], wva[i,4]) for i in range(3)]
                rks_hess._d1d2_dot_(vmata[ia], mol, [ao[XX], ao[XY], ao[XZ]], aow, mask, ao_loc, False)
                aow = [numint._scale_ao(ao[2], wva[i,4]) for i in range(3)]
                rks_hess._d1d2_dot_(vmata[ia], mol, [ao[YX], ao[YY], ao[YZ]], aow, mask, ao_loc, False)
                aow = [numint._scale_ao(ao[3], wva[i,4]) for i in range(3)]
                rks_hess._d1d2_dot_(vmata[ia], mol, [ao[ZX], ao[ZY], ao[ZZ]], aow, mask, ao_loc, False)
                aow = [numint._scale_ao(ao[1], wvb[i,4]) for i in range(3)]
                rks_hess._d1d2_dot_(vmatb[ia], mol, [ao[XX], ao[XY], ao[XZ]], aow, mask, ao_loc, False)
                aow = [numint._scale_ao(ao[2], wvb[i,4]) for i in range(3)]
                rks_hess._d1d2_dot_(vmatb[ia], mol, [ao[YX], ao[YY], ao[YZ]], aow, mask, ao_loc, False)
                aow = [numint._scale_ao(ao[3], wvb[i,4]) for i in range(3)]
                rks_hess._d1d2_dot_(vmatb[ia], mol, [ao[ZX], ao[ZY], ao[ZZ]], aow, mask, ao_loc, False)

        for ia in range(mol.natm):
            p0, p1 = aoslices[ia][2:]
            vmata[ia,:,:,:,p0:p1] += ipipa[:,:,:,p0:p1]
            vmata[ia,:,:,:,p0:p1] += ipipa[:,:,p0:p1].transpose(1,0,3,2)
            vmatb[ia,:,:,:,p0:p1] += ipipb[:,:,:,p0:p1]
            vmatb[ia,:,:,:,p0:p1] += ipipb[:,:,p0:p1].transpose(1,0,3,2)

    return vmata, vmatb

def _get_vxc_deriv2_dm(hessobj, mo_coeff, mo_occ, max_memory):
    '''UKS version of rks_hess._get_vxc_deriv2_dm: (e_a, e_b) with
    e_s[A,B,x,y] = sum_{p in B} sum_q vxc_s[A,x,y,p,q] dm0_s[p,q], vxc_s from
    _get_vxc_deriv2, without building vxc_s.
    '''
    mol = hessobj.mol
    mf = hessobj.base
    if hessobj.grids is not None:
        grids = hessobj.grids
    else:
        grids = mf.grids
    if grids.coords is None:
        grids.build(with_non0tab=True)

    nao, nmo = mo_coeff[0].shape
    ni = mf._numint
    xctype = ni._xc_type(mf.xc)
    aoslices = mol.aoslice_by_atom()
    natm = mol.natm
    shls_slice = (0, mol.nbas)
    ao_loc = mol.ao_loc_nr()
    prog = logger.Progress(hessobj, 'XC second derivatives, pair terms', grids.weights.size)
    dm0a, dm0b = mf.make_rdm1(mo_coeff, mo_occ)
    _atom_pair_sum = rks_hess._atom_pair_sum
    _D2 = rks_hess._D2
    XX, XY, XZ = 4, 5, 6
    YX, YY, YZ = 5, 7, 8
    ZX, ZY, ZZ = 6, 8, 9

    vxc_dm = numpy.zeros((2,natm,natm,3,3))
    ipipa = numpy.zeros((3,3,nao,nao))
    ipipb = numpy.zeros((3,3,nao,nao))
    # The arrays of a block beside the AO values, as in rks_hess._get_vxc_deriv2_dm with the AO-density
    # products and the vectors of both spins (the weighted AOs of one spin at a time): without them in the
    # block size, a block of the meta-GGA held 2.2 times the memory block_loop was given.
    held = (ipipa.nbytes + ipipb.nbytes) / 1e6
    if xctype == 'LDA':
        max_memory = rks_hess._xc_block_memory(mf, max_memory, 1, 5*nao + 12*natm, held)
    elif xctype == 'GGA':
        max_memory = rks_hess._xc_block_memory(mf, max_memory, 2, 11*nao + 48*natm, held)
    else:
        max_memory = rks_hess._xc_block_memory(mf, max_memory, 2, 17*nao + 60*natm, held)
    max_memory = max(1000, max_memory)
    if xctype == 'LDA':
        ao_deriv = 1
        for ao, mask, weight, coords \
                in prog.blocks(ni.block_loop(mol, grids, nao, ao_deriv, max_memory)):
            rhoa = ni.eval_rho2(mol, ao[0], mo_coeff[0], mo_occ[0], mask, xctype)
            rhob = ni.eval_rho2(mol, ao[0], mo_coeff[1], mo_occ[1], mask, xctype)
            vxc, fxc = ni.eval_xc_eff(mf.xc, (rhoa, rhob), 2, xctype=xctype)[1:3]
            wv = weight * vxc[:,0]
            aow = numpy.einsum('xpi,p->xpi', ao[1:4], wv[0])
            rks_hess._d1d2_dot_(ipipa, mol, aow, ao[1:4], mask, ao_loc, False)
            aow = numpy.einsum('xpi,p->xpi', ao[1:4], wv[1])
            rks_hess._d1d2_dot_(ipipb, mol, aow, ao[1:4], mask, ao_loc, False)

            ao_dm0a = numint._dot_ao_dm(mol, ao[0], dm0a, mask, shls_slice, ao_loc)
            ao_dm0b = numint._dot_ao_dm(mol, ao[0], dm0b, mask, shls_slice, ao_loc)
            wf = weight * fxc[:,0,:,0]
            t = [numpy.array([_atom_pair_sum(aoslices, ao[1+d], ao_dm0)
                              for d in range(3)]).transpose(1,0,2)
                 for ao_dm0 in (ao_dm0a, ao_dm0b)]
            wv = numpy.empty((2,natm,3,weight.size))
            for ia in range(natm):
                p0, p1 = aoslices[ia][2:]
                # *2 for \nabla|ket> in rho1
                rho1a = numpy.einsum('xpi,pi->xp', ao[1:,:,p0:p1], ao_dm0a[:,p0:p1]) * 2
                rho1b = numpy.einsum('xpi,pi->xp', ao[1:,:,p0:p1], ao_dm0b[:,p0:p1]) * 2
                w  = wf[0,:,None] * rho1a
                w += wf[1,:,None] * rho1b
                wv[:,ia] = w
            for s in range(2):
                vxc_dm[s] += rks_hess._atom_pair_dot(wv[s], t[s])
            ao_dm0a = ao_dm0b = aow = t = wv = None

    elif xctype in ('GGA', 'MGGA'):
        ao_deriv = 2
        if xctype == 'GGA':
            ncomp, nrho = 4, 4
        else:
            ncomp, nrho = 5, 10
        for ao, mask, weight, coords \
                in prog.blocks(ni.block_loop(mol, grids, nao, ao_deriv, max_memory)):
            rhoa = ni.eval_rho2(mol, ao[:nrho], mo_coeff[0], mo_occ[0], mask, xctype)
            rhob = ni.eval_rho2(mol, ao[:nrho], mo_coeff[1], mo_occ[1], mask, xctype)
            vxc, fxc = ni.eval_xc_eff(mf.xc, (rhoa, rhob), 2, xctype=xctype)[1:3]
            wv = weight * vxc
            wv[:,0] *= .5
            if xctype == 'MGGA':
                wv[:,4] *= .25
            for s, ipip in enumerate((ipipa, ipipb)):
                aow = rks_grad._make_dR_dao_w(ao, wv[s])
                rks_hess._d1d2_dot_(ipip, mol, aow, ao[1:4], mask, ao_loc, False)
                if xctype == 'MGGA':
                    aow = [numint._scale_ao(ao[i], wv[s,4]) for i in range(4, 10)]
                    rks_hess._d1d2_dot_(ipip, mol, [aow[0], aow[1], aow[2]], [ao[XX], ao[XY], ao[XZ]], mask, ao_loc, False)
                    rks_hess._d1d2_dot_(ipip, mol, [aow[1], aow[3], aow[4]], [ao[YX], ao[YY], ao[YZ]], mask, ao_loc, False)
                    rks_hess._d1d2_dot_(ipip, mol, [aow[2], aow[4], aow[5]], [ao[ZX], ao[ZY], ao[ZZ]], mask, ao_loc, False)

            ao_dm0a = [numint._dot_ao_dm(mol, ao[i], dm0a, mask, shls_slice, ao_loc) for i in range(4)]
            ao_dm0b = [numint._dot_ao_dm(mol, ao[i], dm0b, mask, shls_slice, ao_loc) for i in range(4)]
            wf = weight * fxc
            # see rks_hess._get_vxc_deriv2_dm for the components of t
            t = numpy.empty((2,natm,3,ncomp,weight.size))
            for s, ao_dm0 in enumerate((ao_dm0a, ao_dm0b)):
                for d in range(3):
                    t[s,:,d,0] = _atom_pair_sum(aoslices, ao[1+d], ao_dm0[0]) * 2
                    for c in range(1, 4):
                        t[s,:,d,c] = _atom_pair_sum(aoslices, ao[_D2[d][c-1]], ao_dm0[0])
                        t[s,:,d,c] += _atom_pair_sum(aoslices, ao[1+d], ao_dm0[c])
                    if xctype == 'MGGA':
                        t[s,:,d,4] = sum(_atom_pair_sum(aoslices, ao[_D2[x][d]], ao_dm0[1+x])
                                         for x in range(3))
            wv = numpy.empty((2,natm,3,ncomp,weight.size))
            for ia in range(natm):
                dR_rho1a = rks_hess._make_dR_rho1(ao, ao_dm0a, ia, aoslices, xctype)
                dR_rho1b = rks_hess._make_dR_rho1(ao, ao_dm0b, ia, aoslices, xctype)
                w  = numpy.einsum('xbyg,sxg->bsyg', wf[0], dR_rho1a)
                w += numpy.einsum('xbyg,sxg->bsyg', wf[1], dR_rho1b)
                wv[:,ia] = w
            wv[:,:,:,0] *= .5
            if xctype == 'MGGA':
                wv[:,:,:,4] *= .5
            for s in range(2):
                vxc_dm[s] += rks_hess._atom_pair_dot(wv[s], t[s])
            ao_dm0a = ao_dm0b = aow = t = wv = None

    # The atom-independent ipip terms enter vxc_s[A] through the AO columns of atom A
    for s, (ipip, dm0) in enumerate(((ipipa, dm0a), (ipipb, dm0b))):
        for ia in range(natm):
            p0, p1 = aoslices[ia][2:]
            for ja in range(natm):
                q0, q1 = aoslices[ja][2:]
                vxc_dm[s,ia,ja] += numpy.einsum('xypq,pq->xy', ipip[:,:,q0:q1,p0:p1], dm0[q0:q1,p0:p1])
                if xctype != 'LDA':
                    vxc_dm[s,ia,ja] += numpy.einsum('yxqp,pq->xy', ipip[:,:,p0:p1,q0:q1], dm0[q0:q1,p0:p1])
    return vxc_dm[0], vxc_dm[1]

def _get_vxc_deriv1(hessobj, mo_coeff, mo_occ, max_memory, occ_out=None):
    '''The XC part of the Fock matrix derivatives of both spins, each [natm,3,nao,nao].

    With occ_out = (occ_a, occ_b), occ_s [natm,3,nao,nocc_s]: as hessian.rks._get_vxc_deriv1, the
    potential matrices of the 3*natm density derivatives (the kernel term) are added to occ_out as
    products with the occupied orbitals of each spin and left out of the matrices returned, where
    the fused XC kernels apply.'''
    mol = hessobj.mol
    mf = hessobj.base
    if hessobj.grids is not None:
        grids = hessobj.grids
    else:
        grids = mf.grids
    if grids.coords is None:
        grids.build(with_non0tab=True)

    nao, nmo = mo_coeff[0].shape
    ni = mf._numint
    xctype = ni._xc_type(mf.xc)
    aoslices = mol.aoslice_by_atom()
    shls_slice = (0, mol.nbas)
    ao_loc = mol.ao_loc_nr()
    prog = logger.Progress(hessobj, 'XC Fock matrix derivatives', grids.weights.size)
    dm0a, dm0b = mf.make_rdm1(mo_coeff, mo_occ)

    # vmat[0] for alpha, vmat[1] for beta
    vmat = numpy.zeros((2,mol.natm,3,nao,nao))
    vmata, vmatb = vmat
    # The arrays of a block beside the AO values (as in rks_hess._get_vxc_deriv1): the AO-density products of
    # both spins and the potentials of the 3*natm perturbations of both
    ncomp = {'LDA': 1, 'GGA': 4, 'MGGA': 5}[xctype]
    if xctype == 'LDA':
        max_memory = rks_hess._xc_block_memory(mf, max_memory, 1, 4*nao + 12*mol.natm, vmat.nbytes/1e6)
    else:
        max_memory = rks_hess._xc_block_memory(mf, max_memory, 2, 13*nao + 12*ncomp*mol.natm,
                                               vmat.nbytes/1e6)
    # at least 2000 MB, as before: with less, the sets of perturbations a pass of the fused kernels takes
    # (mo_chunk) become few and the passes many
    max_memory = max(2000, max_memory)
    # the grid response of each spin's potentials (see rks_hess._grid_response_wv_, _grid_motion_vmat_)
    grid_response = getattr(hessobj, 'grid_response', False)
    if grid_response:
        table = rks_hess._becke_radii_table(mol, grids)
        def grid_terms(wv, vxc, wv0, ao, mask, ip0, ip1, fac):
            own = grids.atm_idx[ip0:ip1]
            dw = rks_hess._becke_weight_derivs(mol, grids, ip0, ip1, None, True, table)[0]
            if wv0_all is None:
                idx = rks_hess._nonzero_aos(mol, mask, nao)
            for s in range(2):
                rks_hess._grid_response_wv_(wv[s], vxc[s], own, dw, fac)
                if wv0_all is not None:
                    # the motion of the points after the loop, from the potential of all points
                    wv0_all[s][:,ip0:ip1] = wv0[s]
                else:
                    rks_hess._grid_motion_vmat_(vmat[s], mol, ao, wv0[s], xctype, own, idx)
    fused = wv0_all = None
    if occ_out is not None:
        fused = numint._fused_xc(ni, mol, grids, nao, xctype, max_memory, (),
                                 match_block_loop=False)
        mocc = [numpy.asarray(mo_coeff[s][:,mo_occ[s]>0], order='C') for s in range(2)]
        occ_sets = [occ_out[s].reshape(mol.natm*3, nao, mocc[s].shape[1]) for s in range(2)]
        if grid_response and fused is not None:
            wv0_all = numpy.zeros((2, {'LDA': 1, 'GGA': 4, 'MGGA': 5}[xctype], grids.weights.size))

    def add_potentials(wv, p0, p1):
        '''The potential matrices of wv[2,natm,3,ncomp,p1-p0] (as rks_hess._get_vxc_deriv1's
        add_potentials): times the occupied orbitals of each spin into occ_out, with the sign vmat
        gets at the end. False, nothing done, without the fused kernels.'''
        if fused is None:
            return False
        nset = wv.shape[1] * wv.shape[2]
        for s in range(2):
            nocc = mocc[s].shape[1]
            if nocc == 0:
                continue
            w = wv[s].reshape(nset, wv.shape[3], p1-p0)
            if w.shape[1] == 5:
                w[:,4] *= 2  # dot_ao_mo takes the factor 1/2 of tau alone
            w *= -1  # the sign of vmat, so that the kernel adds to occ_out itself
            chunk = fused.mo_chunk(nset, nocc)
            for k0, k1 in lib.prange(0, nset, chunk):
                fused.dot_ao_mo(p0, p1, w[k0:k1], xctype, mocc[s], occ_sets[s][k0:k1])
        return True
    ip1 = 0
    if xctype == 'LDA':
        ao_deriv = 1
        vipa = numpy.zeros((3,nao,nao))
        vipb = numpy.zeros((3,nao,nao))
        for ao, mask, weight, coords \
                in prog.blocks(ni.block_loop(mol, grids, nao, ao_deriv, max_memory)):
            ip0, ip1 = ip1, ip1 + weight.size
            rhoa = ni.eval_rho2(mol, ao[0], mo_coeff[0], mo_occ[0], mask, xctype)
            rhob = ni.eval_rho2(mol, ao[0], mo_coeff[1], mo_occ[1], mask, xctype)
            vxc, fxc = ni.eval_xc_eff(mf.xc, (rhoa, rhob), 2, xctype=xctype)[1:3]
            wv = weight * vxc[:,0]
            # The rows of atom ia of vip enter vmat[ia] (as in rks_hess._get_vxc_deriv1)
            aow = numint._scale_ao(ao[0], wv[0])
            rks_grad._d1_dot_(vipa, mol, ao[1:4], aow, mask, ao_loc, True)
            aow = numint._scale_ao(ao[0], wv[1])
            rks_grad._d1_dot_(vipb, mol, ao[1:4], aow, mask, ao_loc, True)
            ao_dm0a = numint._dot_ao_dm(mol, ao[0], dm0a, mask, shls_slice, ao_loc)
            ao_dm0b = numint._dot_ao_dm(mol, ao[0], dm0b, mask, shls_slice, ao_loc)
            wf = weight * fxc[:,0,:,0]
            wv = numpy.empty((2,mol.natm,3,1,weight.size))
            for ia in range(mol.natm):
                p0, p1 = aoslices[ia][2:]
# First order density = rho1 * 2.  *2 is not applied because + c.c. in the end
                rho1a = numpy.einsum('xpi,pi->xp', ao[1:,:,p0:p1], ao_dm0a[:,p0:p1])
                rho1b = numpy.einsum('xpi,pi->xp', ao[1:,:,p0:p1], ao_dm0b[:,p0:p1])
                w  = wf[0,:,None] * rho1a
                w += wf[1,:,None] * rho1b
                wv[:,ia,:,0] = w
            if grid_response:
                grid_terms(wv, vxc, (weight * vxc[:,0])[:,None], ao, mask, ip0, ip1, .5)
            # vmat[s,ia,i] += (ao[0]*wv[s,ia,i]).T.dot(ao[0]) for both spins and all atoms
            if fused is not None:
                # LDA: vmat holds half of the matrix, dot_ao_mo gives the whole one
                wv *= 2
            if not add_potentials(wv, ip0, ip1):
                numint._dot_sets_aow_ao(vmat.reshape(-1,nao,nao), ao, wv.reshape(-1,1,weight.size),
                                        mask, ao_loc)
            ao_dm0a = ao_dm0b = aow = wv = None

        for ia in range(mol.natm):
            p0, p1 = aoslices[ia][2:]
            vmata[ia,:,p0:p1] += vipa[:,p0:p1]
            vmatb[ia,:,p0:p1] += vipb[:,p0:p1]
            vmata[ia] = -vmata[ia] - vmata[ia].transpose(0,2,1)
            vmatb[ia] = -vmatb[ia] - vmatb[ia].transpose(0,2,1)

    elif xctype == 'GGA':
        ao_deriv = 2
        vipa = numpy.zeros((3,nao,nao))
        vipb = numpy.zeros((3,nao,nao))
        for ao, mask, weight, coords \
                in prog.blocks(ni.block_loop(mol, grids, nao, ao_deriv, max_memory)):
            ip0, ip1 = ip1, ip1 + weight.size
            rhoa = ni.eval_rho2(mol, ao[:4], mo_coeff[0], mo_occ[0], mask, xctype)
            rhob = ni.eval_rho2(mol, ao[:4], mo_coeff[1], mo_occ[1], mask, xctype)
            vxc, fxc = ni.eval_xc_eff(mf.xc, (rhoa, rhob), 2, xctype=xctype)[1:3]
            wv = weight * vxc
            wv[:,0] *= .5
            rks_grad._gga_grad_sum_(vipa, mol, ao, wv[0], mask, ao_loc)
            rks_grad._gga_grad_sum_(vipb, mol, ao, wv[1], mask, ao_loc)

            ao_dm0a = [numint._dot_ao_dm(mol, ao[i], dm0a, mask, shls_slice, ao_loc) for i in range(4)]
            ao_dm0b = [numint._dot_ao_dm(mol, ao[i], dm0b, mask, shls_slice, ao_loc) for i in range(4)]
            wf = weight * fxc
            wv0 = wv
            wv = numpy.empty((2,mol.natm,3,4,weight.size))
            for ia in range(mol.natm):
                dR_rho1a = rks_hess._make_dR_rho1(ao, ao_dm0a, ia, aoslices, xctype)
                dR_rho1b = rks_hess._make_dR_rho1(ao, ao_dm0b, ia, aoslices, xctype)
                w  = numpy.einsum('xbyg,sxg->bsyg', wf[0], dR_rho1a)
                w += numpy.einsum('xbyg,sxg->bsyg', wf[1], dR_rho1b)
                wv[:,ia] = w
            if grid_response:
                grid_terms(wv, vxc, wv0, ao, mask, ip0, ip1, 1.)
            wv[:,:,:,0] *= .5
            # vmat[s,ia,i] += einsum('xgp,xg->gp', ao[:4], wv[s,ia,i]).T.dot(ao[0])
            if not add_potentials(wv, ip0, ip1):
                numint._dot_sets_aow_ao(vmat.reshape(-1,nao,nao), ao, wv.reshape(-1,4,weight.size),
                                        mask, ao_loc)
            ao_dm0a = ao_dm0b = wv = None

        for ia in range(mol.natm):
            p0, p1 = aoslices[ia][2:]
            vmata[ia,:,p0:p1] += vipa[:,p0:p1]
            vmatb[ia,:,p0:p1] += vipb[:,p0:p1]
            vmata[ia] = -vmata[ia] - vmata[ia].transpose(0,2,1)
            vmatb[ia] = -vmatb[ia] - vmatb[ia].transpose(0,2,1)

    elif xctype == 'MGGA':
        rks_hess._check_mgga_grids(grids)
        ao_deriv = 2
        vipa = numpy.zeros((3,nao,nao))
        vipb = numpy.zeros((3,nao,nao))
        for ao, mask, weight, coords \
                in prog.blocks(ni.block_loop(mol, grids, nao, ao_deriv, max_memory)):
            ip0, ip1 = ip1, ip1 + weight.size
            rhoa = ni.eval_rho2(mol, ao[:10], mo_coeff[0], mo_occ[0], mask, xctype)
            rhob = ni.eval_rho2(mol, ao[:10], mo_coeff[1], mo_occ[1], mask, xctype)
            vxc, fxc = ni.eval_xc_eff(mf.xc, (rhoa, rhob), 2, xctype=xctype)[1:3]
            wv = weight * vxc
            wv[:,0] *= .5
            wv[:,4] *= .5
            rks_grad._gga_grad_sum_(vipa, mol, ao, wv[0], mask, ao_loc)
            rks_grad._gga_grad_sum_(vipb, mol, ao, wv[1], mask, ao_loc)

            rks_grad._tau_grad_dot_(vipa, mol, ao, wv[0,4], mask, ao_loc, True)
            rks_grad._tau_grad_dot_(vipb, mol, ao, wv[1,4], mask, ao_loc, True)

            ao_dm0a = [numint._dot_ao_dm(mol, ao[i], dm0a, mask, shls_slice, ao_loc) for i in range(4)]
            ao_dm0b = [numint._dot_ao_dm(mol, ao[i], dm0b, mask, shls_slice, ao_loc) for i in range(4)]
            wf = weight * fxc
            wv0 = wv
            wv = numpy.empty((2,mol.natm,3,5,weight.size))
            for ia in range(mol.natm):
                dR_rho1a = rks_hess._make_dR_rho1(ao, ao_dm0a, ia, aoslices, xctype)
                dR_rho1b = rks_hess._make_dR_rho1(ao, ao_dm0b, ia, aoslices, xctype)
                w  = numpy.einsum('xbyg,sxg->bsyg', wf[0], dR_rho1a)
                w += numpy.einsum('xbyg,sxg->bsyg', wf[1], dR_rho1b)
                wv[:,ia] = w
            if grid_response:
                grid_terms(wv, vxc, wv0, ao, mask, ip0, ip1, 1.)
            wv[:,:,:,0] *= .5
            wv[:,:,:,4] *= .25
            # vmat[s,ia,i] += einsum('xgp,xg->gp', ao[:4], wv[s,ia,i,:4]).T.dot(ao[0])
            #               + sum_j (ao[j]*wv[s,ia,i,4]).T.dot(ao[j])
            if not add_potentials(wv, ip0, ip1):
                numint._dot_sets_aow_ao(vmat.reshape(-1,nao,nao), ao, wv.reshape(-1,5,weight.size),
                                        mask, ao_loc)
            ao_dm0a = ao_dm0b = wv = None

        for ia in range(mol.natm):
            p0, p1 = aoslices[ia][2:]
            vmata[ia,:,p0:p1] += vipa[:,p0:p1]
            vmatb[ia,:,p0:p1] += vipb[:,p0:p1]
            vmata[ia] = -vmata[ia] - vmata[ia].transpose(0,2,1)
            vmatb[ia] = -vmatb[ia] - vmatb[ia].transpose(0,2,1)

    if wv0_all is not None:
        # The points of atom G move with it (see rks_hess._get_vxc_deriv1): v_G + v_G^T of each spin's
        # ground-state potential on the points of G, times the occupied orbitals
        terms = numint._xc_grad_terms(xctype)
        for s in range(2):
            if mocc[s].shape[1] > 0:
                fused.dot_terms_owner_mo(wv0_all[s], terms, grids.atm_idx, mol.natm, mocc[s],
                                         occ_out[s])
    return vmata, vmatb


class Hessian(rhf_hess.HessianBase):
    '''Non-relativistic UKS hessian.

    grid_response = True adds the response of the XC (and VV10) grids, as in
    hessian.rks.Hessian.
    '''

    _keys = {'grids', 'grid_response'}

    def __init__(self, mf):
        uhf_hess.Hessian.__init__(self, mf)
        self.grids = None
        self.grid_response = False

    hess_elec = uhf_hess.hess_elec
    gen_hop = uhf_hess.gen_hop
    solve_mo1 = uhf_hess.Hessian.solve_mo1
    partial_hess_elec = partial_hess_elec
    make_h1 = make_h1

from pyscf import dft
dft.uks.UKS.Hessian = dft.uks_symm.UKS.Hessian = lib.class_as_method(Hessian)


if __name__ == '__main__':
    from pyscf import gto
    from pyscf import dft

    #xc_code = 'lda,vwn'
    xc_code = 'wb97x'
    #xc_code = 'b3lyp'

    mol = gto.Mole()
    mol.verbose = 0
    mol.output = None
    mol.atom = [
        [1 , (1. ,  0.     , 0.000)],
        [1 , (0. ,  1.     , 0.000)],
        [1 , (0. , -1.517  , 1.177)],
        [1 , (0. ,  1.517  , 1.177)] ]
    mol.basis = '631g'
    mol.unit = 'B'
    mol.build()
    mf = dft.UKS(mol)
    mf.xc = xc_code
    mf.conv_tol = 1e-14
    mf.kernel()
    n3 = mol.natm * 3
    hobj = mf.Hessian()
    e2 = hobj.kernel().transpose(0,2,1,3).reshape(n3,n3)
    print(lib.fp(e2) - -0.42286407986042956)
    print(lib.fp(e2) - -0.45453541215680582)
    print(lib.fp(e2) - -0.41385170026016327)

    mol.spin = 2
    mf = dft.UKS(mol)
    mf.conv_tol = 1e-14
    mf.xc = xc_code
    mf.scf()
    n3 = mol.natm * 3
    hobj = Hessian(mf)
    e2 = hobj.kernel().transpose(0,2,1,3).reshape(n3,n3)

    def grad_full(ia, inc):
        coord = mol.atom_coord(ia).copy()
        ptr = mol._atm[ia,gto.PTR_COORD]
        de = []
        for i in range(3):
            mol._env[ptr+i] = coord[i] + inc
            mf = dft.UKS(mol).run(conv_tol=1e-14, xc=xc_code).run()
            e1a = mf.nuc_grad_method().set(grid_response=True).kernel()
            mol._env[ptr+i] = coord[i] - inc
            mf = dft.UKS(mol).run(conv_tol=1e-14, xc=xc_code).run()
            e1b = mf.nuc_grad_method().set(grid_response=True).kernel()
            mol._env[ptr+i] = coord[i]
            de.append((e1a-e1b)/(2*inc))
        return de
    e2ref = [grad_full(ia, .5e-3) for ia in range(mol.natm)]
    e2ref = numpy.asarray(e2ref).reshape(n3,n3)
    print(numpy.linalg.norm(e2-e2ref))
    print(abs(e2-e2ref).max())
    print(numpy.allclose(e2,e2ref,atol=1e-4))

# \partial^2 E / \partial R \partial R'
    e2 = hobj.partial_hess_elec(mf.mo_energy, mf.mo_coeff, mf.mo_occ)
    e2 += hobj.hess_nuc(mol)
    e2 = e2.transpose(0,2,1,3).reshape(n3,n3)
    def grad_partial_R(ia, inc):
        coord = mol.atom_coord(ia).copy()
        ptr = mol._atm[ia,gto.PTR_COORD]
        de = []
        for i in range(3):
            mol._env[ptr+i] = coord[i] + inc
            e1a = mf.nuc_grad_method().kernel()
            mol._env[ptr+i] = coord[i] - inc
            e1b = mf.nuc_grad_method().kernel()
            mol._env[ptr+i] = coord[i]
            de.append((e1a-e1b)/(2*inc))
        return de
    e2ref = [grad_partial_R(ia, .5e-4) for ia in range(mol.natm)]
    e2ref = numpy.asarray(e2ref).reshape(n3,n3)
    print(numpy.linalg.norm(e2-e2ref))
    print(abs(e2-e2ref).max())
    print(numpy.allclose(e2,e2ref,atol=1e-6))
