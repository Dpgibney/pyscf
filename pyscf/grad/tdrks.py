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
# Ref:
# J. Chem. Phys. 117, 7433
#


from functools import reduce
import numpy
from pyscf import lib
from pyscf.lib import logger
from pyscf.dft import rks
from pyscf.dft import numint
from pyscf.scf import cphf
from pyscf.grad import rks as rks_grad
from pyscf.grad import tdrhf
from pyscf import __config__


#
# Given Y = 0, TDDFT gradients (XAX+XBY+YBX+YAY)^1 turn to TDA gradients (XAX)^1
#
def grad_elec(td_grad, x_y, singlet=True, atmlst=None,
              max_memory=2000, verbose=logger.INFO):
    '''
    Electronic part of TDA, TDDFT nuclear gradients

    Args:
        td_grad : grad.tdrhf.Gradients or grad.tdrks.Gradients object.

        x_y : a two-element list of numpy arrays
            TDDFT X and Y amplitudes. If Y is set to 0, this function computes
            TDA energy gradients.
    '''
    log = logger.new_logger(td_grad, verbose)
    time0 = logger.process_clock(), logger.perf_counter()

    assert td_grad.base.frozen is None

    mol = td_grad.mol
    mf = td_grad.base._scf
    mo_coeff = mf.mo_coeff
    mo_energy = mf.mo_energy
    mo_occ = mf.mo_occ
    nao, nmo = mo_coeff.shape
    nocc = (mo_occ>0).sum()
    nvir = nmo - nocc
    x, y = x_y
    xpy = (x+y).reshape(nocc,nvir).T
    xmy = (x-y).reshape(nocc,nvir).T
    orbv = mo_coeff[:,nocc:]
    orbo = mo_coeff[:,:nocc]

    dvv = numpy.einsum('ai,bi->ab', xpy, xpy) + numpy.einsum('ai,bi->ab', xmy, xmy)
    doo =-numpy.einsum('ai,aj->ij', xpy, xpy) - numpy.einsum('ai,aj->ij', xmy, xmy)
    dmxpy = reduce(numpy.dot, (orbv, xpy, orbo.T))
    dmxmy = reduce(numpy.dot, (orbv, xmy, orbo.T))
    dmzoo = reduce(numpy.dot, (orbo, doo, orbo.T))
    dmzoo+= reduce(numpy.dot, (orbv, dvv, orbv.T))

    mem_now = lib.current_memory()[0]
    max_memory = max(2000, td_grad.max_memory*.9-mem_now)

    ni = mf._numint
    ni.libxc.test_deriv_order(mf.xc, 3, raise_error=True)
    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, mol.spin)
    with_nlc = _check_nlc(td_grad)
    f1vo, f1oo, vxc1, k1ao = \
            _contract_xc_kernel(td_grad, mf.xc, dmxpy,
                                dmzoo, True, True, singlet, max_memory,
                                nlc_terms=with_nlc)
    # the VV10 responses at the points of the two _vv10_terms below, which the
    # grid response takes (that of rho_P is half their sum)
    nlc_f_t = [] if td_grad.grid_response else None
    if with_nlc:
        # The VV10 response of the difference density (of the total density
        # 2 dmzoo, as f1oo) and the derivatives of the ground-state VV10
        # potential (as vxc1), see _vv10_terms
        f1oo_nlc, vxc1_nlc = _vv10_terms(td_grad, dmzoo[numpy.newaxis]*2, True,
                                         max_memory, nlc_f_t)
        f1oo += f1oo_nlc[0]
        vxc1[1:] += vxc1_nlc
        f1oo_nlc = vxc1_nlc = None

    if ni.libxc.is_hybrid_xc(mf.xc):
        dm = (dmzoo, dmxpy+dmxpy.T, dmxmy-dmxmy.T)
        vj, vk = mf.get_jk(mol, dm, hermi=0)
        vk *= hyb
        if omega != 0:
            vk += mf.get_k(mol, dm, hermi=0, omega=omega) * (alpha-hyb)
        veff0doo = vj[0] * 2 - vk[0] + f1oo[0] + k1ao[0] * 2
        wvo = reduce(numpy.dot, (orbv.T, veff0doo, orbo)) * 2
        if singlet:
            veff = vj[1] * 2 - vk[1] + f1vo[0] * 2
        else:
            veff = f1vo[0] - vk[1]
        veff0mop = reduce(numpy.dot, (mo_coeff.T, veff, mo_coeff))
        wvo -= numpy.einsum('ki,ai->ak', veff0mop[:nocc,:nocc], xpy) * 2
        wvo += numpy.einsum('ac,ai->ci', veff0mop[nocc:,nocc:], xpy) * 2
        veff = -vk[2]
        veff0mom = reduce(numpy.dot, (mo_coeff.T, veff, mo_coeff))
        wvo -= numpy.einsum('ki,ai->ak', veff0mom[:nocc,:nocc], xmy) * 2
        wvo += numpy.einsum('ac,ai->ci', veff0mom[nocc:,nocc:], xmy) * 2
    else:
        vj = mf.get_j(mol, (dmzoo, dmxpy+dmxpy.T), hermi=1)
        veff0doo = vj[0] * 2 + f1oo[0] + k1ao[0] * 2
        wvo = reduce(numpy.dot, (orbv.T, veff0doo, orbo)) * 2
        if singlet:
            veff = vj[1] * 2 + f1vo[0] * 2
        else:
            veff = f1vo[0]
        veff0mop = reduce(numpy.dot, (mo_coeff.T, veff, mo_coeff))
        wvo -= numpy.einsum('ki,ai->ak', veff0mop[:nocc,:nocc], xpy) * 2
        wvo += numpy.einsum('ac,ai->ci', veff0mop[nocc:,nocc:], xpy) * 2
        veff0mom = numpy.zeros((nmo,nmo))

    # set singlet=None, generate function for CPHF type response kernel.
    # The orbital response of the ground state has the VV10 kernel whether or
    # not the excitation energies have it (exclude_nlc).
    vresp = mf.gen_response(singlet=None, hermi=1, with_nlc=True)
    def fvind(x):
        dm = reduce(numpy.dot, (orbv, x.reshape(nvir,nocc)*2, orbo.T))
        v1ao = vresp(dm+dm.T)
        return reduce(numpy.dot, (orbv.T, v1ao, orbo)).ravel()
    z1 = cphf.solve(fvind, mo_energy, mo_occ, wvo,
                    max_cycle=td_grad.cphf_max_cycle,
                    tol=td_grad.cphf_conv_tol, verbose=log)[0]
    z1 = z1.reshape(nvir,nocc)
    time1 = log.timer('Z-vector using CPHF solver', *time0)

    z1ao = reduce(numpy.dot, (orbv, z1, orbo.T))
    veff = vresp(z1ao+z1ao.T)

    im0 = numpy.zeros((nmo,nmo))
    im0[:nocc,:nocc] = reduce(numpy.dot, (orbo.T, veff0doo+veff, orbo))
    im0[:nocc,:nocc]+= numpy.einsum('ak,ai->ki', veff0mop[nocc:,:nocc], xpy)
    im0[:nocc,:nocc]+= numpy.einsum('ak,ai->ki', veff0mom[nocc:,:nocc], xmy)
    im0[nocc:,nocc:] = numpy.einsum('ci,ai->ac', veff0mop[nocc:,:nocc], xpy)
    im0[nocc:,nocc:]+= numpy.einsum('ci,ai->ac', veff0mom[nocc:,:nocc], xmy)
    im0[nocc:,:nocc] = numpy.einsum('ki,ai->ak', veff0mop[:nocc,:nocc], xpy)*2
    im0[nocc:,:nocc]+= numpy.einsum('ki,ai->ak', veff0mom[:nocc,:nocc], xmy)*2

    zeta = lib.direct_sum('i+j->ij', mo_energy, mo_energy) * .5
    zeta[nocc:,:nocc] = mo_energy[:nocc]
    zeta[:nocc,nocc:] = mo_energy[nocc:]
    dm1 = numpy.zeros((nmo,nmo))
    dm1[:nocc,:nocc] = doo
    dm1[nocc:,nocc:] = dvv
    dm1[nocc:,:nocc] = z1
    dm1[:nocc,:nocc] += numpy.eye(nocc)*2 # for ground state
    im0 = reduce(numpy.dot, (mo_coeff, im0+zeta*dm1, mo_coeff.T))

    # Initialize hcore_deriv with the underlying SCF object because some
    # extensions (e.g. QM/MM, solvent) modifies the SCF object only.
    mf_grad = td_grad.base._scf.nuc_grad_method()
    hcore_deriv = mf_grad.hcore_generator(mol)
    s1 = mf_grad.get_ovlp(mol)

    dmz1doo = z1ao + dmzoo
    oo0 = reduce(numpy.dot, (orbo, orbo.T))
    if ni.libxc.is_hybrid_xc(mf.xc):
        dm = (oo0, dmz1doo+dmz1doo.T, dmxpy+dmxpy.T, dmxmy-dmxmy.T)
        vj, vk = td_grad.get_jk(mol, dm)
        vk *= hyb
        if omega != 0:
            vk += td_grad.get_k(mol, dm, omega=omega) * (alpha-hyb)
        vj = vj.reshape(-1,3,nao,nao)
        vk = vk.reshape(-1,3,nao,nao)
        veff1 = -vk
        if singlet:
            veff1 += vj * 2
        else:
            veff1[:2] += vj[:2] * 2
    else:
        vj = td_grad.get_j(mol, (oo0, dmz1doo+dmz1doo.T, dmxpy+dmxpy.T))
        vj = vj.reshape(-1,3,nao,nao)
        veff1 = numpy.zeros((4,3,nao,nao))
        if singlet:
            veff1[:3] = vj * 2
        else:
            veff1[:2] = vj[:2] * 2

    fxcz1 = _contract_xc_kernel(td_grad, mf.xc, z1ao, None,
                                False, False, True, max_memory,
                                nlc_terms=with_nlc)[0]
    if with_nlc:
        # the VV10 response of the orbital response (of the total density
        # z1ao + z1ao^T, as fxcz1)
        fxcz1 += _vv10_terms(td_grad, (z1ao+z1ao.T)[numpy.newaxis], False,
                             max_memory, nlc_f_t)[0][0]

    veff1[0] += vxc1[1:]
    veff1[1] +=(f1oo[1:] + fxcz1[1:] + k1ao[1:]*2)*2 # *2 for dmz1doo+dmz1oo.T
    if singlet:
        veff1[2] += f1vo[1:] * 2
    else:
        veff1[2] += f1vo[1:]
    time1 = log.timer('2e AO integral derivatives', *time1)

    if atmlst is None:
        atmlst = range(mol.natm)
    de_grid = None
    if td_grad.grid_response:
        # bool: None is the triplet here, as in the terms above
        de_grid = _grid_response(td_grad, oo0*2, dmz1doo, dmxpy, bool(singlet),
                                 max_memory)
        if with_nlc:
            # rho_P = rho[2 dmzoo + z1ao + z1ao^T] / 2
            f_t = [(x[0] + y[0]) * .5 for x, y in zip(*nlc_f_t)]
            de_grid += _vv10_grid_response(td_grad, dmz1doo, max_memory, f_t)
        log.timer('grid response', *time1)
    offsetdic = mol.offset_nr_by_atom()
    de = numpy.zeros((len(atmlst),3))
    for k, ia in enumerate(atmlst):
        shl0, shl1, p0, p1 = offsetdic[ia]

        # Ground state gradients
        h1ao = hcore_deriv(ia)
        h1ao[:,p0:p1]   += veff1[0,:,p0:p1]
        h1ao[:,:,p0:p1] += veff1[0,:,p0:p1].transpose(0,2,1)
        # oo0*2 for doubly occupied orbitals
        e1  = numpy.einsum('xpq,pq->x', h1ao, oo0) * 2

        e1 += numpy.einsum('xpq,pq->x', h1ao, dmz1doo)
        e1 -= numpy.einsum('xpq,pq->x', s1[:,p0:p1], im0[p0:p1])
        e1 -= numpy.einsum('xqp,pq->x', s1[:,p0:p1], im0[:,p0:p1])

        e1 += numpy.einsum('xij,ij->x', veff1[1,:,p0:p1], oo0[p0:p1])
        e1 += numpy.einsum('xij,ij->x', veff1[2,:,p0:p1], dmxpy[p0:p1,:]) * 2
        e1 += numpy.einsum('xji,ij->x', veff1[2,:,p0:p1], dmxpy[:,p0:p1]) * 2
        e1 += numpy.einsum('xij,ij->x', veff1[3,:,p0:p1], dmxmy[p0:p1,:]) * 2
        e1 -= numpy.einsum('xji,ij->x', veff1[3,:,p0:p1], dmxmy[:,p0:p1]) * 2

        e1 += td_grad.extra_force(ia, locals())

        de[k] = e1
    if de_grid is not None:
        de += de_grid[list(atmlst)]

    log.timer('TDRKS nuclear gradients', *time0)
    return de


# dmvo, dmoo in AO-representation
# Note spin-trace is applied for fxc, kxc
# The terms of the grids (td_grad.grid_response) are those of _grid_response
# and _vv10_grid_response.
def _contract_xc_kernel(td_grad, xc_code, dmvo, dmoo=None, with_vxc=True,
                        with_kxc=True, singlet=True, max_memory=2000,
                        nlc_terms=False):
    '''The semilocal XC terms on fixed grids; nlc_terms: the caller adds those
    of VV10 (_vv10_terms), otherwise a functional with VV10 raises'''
    mol = td_grad.mol
    mf = td_grad.base._scf
    grids = mf.grids

    ni = mf._numint
    xctype = ni._xc_type(xc_code)

    mo_coeff = mf.mo_coeff
    mo_occ = mf.mo_occ
    nao, nmo = mo_coeff.shape
    shls_slice = (0, mol.nbas)
    ao_loc = mol.ao_loc_nr()

    # dmvo ~ reduce(numpy.dot, (orbv, Xai, orbo.T))
    dmvo = (dmvo + dmvo.T) * .5 # because K_{ia,jb} == K_{ia,bj}

    f1vo = numpy.zeros((4,nao,nao))  # 0th-order, d/dx, d/dy, d/dz
    deriv = 2
    if dmoo is not None:
        f1oo = numpy.zeros((4,nao,nao))
    else:
        f1oo = None
    if with_vxc:
        v1ao = numpy.zeros((4,nao,nao))
    else:
        v1ao = None
    if with_kxc:
        k1ao = numpy.zeros((4,nao,nao))
        deriv = 3
    else:
        k1ao = None

    if xctype == 'HF':
        return f1vo, f1oo, v1ao, k1ao
    elif xctype == 'LDA':
        fmat_, ao_deriv = _lda_eval_mat_, 1
    elif xctype == 'GGA':
        fmat_, ao_deriv = _gga_eval_mat_, 2
    elif xctype == 'MGGA':
        fmat_, ao_deriv = _mgga_eval_mat_, 2
        if not getattr(td_grad, 'grid_response', False):
            logger.warn(td_grad, 'TDRKS-MGGA Gradients may be inaccurate due to grids response '
                        '(grid_response = True adds it)')
    else:
        raise NotImplementedError(f'td-rks for functional {xc_code}')

    if mf.do_nlc() and not nlc_terms:
        raise NotImplementedError('The VV10 (NLC) terms of these gradients are not implemented')

    if singlet:
        for ao, mask, weight, coords \
                in ni.block_loop(mol, grids, nao, ao_deriv, max_memory):
            if xctype == 'LDA':
                ao0 = ao[0]
            else:
                ao0 = ao
            rho = ni.eval_rho2(mol, ao0, mo_coeff, mo_occ, mask, xctype, with_lapl=False)
            vxc, fxc, kxc = ni.eval_xc_eff(xc_code, rho, deriv, xctype=xctype)[1:]

            rho1 = ni.eval_rho(mol, ao0, dmvo, mask, xctype, hermi=1,
                               with_lapl=False) * 2  # *2 for alpha + beta
            if xctype == 'LDA':
                rho1 = rho1[numpy.newaxis]
            wv = numpy.einsum('yg,xyg,g->xg', rho1, fxc, weight)
            fmat_(mol, f1vo, ao, wv, mask, shls_slice, ao_loc)

            if dmoo is not None:
                rho2 = ni.eval_rho(mol, ao0, dmoo, mask, xctype, hermi=1, with_lapl=False) * 2
                if xctype == 'LDA':
                    rho2 = rho2[numpy.newaxis]
                wv = numpy.einsum('yg,xyg,g->xg', rho2, fxc, weight)
                fmat_(mol, f1oo, ao, wv, mask, shls_slice, ao_loc)
            if with_vxc:
                fmat_(mol, v1ao, ao, vxc * weight, mask, shls_slice, ao_loc)
            if with_kxc:
                wv = numpy.einsum('yg,zg,xyzg,g->xg', rho1, rho1, kxc, weight)
                fmat_(mol, k1ao, ao, wv, mask, shls_slice, ao_loc)
    else:
        for ao, mask, weight, coords \
                in ni.block_loop(mol, grids, nao, ao_deriv, max_memory):
            if xctype == 'LDA':
                ao0 = ao[0]
            else:
                ao0 = ao
            rho = ni.eval_rho2(mol, ao0, mo_coeff, mo_occ, mask, xctype, with_lapl=False)
            rho *= .5
            rho = numpy.repeat(rho[numpy.newaxis], 2, axis=0)
            vxc, fxc, kxc = ni.eval_xc_eff(xc_code, rho, deriv, xctype=xctype)[1:]
            # fxc_t couples triplet excitation amplitudes
            # 1/2 int (tia - tIA) fxc (tjb - tJB) = tia fxc_t tjb
            fxc_t = fxc[:,:,0] - fxc[:,:,1]
            fxc_t = fxc_t[0] - fxc_t[1]

            rho1 = ni.eval_rho(mol, ao0, dmvo, mask, xctype, hermi=1, with_lapl=False)
            if xctype == 'LDA':
                rho1 = rho1[numpy.newaxis]
            wv = numpy.einsum('yg,xyg,g->xg', rho1, fxc_t, weight)
            fmat_(mol, f1vo, ao, wv, mask, shls_slice, ao_loc)

            if dmoo is not None:
                # fxc_s == 2 * fxc of spin restricted xc kernel
                # provides f1oo to couple the interaction between first order MO
                # and density response of tddft amplitudes, which is described by dmoo
                fxc_s = fxc[0,:,0] + fxc[0,:,1]
                rho2 = ni.eval_rho(mol, ao0, dmoo, mask, xctype, hermi=1, with_lapl=False)
                if xctype == 'LDA':
                    rho2 = rho2[numpy.newaxis]
                wv = numpy.einsum('yg,xyg,g->xg', rho2, fxc_s, weight)
                fmat_(mol, f1oo, ao, wv, mask, shls_slice, ao_loc)
            if with_vxc:
                vxc = vxc[0]
                fmat_(mol, v1ao, ao, vxc * weight, mask, shls_slice, ao_loc)
            if with_kxc:
                # kxc in terms of the triplet coupling
                # 1/2 int (tia - tIA) kxc (tjb - tJB) = tia kxc_t tjb
                kxc = kxc[0,:,0] - kxc[0,:,1]
                kxc = kxc[:,:,0] - kxc[:,:,1]
                wv = numpy.einsum('yg,zg,xyzg,g->xg', rho1, rho1, kxc, weight)
                fmat_(mol, k1ao, ao, wv, mask, shls_slice, ao_loc)

    f1vo[1:] *= -1
    if f1oo is not None: f1oo[1:] *= -1
    if v1ao is not None: v1ao[1:] *= -1
    if k1ao is not None: k1ao[1:] *= -1
    return f1vo, f1oo, v1ao, k1ao

def _check_nlc(td_grad):
    '''Whether the gradients take the VV10 terms of _vv10_terms. Raises where the
    excitation energies have the VV10 kernel (exclude_nlc = False): the terms of
    that kernel (its derivatives) are not implemented.'''
    if not td_grad.base._scf.do_nlc():
        return False
    if not td_grad.base.exclude_nlc:
        raise NotImplementedError(
            'TDDFT gradients with the VV10 kernel in the excitation energies '
            '(exclude_nlc = False) are not implemented. With exclude_nlc = True '
            '(the default), the gradients include the VV10 terms of the '
            'ground-state Fock matrix.')
    return True

def _vv10_terms(td_grad, dms, with_vxc=False, max_memory=2000, f_t_kept=None):
    '''The VV10 terms of the gradients of excitation energies whose kernel leaves
    VV10 out (exclude_nlc). The orbital energies still come from the ground-state
    Fock matrix with the VV10 potential, so the orbital response (the Z-vector,
    its right-hand side, the energy-weighted density) and the derivative of that
    Fock matrix, contracted with the relaxed density, have VV10 terms; the VV10
    kernel's own derivative does not enter. On mf.nlcgrids, in the form of
    _contract_xc_kernel's f1oo and v1ao:

    Returns (f, vxc1): f[k,0] the VV10 response matrix of the total density
    change dms[k] (symmetric) and f[k,1:] its AO derivatives, with the minus sign
    of the nuclear derivatives; with_vxc, vxc1 [3,nao,nao] the AO derivatives of
    the ground-state VV10 potential (grad.rks.get_nlc_vxc), otherwise None.
    f_t_kept: a list to which the responses at the points of the mask,
    (f_rho_t, f_gamma_t) [nset,ngrids] (_VV10HessData.f_t), are appended.
    '''
    from pyscf.hessian import rks as rks_hess
    mol = td_grad.mol
    mf = td_grad.base._scf
    ni = mf._numint
    nao = mol.nao
    grids = mf.nlcgrids
    if grids.coords is None:
        grids.build(with_non0tab=True)
    dm0 = numpy.asarray(mf.make_rdm1())
    if dm0.ndim == 3:  # the total density of UKS
        dm0 = dm0[0] + dm0[1]
    vxc1 = None
    if with_vxc:
        if ni.libxc.is_nlc(mf.xc):
            xc = mf.xc
        else:
            xc = mf.nlc
        vxc1 = rks_grad.get_nlc_vxc(ni, mol, grids, xc, dm0, max_memory=max_memory)[1]

    # The response potentials of the dms, as hessian.rks.get_vnlc_resp1, on all
    # points, then their matrices and the AO derivatives of these
    dms = numpy.asarray(dms, dtype=numpy.double).reshape(-1,nao,nao)
    nset = len(dms)
    vv = rks_hess._vv10_hess_data(mf, mol, dm0, max_memory, grids)
    mask = vv.mask
    fused = numint._fused_xc(ni, mol, grids, nao, 'GGA', max_memory, (dms,),
                             radial_cache=False)
    rho1 = rks_hess._vv10_rho(ni, mol, grids, dms, 1, max_memory, fused)
    rho_t = rho1[:,0,mask]
    nabla_rho_t = rho1[:,1:4,mask]
    rho1 = None
    # The factor of 2 before the gamma_j^t term in equation (22)
    gamma_t = 2 * numpy.einsum('ig,tig->tg', vv.nabla_rho, nabla_rho_t)
    f_rho_t, f_gamma_t = vv.f_t(rho_t, gamma_t)
    if f_t_kept is not None:
        f_t_kept.append((f_rho_t, f_gamma_t))
    rho_t = gamma_t = None
    wv = numpy.zeros((nset, 4, vv.ngrids_full))
    wv[:,0,mask] = f_rho_t * vv.weights
    wv[:,1:4,mask] = (vv.nabla_rho * f_gamma_t[:,numpy.newaxis]
                      + nabla_rho_t * vv.f_gamma) * (2 * vv.weights)
    f_rho_t = f_gamma_t = nabla_rho_t = None
    v = numpy.zeros((nset, nao, nao))
    # (halves wv[:,0], as the AO derivatives below take it)
    rks_hess._vv10_vmat_(ni, mol, grids, wv, v, max_memory, fused)
    g = numpy.zeros((nset, 3, nao, nao))
    rks_hess._vv10_dot_terms(ni, mol, grids, wv, 'grad', g, max_memory, fused)
    f = numpy.empty((nset, 4, nao, nao))
    f[:,0] = v + v.transpose(0,2,1)
    # - sign because nabla_X = -nabla_x
    f[:,1:] = -g
    return f, vxc1

# The grid response (td_grad.grid_response). The XC terms of the gradients
# above are the derivatives, on fixed grids, of a sum over the points
# sum_g w_g G(r_g): with the relaxed difference density rho_P (total, of
# dmz1doo) and the transition density of X+Y,
#
#   RKS singlet: G = e_xc[rho0] + v_xc rho_P + rho_T f_xc rho_T, rho_T = 2 rho[dmxpy]
#   RKS triplet: G = e_xc[rho0] + v_xc rho_P + rho_T f_t rho_T, rho_T = rho[dmxpy]
#   UKS:         G = e_xc[rho0] + sum_s v_s rho_P,s + sum_st rho_T,s f_st rho_T,t
#
# (products over the components of the densities that the functional takes:
# rho, nabla rho, tau; f_t the triplet kernel of _contract_xc_kernel; rho_P,s =
# rho[dmz1doo_s] / 2 for UKS), and the VV10 terms those of the ground-state VV10
# energy and of int v_nlc[rho0] rho_P (exclude_nlc). The points of an atom's grid
# move with it and the Becke weights depend on all atom positions, which adds
# sum_g dw_g/dR_A G(r_g) and, for the points of atom A, sum_g w_g nabla G(r_g).

def _rho_motion(mol, ao, dm, mask, xctype, shls_slice, ao_loc):
    '''rho [ncomp,ng] of the symmetric dm on the points of ao (AO values to second
    derivatives for GGA and MGGA, first for LDA), and its derivatives with respect
    to the position of the points, drho [3,ncomp,ng]'''
    from pyscf.hessian.rks import _D2
    dot = numint._contract_rho
    c0 = numint._dot_ao_dm(mol, ao[0], dm, mask, shls_slice, ao_loc)
    if xctype == 'LDA':
        rho = dot(ao[0], c0)[numpy.newaxis]
        drho = numpy.array([dot(ao[1+d], c0) for d in range(3)])[:,numpy.newaxis] * 2
        return rho, drho
    ncomp = 5 if xctype == 'MGGA' else 4
    ng = ao.shape[1]
    c = [c0] + [numint._dot_ao_dm(mol, ao[1+x], dm, mask, shls_slice, ao_loc)
                for x in range(3)]
    rho = numpy.empty((ncomp,ng))
    drho = numpy.empty((3,ncomp,ng))
    rho[0] = dot(ao[0], c0)
    for x in range(3):
        rho[1+x] = dot(ao[1+x], c0) * 2
    drho[:,0] = rho[1:4]
    for d in range(3):
        for x in range(3):
            drho[d,1+x] = (dot(ao[_D2[d][x]], c0) + dot(ao[1+d], c[1+x])) * 2
    if xctype == 'MGGA':
        rho[4] = sum(dot(ao[1+x], c[1+x]) for x in range(3)) * .5
        for d in range(3):
            drho[d,4] = sum(dot(ao[_D2[d][x]], c[1+x]) for x in range(3))
    return rho, drho

def _add_point_motion_(de, own, wdG):
    '''de[A] += the sum of wdG [3,ng] over the points of atom A (own: the atoms of
    the points, -1 for padding)'''
    sel = own >= 0
    for x in range(3):
        de[:,x] += numpy.bincount(own[sel], weights=wdG[x,sel], minlength=len(de))
    return de

def _grid_response(td_grad, dm0, dmP, dmT, singlet=True, max_memory=2000):
    '''The grid response of the semilocal XC terms of the gradients, [natm,3]
    (see the comment above). dm0, dmP, dmT: for RKS (singlet True or False) the
    density matrix of the ground state, the relaxed difference density matrix
    (both total) and the transition density matrix of X+Y (dmxpy); for UKS
    (singlet None) those of each spin, [2,nao,nao], dmP[s] = dmz1doo_s / 2.'''
    from pyscf.hessian import rks as rks_hess
    mol = td_grad.mol
    mf = td_grad.base._scf
    grids = mf.grids
    if grids.coords is None:
        grids.build(with_non0tab=True)
    if getattr(grids, 'atm_idx', None) is None:
        raise RuntimeError('grid_response needs the atoms of the grid points '
                           '(grids.atm_idx, from grids.build())')
    ni = mf._numint
    xc_code = mf.xc
    xctype = ni._xc_type(xc_code)
    natm = mol.natm
    nao = mol.nao
    de = numpy.zeros((natm,3))
    if xctype not in ('LDA', 'GGA', 'MGGA'):
        return de
    shls_slice = (0, mol.nbas)
    ao_loc = mol.ao_loc_nr()
    ao_deriv = 1 if xctype == 'LDA' else 2
    ncomp = {'LDA': 1, 'GGA': 4, 'MGGA': 5}[xctype]
    table = rks_hess._becke_radii_table(mol, grids)

    def sym(dm):
        dm = numpy.asarray(dm)
        return (dm + dm.swapaxes(-1,-2)) * .5
    dm0, dmP, dmT = sym(dm0), sym(dmP), sym(dmT)
    restricted = singlet is not None
    if restricted:
        dms = (dm0, dmP, dmT)
    else:
        dms = (dm0[0], dm0[1], dmP[0], dmP[1], dmT[0], dmT[1])
    # the AO values to ao_deriv, the products of four AO components with one
    # density matrix, and for each point the densities, the XC derivatives
    # (kxc for UKS) and the weight derivatives
    max_memory = rks_hess._xc_block_memory(
        mf, max_memory, ao_deriv,
        4*nao + 64*ncomp**3 + 8*len(dms)*ncomp + 3*natm + 64)
    p1 = 0
    for ao, mask, weight, coords \
            in ni.block_loop(mol, grids, nao, ao_deriv, max_memory):
        p0, p1 = p1, p1 + weight.size
        rho, drho = zip(*[_rho_motion(mol, ao, dm, mask, xctype, shls_slice, ao_loc)
                          for dm in dms])
        if singlet:
            # the functional of the total density
            rho0, rhoP, rhoT = rho
            drho0, drhoP, drhoT = drho
            rhoT = rhoT * 2  # *2 for alpha + beta
            drhoT = drhoT * 2
            exc, vxc, fxc, kxc = ni.eval_xc_eff(
                xc_code, rho0[0] if xctype == 'LDA' else rho0, 3, xctype=xctype)[:4]
            fT = numpy.einsum('xyg,yg->xg', fxc, rhoT)
            G = (exc * rho0[0] + numpy.einsum('xg,xg->g', vxc, rhoP)
                 + numpy.einsum('xg,xg->g', fT, rhoT))
            u0 = (vxc + numpy.einsum('xyg,yg->xg', fxc, rhoP)
                  + numpy.einsum('xyzg,yg,zg->xg', kxc, rhoT, rhoT))
            dG = (numpy.einsum('xg,dxg->dg', u0, drho0)
                  + numpy.einsum('xg,dxg->dg', vxc, drhoP)
                  + numpy.einsum('xg,dxg->dg', fT, drhoT) * 2)
        else:
            if restricted:
                # RKS triplet: the spin densities of rho0 / 2, rho_P / 2 and
                # the transition densities t, -t
                r0, rP, rT = rho
                d0, dP, dT = drho
                rho0 = numpy.array((r0, r0)) * .5
                rhoP = numpy.array((rP, rP)) * .5
                rhoT = numpy.array((rT, -rT))
                drho0 = numpy.array((d0, d0)) * .5
                drhoP = numpy.array((dP, dP)) * .5
                drhoT = numpy.array((dT, -dT))
            else:
                rho0, rhoP, rhoT = [numpy.array(rho[i:i+2]) for i in (0, 2, 4)]
                drho0, drhoP, drhoT = [numpy.array(drho[i:i+2]) for i in (0, 2, 4)]
            exc, vxc, fxc, kxc = ni.eval_xc_eff(
                xc_code, rho0[:,0] if xctype == 'LDA' else rho0, 3, xctype=xctype,
                spin=1)[:4]
            vxc = vxc.reshape(2,ncomp,-1)
            fxc = fxc.reshape(2,ncomp,2,ncomp,-1)
            kxc = kxc.reshape(2,ncomp,2,ncomp,2,ncomp,-1)
            fT = numpy.einsum('axbyg,byg->axg', fxc, rhoT)
            G = (exc * (rho0[0,0] + rho0[1,0]) + numpy.einsum('axg,axg->g', vxc, rhoP)
                 + numpy.einsum('axg,axg->g', fT, rhoT))
            u0 = (vxc + numpy.einsum('axbyg,byg->axg', fxc, rhoP)
                  + numpy.einsum('axbyczg,byg,czg->axg', kxc, rhoT, rhoT))
            dG = (numpy.einsum('axg,adxg->dg', u0, drho0)
                  + numpy.einsum('axg,adxg->dg', vxc, drhoP)
                  + numpy.einsum('axg,adxg->dg', fT, drhoT) * 2)
        rho = drho = rho0 = rhoP = rhoT = drho0 = drhoP = drhoT = None
        exc = vxc = fxc = kxc = fT = u0 = None

        # the weights, and the motion of the points
        dw = rks_hess._becke_weight_derivs(mol, grids, p0, p1, None, True, table)[0]
        de += dw.reshape(natm*3,-1).dot(G).reshape(natm,3)
        _add_point_motion_(de, grids.atm_idx[p0:p1], dG * weight)
        dw = G = dG = None
    return de

def _vv10_f_t_source(vv, rho_t, gamma_t):
    '''S_i = sum_j w_j d(rho_i rho_j Phi_ij)/dq_j q_t,j on the points of vv
    (hessian.rks._VV10HessData) for the trial density q_t = (rho_t, gamma_t):
    the change of the pair sums of point i with the density at the other point
    of each pair alone, rho_i times the response of vv.f_t with the derivatives
    at the other point alone (VXC_vv10nlc_hessian_eval_f_t_source, each pair
    once).'''
    import ctypes
    from pyscf.dft.numint import libdft
    w_rho = vv.weights * vv.rho
    a = numpy.ascontiguousarray(vv.weights * rho_t)
    b = numpy.ascontiguousarray(w_rho * (vv.domega_drho * rho_t + vv.domega_dgamma * gamma_t))
    c = numpy.ascontiguousarray(w_rho * vv.dkappa_drho * rho_t)
    F = numpy.empty(vv.ngrids)
    with vv._kernel_progress('VV10 pair kernel, grid response'):
        libdft.VXC_vv10nlc_hessian_eval_f_t_source(
            F.ctypes.data_as(ctypes.c_void_p),
            *[numpy.ascontiguousarray(x).ctypes.data_as(ctypes.c_void_p)
              for x in (vv.coords, vv.omega, vv.kappa)],
            a.ctypes.data_as(ctypes.c_void_p), b.ctypes.data_as(ctypes.c_void_p),
            c.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(vv.ngrids))
    return vv.rho * F

def _vv10_grid_response(td_grad, dmP, max_memory=2000, f_t=None):
    '''The grid response of the VV10 terms of the gradients (exclude_nlc), [natm,3]:
    of the ground-state VV10 energy and of int v_nlc[rho0] rho_P, rho_P the
    relaxed difference density (total) of dmP, on mf.nlcgrids. With the pair sums
    E_g, U_g, W_g of hessian.rks._VV10HessData, q = (rho, gamma) at each point, the
    potential f = (f_rho, f_gamma) and q_P = (rho_P, 2 nabla rho . nabla rho_P),

        E_nlc = sum_g w_g rho_g (beta + E_g / 2),    L = sum_g w_g f_g . q_P,g

    and the terms of the points, which move with their atoms, and of the weights:

        weights:   sum_g dw_g [rho_g (beta + E_g) + f_g . q_P,g + S_g]
        densities at the moving points: sum_g w_g [(f_g + f_t,g) . nabla q_g
                                                   + f_g . nabla q_P,g]
        distances of the pairs: sum_g w_g [(rho_g / 2 + rho_P,g) dE_g
                                           + rho_g (dkappa_g dU_g + domega_g dW_g)]

    f_t: the response of f to q_P (the VV10 kernel), given as (f_rho_t, f_gamma_t)
    on the points of the mask when the caller has it (grad_elec, from
    _vv10_terms), otherwise from _VV10HessData.f_t; S_g: the change of the pair
    sums with q_P at the other point of each pair (_vv10_f_t_source); dkappa,
    domega: the changes of kappa and omega with q_P; dE, dU, dW: those of the pair
    sums with the motion of the points (_VV10HessData.grid_response_pair).'''
    from pyscf.hessian import rks as rks_hess
    mol = td_grad.mol
    mf = td_grad.base._scf
    ni = mf._numint
    natm = mol.natm
    nao = mol.nao
    grids = mf.nlcgrids
    if grids.coords is None:
        grids.build(with_non0tab=True)
    if getattr(grids, 'atm_idx', None) is None:
        raise RuntimeError('grid_response needs the atoms of the grid points '
                           '(nlcgrids.atm_idx, from nlcgrids.build())')
    dm0 = numpy.asarray(mf.make_rdm1())
    if dm0.ndim == 3:  # the total density of UKS
        dm0 = dm0[0] + dm0[1]
    dmP = numpy.asarray(dmP)
    dmP = (dmP + dmP.T) * .5
    vv = rks_hess._vv10_hess_data(mf, mol, dm0, max_memory, grids)
    mask = vv.mask
    ngrids = vv.ngrids
    shls_slice = (0, mol.nbas)
    ao_loc = mol.ao_loc_nr()

    # rho_P, nabla rho_P and the derivatives of q and q_P with respect to the
    # points, on the points of the mask
    rhoP = numpy.empty((4,ngrids))
    drho0 = numpy.empty((3,4,ngrids))
    drhoP = numpy.empty((3,4,ngrids))
    blk_memory = rks_hess._xc_block_memory(mf, max_memory, 2, 4*nao + 64)
    p1 = q1 = 0
    for ao, mask_ao, weight, coords \
            in ni.block_loop(mol, grids, nao, 2, blk_memory):
        p0, p1 = p1, p1 + weight.size
        sel = mask[p0:p1]
        q0, q1 = q1, q1 + numpy.count_nonzero(sel)
        if q1 == q0:
            continue
        d0 = _rho_motion(mol, ao, dm0, mask_ao, 'GGA', shls_slice, ao_loc)[1]
        rP, dP = _rho_motion(mol, ao, dmP, mask_ao, 'GGA', shls_slice, ao_loc)
        drho0[:,:,q0:q1] = d0[:,:,sel]
        rhoP[:,q0:q1] = rP[:,sel]
        drhoP[:,:,q0:q1] = dP[:,:,sel]
        d0 = rP = dP = None
    rho = vv.rho
    nabla_rho = vv.nabla_rho
    w = vv.weights
    gammaP = 2 * numpy.einsum('xg,xg->g', nabla_rho, rhoP[1:4])
    dgamma0 = 2 * numpy.einsum('dxg,xg->dg', drho0[:,1:4], nabla_rho)
    dgammaP = 2 * (numpy.einsum('dxg,xg->dg', drho0[:,1:4], rhoP[1:4])
                   + numpy.einsum('dxg,xg->dg', drhoP[:,1:4], nabla_rho))
    if f_t is None:
        f_t = [x[0] for x in vv.f_t(rhoP[0][numpy.newaxis], gammaP[numpy.newaxis])]
    f_rho_t, f_gamma_t = f_t
    S = _vv10_f_t_source(vv, rhoP[0], gammaP)
    f_rho = vv.f_rho
    f_gamma = vv.f_gamma

    de = numpy.zeros((natm,3))
    # the weights
    Gw = vv.full(rho * (vv.beta + vv.E) + f_rho * rhoP[0] + f_gamma * gammaP + S)
    table = rks_hess._becke_radii_table(mol, grids)
    blksize = max(1000, int(max_memory*.1e6 / (8*natm*3)))
    for p0, p1 in lib.prange(0, vv.ngrids_full, blksize):
        dw = rks_hess._becke_weight_derivs(mol, grids, p0, p1, None, True, table)[0]
        de += dw.reshape(natm*3,-1).dot(Gw[p0:p1]).reshape(natm,3)
        dw = None
    Gw = None
    # the densities at the moving points
    dq = ((f_rho + f_rho_t) * drho0[:,0] + (f_gamma + f_gamma_t) * dgamma0
          + f_rho * drhoP[:,0] + f_gamma * dgammaP)
    _add_point_motion_(de, vv.atm_idx, dq * w)
    dq = drho0 = drhoP = dgamma0 = dgammaP = None
    # the distances of the pairs
    E, U, W = vv.grid_response_pair(natm)
    de += E.dot(w * (rho * .5 + rhoP[0])).reshape(natm,3)
    de += U.dot(w * rho * vv.dkappa_drho * rhoP[0]).reshape(natm,3)
    de += W.dot(w * rho * (vv.domega_drho * rhoP[0]
                           + vv.domega_dgamma * gammaP)).reshape(natm,3)
    return de

def _lda_eval_mat_(mol, vmat, ao, wv, mask, shls_slice, ao_loc):
    aow = numint._scale_ao(ao[0], wv[0])
    for k in range(4):
        vmat[k] += numint._dot_ao_ao(mol, ao[k], aow, mask, shls_slice, ao_loc)
    return vmat

def _gga_eval_mat_(mol, vmat, ao, wv, mask, shls_slice, ao_loc):
    wv[0] *= .5  # *.5 because vmat + vmat.T at the end
    aow = numint._scale_ao(ao[:4], wv[:4])
    tmp = numint._dot_ao_ao(mol, ao[0], aow, mask, shls_slice, ao_loc)
    vmat[0] += tmp + tmp.T
    rks_grad._gga_grad_sum_(vmat[1:], mol, ao, wv, mask, ao_loc)
    return vmat

def _mgga_eval_mat_(mol, vmat, ao, wv, mask, shls_slice, ao_loc):
    wv[0] *= .5  # *.5 because vmat + vmat.T at the end
    wv[4] *= .5  # *.5 for 1/2 in tau
    aow = numint._scale_ao(ao[:4], wv[:4])
    tmp = numint._dot_ao_ao(mol, ao[0], aow, mask, shls_slice, ao_loc)
    vmat[0] += tmp + tmp.T
    vmat[0] += numint._tau_dot(mol, ao, ao, wv[4], mask, shls_slice, ao_loc)
    rks_grad._gga_grad_sum_(vmat[1:], mol, ao, wv[:4], mask, ao_loc)
    rks_grad._tau_grad_dot_(vmat[1:], mol, ao, wv[4], mask, ao_loc, True)
    return vmat


class Gradients(tdrhf.Gradients):
    '''TDDFT (TDA) nuclear gradients. grid_response = True adds the response of the
    XC (and VV10) grids: their points move with the atoms and their weights depend
    on the atom positions (see _grid_response); without it, the gradients are those
    of fixed grids.'''

    grid_response = getattr(__config__, 'grad_tdrks_Gradients_grid_response', False)

    _keys = {'grid_response'}

    def dump_flags(self, verbose=None):
        tdrhf.Gradients.dump_flags(self, verbose)
        logger.info(self, 'grid_response = %s', self.grid_response)
        return self

    @lib.with_doc(grad_elec.__doc__)
    def grad_elec(self, xy, singlet, atmlst=None):
        return grad_elec(self, xy, singlet, atmlst, self.max_memory, self.verbose)

Grad = Gradients
