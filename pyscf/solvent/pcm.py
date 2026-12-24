#!/usr/bin/env python
# Copyright 2014-2023 The PySCF Developers. All Rights Reserved.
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
# Author: Xiaojie Wu <wxj6000@gmail.com>
#

'''
PCM family solvent models
'''

import ctypes
import contextlib
import numpy
import scipy
import scipy.linalg
from pyscf import lib
from pyscf import __config__
from pyscf.lib import logger
from pyscf import gto
from pyscf.dft import gen_grid
from pyscf.data import radii
from pyscf.solvent import ddcosmo
from pyscf.solvent import _attach_solvent
from pyscf.solvent import _solvent_data
from scipy.special import erf

def _as_solvent_obj(solvent_obj, mol):
    '''Allows the solvent model to be specified by the name of the solvent,
    e.g. mf.PCM('toluene')
    '''
    if isinstance(solvent_obj, str):
        solvent_obj = PCM(mol, solvent_obj)
    return solvent_obj

@lib.with_doc(_attach_solvent._for_scf.__doc__)
def pcm_for_scf(mf, solvent_obj=None, dm=None):
    solvent_obj = _as_solvent_obj(solvent_obj, mf.mol)
    if solvent_obj is None:
        solvent_obj = PCM(mf.mol)
    return _attach_solvent._for_scf(mf, solvent_obj, dm)

@lib.with_doc(_attach_solvent._for_casscf.__doc__)
def pcm_for_casscf(mc, solvent_obj=None, dm=None):
    solvent_obj = _as_solvent_obj(solvent_obj, mc.mol)
    if solvent_obj is None:
        if isinstance(getattr(mc._scf, 'with_solvent', None), PCM):
            solvent_obj = mc._scf.with_solvent
        else:
            solvent_obj = PCM(mc.mol)
    return _attach_solvent._for_casscf(mc, solvent_obj, dm)

@lib.with_doc(_attach_solvent._for_casci.__doc__)
def pcm_for_casci(mc, solvent_obj=None, dm=None):
    solvent_obj = _as_solvent_obj(solvent_obj, mc.mol)
    if solvent_obj is None:
        if isinstance(getattr(mc._scf, 'with_solvent', None), PCM):
            solvent_obj = mc._scf.with_solvent
        else:
            solvent_obj = PCM(mc.mol)
    return _attach_solvent._for_casci(mc, solvent_obj, dm)

@lib.with_doc(_attach_solvent._for_post_scf.__doc__)
def pcm_for_post_scf(method, solvent_obj=None, dm=None):
    solvent_obj = _as_solvent_obj(solvent_obj, method.mol)
    if solvent_obj is None:
        if isinstance(getattr(method._scf, 'with_solvent', None), PCM):
            solvent_obj = method._scf.with_solvent
        else:
            solvent_obj = PCM(method.mol)
    return _attach_solvent._for_post_scf(method, solvent_obj, dm)

pcm_for_tdscf = _attach_solvent._for_tdscf


# Inject PCM to other methods
from pyscf import scf
from pyscf import mcscf
from pyscf import mp, ci, cc
from pyscf import tdscf
scf.hf.SCF.PCM    = scf.hf.SCF.PCM    = pcm_for_scf
mp.mp2.MP2.PCM    = mp.mp2.MP2.PCM    = pcm_for_post_scf
ci.cisd.CISD.PCM  = ci.cisd.CISD.PCM  = pcm_for_post_scf
cc.ccsd.CCSD.PCM  = cc.ccsd.CCSD.PCM  = pcm_for_post_scf
tdscf.rhf.TDBase.PCM = tdscf.rhf.TDBase.PCM = pcm_for_tdscf
mcscf.casci.CASCI.PCM = mcscf.casci.CASCI.PCM = pcm_for_casci
mcscf.mc1step.CASSCF.PCM = mcscf.mc1step.CASSCF.PCM = pcm_for_casscf

# TABLE II,  J. Chem. Phys. 122, 194110 (2005)
XI = {
    6: 4.84566077868,
    14: 4.86458714334,
    26: 4.85478226219,
    38: 4.90105812685,
    50: 4.89250673295,
    86: 4.89741372580,
    110: 4.90101060987,
    146: 4.89825187392,
    170: 4.90685517725,
    194: 4.90337644248,
    302: 4.90498088169,
    350: 4.86879474832,
    434: 4.90567349080,
    590: 4.90624071359,
    770: 4.90656435779,
    974: 4.90685167998,
    1202: 4.90704098216,
    1454: 4.90721023869,
    1730: 4.90733270691,
    2030: 4.90744499142,
    2354: 4.90753082825,
    2702: 4.90760972766,
    3074: 4.90767282394,
    3470: 4.90773141371,
    3890: 4.90777965981,
    4334: 4.90782469526,
    4802: 4.90749125553,
    5294: 4.90762073452,
    5810: 4.90792902522,
}

modified_Bondi = radii.VDW.copy()
modified_Bondi[1] = 1.1/radii.BOHR      # modified version
PI = numpy.pi

def switch_h(x):
    '''
    switching function (eq. 3.19)
    J. Chem. Phys. 133, 244111 (2010)
    notice the typo in the paper
    '''
    y = x**3 * (10.0 - 15.0*x + 6.0*x**2)
    y[x<0] = 0.0
    y[x>1] = 1.0
    return y

def gen_surface(mol, ng=302, rad=modified_Bondi, surface_discretization_method="SWIG"):
    '''J. Phys. Chem. A 1999, 103, 11060-11079'''
    unit_sphere = gen_grid.MakeAngularGrid(ng)
    atom_coords = mol.atom_coords(unit='B')
    N_J = ng * numpy.ones(mol.natm)
    from pyscf.data.elements import charge as charge_of_element
    element_index = [charge_of_element(e) for e in mol.elements]
    R_J = numpy.asarray([rad[chg] for chg in element_index])
    if surface_discretization_method.upper() == "SWIG":
        R_sw_J = R_J * (14.0 / N_J)**0.5
        alpha_J = 1.0/2.0 + R_J/R_sw_J - ((R_J/R_sw_J)**2 - 1.0/28)**0.5
        R_in_J = R_J - alpha_J * R_sw_J

    grid_coords = []
    weights = []
    charge_exp = []
    switch_fun = []
    R_vdw = []
    norm_vec = []
    area = []
    gslice_by_atom = []
    p0 = p1 = 0
    for ia in range(mol.natm):
        r_vdw = R_J[ia]

        atom_grid = r_vdw * unit_sphere[:,:3] + atom_coords[ia,:]
        riJ = scipy.spatial.distance.cdist(atom_grid[:,:3], atom_coords)

        w = unit_sphere[:,3] * 4.0 * PI
        xi = XI[ng] / (r_vdw * w**0.5)

        if surface_discretization_method.upper() == "SWIG":
            diJ = (riJ - R_in_J) / R_sw_J
            diJ[:,ia] = 1.0
            diJ[diJ < 1e-8] = 0.0
            fiJ = switch_h(diJ)
        elif surface_discretization_method.upper() == "ISWIG":
            fiJ = 1 - 0.5 * (erf(xi[:, None] * (R_J[None, :] - riJ)) + erf(xi[:, None] * (R_J[None, :] + riJ)))
            fiJ[:,ia] = 1.0
            fiJ[fiJ < 1e-8] = 0
        else:
            raise NotImplementedError(f"surface_discretization_method = {surface_discretization_method} not recognized")

        swf = numpy.prod(fiJ, axis=1)

        idx = w*swf > 1e-16

        p0, p1 = p1, p1+sum(idx)
        gslice_by_atom.append([p0,p1])
        grid_coords.append(atom_grid[idx,:3])
        weights.append(w[idx])
        switch_fun.append(swf[idx])
        norm_vec.append(unit_sphere[idx,:3])
        charge_exp.append(xi[idx])
        R_vdw.append(numpy.ones(sum(idx)) * r_vdw)
        area.append(w[idx]*r_vdw**2*swf[idx])

    grid_coords = numpy.vstack(grid_coords)
    norm_vec = numpy.vstack(norm_vec)
    weights = numpy.concatenate(weights)
    charge_exp = numpy.concatenate(charge_exp)
    switch_fun = numpy.concatenate(switch_fun)
    area = numpy.concatenate(area)
    R_vdw = numpy.concatenate(R_vdw)

    surface = {
        'ng': ng,
        'gslice_by_atom': gslice_by_atom,
        'grid_coords': grid_coords,
        'weights': weights,
        'charge_exp': charge_exp,
        'switch_fun': switch_fun,
        'R_vdw': R_vdw,
        'norm_vec': norm_vec,
        'area': area,
        'atom_coords': atom_coords
    }
    if surface_discretization_method.upper() == "SWIG":
        surface.update({
            'R_in_J': R_in_J,
            'R_sw_J': R_sw_J,
        })
    elif surface_discretization_method.upper() == "ISWIG":
        surface.update({
            'R_J': R_J,
        })
    return surface

def get_F_A(surface):
    '''
    generate F and A matrix in  J. Chem. Phys. 133, 244111 (2010)
    '''
    R_vdw = surface['R_vdw']
    switch_fun = surface['switch_fun']
    weights = surface['weights']
    A = weights*R_vdw**2*switch_fun
    return switch_fun, A


# The rows of a task of _row_blocks_over_threads: this part of a thread's share
# of a block of the serial loop. What a thread frees goes to the heap that the
# C library keeps for it, which stays in the resident memory and which only
# the threads of a later pool take up again: 161 MB after get_D_S for 12810
# surface points on 8 threads with tasks of a whole share (arrays of 16 MB),
# 18 MB with a 16th of it, for 0.6 s (3.0 s for 2.4 s).
ROW_TASK_FRACTION = 16

def _row_blocks_over_threads(n, rows, fn):
    '''fn(i0, i1) for the blocks of the n rows, over the threads: the kernels
    of the surface matrices are numpy functions of large arrays, which release
    the interpreter lock. rows is the block of a serial loop; the tasks that
    run at one time are 1/ROW_TASK_FRACTION of it together.'''
    nthreads = max(1, min(lib.num_threads(), n // max(1, rows) + 1))
    if nthreads == 1:
        for i0, i1 in lib.prange(0, n, rows):
            fn(i0, i1)
        return
    from concurrent.futures import ThreadPoolExecutor
    tasks = list(lib.prange(0, n, max(1, rows // (nthreads * ROW_TASK_FRACTION))))
    with lib.with_omp_threads(1):
        with ThreadPoolExecutor(nthreads) as pool:
            # list(): the exception of a block is raised here
            list(pool.map(lambda t: fn(*t), tasks))

def get_D_S(surface, with_S=True, with_D=False):
    '''
    generate D and S matrix in  J. Chem. Phys. 133, 244111 (2010)
    The diagonal entries of S is not filled

    The matrices are made a block of rows at a time, so that the temporaries are
    a few (rows, ngrids) arrays rather than a dozen (ngrids, ngrids) ones, the
    blocks over the threads; every element is computed as before.
    '''
    charge_exp  = surface['charge_exp']
    grid_coords = surface['grid_coords']
    switch_fun  = surface['switch_fun']
    norm_vec    = surface['norm_vec']
    R_vdw       = surface['R_vdw']
    ngrids = grid_coords.shape[0]

    S = numpy.empty((ngrids, ngrids)) if with_S else None
    D = numpy.empty((ngrids, ngrids)) if with_D else None
    # about 128 MB for each of the (rows, ngrids, 3) temporaries
    rows = max(1, int(128e6 / 8 / (ngrids * 3)))
    xi_j = charge_exp[None,:]
    def block(i0, i1):
        xi_i = charge_exp[i0:i1,None]
        xi_ij = xi_i * xi_j / (xi_i**2 + xi_j**2)**0.5
        rij = scipy.spatial.distance.cdist(grid_coords[i0:i1], grid_coords)
        xi_r_ij = xi_ij * rij
        rij[numpy.arange(i1-i0), numpy.arange(i0,i1)] = 1
        s_rows = erf(xi_r_ij) / rij
        if with_S:
            S[i0:i1] = s_rows
        if with_D:
            # The diagonal of S is not set yet here; that of D is overwritten below
            drij = numpy.expand_dims(grid_coords[i0:i1], axis=1) - grid_coords
            nrij = numpy.sum(drij * norm_vec, axis=-1)
            D[i0:i1] = s_rows*nrij/rij**2 -2.0*xi_r_ij/PI**0.5*numpy.exp(-xi_r_ij**2)*nrij/rij**3
    _row_blocks_over_threads(ngrids, rows, block)
    if with_S:
        numpy.fill_diagonal(S, charge_exp * (2.0 / PI)**0.5 / switch_fun)
    if with_D:
        numpy.fill_diagonal(D, -charge_exp * (2.0 / PI)**0.5 / (2.0 * R_vdw))

    return D, S

def _S_dot(surface, q):
    '''S q for the charges q[ngrids], with the diagonal of S, by blocks of rows
    over the threads: without the [ngrids,ngrids] array'''
    charge_exp  = surface['charge_exp']
    grid_coords = surface['grid_coords']
    ngrids = grid_coords.shape[0]
    out = numpy.empty(ngrids)
    xi_j = charge_exp[None,:]
    diag = charge_exp * (2.0 / PI)**0.5 / surface['switch_fun']
    def block(i0, i1):
        xi_i = charge_exp[i0:i1,None]
        xi_ij = xi_i * xi_j / (xi_i**2 + xi_j**2)**0.5
        rij = scipy.spatial.distance.cdist(grid_coords[i0:i1], grid_coords)
        xi_ij *= rij
        on_diag = (numpy.arange(i1-i0), numpy.arange(i0,i1))
        rij[on_diag] = 1
        s_rows = erf(xi_ij) / rij
        s_rows[on_diag] = diag[i0:i1]
        out[i0:i1] = numpy.dot(s_rows, q)
    _row_blocks_over_threads(ngrids, max(1, int(128e6 / 8 / ngrids)), block)
    return out

# Shell pairs whose overlap (the largest |S_ij| of the pair) is below this are
# left out of the surface integrals; that changes no result beyond rounding.
INT1E_GRIDS_CUTOFF = 1e-15

def _int1e_grids_dot(mol, surface, dms=None, charges=None):
    r'''
    The integrals of the AO pairs with the Gaussian charges of the surface,
    (ij|g) = \int \phi_i \phi_j erf(\xi_g |r-R_g|) / |r-R_g| dr, contracted as
    they are made: sum_ij D_ij (ij|g) for each density matrix of dms, or
    sum_g q_g (ij|g) for each set of charges.

    int1e_grids takes the Gaussian charge model (PTR_RINV_ZETA) with one
    exponent at a time, and the charge exponents take one value per Lebedev
    weight and atomic radius. So the points are sorted by exponent and cut into
    batches that keep to one exponent, and the SGX driver runs all the batches,
    each with its exponent, over the threads in one call. It evaluates the
    integrals of each shell pair (i >= j) over a batch and contracts them at
    once; no (nao, nao, ngrids) tensor is kept.
    '''
    from pyscf.sgx import sgx
    from pyscf.scf import _vhf
    xi, group = numpy.unique(surface['charge_exp'], return_inverse=True)
    order = numpy.argsort(group, kind='stable')
    ngrids = order.size
    blksize = _vhf.libcvhf.SGXreturn_blksize()
    group_loc = numpy.append(0, numpy.cumsum(numpy.bincount(group)))
    batch_loc = numpy.append(
        numpy.hstack([numpy.arange(p0, p1, blksize)
                      for p0, p1 in zip(group_loc[:-1], group_loc[1:])]),
        ngrids).astype(numpy.int32)
    batch_zeta = numpy.ascontiguousarray(xi[group[order[batch_loc[:-1]]]]**2)
    coords = numpy.asarray(surface['grid_coords'][order], order='C')
    env = numpy.append(mol._env, coords.ravel())
    env[gto.NGRIDS] = ngrids
    env[gto.PTR_GRIDS] = mol._env.size
    sgxopt = sgx._make_opt(mol, False, INT1E_GRIDS_CUTOFF)
    ao_loc = gto.moleintor.make_loc(mol._bas, sgxopt._intor)
    if dms is not None:
        # (ij|g) is symmetric in ij, so only the symmetric part of D contributes
        ins = [numpy.ascontiguousarray(dm + dm.T) * .5 for dm in dms]
        out = numpy.zeros((len(ins), ngrids))
        fjk = 'SGXnrs2_ijg_ji_g'
    else:
        ins = [numpy.ascontiguousarray(c[order]) for c in charges]
        out = numpy.zeros((len(ins), mol.nao, mol.nao))
        fjk = 'SGXnrs2_ijg_g_ij'
    n = len(ins)
    def ptrs(arrays):
        return (ctypes.c_void_p*n)(*[a.ctypes.data_as(ctypes.c_void_p) for a in arrays])
    if dms is None:
        # The shell pairs over the threads, summed into the matrices directly:
        # the driver below would keep a matrix per set of charges in each thread
        _vhf.libcvhf.SGXnr_g_ij_drv_batches(
            _vhf._fpointer(sgxopt._intor), ptrs(ins), ptrs(out), ctypes.c_int(n),
            (ctypes.c_int*4)(0, mol.nbas, 0, mol.nbas),
            ao_loc.ctypes.data_as(ctypes.c_void_p),
            sgxopt._cintopt, ctypes.byref(sgxopt._this),
            mol._atm.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(mol.natm),
            mol._bas.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(mol.nbas),
            env.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(2),
            ctypes.c_int(batch_loc.size - 1), batch_loc.ctypes.data_as(ctypes.c_void_p),
            batch_zeta.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(env.size))
        for v in out:
            # the driver fills the lower triangle
            lib.hermi_triu(v, inplace=True)
        return out
    _vhf.libcvhf.SGXnr_direct_drv_batches(
        _vhf._fpointer(sgxopt._intor), (ctypes.c_void_p*n)(*[_vhf._fpointer(fjk)]*n),
        ptrs(ins), ptrs(out), ctypes.c_int(n), ctypes.c_int(1),
        (ctypes.c_int*4)(0, mol.nbas, 0, mol.nbas),
        ao_loc.ctypes.data_as(ctypes.c_void_p),
        sgxopt._cintopt, ctypes.byref(sgxopt._this),
        mol._atm.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(mol.natm),
        mol._bas.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(mol.nbas),
        env.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(2),
        ctypes.c_int(batch_loc.size - 1), batch_loc.ctypes.data_as(ctypes.c_void_p),
        batch_zeta.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(env.size))
    if dms is not None:
        v = numpy.empty_like(out)
        v[:,order] = out
        return v
    for v in out:
        # the driver fills the lower triangle
        lib.hermi_triu(v, inplace=True)
    return out

def _int1e_grids_deriv(mol, surface, intor, comp, dms=None, charges=None,
                       dms_i=None, grids=None):
    r'''
    The derivative integrals of the AO pairs with the Gaussian charges of the
    surface, intor = 'int1e_grids_ip' (\nabla i j|g), 'int1e_grids_ipip'
    (\nabla\nabla i j|g) or 'int1e_grids_ipvip' (\nabla i \nabla j|g), with
    comp components, contracted as they are made in one pass (see
    _int1e_grids_dot). The pairs are not symmetric. Any of

    dms     : sum_ij D_ij (ij|g)  -> [len(dms),comp,ngrids]
    dms_i   : sum_j D_ij (ij|g)   -> [len(dms_i),comp,nao,ngrids]
    charges : sum_g q_g (ij|g)    -> [len(charges),comp,nao,nao]

    in this order in the list returned. grids = (g0, g1) takes these surface
    points only (the charges and the outputs are of g1-g0 points then).

    The derivatives with respect to the position of a charge follow from
    these: (ij|\nabla g) = -(\nabla i j|g) - (i \nabla j|g).
    '''
    from pyscf.sgx import sgx
    from pyscf.scf import _vhf
    g0, g1 = (0, len(surface['charge_exp'])) if grids is None else grids
    xi, group = numpy.unique(surface['charge_exp'][g0:g1], return_inverse=True)
    order = numpy.argsort(group, kind='stable')
    ngrids = order.size
    nao = mol.nao
    blksize = _vhf.libcvhf.SGXreturn_blksize()
    group_loc = numpy.append(0, numpy.cumsum(numpy.bincount(group)))
    batch_loc = numpy.append(
        numpy.hstack([numpy.arange(p0, p1, blksize)
                      for p0, p1 in zip(group_loc[:-1], group_loc[1:])]),
        ngrids).astype(numpy.int32)
    batch_zeta = numpy.ascontiguousarray(xi[group[order[batch_loc[:-1]]]]**2)
    coords = numpy.asarray(surface['grid_coords'][g0:g1][order], order='C')
    env = numpy.append(mol._env, coords.ravel())
    env[gto.NGRIDS] = ngrids
    env[gto.PTR_GRIDS] = mol._env.size
    sgxopt = sgx._make_opt(mol, False, INT1E_GRIDS_CUTOFF)
    intor = mol._add_suffix(intor)
    cintopt = gto.moleintor.make_cintopt(mol._atm, mol._bas, mol._env, intor)
    ao_loc = gto.moleintor.make_loc(mol._bas, intor)
    ins, outs, ops, kinds = [], [], [], []
    # the operators index the density as D[j,i]
    for dm in (() if dms is None else dms):
        ins.append(numpy.ascontiguousarray(dm.T))
        outs.append(numpy.zeros((comp, ngrids)))
        ops.append('SGXnrs1_ijg_ji_g')
        kinds.append('g')
    for dm in (() if dms_i is None else dms_i):
        ins.append(numpy.ascontiguousarray(dm.T))
        outs.append(numpy.zeros((comp, nao, ngrids)))
        ops.append('SGXnrs1_ijg_ji_gi')
        kinds.append('g')
    for c in (() if charges is None else charges):
        ins.append(numpy.ascontiguousarray(c[order]))
        outs.append(numpy.zeros((comp, nao, nao)))
        ops.append('SGXnrs1_ijg_g_ij')
        kinds.append('ij')
    n = len(ins)
    def ptrs(arrays):
        return (ctypes.c_void_p*n)(*[a.ctypes.data_as(ctypes.c_void_p) for a in arrays])
    _vhf.libcvhf.SGXnr_direct_drv_batches(
        _vhf._fpointer(intor), (ctypes.c_void_p*n)(*[_vhf._fpointer(op) for op in ops]),
        ptrs(ins), ptrs(outs), ctypes.c_int(n), ctypes.c_int(comp),
        (ctypes.c_int*4)(0, mol.nbas, 0, mol.nbas),
        ao_loc.ctypes.data_as(ctypes.c_void_p),
        cintopt, ctypes.byref(sgxopt._this),
        mol._atm.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(mol.natm),
        mol._bas.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(mol.nbas),
        env.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(1),
        ctypes.c_int(batch_loc.size - 1), batch_loc.ctypes.data_as(ctypes.c_void_p),
        batch_zeta.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(env.size))
    for k, kind in enumerate(kinds):
        if kind == 'g':
            v = numpy.empty_like(outs[k])
            v[...,order] = outs[k]
            outs[k] = v
    return outs

class _SurfaceMatrices(dict):
    '''The intermediates of a surface. Of its [n,n] matrices only D (for the
    models with one: IEF-PCM, SS(V)PE, SMD) and the factors of K are kept, the
    latter made in the memory of K (_K_solve): the charges of a potential are
    two solves and two products with R = -f (1 - D A / 2 pi), which come from D
    (_R_dot). S, K = S - c (D A S [+ S A D^T]) and R were kept as well, five
    arrays with the factors. ['S'], ['K'] and ['R'] make these matrices for
    the code that works with them (S in the gradients, all three in the
    Hessians), a new array each time. For C-PCM and COSMO K is S and R is None
    (-f times the identity).'''
    def __missing__(self, key):
        if key == 'S':
            return get_D_S(self['surface'], with_S=True, with_D=False)[1]
        if key == 'K' and 'K_coeff' not in self:
            return self['S']
        if key == 'R' and 'K_coeff' not in self:
            return None
        if key == 'K' and 'K_coeff' in self:
            return _make_K(self)
        if key == 'R' and 'K_coeff' in self:
            f_epsilon = self['f_epsilon']
            R = self['D'] * (f_epsilon / (2.0*PI) * self['A'])
            R[numpy.diag_indices_from(R)] -= f_epsilon
            return R
        raise KeyError(key)

def _make_K(im):
    '''K = S - c D A S (IEF-PCM, SMD; c = f/2 pi), or S - c (D A S + S A D^T)
    (SS(V)PE; c = f/4 pi), by blocks of rows of D A: one [n,n] array'''
    S, D, A = im['S'], im['D'], im['A']
    c, symmetrized = im['K_coeff']
    n = S.shape[0]
    K = numpy.empty((n,n))
    blksize = max(1, int(128e6 / (8 * n)))
    for i0, i1 in lib.prange(0, n, blksize):
        K[i0:i1] = numpy.dot(D[i0:i1] * A, S)
    if symmetrized:
        K = lib.hermi_sum(K, inplace=True)
    K *= -c
    K += S
    return K

def _R_dot(pcmobj, x, trans=False):
    '''R x (R^T x with trans) over the last axis of x, the surface points:
    -f_epsilon x for C-PCM and COSMO, -f_epsilon (x - D A x / 2 pi) otherwise,
    from D.'''
    im = pcmobj._intermediates
    f_epsilon = im['f_epsilon']
    if 'K_coeff' not in im:
        return -f_epsilon * x
    D, A = im['D'], im['A']
    # one matrix product: numpy.dot of an array of more than two indices with a
    # matrix is a loop of dot products
    x2 = x.reshape(-1, x.shape[-1])
    if trans:
        y = numpy.dot(x2, D) * A
    else:
        y = numpy.dot(x2 * A, D.T)
    y *= f_epsilon / (2.0*PI)
    y -= f_epsilon * x2
    return y.reshape(x.shape)

def _K_solve(pcmobj, b, trans=False):
    '''K^-1 b (K^-T b with trans) over the last axis of b, the surface points,
    with a factorization of K made at the first call and kept in
    _intermediates: Cholesky for C-PCM and COSMO, whose K = S is symmetric
    positive definite, LU otherwise.'''
    intermediates = pcmobj._intermediates
    if 'K_coeff' not in intermediates:
        if 'K_cho' not in intermediates:
            # K = S is symmetric: its transpose is the Fortran-ordered array LAPACK overwrites
            K = intermediates['K']
            intermediates['K_cho'] = scipy.linalg.cho_factor(K.T, overwrite_a=True, check_finite=False)
        return scipy.linalg.cho_solve(intermediates['K_cho'], b.T).T
    if 'K_lu' not in intermediates:
        # the factors of K^T: the transpose of the C-ordered K is the Fortran-ordered
        # array LAPACK overwrites, so the factors take the place of K
        K = intermediates['K']
        intermediates['K_lu'] = scipy.linalg.lu_factor(K.T, overwrite_a=True, check_finite=False)
    return scipy.linalg.lu_solve(intermediates['K_lu'], b.T, trans=int(not trans)).T


# The share of max_memory that the integrals of the auxiliary functions with the
# surface charges may take (FittedSurfaceTerms); a model with more of them keeps
# the exact surface terms
FIT_MEMORY = getattr(__config__, 'solvent_pcm_fit_memory', .15)

def fitted_surface_terms(pcmobj, mf):
    '''The surface terms of the solvent model pcmobj from the Coulomb fit of the
    model mf (FittedSurfaceTerms), as a solvent object for mf; None where
    mf has no such fit (RI-J through the J-engine of df.df_jk: an SGX object
    with dfj, spherical functions), pcmobj is not a PCM or SMD model that
    responds to the density, or the integrals take more than FIT_MEMORY of
    max_memory.'''
    from pyscf.df import df_jk
    from pyscf.scf import _vhf
    dfobj = getattr(mf, 'with_df', None)
    if (not isinstance(pcmobj, PCM) or pcmobj.frozen or dfobj is None
            or not getattr(dfobj, 'dfj', False) or dfobj.mol is not pcmobj.mol
            or not hasattr(_vhf.libcvhf, 'RIJdrv_many') or not df_jk._rij_engine_ok(dfobj)):
        return None
    if not pcmobj._intermediates:
        pcmobj.build()
    if dfobj.auxmol is None:
        from pyscf.df import addons
        dfobj.auxmol = addons.make_auxmol(dfobj.mol, dfobj.auxbasis)
    naux = dfobj.auxmol.nao
    ngrids = pcmobj.surface['grid_coords'].shape[0]
    if naux * ngrids * 8e-6 > FIT_MEMORY * pcmobj.max_memory:
        logger.info(pcmobj, 'The surface terms stay exact in the cheap model: the integrals of '
                    '%d auxiliary functions with %d surface charges are %.0f MB, more than %g '
                    'of max_memory', naux, ngrids, naux * ngrids * 8e-6, FIT_MEMORY)
        return None
    return FittedSurfaceTerms(pcmobj, mf)

def _total_density(dm):
    '''The density matrix that the surface terms are made of: the sum of the
    two spin densities, as in PCM._get_vind'''
    dm = numpy.asarray(dm).view(numpy.ndarray)
    if dm.ndim == 3:
        return dm[0] + dm[1] if len(dm) == 2 else dm[0]
    return dm

def _same_density(a, b):
    return a.shape == b.shape and abs(a - b).max() < 1e-12

class FittedSurfaceTerms(lib.StreamObject):
    '''The surface terms of a PCM or SMD model for an SCF model whose J is
    fitted (RI-J), made from that fit. With the fitted density rho_P of the
    density matrix, D_ij |ij) ~ rho_P |P), and M_Ps = (P|s) the integrals of the
    auxiliary functions with the surface charges,

    * the potential of the density at the surface is rho M, in place of
      D_ij (ij|s), and
    * the Fock term of the surface charges q is -(ij|P) c_P with
      c = (P|Q)^-1 M q, in place of -(ij|s) q_s:

    the derivative of the energy of the first with the density matrix, so the
    SCF of such a model is variational. Within a Fock build (in_j_build) the
    J build that fits the density hands its coefficients to this object and
    makes the Fock term in its second pass, with J (fitted_densities and
    fitted_potentials, called by df.df_jk._RIJEngineData.get_j_with): the two
    passes over the surface integrals that PCM._get_vind makes for every build
    are then no pass at all. An incremental J build fits the change of the
    density; the coefficients of the last build are kept for it. Where a Fock
    build makes no J of its density, kernel makes the terms with two passes of
    the fit of its own.

    The surface, its matrices and the solver of the charges are those of
    pcmobj, which this object leaves as it finds it: the charges and potentials
    of its densities are kept here (_intermediates), not in pcmobj's. The terms
    differ from the exact ones by the fitting error (with aug_etb the energy
    of the term by 1e-5 to 1e-4 Eh for neutral molecules of 24 to 57 atoms in
    def2-TZVP(D), its change with the density by 1e-7 Eh; by 2.5e-3 Eh for an
    anion in def2-SVP): for a cheap model whose SCF another model corrects
    (scf.two_level), not for a final energy.
    '''
    _keys = {'base', 'mol', 'with_df', 'direct_scf_tol', 'frozen',
             'equilibrium_solvation', 'e', 'v'}

    def __init__(self, pcmobj, mf):
        self.base = pcmobj
        self.mol = pcmobj.mol
        self.stdout = pcmobj.stdout
        self.verbose = pcmobj.verbose
        self.max_memory = pcmobj.max_memory
        self.with_df = mf.with_df
        self.direct_scf_tol = mf.direct_scf_tol
        self.frozen = False
        self.equilibrium_solvation = pcmobj.equilibrium_solvation
        self.e = None
        self.v = None
        self._dm = None
        self._intermediates = {}
        # (P|s), and the auxiliary molecule and surface it was made for
        self._m = self._m_of = None
        # the total density of the last build and its fitted coefficients
        self._fit = None
        # the total density of the Fock build under way, what its J build left to finish in
        # the second pass, and what it delivered
        self._build = self._pending = self._result = None

    @property
    def method(self):
        return self.base.method

    @property
    def surface(self):
        return self.base.surface

    def dump_flags(self, verbose=None):
        self.base.dump_flags(verbose)
        logger.info(self, 'surface terms from the fitted density (RI-J) of the model')
        return self

    def get_cds(self):
        return self.base.get_cds()

    def reset(self, mol=None):
        if mol is not None:
            self.mol = mol
        self._m = self._m_of = self._fit = None
        self._build = self._pending = self._result = None
        self._intermediates = {}
        return self

    def _engine(self):
        from pyscf.df import df_jk
        return df_jk._rij_engine_of(self.with_df, self.direct_scf_tol)

    def prepare(self):
        '''The surface and the factors of its matrix K, of the solvent model,
        and (P|s): before the J and K caches of a Fock build are sized, as the
        first call of a solvent model in SCFWithSolvent.get_veff. Returns the
        J-engine's data and (P|s).'''
        base = self.base
        if not base._intermediates:
            base.build()
        im = base._intermediates
        ngrids = base.surface['grid_coords'].shape[0]
        if 'K_lu' not in im and 'K_cho' not in im:
            _K_solve(base, numpy.zeros((1, ngrids)))
        engine = self._engine()
        made_of = (engine.auxmol, base.surface)
        if self._m is None or self._m_of[0] is not made_of[0] or self._m_of[1] is not made_of[1]:
            t0 = (logger.process_clock(), logger.perf_counter())
            auxmol = engine.auxmol
            surface = base.surface
            fakemol = gto.fakemol_for_charges(surface['grid_coords'],
                                              expnt=surface['charge_exp']**2)
            self._m = gto.mole.intor_cross(auxmol._add_suffix('int2c2e'), auxmol, fakemol)
            self._m_of = made_of
            self._fit = None
            logger.timer_debug1(self, 'the integrals of %d auxiliary functions with %d surface '
                                'charges' % self._m.shape, *t0)
        return engine, self._m

    def _charges(self, c):
        '''For the fitted coefficients c of a density: the energy of the term,
        the charges, their symmetrized form and the potential at the surface'''
        base = self.base
        v_grids = base.v_grids_n - numpy.dot(c, self._m)
        q, q_sym = base._get_q(v_grids[None])
        e = 0.5 * numpy.dot(q_sym[0], v_grids)
        return e, q[0], q_sym[0], v_grids

    def _keep(self, dm, c, q, q_sym, v_grids):
        self._fit = (numpy.array(dm), c)
        self._intermediates = {'q': q, 'q_sym': q_sym, 'v_grids': v_grids, 'dm': self._fit[0]}

    @contextlib.contextmanager
    def in_j_build(self, dm):
        '''For the Fock build of the density dm that runs within: its J build,
        of dm or of its change from the density of the last build, gives the
        surface terms of dm, which kernel(dm) then returns'''
        # the J-engine's data of the fitting object, which its J build of the same
        # threshold takes: the companion is theirs for the build, not the fitting
        # object's, whose copies would keep it
        engine = self.prepare()[0]
        self._build = _total_density(dm)
        self._pending = self._result = None
        engine.companion = self
        try:
            yield self
        finally:
            engine.companion = None
            self._build = self._pending = None

    def fitted_densities(self, engine, dms, rho):
        '''Called by the J build with the fitted densities rho[nset,naux] of
        its density matrices dms. If their sum is the density of the Fock build,
        or its change from the last one, the coefficients c of the Fock term
        of the charges for the second pass; otherwise None.'''
        dm = self._build
        if dm is None or engine.auxmol is not self._m_of[0]:
            return None
        d = _total_density(dms) if len(dms) <= 2 else None
        if d is None:
            return None
        c = rho[0] if len(rho) == 1 else rho[0] + rho[1]
        if _same_density(d, dm):
            pass
        elif self._fit is not None and _same_density(d, dm - self._fit[0]):
            c = c + self._fit[1]
        else:
            return None
        e, q, q_sym, v_grids = self._charges(c)
        self._pending = (dm, c, e, q, q_sym, v_grids)
        return engine.solve(numpy.dot(self._m, q_sym))[None]

    def fitted_potentials(self, engine, v):
        '''Called by the J build with (ij|P) c_P of fitted_densities'''
        dm, c, e, q, q_sym, v_grids = self._pending
        self._pending = None
        self._keep(dm, c, q, q_sym, v_grids)
        self._result = (self._fit[0], e, -v[0])

    def kernel(self, dm):
        '''The energy and the Fock term of the surface charges of dm: those
        the J build of its Fock build made (in_j_build), or from passes of
        their own'''
        self._dm = dm
        result, self._result = self._result, None
        if result is not None and _same_density(_total_density(dm), result[0]):
            self.e, self.v = result[1:]
        else:
            self.e, self.v = self._get_vind(dm)
        logger.info(self, '%s (fitted density) E_diel = %.15g', self.base.__class__.__name__,
                    self.e)
        return self.e, self.v

    def _get_vind(self, dms):
        '''As PCM._get_vind, with the fit's integrals: the density is fitted
        (unless it is the one of the last build) and the Fock term made in a
        pass of its own'''
        engine, m = self.prepare()
        dm = _total_density(dms)
        if self._fit is not None and _same_density(dm, self._fit[0]):
            c = self._fit[1]
        else:
            c = engine.fit(dm[None])[0]
        e, q, q_sym, v_grids = self._charges(c)
        vmat = -engine.potentials(engine.solve(numpy.dot(m, q_sym))[None])[0]
        self._keep(dm, c, q, q_sym, v_grids)
        return e, vmat


class PCM(lib.StreamObject):
    '''
    PCM Solvent Model

    This class implements the Polarizable Continuum Model (PCM) for solvent effects.

    Examples:

    >>> mf = mol.RHF().PCM()
    >>> mf.with_solvent.solvent = 'toluene'
    >>> mf.kernel()

    Input Attributes:
    -----------------
    method : str
        The PCM model. Options include 'C-PCM', 'IEF-PCM', 'COSMO', and 'SS(V)PE'.
        Default is 'C-PCM'.

    vdw_scale : float
        A scaling factor for van der Waals radii. Default is 1.2, consistent with Q-Chem settings.

    r_probe : float
        An additional radius (in Angstrom) added to the van der Waals radii.
        Default is 0.0.

    radii_table : dict
        Custom van der Waals radii for each element. By default, scaled van der Waals radii
        from `vdw_scale` and `r_probe` are used.

    lebedev_order : int
        The order of the Lebedev mesh used for the cavity sphere. Default is 29 (302 grids).

    solvent : str
        The name of the solvent. Assigning this attribute applies the dielectric constant
        and the refractive index of the solvent to `eps` and `eps_optical`, which can be
        overwritten afterwards. Supported solvents can be accessed via the variable
        `pyscf.solvent.smd.solvent_db`. Their names are matched case-insensitively,
        ignoring spaces and hyphens, and common abbreviations (such as "DMSO") are
        recognized as well. Default is '' (the parameters of water are then applied).

    eps : float
        The dielectric constant of the solvent. Default is 78.3553, the dielectric constant
        for water. It is overwritten by `solvent` if a solvent name is specified.

    eps_optical : float
        The optical (high-frequency) dielectric constant of the solvent, i.e. the square of
        its refractive index. It is only used by the non-equilibrium solvation of excited
        states (see `equilibrium_solvation`). It is assigned by `solvent` if a solvent name
        is specified. Otherwise, the value of water (eps_optical=1.78) is applied and a
        warning is issued whenever `eps` indicates a solvent other than water.
        Default is None.

    frozen : bool
        Whether to freeze the potential produced by the solvent during SCF iterations or
        other convergence processes. When frozen=True is set, the solvent is
        assumed to respond slowly, while the electron density relaxes quickly.
        Default is False.

    max_cycle : int
        The maximum number of iterations to relax the solvent.

    conv_tol : float
        The convergence tolerance for total energy during solvent relaxation.

    equilibrium_solvation : bool
        Affects TDDFT and other excited state computations. Controls whether the solvent
        relaxes rapidly with respect to the electron density of the excited state.
        For vertical excitations, it is recommended to set this to False, as the solvent
        typically does not fully relax. The non-equilibrium solvation is then applied with
        the optical dielectric constant `eps_optical`. Default is False.

    state_id : int
        Specifies the target state in excited state calculations.
        `state_id=0` corresponds to the ground state, while `state_id=1` corresponds
        to the first excited state. Default is 0.

    surface_discretization_method : str
        Specifies the algorithm for the switching function, i.e. how each grid is partitioned
        among the atoms.
        Available options are "SWIG" (switching/Gaussian method) and "ISWIG" (improved SWIG).
        Please refer to the following paper for the definition of both algorithms:
        Lange, A. W.; Herbert, J. M. A smooth, nonsingular, and faithful discretization scheme
        for polarizable continuum models: The switching/Gaussian approach. The Journal of
        Chemical Physics 2010, 133. https://doi.org/10.1063/1.3511297

    Saved Results:
    --------------
    e_tot : float
        The energy contribution from the solvent.

    v : ndarray
        The potential matrix generated by the solvent.

    Intermediate Attributes:
    ------------------------
    These attributes are generated during calculations and should not be modified.
    Additionally, they may not be compatible between GPU and CPU implementations.

    - surface
    - _intermediates
    - v_grids_n
    '''

    _keys = {
        'method', 'vdw_scale', 'surface', 'r_probe',
        'mol', 'radii_table', 'lebedev_order', 'solvent',
        'eps', 'eps_optical', 'max_cycle', 'conv_tol', 'state_id', 'frozen',
        'equilibrium_solvation', 'e', 'v', 'v_grids_n',
        'surface_discretization_method',
    }

    kernel = ddcosmo.DDCOSMO.kernel
    get_eps_optical = ddcosmo.DDCOSMO.get_eps_optical

    def __init__(self, mol, solvent=None):
        self.mol = mol
        self.stdout = mol.stdout
        self.verbose = mol.verbose
        self.max_memory = mol.max_memory
        self.method = 'C-PCM'

        self.vdw_scale = 1.2 # default value in qchem
        self.r_probe = 0.0
        self.radii_table = None
        self.lebedev_order = 29
        self.eps = ddcosmo.EPS_WATER
        self.eps_optical = None
        # Assigning .solvent overwrites .eps and .eps_optical with the
        # parameters of the solvent (see .__setattr__)
        self.solvent = solvent or ''
        self.surface_discretization_method = "SWIG"

        self.max_cycle = 20
        self.conv_tol = 1e-7
        self.state_id = 0

        self.frozen = False
        self.equilibrium_solvation = False

        self.surface = {}
        self._intermediates = {}
        self.v_grids_n = None # nuclear potential on grids

        self.e = None
        self.v = None
        self._dm = None

    def __setattr__(self, key, val):
        if key == 'solvent' and val:
            val = self._set_solvent(val)
        super().__setattr__(key, val)

    def _set_solvent(self, solvent):
        '''Applies the dielectric constant and the refractive index of the
        solvent found in the solvent database. Returns the name of the solvent
        as it is stored in the database.
        '''
        name = _solvent_data.resolve_solvent_name(solvent)
        n, _, _, _, _, eps = _solvent_data.solvent_db[name][:6]
        self.eps = eps
        self.eps_optical = n**2
        if getattr(self, '_intermediates', None):
            # .eps was modified. The cached intermediates are outdated.
            self.reset()
        return name

    def dump_flags(self, verbose=None):
        logger.info(self, '******** %s (In testing) ********', self.__class__)
        logger.warn(self, 'PCM is an experimental feature. It is '
                    'still in testing.\nFeatures and APIs may be changed '
                    'in the future.')
        logger.info(self, 'lebedev_order = %s (%d grids per sphere)',
                    self.lebedev_order, gen_grid.LEBEDEV_ORDER[self.lebedev_order])
        solvent = getattr(self, 'solvent', '')
        if solvent:
            logger.info(self, 'solvent = %s'  , solvent)
        logger.info(self, 'eps = %s'          , self.eps)
        logger.info(self, 'eps_optical = %s'  , self.eps_optical)
        logger.info(self, 'frozen = %s'       , self.frozen)
        #logger.info(self, 'equilibrium_solvation = %s', self.equilibrium_solvation)
        return self

    def to_gpu(self):
        from pyscf.lib import to_gpu
        obj = to_gpu(self)
        return obj.reset()

    def reset(self, mol=None):
        if mol is not None:
            self.mol = mol
        self._intermediates = None
        self.surface = None
        self.v_grids_n = None
        return self

    def build(self, ng=None):
        if self.radii_table is None:
            vdw_scale = self.vdw_scale
            radii_table = vdw_scale * modified_Bondi + self.r_probe/radii.BOHR
        else:
            radii_table = self.radii_table
        logger.debug2(self, 'radii_table %s', radii_table)
        mol = self.mol
        if ng is None:
            ng = gen_grid.LEBEDEV_ORDER[self.lebedev_order]

        self.surface = gen_surface(mol, rad=radii_table, ng=ng,
                                   surface_discretization_method = self.surface_discretization_method)
        self._intermediates = _SurfaceMatrices()
        F, A = get_F_A(self.surface)
        # C-PCM and COSMO need no D
        with_D = self.method.upper() not in ['C-PCM', 'CPCM', 'COSMO']
        D = get_D_S(self.surface, with_S=False, with_D=True)[0] if with_D else None

        epsilon = self.eps
        intermediates = {'surface': self.surface, 'D': D, 'A': A}
        # C-PCM and COSMO: K = S, and R is -f_epsilon times the identity (None).
        # S, K and R are made where they are needed (_SurfaceMatrices)
        if self.method.upper() in ['C-PCM', 'CPCM']:
            f_epsilon = (epsilon-1.)/epsilon if epsilon != float('inf') else 1.0
        elif self.method.upper() == 'COSMO':
            f_epsilon = (epsilon - 1.0)/(epsilon + 1.0/2.0) if epsilon != float('inf') else 1.0
        elif self.method.upper() in ['IEF-PCM', 'IEFPCM']:
            f_epsilon = (epsilon - 1.0)/(epsilon + 1.0) if epsilon != float('inf') else 1.0
            intermediates['K_coeff'] = (f_epsilon/(2.0*PI), False)
        elif self.method.upper() == 'SS(V)PE':
            f_epsilon = (epsilon - 1.0)/(epsilon + 1.0) if epsilon != float('inf') else 1.0
            intermediates['K_coeff'] = (f_epsilon/(4.0*PI), True)
        else:
            raise RuntimeError(f"Unknown implicit solvent model: {self.method}")
        intermediates['f_epsilon'] = f_epsilon
        self._intermediates.update(intermediates)

        charge_exp  = self.surface['charge_exp']
        grid_coords = self.surface['grid_coords']
        atom_coords = mol.atom_coords(unit='B')
        atom_charges = mol.atom_charges()

        int2c2e = mol._add_suffix('int2c2e')
        fakemol = gto.fakemol_for_charges(grid_coords, expnt=charge_exp**2)
        fakemol_nuc = gto.fakemol_for_charges(atom_coords)
        v_ng = gto.mole.intor_cross(int2c2e, fakemol_nuc, fakemol)
        self.v_grids_n = numpy.dot(atom_charges, v_ng)

    def _get_vind(self, dms, with_vmat=True):
        '''The energy of the surface charges of the density and their Fock
        term; the charges and the potential at the surface are kept in
        _intermediates. Without with_vmat the Fock term, a pass over the
        surface integrals, is not made (None): for the derivatives, which
        take the charges.'''
        if not self._intermediates:
            self.build()

        nao = dms.shape[-1]
        dms = dms.reshape(-1,nao,nao)
        if dms.shape[0] == 2:
            dms = (dms[0] + dms[1]).reshape(-1,nao,nao)

        v_grids_e = self._get_v(dms)
        v_grids = self.v_grids_n - v_grids_e

        q, q_sym = self._get_q(v_grids)

        vmat = self._get_vmat(q_sym)[0] if with_vmat else None
        epcm = 0.5 * numpy.dot(q_sym[0], v_grids[0])

        self._intermediates['q'] = q[0]
        self._intermediates['q_sym'] = q_sym[0]
        self._intermediates['v_grids'] = v_grids[0]
        self._intermediates['dm'] = dms
        return epcm, vmat

    def _get_q(self, v_grids):
        '''The surface charges q = K^-1 R v of the potentials v_grids (one set
        a row), and their symmetrized form (q + R^T K^-T v) / 2'''
        q = _K_solve(self, _R_dot(self, v_grids))
        if 'K_coeff' not in self._intermediates:
            # C-PCM and COSMO: K is symmetric and R = -f_epsilon I
            return q, q
        qt = _R_dot(self, _K_solve(self, v_grids, trans=True), trans=True)
        return q, (q + qt)/2.0

    def _get_v(self, dms):
        '''
        return electrostatic potential on surface
        '''
        nao = dms.shape[-1]
        dms = dms.reshape(-1,nao,nao)
        return _int1e_grids_dot(self.mol, self.surface, dms=dms)

    def _get_vmat(self, q):
        ngrids = self.surface['grid_coords'].shape[0]
        q = q.reshape([-1,ngrids])
        return -_int1e_grids_dot(self.mol, self.surface, charges=q)

    def nuc_grad_method(self, grad_method):
        raise DeprecationWarning('Use the make_grad_object function from '
                                 'pyscf.solvent.grad.pcm or '
                                 'pyscf.solvent._ddcosmo_tdscf_grad instead.')

    def grad(self, dm):
        '''Computes the Jacobian for the energy associated with the solvent,
        including the derivatives of the solvent itsself and the interactions
        between the solvent and the charge density of the solute.
        '''
        from pyscf.solvent.grad.pcm import grad_qv, grad_nuc, grad_solver
        de_solvent = grad_qv(self, dm)
        de_solvent+= grad_nuc(self, dm)
        de_solvent+= grad_solver(self, dm)
        return de_solvent

    def Hessian(self, hess_method):
        raise DeprecationWarning('Use the make_hessian_object function from '
                                 'pyscf.solvent.hessian.pcm instead.')

    def hess(self, dm):
        '''Computes the Hessian for the energy associated with the solvent,
        including the derivatives of the solvent itsself and the interactions
        between the solvent and the charge density of the solute.
        '''
        from pyscf.solvent.hessian.pcm import (
            analytical_hess_nuc, analytical_hess_qv, analytical_hess_solver)
        with logger.Progress(self, "the solvent's second derivatives", 0):
            de_solvent  =    analytical_hess_nuc(self, dm, verbose=self.verbose)
            de_solvent +=     analytical_hess_qv(self, dm, verbose=self.verbose)
            de_solvent += analytical_hess_solver(self, dm, verbose=self.verbose)
        return de_solvent

    def _B_dot_x(self, dms):
        if not self._intermediates:
            self.build()
        out_shape = dms.shape
        nao = dms.shape[-1]
        dms = dms.reshape(-1,nao,nao)

        v_grids = -self._get_v(dms)
        q_sym = self._get_q(v_grids)[1]

        vmat = self._get_vmat(q_sym)
        return vmat.reshape(out_shape)
