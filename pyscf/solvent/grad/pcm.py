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
Gradient of PCM family solvent models, copied from GPU4PySCF with modifications
'''

import numpy
from scipy.special import erf
from pyscf import lib
from pyscf.lib import logger
from pyscf import gto, df
from pyscf.solvent.pcm import PI, switch_h, PCM, _K_solve, _S_dot
from pyscf.grad import rhf as rhf_grad

def grad_switch_h(x):
    ''' first derivative of h(x)'''
    dy = 30.0*x**2 - 60.0*x**3 + 30.0*x**4
    dy[x<0] = 0.0
    dy[x>1] = 0.0
    return dy

def get_dF_dA(surface, surface_discretization_method = "SWIG"):
    '''
    J. Chem. Phys. 133, 244111 (2010), Appendix C
    '''

    atom_coords = surface['atom_coords']
    grid_coords = surface['grid_coords']
    switch_fun  = surface['switch_fun']
    area        = surface['area']
    if surface_discretization_method.upper() == "SWIG":
        R_in_J = surface['R_in_J']
        R_sw_J = surface['R_sw_J']
    elif surface_discretization_method.upper() == "ISWIG":
        charge_exp = surface['charge_exp']
        R_J = surface['R_J']

    ngrids = grid_coords.shape[0]
    natom = atom_coords.shape[0]
    dF = numpy.zeros([ngrids, natom, 3])
    dA = numpy.zeros([ngrids, natom, 3])

    for ia in range(natom):
        p0,p1 = surface['gslice_by_atom'][ia]
        coords = grid_coords[p0:p1]
        ri_rJ = numpy.expand_dims(coords, axis=1) - atom_coords
        riJ = numpy.linalg.norm(ri_rJ, axis=-1)
        ri_rJ[:,ia,:] = 0.0

        if surface_discretization_method.upper() == "SWIG":
            diJ = (riJ - R_in_J) / R_sw_J
            diJ[:,ia] = 1.0
            diJ[diJ < 1e-8] = 0.0
            ri_rJ[diJ < 1e-8] = 0.0

            fiJ = switch_h(diJ)
            dfiJ = grad_switch_h(diJ) / (fiJ * riJ * R_sw_J)
            dfiJ = numpy.expand_dims(dfiJ, axis=-1) * ri_rJ
        elif surface_discretization_method.upper() == "ISWIG":
            xi = charge_exp[p0:p1]
            erf_input_p = xi[:, None] * (R_J[None, :] + riJ)
            erf_input_m = xi[:, None] * (R_J[None, :] - riJ)
            fiJ = 1 - 0.5 * (erf(erf_input_m) + erf(erf_input_p))
            fiJ[:,ia] = 1.0

            dfiJ = 1/numpy.sqrt(numpy.pi) * xi[:, None] * \
                   (numpy.exp(-erf_input_m**2) - numpy.exp(-erf_input_p**2)) / (fiJ * riJ)
            dfiJ = numpy.expand_dims(dfiJ, axis=-1) * ri_rJ

            dfiJ[:, ia, :] = -numpy.sum(dfiJ, axis=1) # Translation invariance for diagonal terms
        else:
            raise NotImplementedError(f"surface_discretization_method = {surface_discretization_method} not recognized")

        Fi = switch_fun[p0:p1]
        Ai = area[p0:p1]

        # grids response
        Fi = numpy.expand_dims(Fi, axis=-1)
        Ai = numpy.expand_dims(Ai, axis=-1)
        dFi_grid = numpy.sum(dfiJ, axis=1)

        dF[p0:p1,ia,:] += Fi * dFi_grid
        dA[p0:p1,ia,:] += Ai * dFi_grid

        # atom response
        Fi = numpy.expand_dims(Fi, axis=-2)
        Ai = numpy.expand_dims(Ai, axis=-2)
        dF[p0:p1,:,:] -= Fi * dfiJ
        dA[p0:p1,:,:] -= Ai * dfiJ

    return dF, dA

# The memory (MB) of a block of rows of the derivatives of S and D
D1_BLOCK_MEMORY = 200

def get_dD_dS(surface, dF, with_S=True, with_D=False, rows=None):
    '''
    derivative of D and S w.r.t grids, partial_i D_ij = -partial_j D_ij
    S is symmetric, D is not

    With rows = (i0, i1), those rows of dD and dS only: [i1-i0,n,3].
    '''
    grid_coords = surface['grid_coords']
    exponents   = surface['charge_exp']
    norm_vec    = surface['norm_vec']
    switch_fun  = surface['switch_fun']
    n = exponents.shape[0]
    i0, i1 = (0, n) if rows is None else rows
    diag = (numpy.arange(i1-i0), numpy.arange(i0, i1))

    xi_i, xi_j = numpy.meshgrid(exponents[i0:i1], exponents, indexing='ij')
    xi_ij = xi_i * xi_j / (xi_i**2 + xi_j**2)**0.5
    ri_rj = numpy.expand_dims(grid_coords[i0:i1], axis=1) - grid_coords
    rij = numpy.linalg.norm(ri_rj, axis=-1)
    xi_r_ij = xi_ij * rij
    rij[diag] = 1

    dS_dr = -(erf(xi_r_ij) - 2.0*xi_r_ij/PI**0.5*numpy.exp(-xi_r_ij**2))/rij**2
    dS_dr[diag] = 0

    dS_dr= numpy.expand_dims(dS_dr, axis=-1)
    drij = ri_rj/numpy.expand_dims(rij, axis=-1)
    dS = dS_dr * drij

    dD = None
    if with_D:
        nj_rij = numpy.sum(ri_rj * norm_vec, axis=-1)
        dD_dri = 4.0*xi_r_ij**2 * xi_ij / PI**0.5 * numpy.exp(-xi_r_ij**2) * nj_rij / rij**3
        dD_dri[diag] = 0.0

        rij = numpy.expand_dims(rij, axis=-1)
        nj_rij = numpy.expand_dims(nj_rij, axis=-1)
        nj = numpy.expand_dims(norm_vec, axis=0)
        dD_dri = numpy.expand_dims(dD_dri, axis=-1)

        dD = dD_dri * drij + dS_dr * (-nj/rij + 3.0*nj_rij/rij**2 * drij)

    dSii = None
    if dF is not None:
        dSii_dF = -exponents * (2.0/PI)**0.5 / switch_fun**2
        dSii = numpy.expand_dims(dSii_dF, axis=(1,2)) * dF

    return dD, dS, dSii

def _d1_block_rows(n):
    # a row of the 3 components and the temporaries of get_dD_dS
    return max(1, int(D1_BLOCK_MEMORY * 1e6 / (8 * n * 3 * 8)))

def _map_row_blocks(n, blksize, fn, consume=None):
    '''[fn(i0, i1) for the blocks of rows], over the threads: the kernels of the
    surface matrices are numpy functions of large arrays, which release the
    interpreter lock. The blocks share the memory of one block of blksize rows.

    With consume, consume(fn(i0, i1)) is called for the blocks in their order, as
    the threads return them (a few times the number of threads at a time), and
    nothing is returned. For results that are arrays: the list of all of them,
    one per block of blksize/nthreads rows, grows with the number of threads and
    as n^2 times the size of a result (22 GB for the [3,n,natm] arrays of 13000
    points and 57 atoms on 8 threads).'''
    nthreads = max(1, min(lib.num_threads(), (n + blksize - 1) // blksize))
    blksize = max(1, blksize // nthreads)
    tasks = list(lib.prange(0, n, blksize))
    if nthreads == 1:
        if consume is None:
            return [fn(i0, i1) for i0, i1 in tasks]
        for i0, i1 in tasks:
            consume(fn(i0, i1))
        return None
    from concurrent.futures import ThreadPoolExecutor
    with lib.with_omp_threads(1):
        with ThreadPoolExecutor(nthreads) as pool:
            if consume is None:
                return list(pool.map(lambda t: fn(*t), tasks))
            for k in range(0, len(tasks), 4*nthreads):
                for x in pool.map(lambda t: fn(*t), tasks[k:k+4*nthreads]):
                    consume(x)

def _sum_row_blocks(n, blksize, fn):
    '''sum(_map_row_blocks(n, blksize, fn)) without the list of the blocks' results'''
    total = []
    def add(x):
        if total:
            total[0] += x
        else:
            total.append(numpy.array(x))
    _map_row_blocks(n, blksize, fn, add)
    return total[0]

def _d1_antisym(surface, kind, v, q):
    '''v[i] dX[x,i,j] q[j] summed over j, for each point i, minus the same summed
    over i, for each point j: [n,3], for dX = dS or dD (kind 'S' or 'D') of
    get_dD_dS, by blocks of rows without the [n,n,3] array'''
    n = v.shape[0]
    out = numpy.zeros([n, 3])
    def block(i0, i1):
        dD, dS, _ = get_dD_dS(surface, None, with_D=kind == 'D', rows=(i0, i1))
        dX = dD if kind == 'D' else dS
        out[i0:i1] = v[i0:i1, None] * numpy.einsum('ijx,j->ix', dX, q)
        return numpy.einsum('i,ijx->jx', v[i0:i1], dX)
    out -= _sum_row_blocks(n, _d1_block_rows(n), block) * q[:, None]
    return out

def _d1_antisym_pair(surface, v_d, q_d, v_s, q_s):
    '''_d1_antisym(surface, 'D', v_d, q_d) + _d1_antisym(surface, 'S', v_s, q_s)
    in one pass over the pairs of surface points: get_dD_dS makes dS on the way
    to dD, and the terms of a gradient that are bilinear in the same derivative
    are one term of the sum of their vectors'''
    n = v_d.shape[0]
    out = numpy.zeros([n, 3])
    def block(i0, i1):
        dD, dS, _ = get_dD_dS(surface, None, with_D=True, rows=(i0, i1))
        out[i0:i1] = (v_d[i0:i1, None] * numpy.einsum('ijx,j->ix', dD, q_d)
                      + v_s[i0:i1, None] * numpy.einsum('ijx,j->ix', dS, q_s))
        return numpy.array([numpy.einsum('i,ijx->jx', v_d[i0:i1], dD),
                            numpy.einsum('i,ijx->jx', v_s[i0:i1], dS)])
    back = _sum_row_blocks(n, _d1_block_rows(n), block)
    out -= back[0] * q_d[:, None] + back[1] * q_s[:, None]
    return out

def _charges_of(pcmobj, dm):
    '''The charges and the surface potential of dm in pcmobj._intermediates:
    those it keeps, if they are of dm, or made here without the Fock term of
    the charges, which the derivatives do not take'''
    if not pcmobj._intermediates:
        pcmobj.build()
    dm_cache = pcmobj._intermediates.get('dm', None)
    if dm_cache is not None and numpy.linalg.norm(dm_cache - dm) < 1e-10:
        return
    pcmobj._get_vind(dm, with_vmat=False)

def grad_nuc(pcmobj, dm, q_sym = None):
    mol = pcmobj.mol
    log = logger.new_logger(mol, mol.verbose)
    t1 = (logger.process_clock(), logger.perf_counter())
    _charges_of(pcmobj, dm)

    mol = pcmobj.mol
    if q_sym is None:
        q_sym = pcmobj._intermediates['q_sym']
    gridslice    = pcmobj.surface['gslice_by_atom']
    grid_coords  = pcmobj.surface['grid_coords']
    exponents    = pcmobj.surface['charge_exp']

    atom_coords = mol.atom_coords(unit='B')
    atom_charges = numpy.asarray(mol.atom_charges(), dtype=numpy.float64)
    fakemol_nuc = gto.fakemol_for_charges(atom_coords)
    fakemol = gto.fakemol_for_charges(grid_coords, expnt=exponents**2)

    int2c2e_ip1 = mol._add_suffix('int2c2e_ip1')

    v_ng_ip1 = gto.mole.intor_cross(int2c2e_ip1, fakemol_nuc, fakemol)

    dv_g = numpy.einsum('g,xng->nx', q_sym, v_ng_ip1)
    de = -numpy.einsum('nx,n->nx', dv_g, atom_charges)

    v_ng_ip1 = gto.mole.intor_cross(int2c2e_ip1, fakemol, fakemol_nuc)

    dv_g = numpy.einsum('n,xgn->gx', atom_charges, v_ng_ip1)
    dv_g = numpy.einsum('gx,g->gx', dv_g, q_sym)

    de -= numpy.asarray([numpy.sum(dv_g[p0:p1], axis=0) for p0,p1 in gridslice])
    t1 = log.timer_debug1('grad nuc', *t1)
    return de

def grad_qv(pcmobj, dm, q_sym = None):
    '''
    contributions due to integrals
    '''
    _charges_of(pcmobj, dm)
    mol = pcmobj.mol
    nao = mol.nao
    log = logger.new_logger(mol, mol.verbose)
    t1 = (logger.process_clock(), logger.perf_counter())
    gridslice    = pcmobj.surface['gslice_by_atom']
    if q_sym is None:
        q_sym = pcmobj._intermediates['q_sym']
    grid_coords  = pcmobj.surface['grid_coords']
    exponents    = pcmobj.surface['charge_exp']

    # w[x,i,g] = sum_j (d i j|g) (D_ij + D_ji), one pass over the integrals.
    # The derivative with the AOs of an atom moving is its rows of w with the
    # charges; with a charge moving, (i j|d g) = -(d i j|g) - (i d j|g).
    from pyscf.solvent.pcm import _int1e_grids_deriv
    w, = _int1e_grids_deriv(mol, pcmobj.surface, 'int1e_grids_ip', 3, dms_i=[dm + dm.T])
    dvj = numpy.dot(w, q_sym)
    dq = -w.sum(axis=1) * q_sym
    w = None

    aoslice = mol.aoslice_by_atom()
    dq = numpy.asarray([numpy.sum(dq[:,p0:p1], axis=1) for p0,p1 in gridslice])
    dvj = numpy.asarray([numpy.sum(dvj[:,p0:p1], axis=1) for p0,p1 in aoslice[:,2:]])
    de = dq + dvj
    t1 = log.timer_debug1('grad qv', *t1)
    return de


def _grad_solver_ief(surface, fac, v_grids, q, A, D, vK_1, dA, dSii):
    '''v^T K^-1 (dR - dK q) / 2 for dR = fac (dD A + D dA) and
    dK = dS - fac (dD A S + D dA S + D A dS), IEF-PCM and SMD, by atom:

      de = fac/2 d1(D; vK_1, A v) + fac/2 d1(D; vK_1, A S q)
           - 1/2 d1(S; vK_1, q) + fac/2 d1(S; vK_1 D A, q) + the terms of dA and
           of the diagonal of dS,

    d1 of _d1_antisym. The two terms with dD are one of the sum of their second
    vectors and the two with dS one of the sum of their first, and dS is made on
    the way to dD: one pass over the pairs of surface points (_d1_antisym_pair)
    in place of four; S q by blocks of rows (_S_dot), without the matrix S.
    dA and dSii are [3,n,natm].'''
    gridslice = surface['gslice_by_atom']
    vK_1_D = vK_1.dot(D)
    # v K^-1 (D*A): the columns of D scaled by the areas, without the [n,n] product
    vK_1_DA = vK_1_D * A
    Sq = _S_dot(surface, q)
    d1 = _d1_antisym_pair(surface, 0.5*fac * vK_1, A * (v_grids + Sq),
                          -0.5 * (vK_1 - fac * vK_1_DA), q)
    de = numpy.asarray([numpy.sum(d1[p0:p1], axis=0) for p0,p1 in gridslice])
    de += 0.5*fac * numpy.einsum('j,xjn->nx', vK_1_D * (v_grids + Sq), dA)
    de -= 0.5 * numpy.einsum('i,xin->nx', (vK_1 - fac * vK_1_DA) * q, dSii)
    return de

def grad_solver(pcmobj, dm):
    '''
    dE = 0.5*v* d(K^-1 R) *v + q*dv
    v^T* d(K^-1 R)v = v^T*K^-1(dR - dK K^-1R)v = v^T K^-1(dR - dK q)
    '''
    mol = pcmobj.mol
    log = logger.new_logger(mol, mol.verbose)
    t1 = (logger.process_clock(), logger.perf_counter())
    _charges_of(pcmobj, dm)

    gridslice    = pcmobj.surface['gslice_by_atom']
    v_grids      = pcmobj._intermediates['v_grids']
    A            = pcmobj._intermediates['A']
    D            = pcmobj._intermediates['D']
    q            = pcmobj._intermediates['q']

    vK_1 = _K_solve(pcmobj, v_grids, trans=True)

    dF, dA = get_dF_dA(pcmobj.surface, pcmobj.surface_discretization_method)

    with_D = pcmobj.method.upper() in ['IEF-PCM', 'IEFPCM', 'SS(V)PE']
    # dS and dD by blocks of rows in _d1_antisym; the diagonal's derivative here
    exponents = pcmobj.surface['charge_exp']
    dSii = numpy.expand_dims(-exponents * (2.0/PI)**0.5 / pcmobj.surface['switch_fun']**2, axis=(1,2)) * dF
    surface = pcmobj.surface

    epsilon = pcmobj.eps

    #de_dF = v0 * -dSii_dF * q
    #de += 0.5*numpy.einsum('i,inx->nx', de_dF, dF)
    # dQ = v^T K^-1 (dR - dK K^-1 R) v
    de = numpy.zeros([pcmobj.mol.natm,3])
    if pcmobj.method.upper() in ['C-PCM', 'CPCM', 'COSMO']:
        dSii = dSii.transpose([2,0,1])

        # dR = 0, dK = dS
        de_dS = 0.5*_d1_antisym(surface, 'S', vK_1, q)
        de -= numpy.asarray([numpy.sum(de_dS[p0:p1], axis=0) for p0,p1, in gridslice])
        de -= 0.5*numpy.einsum('i,xij->jx', vK_1*q, dSii) # 0.5*numpy.einsum('i,xij,i->jx', vK_1, dSii, q)

    elif pcmobj.method.upper() in ['IEF-PCM', 'IEFPCM']:
        dSii = dSii.transpose([2,0,1])
        dA = dA.transpose([2,0,1])

        # dR = f_eps/(2*pi) * (dD*A + D*dA)
        # dK = dS - f_eps/(2*pi) * (dD*A*S + D*dA*S + D*A*dS)
        f_epsilon = (epsilon - 1.0)/(epsilon + 1.0)
        fac = f_epsilon/(2.0*PI)
        de += _grad_solver_ief(surface, fac, v_grids, q, A, D, vK_1, dA, dSii)

    elif pcmobj.method.upper() in ['SS(V)PE']:
        dSii = dSii.transpose([2,0,1])
        dA = dA.transpose([2,0,1])

        # dR = f_eps/(2*pi) * (dD*A + D*dA),
        # dK = dS - f_eps/(4*pi) * (dD*A*S + D*dA*S + D*A*dS + dS*A*DT + S*dA*DT + S*A*dDT)
        f_epsilon = (epsilon - 1.0)/(epsilon + 1.0)
        fac_R = f_epsilon/(2.0*PI)

        Av = A*v_grids
        de_dR = 0.5*fac_R * _d1_antisym(surface, 'D', vK_1, Av)
        de_dR  = numpy.asarray([numpy.sum(de_dR[p0:p1], axis=0) for p0,p1 in gridslice])

        vK_1_D = vK_1.dot(D)
        vK_1_Dv = vK_1_D * v_grids
        de_dR += 0.5*fac_R * numpy.einsum('j,xjn->nx', vK_1_Dv, dA)

        de_dS0 = 0.5*_d1_antisym(surface, 'S', vK_1, q)
        de_dS0  = numpy.asarray([numpy.sum(de_dS0[p0:p1], axis=0) for p0,p1 in gridslice])

        vK_1_q = vK_1 * q
        de_dS0 += 0.5*numpy.einsum('i,xin->nx', vK_1_q, dSii)

        # v K^-1 (D*A): the columns of D scaled by the areas, without the [n,n] product
        vK_1_DA = vK_1_D * A
        de_dS1 = 0.5*_d1_antisym(surface, 'S', vK_1_DA, q)
        de_dS1  = numpy.asarray([numpy.sum(de_dS1[p0:p1], axis=0) for p0,p1 in gridslice])
        vK_1_DAq = vK_1_DA*q
        de_dS1 += 0.5*numpy.einsum('j,xjn->nx', vK_1_DAq, dSii)

        DT_q = numpy.dot(D.T, q)
        ADT_q = A * DT_q
        de_dS1_T = 0.5*_d1_antisym(surface, 'S', vK_1, ADT_q)
        de_dS1_T  = numpy.asarray([numpy.sum(de_dS1_T[p0:p1], axis=0) for p0,p1 in gridslice])
        vK_1_ADT_q = vK_1 * ADT_q
        de_dS1_T += 0.5*numpy.einsum('j,xjn->nx', vK_1_ADT_q, dSii)

        S = pcmobj._intermediates['S']
        Sq = numpy.dot(S, q)
        ASq = A*Sq
        de_dD = 0.5*_d1_antisym(surface, 'D', vK_1, ASq)
        de_dD  = numpy.asarray([numpy.sum(de_dD[p0:p1], axis=0) for p0,p1 in gridslice])

        vK_1_S = numpy.dot(vK_1, S)
        S = None
        vK_1_SA = vK_1_S * A
        # the transpose of dD with a minus sign: the two vectors change places
        de_dD_T = 0.5*_d1_antisym(surface, 'D', q, vK_1_SA)
        de_dD_T  = numpy.asarray([numpy.sum(de_dD_T[p0:p1], axis=0) for p0,p1 in gridslice])

        de_dA = 0.5*numpy.einsum('j,xjn->nx', vK_1_D*Sq, dA)

        de_dA_T = 0.5*numpy.einsum('j,xjn->nx', vK_1_S*DT_q, dA)

        fac_K = f_epsilon/(4.0*PI)
        de_dK = de_dS0 - fac_K * (de_dD + de_dA + de_dS1 + de_dD_T + de_dA_T + de_dS1_T)
        de += de_dR - de_dK

    else:
        raise RuntimeError(f"Unknown implicit solvent model: {pcmobj.method}")
    t1 = log.timer_debug1('grad solver', *t1)
    return de

def make_grad_object(base_method):
    '''Create nuclear gradients object with solvent contributions for the given
    solvent-attached method based on its gradients method in vaccum
    '''
    from pyscf.solvent._attach_solvent import _Solvation
    if isinstance(base_method, rhf_grad.GradientsBase):
        # For backward compatibility. The input argument is a gradient object in
        # previous implementations.
        base_method = base_method.base

    # Must be a solvent-attached method
    assert isinstance(base_method, _Solvation)
    with_solvent = base_method.with_solvent
    if with_solvent.frozen:
        raise RuntimeError('Frozen solvent model is not available for energy gradients')

    # create the Gradients in vacuum. Cannot call super().Gradients() here
    # because other dynamic corrections might be applied to the base_method.
    # Calling super().Gradients might discard these corrections.
    vac_grad = base_method.undo_solvent().Gradients()
    # The base method for vac_grad discards the with_solvent. Change its base to
    # the solvent-attached base method
    vac_grad.base = base_method
    name = with_solvent.__class__.__name__ + vac_grad.__class__.__name__
    return lib.set_class(WithSolventGrad(vac_grad),
                         (WithSolventGrad, vac_grad.__class__), name)

class WithSolventGrad:
    _keys = {'de_solvent', 'de_solute'}

    def __init__(self, grad_method):
        self.__dict__.update(grad_method.__dict__)
        self.de_solvent = None
        self.de_solute = None

    def undo_solvent(self):
        cls = self.__class__
        name_mixin = self.base.with_solvent.__class__.__name__
        obj = lib.view(self, lib.drop_class(cls, WithSolventGrad, name_mixin))
        del obj.de_solvent
        del obj.de_solute
        return obj

    def to_gpu(self):
        from pyscf.lib.misc import to_gpu
        from pyscf.tdscf.rhf import TDBase
        # Only PCM and SMD are available on GPU.
        # FIXME: The SMD class is a child class of PCM now. Additional check for
        # SMD should be made if SMD is refactored as an independent class
        assert isinstance(self.base.with_solvent, PCM)
        if isinstance(self, TDBase):
            raise NotImplementedError('.to_gpu() for PCM-TDDFT')
        return to_gpu(self, self.base.to_gpu().Gradients())

    def kernel(self, *args, dm=None, atmlst=None, **kwargs):
        logger.debug(self, 'Compute gradients from solutes')
        self.de_solute = super().kernel(*args, **kwargs)

        if dm is None:
            dm = self.base.make_rdm1(ao_repr=True)
        if dm.ndim == 3:
            dm = dm[0] + dm[1]

        logger.debug(self, 'Compute gradients from solvents')
        self.de_solvent = self.base.with_solvent.grad(dm)
        self.de = self.de_solute + self.de_solvent

        if self.verbose >= logger.NOTE:
            logger.note(self, '--------------- %s (+%s) gradients ---------------',
                        self.base.__class__.__name__,
                        self.base.with_solvent.__class__.__name__)
            rhf_grad._write(self, self.mol, self.de, self.atmlst)
            logger.note(self, '----------------------------------------------')
        return self.de

    def _finalize(self):
        # disable _finalize. It is called in grad_method.kernel method
        # where self.de was not yet initialized.
        pass
