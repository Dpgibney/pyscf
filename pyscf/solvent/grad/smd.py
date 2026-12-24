# Copyright 2023 The GPU4PySCF Authors. All Rights Reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

'''
Gradient of SMD solvent model, copied from GPU4PySCF with modification for CPU
'''
# pylint: disable=C0103

import numpy as np
from pyscf import lib
from pyscf.grad import rhf as rhf_grad

from pyscf.solvent import smd
from pyscf.solvent.pcm import _K_solve
from pyscf.solvent.grad import pcm as pcm_grad
from pyscf.lib import logger

def grad_solver(pcmobj, dm):
    '''
    dE = 0.5*v* d(K^-1 R) *v + q*dv
    v^T* d(K^-1 R)v = v^T*K^-1(dR - dK K^-1R)v = v^T K^-1(dR - dK q)

    As the IEF-PCM branch of pcm_grad.grad_solver: the derivatives of S and D
    are contracted by blocks of rows in one pass over the pairs of surface
    points (pcm_grad._grad_solver_ief) instead of held as [n,n,3] arrays,
    which with their temporaries are about 25 [n,n] arrays (45 GB for 15000
    surface points), and K^-T v comes from the factorization of K that the SCF
    keeps.
    '''
    mol = pcmobj.mol
    log = logger.new_logger(mol, mol.verbose)
    t1 = (logger.process_clock(), logger.perf_counter())
    pcm_grad._charges_of(pcmobj, dm)

    surface      = pcmobj.surface
    v_grids      = pcmobj._intermediates['v_grids']
    A            = pcmobj._intermediates['A']
    D            = pcmobj._intermediates['D']
    q            = pcmobj._intermediates['q']

    vK_1 = _K_solve(pcmobj, v_grids, trans=True)

    dF, dA = pcm_grad.get_dF_dA(surface)
    # the derivative of the diagonal of S; the rest of dS and dD in _d1_antisym
    dSii = np.expand_dims(-surface['charge_exp'] * (2.0/np.pi)**0.5
                          / surface['switch_fun']**2, axis=(1,2)) * dF
    dSii = dSii.transpose([2,0,1])
    dA = dA.transpose([2,0,1])

    solvent_descriptors = pcmobj.solvent_descriptors or smd.solvent_db[pcmobj.solvent]
    epsilon = pcmobj.eps or solvent_descriptors[5]

    # dQ = v^T K^-1 (dR - dK K^-1 R) v
    # IEF-PCM and SS(V)PE formally are the same in gradient calculation
    # dR = f_eps/(2*pi) * (dD*A + D*dA),
    # dK = dS - f_eps/(2*pi) * (dD*A*S + D*dA*S + D*A*dS)
    f_epsilon = (epsilon - 1.0)/(epsilon + 1.0)
    fac = f_epsilon/(2.0*np.pi)
    de = pcm_grad._grad_solver_ief(surface, fac, v_grids, q, A, D, vK_1, dA, dSii)

    t1 = log.timer_debug1('grad solver', *t1)
    return de

def get_cds(smdobj):
    return smd.get_cds_legacy(smdobj)[1]

make_grad_object = pcm_grad.make_grad_object
