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

import unittest
import numpy
from pyscf import gto, scf, dft, df, lib
from pyscf.df.hessian import rij
from pyscf.hessian import rhf as rhf_hess


def setUpModule():
    global mol, dm, auxbasis
    mol = gto.M(atom='O 0 0.7 -0.1; O 0 -0.7 -0.1; H 0.8 0.9 0.5; H -0.7 -0.95 0.6',
                basis='def2-svp', verbose=0)
    auxbasis = 'def2-universal-jfit'
    mf = dft.RKS(mol, xc='pbe').density_fit(auxbasis=auxbasis)
    mf.grids.level = 1
    mf.kernel()
    dm = mf.make_rdm1()

def tearDownModule():
    global mol, dm
    del mol, dm


def dense_j(mol, dm, auxbasis):
    '''The RI-J matrix of dm and the gradient of 1/2 tr(D J) at fixed D from arrays of the
    three-index integrals'''
    auxmol = df.addons.make_auxmol(mol, auxbasis)
    int3c = df.incore.aux_e2(mol, auxmol, 'int3c2e', aosym='s1')
    v = auxmol.intor('int2c2e')
    c = numpy.linalg.solve(v, numpy.einsum('ijp,ij->p', int3c, dm))
    vj = numpy.einsum('ijp,p->ij', int3c, c)
    ip1 = df.incore.aux_e2(mol, auxmol, 'int3c2e_ip1', aosym='s1', comp=3)
    ip2 = df.incore.aux_e2(mol, auxmol, 'int3c2e_ip2', aosym='s1', comp=3)
    v1 = auxmol.intor('int2c2e_ip1', comp=3)
    g = numpy.zeros((mol.natm, 3))
    aos, auxs = mol.aoslice_by_atom(), auxmol.aoslice_by_atom()
    for ia in range(mol.natm):
        p0, p1 = aos[ia,2:]
        q0, q1 = auxs[ia,2:]
        gx = -2 * numpy.einsum('xijp,ij->xp', ip1[:,p0:p1], dm[p0:p1])
        gx[:,q0:q1] -= numpy.einsum('xijp,ij->xp', ip2[:,:,:,q0:q1], dm)
        vx = numpy.zeros((3, auxmol.nao))
        vx[:,q0:q1] -= numpy.einsum('xpq,q->xp', v1[:,q0:q1], c)
        vx -= numpy.einsum('xqp,q->xp', v1[:,q0:q1], c[q0:q1])
        g[ia] = gx.dot(c) - .5 * vx.dot(c)
    return vj, g

def finite_difference(mol, dm, auxbasis, h=2e-3):
    natm, nao = mol.natm, mol.nao
    coords = mol.atom_coords()
    vj = numpy.empty((natm, 3, nao, nao))
    ej = numpy.empty((natm, natm, 3, 3))
    def central(ia, x, step):
        res = []
        for s in (1, -1):
            c = coords.copy()
            c[ia,x] += s * step
            res.append(dense_j(mol.set_geom_(c, unit='Bohr', inplace=False), dm, auxbasis))
        return (res[0][0] - res[1][0]) / (2 * step), (res[0][1] - res[1][1]) / (2 * step)
    for ia in range(natm):
        for x in range(3):
            # without the h^2 term of the central differences
            a1, b1 = central(ia, x, h)
            a2, b2 = central(ia, x, 2 * h)
            vj[ia,x] = (4 * a1 - a2) / 3
            ej[:,ia,:,x] = (4 * b1 - b2) / 3
    return ej, vj


class KnownValues(unittest.TestCase):
    def test_finite_difference(self):
        auxmol = df.addons.make_auxmol(mol, auxbasis)
        ej, vj = rij.get_j_deriv(mol, auxmol, dm)
        ej0, vj0 = finite_difference(mol, dm, auxbasis)
        self.assertAlmostEqual(abs(vj - vj0).max(), 0, 8)
        self.assertAlmostEqual(abs(ej - ej0).max(), 0, 8)
        self.assertAlmostEqual(abs(ej - ej.transpose(1,0,3,2)).max(), 0, 12)
        self.assertAlmostEqual(abs(vj - vj.transpose(0,1,3,2)).max(), 0, 12)
        self.assertAlmostEqual(lib.fp(ej), lib.fp(ej0), 7)

    def test_parts(self):
        auxmol = df.addons.make_auxmol(mol, auxbasis)
        ej, vj = rij.get_j_deriv(mol, auxmol, dm)
        ej1, vj1 = rij.get_j_deriv(mol, auxmol, dm, with_vj=False)
        self.assertIsNone(vj1)
        self.assertAlmostEqual(abs(ej1 - ej).max(), 0, 12)
        # added to the matrices of each atom
        out = [numpy.ones((mol.natm, 3, mol.nao, mol.nao)),
               [numpy.zeros((3, mol.nao, mol.nao)) for ia in range(mol.natm)]]
        with lib.temporary_env(rij, MANY_MEMORY=.05):
            ej1, vj1 = rij.get_j_deriv(mol, auxmol, dm, with_ej=False, vj_out=out)
        self.assertIsNone(ej1)
        self.assertIsNone(vj1)
        self.assertAlmostEqual(abs(out[0] - 1 - vj).max(), 0, 11)
        self.assertAlmostEqual(abs(numpy.array(out[1]) - vj).max(), 0, 11)

    def test_diffuse_basis(self):
        mol1 = gto.M(atom='N 0 0 0.1; H 0.94 0 -0.27; H -0.47 0.81 -0.27; H -0.47 -0.81 -0.3',
                     basis='def2-tzvpd', verbose=0)
        aux = df.aug_etb(mol1)
        dm1 = dft.RKS(mol1, xc='pbe').density_fit().run(conv_tol=1e-6).make_rdm1()
        ej, vj = rij.get_j_deriv(mol1, df.addons.make_auxmol(mol1, aux), dm1)
        ej0, vj0 = finite_difference(mol1, dm1, aux)
        self.assertAlmostEqual(abs(vj - vj0).max(), 0, 8)
        self.assertAlmostEqual(abs(ej - ej0).max(), 0, 8)

    def test_aug_etb_deriv(self):
        # H + H2: no atom has a neighbour with more fitting functions than its
        # own. The second derivatives hold the Coulomb energy of the fitted
        # derivative of the density, which the functions of df.aug_etb do not
        # span: they are too low
        mol1 = gto.M(atom='H 0 0 -0.93; H 0 0 0; H 0.05 0 0.95', basis='def2-tzvp',
                     spin=1, verbose=0)
        dm1 = scf.UHF(mol1).run(conv_tol=1e-10).make_rdm1().sum(axis=0)
        ej0 = rhf_hess._partial_hess_2e(mol1, dm1, [dm1], 1, range(mol1.natm), with_k=False)[0]

        def nshl(aux):
            return [sum(1 for b in aux['H'] if b[0] == l) for l in range(5)]
        aux0 = df.aug_etb(mol1)
        aux1 = rij.aug_etb_deriv(mol1)
        # each angular momentum with the exponents of the one below, and one more
        n0 = nshl(aux0)
        self.assertEqual(n0[3:], [0, 0])
        self.assertEqual(nshl(aux1), [n0[0], n0[0], n0[1], n0[2], 0])
        err = []
        for aux in (aux0, aux1):
            ej = rij.get_j_deriv(mol1, df.addons.make_auxmol(mol1, aux), dm1, with_vj=False)[0]
            err.append(ej - ej0)
        self.assertGreater(abs(err[0]).max(), 2e-5)
        self.assertLess(err[0].flat[abs(err[0]).argmax()], 0)
        self.assertLess(abs(err[1]).max(), 2e-7)
        # the ratio of the exponents
        n1 = nshl(rij.aug_etb_deriv(mol1, 1.6))
        self.assertGreater(n1[1], n0[0])
        self.assertEqual(n1[4], 0)
        # a basis for every element of the molecule
        self.assertEqual(set(rij.aug_etb_deriv(mol)), {'O', 'H'})

    def test_cart(self):
        mol1 = mol.copy()
        mol1.cart = True
        auxmol = df.addons.make_auxmol(mol, auxbasis)
        self.assertRaises(NotImplementedError, rij.get_j_deriv, mol1, auxmol, numpy.eye(mol1.nao))


if __name__ == "__main__":
    print("Full Tests for the RI-J terms of Hessians")
    unittest.main()
