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

'''HessianBase.sgx_deriv: the exchange terms at fixed orbitals by seminumerical exchange, the
Coulomb terms by RI-J'''

import unittest
import numpy
from pyscf import gto, scf, dft, df, lib
from pyscf.hessian import rhf as rhf_hess
from pyscf.hessian import rks as rks_hess


def setUpModule():
    global mol, molu, mfs, hess0
    mol = gto.M(atom='O 0 0.7 -0.1; O 0 -0.7 -0.1; H 0.8 0.9 0.5; H -0.7 -0.95 0.6',
                basis='def2-svp', verbose=0)
    molu = gto.M(atom='N 0 0 0.1; H 0.95 0 -0.3; H -0.4 0.85 -0.35', basis='def2-svp',
                 spin=1, verbose=0)
    mfs = {}
    hess0 = {}

def tearDownModule():
    global mol, molu, mfs, hess0
    del mol, molu, mfs, hess0

def scf_of(key):
    '''The SCF of (molecule, xc) and its Hessian with the exact terms'''
    if key not in mfs:
        m, xc = key
        mf = (dft.UKS if m.spin else dft.RKS)(m, xc=xc)
        mf.grids.level = 1
        mf.conv_tol = 1e-11
        if mf.do_nlc():
            mf.nlcgrids.level = 0
        mfs[key] = mf.run()
        hess0[key] = mf.Hessian().kernel()
    return mfs[key], hess0[key]


class KnownValues(unittest.TestCase):
    def test_rks(self):
        mf, h0 = scf_of((mol, 'wb97x'))
        hobj = mf.Hessian()
        hobj.sgx_deriv = True
        h2 = hobj.kernel()
        self.assertLess(abs(h2 - h0).max(), 5e-6)
        self.assertAlmostEqual(abs(h2 - h2.transpose(1,0,3,2)).max(), 0, 9)
        hobj.sgx_deriv_level = 3
        h3 = hobj.kernel()
        self.assertLess(abs(h3 - h0).max(), 1e-6)
        # the exchange part of H1 as AO matrices
        with lib.temporary_env(rks_hess, H1_OCC=False):
            h = hobj.kernel()
        self.assertAlmostEqual(abs(h - h3).max(), 0, 8)
        # make_h1 by itself, not after partial_hess_elec
        h1 = hobj.make_h1(mf.mo_coeff, mf.mo_occ)
        h1s, h1occ = rks_hess._make_h1_split(hobj, mf.mo_coeff, mf.mo_occ)
        mocc = mf.mo_coeff[:,mf.mo_occ>0]
        for ia in range(mol.natm):
            self.assertAlmostEqual(abs(h1[ia].dot(mocc) - h1s[ia].dot(mocc) - h1occ[ia]).max(), 0, 9)
        # a part of the atoms
        atmlst = [0, 2]
        hobj.sgx_deriv_auxbasis = 'aug_etb'
        hr = hobj.kernel()
        h = hobj.kernel(atmlst=atmlst)
        # (as close as with the exact terms: the CPHF equations of fewer atoms)
        self.assertAlmostEqual(abs(h - hr[numpy.ix_(atmlst, atmlst)]).max(), 0, 7)
        self.assertLess(abs(hr - h0).max(), 3e-4)

    def test_uks(self):
        mf, h0 = scf_of((molu, 'wb97x'))
        hobj = mf.Hessian()
        hobj.sgx_deriv = True
        h2 = hobj.kernel()
        self.assertLess(abs(h2 - h0).max(), 5e-6)
        with lib.temporary_env(rks_hess, H1_OCC=False):
            h = hobj.kernel()
        self.assertAlmostEqual(abs(h - h2).max(), 0, 8)
        hobj.sgx_deriv_auxbasis = 'aug_etb'
        h = hobj.kernel()
        self.assertLess(abs(h - h0).max(), 5e-5)
        self.assertGreater(abs(h - h2).max(), 1e-8)

    def test_global_hybrid_and_nlc(self):
        mf, h0 = scf_of((mol, 'b3lyp'))
        hobj = mf.Hessian()
        hobj.sgx_deriv = True
        self.assertLess(abs(hobj.kernel() - h0).max(), 5e-6)
        mf, h0 = scf_of((molu, 'wb97m-v'))
        hobj = mf.Hessian()
        hobj.sgx_deriv = True
        hobj.sgx_deriv_auxbasis = 'aug_etb'
        hobj.sgx_response = True
        hobj.sgx_response_auxbasis = 'aug_etb'
        self.assertLess(abs(hobj.kernel() - h0).max(), 1e-4)

    def test_pure_functional(self):
        # nothing to do without exact exchange and an auxiliary basis
        mf, h0 = scf_of((mol, 'pbe'))
        hobj = mf.Hessian()
        hobj.sgx_deriv = True
        self.assertAlmostEqual(abs(hobj.kernel() - h0).max(), 0, 9)
        hobj.sgx_deriv_auxbasis = 'aug_etb'
        h = hobj.kernel()
        self.assertLess(abs(h - h0).max(), 3e-4)
        self.assertGreater(abs(h - h0).max(), 1e-8)
        # the exact terms are the limit of the fitting basis
        hobj.sgx_deriv_auxbasis = df.aug_etb(mol, 1.5)
        self.assertLess(abs(hobj.kernel() - h0).max(), 3e-5)
        # the RI-J terms as AO matrices from make_h1
        hobj.sgx_deriv_auxbasis = None
        h1 = hobj.make_h1(mf.mo_coeff, mf.mo_occ)
        hobj.sgx_deriv_auxbasis = 'aug_etb'
        h1j = hobj.make_h1(mf.mo_coeff, mf.mo_occ)
        self.assertLess(abs(numpy.array(h1j) - numpy.array(h1)).max(), 1e-3)

    def test_auxbasis_keyword(self):
        # 'aug_etb' is df.hessian.rij.aug_etb_deriv, the even-tempered basis with
        # the functions of the density's derivative. H + H2, whose atoms have
        # no neighbour with more fitting functions: with df.aug_etb itself the
        # bending mode is 1 cm^-1 low
        mol1 = gto.M(atom='H 0 0 -0.93; H 0 0 0; H 0 0 0.93', basis='def2-tzvp',
                     spin=1, verbose=0)
        mf = dft.UKS(mol1, xc='wb97x')
        mf.grids.level = 1
        mf.run(conv_tol=1e-11)
        h0 = mf.Hessian().kernel()
        hobj = mf.Hessian()
        hobj.sgx_deriv = True
        for auxbasis in ('aug_etb', 'AUG-ETB'):
            hobj.sgx_deriv_auxbasis = auxbasis
            self.assertLess(abs(hobj.kernel() - h0).max(), 1e-6)
        hobj.sgx_deriv_auxbasis = df.aug_etb(mol1)
        self.assertGreater(abs(hobj.kernel() - h0).max(), 2e-5)

    def test_grid_response_and_solvent(self):
        mf = dft.RKS(mol, xc='wb97x').PCM()
        mf.grids.level = 1
        mf.with_solvent.lebedev_order = 11
        mf.conv_tol = 1e-11
        mf.run()
        hobj = mf.Hessian()
        hobj.grid_response = True
        h0 = hobj.kernel()
        hobj.sgx_deriv = True
        self.assertLess(abs(hobj.kernel() - h0).max(), 5e-6)
        hobj.sgx_deriv_auxbasis = 'aug_etb'
        self.assertLess(abs(hobj.kernel() - h0).max(), 3e-4)

    def test_not_implemented(self):
        mf = scf.RHF(mol).run()
        hobj = mf.Hessian()
        hobj.sgx_deriv = True
        self.assertRaises(NotImplementedError, hobj.kernel)
        mfu = scf.UHF(molu).run()
        hobj = mfu.Hessian()
        hobj.sgx_deriv = True
        self.assertRaises(NotImplementedError, hobj.kernel)
        mf = dft.RKS(mol, xc='b3lyp').density_fit().run()
        hobj = mf.Hessian()
        hobj.sgx_deriv = True
        self.assertRaises(NotImplementedError, hobj.kernel)

    def test_cart(self):
        # Cartesian functions: the J-engine does not take them, the Coulomb terms are exact
        mol1 = gto.M(atom='O 0 0 0.1; H 0 0.76 -0.47; H 0.1 -0.76 -0.45', basis='def2-svp',
                     cart=True, verbose=0)
        mf = dft.RKS(mol1, xc='b3lyp')
        mf.grids.level = 1
        mf.run(conv_tol=1e-11)
        hobj = mf.Hessian()
        hobj.sgx_deriv = True
        h = hobj.kernel()
        self.assertLess(abs(h - mf.Hessian().kernel()).max(), 5e-6)
        hobj.sgx_deriv_auxbasis = 'aug_etb'
        hobj.verbose = 0
        self.assertAlmostEqual(abs(hobj.kernel() - h).max(), 0, 9)


if __name__ == "__main__":
    print("Full Tests for sgx_deriv of Hessians")
    unittest.main()
