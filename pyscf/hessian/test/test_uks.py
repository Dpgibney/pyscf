#!/usr/bin/env python
# Copyright 2014-2018 The PySCF Developers. All Rights Reserved.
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
from pyscf import gto, dft, lib
from pyscf import grad, hessian
try:
    from pyscf.dispersion import dftd3, dftd4
except (ImportError, OSError):
    dftd3 = dftd4 = None

def setUpModule():
    global mol, h4
    mol = gto.Mole()
    mol.verbose = 5
    mol.output = '/dev/null'
    mol.atom.extend([
        ["O" , (0. , 0.     , 0.)],
        [1   , (0. , -0.757 , 0.587)],
        [1   , (0. , 0.757  , 0.587)] ])
    mol.basis = '6-31g'
    mol.charge = 1
    mol.spin = 1
    mol.build()

    h4 = gto.Mole()
    h4.verbose = 0
    h4.output = '/dev/null'
    h4.atom = [
        [1 , (1. ,  0.     , 0.000)],
        [1 , (0. ,  1.     , 0.000)],
        [1 , (0. , -1.517  , 1.177)],
        [1 , (0. ,  1.517  , 1.177)]]
    h4.basis = '631g'
    h4.spin = 2
    h4.unit = 'B'
    h4.build()

def tearDownModule():
    global mol, h4
    mol.stdout.close()
    h4.stdout.close()
    del mol, h4

def finite_diff(mf):
    mol = mf.mol
    mfs = mf.Gradients().set(grid_response=True).as_scanner()
    def grad_full(ia, inc):
        coord = mol.atom_coord(ia).copy()
        ptr = mol._atm[ia,gto.PTR_COORD]
        de = []
        for i in range(3):
            mol._env[ptr+i] = coord[i] + inc
            e1a = mfs(mol.copy())[1]
            mol._env[ptr+i] = coord[i] - inc
            e1b = mfs(mol.copy())[1]
            mol._env[ptr+i] = coord[i]
            de.append((e1a-e1b)/(2*inc))
        return de
    natm = mol.natm
    e2ref = [grad_full(ia, .5e-3) for ia in range(mol.natm)]
    e2ref = numpy.asarray(e2ref).reshape(natm,3,natm,3).transpose(0,2,1,3)
    return e2ref

def finite_partial_diff(mf):
    # \partial^2 E / \partial R \partial R'
    mol = mf.mol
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
    natm = mol.natm
    e2ref = [grad_partial_R(ia, .5e-3) for ia in range(mol.natm)]
    e2ref = numpy.asarray(e2ref).reshape(natm,3,natm,3).transpose(0,2,1,3)
    return e2ref

class KnownValues(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_grids = dft.radi.ATOM_SPECIFIC_TREUTLER_GRIDS
        dft.radi.ATOM_SPECIFIC_TREUTLER_GRIDS = False

    @classmethod
    def tearDownClass(cls):
        dft.radi.ATOM_SPECIFIC_TREUTLER_GRIDS = cls.original_grids

    def test_grid_response(self):
        # As test_rks.test_grid_response for a radical
        from pyscf.hessian.test.test_rks import finite_diff_rows
        mol1 = gto.M(atom='C 0 0 0; H 0 0.93 0.45; H 0.1 -0.93 0.5; Cl 0 0.1 -1.75', basis='def2-svp', spin=1,
                     verbose=0)
        for xc, df in (('b3lyp', False), ('m06l', True), ('wb97m-v', False)):
            with self.subTest(xc=xc, df=df):
                mf = dft.UKS(mol1, xc=xc)
                if df:
                    mf = mf.density_fit()
                mf.grids.atom_grid = (30, 110)
                mf.nlcgrids.atom_grid = (20, 50)
                mf.conv_tol = 1e-13
                mf.conv_tol_grad = 1e-10
                mf.kernel()
                hobj = mf.Hessian().set(grid_response=True, cphf_residual_tol=1e-8)
                if df:
                    hobj.auxbasis_response = 2
                hess = hobj.kernel()
                ref = finite_diff_rows(mf, 3)
                self.assertAlmostEqual(abs(hess[3] - ref).max(), 0, 6)
                self.assertAlmostEqual(abs(hess.sum(axis=0)).max(), 0, 8)

    def test_exc_deriv2(self):
        # As test_rks.test_exc_deriv2 for the two spin densities of a radical
        from pyscf.hessian import rks as rks_hess
        from pyscf.hessian import uks as uks_hess
        mol1 = gto.M(atom='O 0 0 0.1; H 0 .76 .58; H 0.1 -.8 .5; O 0 9 0.1; H .7 9.6 0', spin=1,
                     basis='6-31g*', verbose=0)
        natm = mol1.natm
        for xc in ('lda,vwn', 'pbe', 'tpss'):
            with self.subTest(xc=xc):
                mf = dft.UKS(mol1, xc=xc)
                mf.grids.atom_grid = (30, 110)
                mf.kernel()
                hobj = mf.Hessian()
                mo_coeff, mo_occ = mf.mo_coeff, mf.mo_occ
                dm0 = mf.make_rdm1()
                diag = uks_hess._get_vxc_diag(hobj, mo_coeff, mo_occ, 2000)
                pair = uks_hess._get_vxc_deriv2_dm(hobj, mo_coeff, mo_occ, 2000)
                ref = numpy.zeros((natm,natm,3,3))
                for ia, (p0, p1) in enumerate(mol1.aoslice_by_atom()[:,2:]):
                    for s in range(2):
                        ref[ia,ia] += numpy.einsum('xypq,pq->xy', diag[s][:,:,p0:p1], dm0[s][p0:p1]) * 2
                    for ja in range(ia+1):
                        ref[ia,ja] += (pair[0][ia,ja] + pair[1][ia,ja]) * 2
                    for ja in range(ia):
                        ref[ja,ia] = ref[ia,ja].T
                for mem in (2000, 1e-3):
                    e2, eg = rks_hess._get_exc_deriv2(hobj, mo_coeff, mo_occ, mem, grid_response=False)
                    self.assertTrue(eg is None)
                    self.assertAlmostEqual(abs(e2 - ref).max(), 0, 10)
                e2g, eg = rks_hess._get_exc_deriv2(hobj, mo_coeff, mo_occ, 2000, grid_response=True)
                self.assertAlmostEqual(abs(e2g - ref).max(), 0, 10)
                eg0 = rks_hess._get_exc_deriv2_grid_response(hobj, mo_coeff, mo_occ, 2000, dms=dm0)
                self.assertAlmostEqual(abs(eg - eg0).max(), 0, 12)

    def test_cphf_xc_lowrank(self):
        # The CPHF operator with the XC response from the factors of the dms
        # (vind_mo of the response function, either path) against the one from
        # the dms
        from pyscf.dft import numint
        from pyscf.hessian import uhf as uhf_hess
        numpy.random.seed(2)
        # H2+: no beta electrons
        h2p = gto.M(atom='H 0 0 0; H 0 0 .74', basis='6-31g', charge=1, spin=1)
        for m, xc in ((mol, 'lda,vwn'), (mol, 'b3lyp'), (mol, 'r2scan'), (h2p, 'pbe')):
            mf = dft.UKS(m, xc=xc).run(conv_tol=1e-8)
            mo, occ = mf.mo_coeff, mf.mo_occ
            nov = sum(c.shape[1] * (o > 0).sum() for c, o in zip(mo, occ))
            mo1 = numpy.random.random((6, nov)) - .5
            self.assertTrue(hasattr(mf.gen_response(mo, occ, hermi=1), 'vind_mo'))
            with lib.temporary_env(numint, FUSED_XC=False):
                ref = uhf_hess.gen_vind(mf, mo, occ)(mo1)
            for cheaper in (True, False):
                with lib.temporary_env(numint._FusedXC,
                                       lowrank_cheaper=lambda *args, **kwargs: cheaper):
                    v = uhf_hess.gen_vind(mf, mo, occ)(mo1)
                self.assertAlmostEqual(abs(v - ref).max() / abs(ref).max(), 0, 13)

    def test_cphf_xc_single(self):
        # As test_rks.py's: the XC response of the trial vectors of both spins with matrix products in
        # single precision
        from pyscf.dft import numint
        from pyscf.hessian import rhf as rhf_hess
        from pyscf.hessian import uhf as uhf_hess
        numpy.random.seed(3)
        # H2+: no beta electrons
        h2p = gto.M(atom='H 0 0 0; H 0 0 .74', basis='6-31g', charge=1, spin=1)
        for m, xc in ((mol, 'lda,vwn'), (mol, 'b3lyp'), (mol, 'r2scan'), (h2p, 'pbe')):
            mf = dft.UKS(m, xc=xc).run(conv_tol=1e-9)
            mo, occ = mf.mo_coeff, mf.mo_occ
            nov = sum(c.shape[1] * (o > 0).sum() for c, o in zip(mo, occ))
            mo1 = numpy.random.random((6, nov)) - .5
            with lib.temporary_env(numint._FusedXC, lowrank_cheaper=lambda *args, **kwargs: True):
                ref = uhf_hess.gen_vind(mf, mo, occ)(mo1)
                v = uhf_hess.gen_vind(mf, mo, occ, xc_single=True)(mo1)
            err = abs(v - ref).max() / abs(ref).max()
            self.assertTrue(0 < err < 1e-6, err)
        mf = dft.UKS(mol, xc='b3lyp').run(conv_tol=1e-9)
        self.assertTrue(rhf_hess._cphf_xc_single(mf.Hessian(), 1e-4))
        real = numint._FusedXC.uks_fxc_mo
        seen = []
        def spy(self, *args, **kwargs):
            seen.append(kwargs.get('single'))
            return real(self, *args, **kwargs)
        def hess(**kwargs):
            del seen[:]
            return mf.Hessian().set(**kwargs).kernel()
        with lib.temporary_env(numint._FusedXC, lowrank_cheaper=lambda *args, **kwargs: True,
                               uks_fxc_mo=spy):
            ref = hess(cphf_xc_single=False)
            self.assertTrue(seen and all(s is None for s in seen))
            h = hess()
            self.assertTrue(any(isinstance(s, numpy.ndarray) for s in seen))
            self.assertTrue(0 < abs(h - ref).max() < 1e-8, abs(h - ref).max())

    def test_uks_hess_atmlst(self):
        mf = dft.UKS(mol)
        mf.xc = 'pbe0'
        mf.conv_tol = 1e-14
        e0 = mf.kernel()

        atmlst = [0, 1]
        hess_1 = mf.Hessian().kernel()[atmlst][:, atmlst]
        hess_2 = mf.Hessian().kernel(atmlst=atmlst)
        self.assertAlmostEqual(abs(hess_1-hess_2).max(), 0.0, 4)

    def test_finite_diff_lda_hess(self):
        mf = dft.UKS(mol)
        mf.conv_tol = 1e-14
        e0 = mf.kernel()
        hess = mf.Hessian().kernel()
        self.assertAlmostEqual(lib.fp(hess), -0.8503072107510495, 4)

        g_scanner = mf.nuc_grad_method().as_scanner()
        pmol = mol.copy()
        e1 = g_scanner(pmol.set_geom_('O  0. 0. 0.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        e2 = g_scanner(pmol.set_geom_('O  0. 0. -.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        #FIXME: errors seems too big
        self.assertAlmostEqual(abs(hess[0,:,2] - (e1-e2)/2e-4*lib.param.BOHR).max(), 0, 3)

    def test_finite_diff_b3lyp_hess(self):
        mf = dft.UKS(mol)
        mf.conv_tol = 1e-14
        mf.xc = 'b3lyp5'
        e0 = mf.kernel()
        mf.conv_tol_cpscf = 1e-9
        hess = mf.Hessian().kernel()
        self.assertAlmostEqual(lib.fp(hess), -0.8208641727673912, 5)

        g_scanner = mf.nuc_grad_method().as_scanner()
        pmol = mol.copy()
        e1 = g_scanner(pmol.set_geom_('O  0. 0. 0.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        e2 = g_scanner(pmol.set_geom_('O  0. 0. -.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        #FIXME: errors seems too big
        self.assertAlmostEqual(abs(hess[0,:,2] - (e1-e2)/2e-4*lib.param.BOHR).max(), 0, 3)

    @unittest.skipIf(dftd3 is None, "requires the dftd3 library")
    def test_finite_diff_b3lyp_d3_hess_high_cost(self):
        mf = dft.UKS(mol)
        mf.conv_tol = 1e-14
        mf.xc = 'b3lyp'
        mf.disp = 'd3bj'
        mf.kernel()
        hess = mf.Hessian().kernel()

        g_scanner = mf.nuc_grad_method().as_scanner()
        pmol = mol.copy()
        e1 = g_scanner(pmol.set_geom_('O  0. 0. 0.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        e2 = g_scanner(pmol.set_geom_('O  0. 0. -.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        #FIXME: errors seems too big
        self.assertAlmostEqual(abs(hess[0,:,2] - (e1-e2)/2e-4*lib.param.BOHR).max(), 0, 3)

    @unittest.skipIf(dftd4 is None, "requires the dftd4 library")
    def test_finite_diff_b3lyp_d4_hess_high_cost(self):
        mf = dft.UKS(mol)
        mf.conv_tol = 1e-14
        mf.xc = 'b3lyp'
        mf.disp = 'd4'
        mf.kernel()
        hess = mf.Hessian().kernel()

        g_scanner = mf.nuc_grad_method().as_scanner()
        pmol = mol.copy()
        e1 = g_scanner(pmol.set_geom_('O  0. 0. 0.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        e2 = g_scanner(pmol.set_geom_('O  0. 0. -.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        #FIXME: errors seems too big
        self.assertAlmostEqual(abs(hess[0,:,2] - (e1-e2)/2e-4*lib.param.BOHR).max(), 0, 3)

    def test_finite_diff_wb97x_hess(self):
        mf = dft.UKS(mol)
        mf.conv_tol = 1e-14
        mf.xc = 'wb97x'
        e0 = mf.kernel()
        hess = mf.Hessian().kernel()
        self.assertAlmostEqual(lib.fp(hess), -0.8207572641132195, 4)

        g_scanner = mf.nuc_grad_method().as_scanner()
        pmol = mol.copy()
        e1 = g_scanner(pmol.set_geom_('O  0. 0. 0.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        e2 = g_scanner(pmol.set_geom_('O  0. 0. -.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        #FIXME: errors seems too big
        self.assertAlmostEqual(abs(hess[0,:,2] - (e1-e2)/2e-4*lib.param.BOHR).max(), 0, 2)

    def test_finite_diff_m06l_hess(self):
        mf = dft.UKS(mol)
        mf.conv_tol = 1e-14
        mf.xc = 'm06l'
        # Note MGGA hessian is sensitive to grids level
        mf.grids.level = 4
        e0 = mf.kernel()
        hess = mf.Hessian().kernel()
        self.assertAlmostEqual(lib.fp(hess), -0.8108006455574677, 6)

        g_scanner = mf.nuc_grad_method().as_scanner()
        pmol = mol.copy()
        e1 = g_scanner(pmol.set_geom_('O  0. 0. 0.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        e2 = g_scanner(pmol.set_geom_('O  0. 0. -.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        #FIXME: errors seems too big
        self.assertAlmostEqual(abs(hess[0,:,2] - (e1-e2)/2e-4*lib.param.BOHR).max(), 0, 1)

    def test_finite_diff_lda_hess_high_cost(self):
        mf = dft.UKS(h4)
        mf.grids.level = 4
        mf.xc = 'lda,vwn'
        mf.conv_tol = 1e-14
        mf.kernel()
        e2 = mf.Hessian().kernel()
        self.assertAlmostEqual(lib.fp(e2), -0.058957876613586674, 3)
        e2ref = finite_diff(mf)
        self.assertAlmostEqual(abs(e2-e2ref).max(), 0, 4)

    def test_finite_diff_b3lyp_hess_high_cost(self):
        mf = dft.UKS(h4)
        mf.grids.level = 4
        mf.xc = 'b3lyp5'
        mf.conv_tol = 1e-14
        mf.kernel()
        e2 = mf.Hessian().kernel()
        self.assertAlmostEqual(lib.fp(e2), -0.12571388626848667, 4)
        e2ref = finite_diff(mf)
        self.assertAlmostEqual(abs(e2-e2ref).max(), 0, 4)

    def test_finite_diff_m06l_hess_high_cost(self):
        mf = dft.UKS(h4)
        mf.grids.level = 4
        mf.xc = 'm06l'
        mf.conv_tol = 1e-14
        mf.kernel()
        e2 = mf.Hessian().kernel()
        self.assertAlmostEqual(lib.fp(e2), -0.1846235372107723, 3)
        e2ref = finite_diff(mf)
        #FIXME: errors seems too big
        self.assertAlmostEqual(abs(e2-e2ref).max(), 0, 2)

    def test_finite_diff_lda_partial_hess_high_cost(self):
        mf = dft.UKS(h4)
        mf.grids.level = 4
        mf.xc = 'lda,vwn'
        mf.conv_tol = 1e-14
        mf.kernel()
        hobj = mf.Hessian()
        e2 = hobj.partial_hess_elec(mf.mo_energy, mf.mo_coeff, mf.mo_occ)
        e2 += hobj.hess_nuc(h4)
        e2ref = finite_partial_diff(mf)
        self.assertAlmostEqual(abs(e2-e2ref).max(), 0, 6)

    def test_finite_diff_b3lyp_partial_hess_high_cost(self):
        mf = dft.UKS(h4)
        mf.grids.level = 4
        mf.xc = 'b3lyp'
        mf.conv_tol = 1e-14
        mf.kernel()
        hobj = mf.Hessian()
        e2 = hobj.partial_hess_elec(mf.mo_energy, mf.mo_coeff, mf.mo_occ)
        e2 += hobj.hess_nuc(h4)
        e2ref = finite_partial_diff(mf)
        self.assertAlmostEqual(abs(e2-e2ref).max(), 0, 6)

    def test_finite_diff_m06l_partial_hess_high_cost(self):
        mf = dft.UKS(h4)
        mf.grids.level = 4
        mf.xc = 'm06l'
        mf.conv_tol = 1e-14
        mf.kernel()
        hobj = mf.Hessian()
        e2 = hobj.partial_hess_elec(mf.mo_energy, mf.mo_coeff, mf.mo_occ)
        e2 += hobj.hess_nuc(h4)
        e2ref = finite_partial_diff(mf)
        self.assertAlmostEqual(abs(e2-e2ref).max(), 0, 6)


    def test_vv10_as_rks(self):
        # VV10 is a functional of the total density: a closed-shell molecule as UKS
        # has the RKS Hessian
        mol1 = gto.M(atom='O 0 0 0.12; H 0 0.76 -0.47; H 0.1 -0.76 -0.47', basis='def2-svp', verbose=0)
        hs = []
        for cls in (dft.RKS, dft.UKS):
            mf1 = cls(mol1, xc='wb97x-v')
            mf1.grids.level = 1
            mf1.nlcgrids.level = 0
            mf1.conv_tol = 1e-11
            mf1.kernel()
            hobj = mf1.Hessian()
            hobj.cphf_residual_tol = 1e-8
            hs.append(hobj.kernel())
        self.assertAlmostEqual(abs(hs[0] - hs[1]).max(), 0, 6)

    def test_cphf_two_level(self):
        # Two-level CPHF for unrestricted orbitals (see test_rks.py): the plain solver's Hessian
        # where both are converged, and at the default tolerance the converged one to second
        # order in the residuals, with the term that hess_elec adds for it
        # (hessian.rhf._second_order_term); with a solvent and the seminumerical response too
        from unittest import mock
        from pyscf.scf import ucphf
        from pyscf.hessian import rhf as rhf_hess
        mol1 = gto.M(atom='O 0 0 0.12; H 0 0.76 -0.47; H 0.1 -0.76 -0.47', basis='def2-svp',
                     charge=1, spin=1, verbose=0)
        mf1 = dft.UKS(mol1, xc='wb97x-v')
        mf1.grids.level = 1
        mf1.nlcgrids.level = 1
        mf1.conv_tol = 1e-11
        mf1.kernel()
        def hess(mf=mf1, **kwargs):
            hobj = mf.Hessian()
            hobj.set(**kwargs)
            return hobj.kernel()
        ref = hess(cphf_two_level=False, cphf_residual_tol=1e-9)
        solve_two_level = ucphf.solve_two_level
        with mock.patch.object(ucphf, 'solve_two_level', side_effect=solve_two_level) as counted:
            self.assertAlmostEqual(abs(hess(cphf_residual_tol=1e-9) - ref).max(), 0, 9)
            h = hess()
            self.assertEqual(counted.call_count, 2)
        self.assertLess(abs(h - ref).max(), 2e-7)       # 1.2e-8
        with mock.patch.object(rhf_hess, '_second_order_term',
                               lambda kept, natm, factor: numpy.zeros((natm,natm,3,3))):
            self.assertGreater(abs(hess() - ref).max(), 5e-7)       # 1.8e-6
        with mock.patch.object(ucphf, 'solve_two_level', side_effect=AssertionError):
            hess(cphf_two_level=False)

        mf2 = dft.UKS(mol1, xc='wb97x-v').PCM()
        mf2.grids.level = 1
        mf2.nlcgrids.level = 1
        mf2.conv_tol = 1e-11
        mf2.kernel()
        mf2.set_second_nlcgrids(1)
        kwargs = dict(sgx_response=True, sgx_response_auxbasis='aug_etb')
        ref = hess(mf2, cphf_two_level=False, cphf_residual_tol=1e-9, **kwargs)
        with mock.patch.object(ucphf, 'solve_two_level', side_effect=solve_two_level) as counted:
            self.assertAlmostEqual(abs(hess(mf2, cphf_residual_tol=1e-9, **kwargs) - ref).max(), 0, 9)
            self.assertLess(abs(hess(mf2, **kwargs) - ref).max(), 2e-7)     # 9e-9
            self.assertEqual(counted.call_count, 2)

    def test_residual_solver_sgx_response(self):
        # ucphf.solve_residual against itself converged, and the seminumerical
        # K of the response on a fine grid against the exact one
        mol1 = gto.M(atom='O 0 0 0.12; H 0 0.76 -0.47; H 0.1 -0.76 -0.47', basis='def2-svp',
                     charge=1, spin=1, verbose=0)
        mf1 = dft.UKS(mol1, xc='b3lyp')
        mf1.grids.level = 1
        mf1.conv_tol = 1e-11
        mf1.kernel()
        def hess(**kwargs):
            hobj = mf1.Hessian()
            hobj.set(**kwargs)
            return hobj.kernel()
        href = hess(cphf_residual_tol=1e-9)
        self.assertAlmostEqual(abs(hess(cphf_residual_tol=1e-5) - href).max(), 0, 8)
        self.assertAlmostEqual(abs(hess(sgx_response=True, sgx_response_level=3) - href).max(), 0, 5)

if __name__ == "__main__":
    print("Full Tests for UKS Hessian")
    unittest.main()
