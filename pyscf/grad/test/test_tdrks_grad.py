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
#
# Author: Qiming Sun <osirpt.sun@gmail.com>
#

import unittest
import numpy
from pyscf import lib
from pyscf import gto, dft
from pyscf import tdscf
from pyscf.grad import tdrks as tdrks_grad

def setUpModule():
    global mol, mf_lda, mf_gga, nstates
    mol = gto.Mole()
    mol.verbose = 0
    mol.output = None
    mol.atom = [
        ['H' , (0. , 0. , 1.804)],
        ['F' , (0. , 0. , 0.)], ]
    mol.unit = 'B'
    mol.basis = '631g'
    mol.build()
    with lib.temporary_env(dft.radi, ATOM_SPECIFIC_TREUTLER_GRIDS=False):
        mf_lda = dft.RKS(mol).set(xc='LDA,')
        mf_lda.grids.prune = False
        mf_lda.conv_tol = 1e-10
        mf_lda.kernel()
        mf_gga = dft.RKS(mol).set(xc='b88,')
        mf_gga.grids.prune = False
        mf_gga.conv_tol = 1e-10
        mf_gga.kernel()
    nstates = 5 # to ensure the first 3 TDSCF states are converged

def tearDownModule():
    global mol, mf_lda, mf_gga
    del mol, mf_lda, mf_gga

def _fixed_grids(mf, grids):
    '''Give mf.grids and mf.nlcgrids the points and weights of other grids
    (those of another geometry), to keep as they are'''
    for g, (coords, weights) in zip((mf.grids, mf.nlcgrids), grids):
        g.coords = coords
        g.weights = weights
        g.non0tab = g.screen_index = g.make_mask(mf.mol, coords)

def _wb97mv_td(mol, tda=True, singlet=True, state=1, grids=None):
    '''The total energy of an excited state of wB97M-V; without grids also
    its gradient and the grids (points and weights), with grids on those.
    With exclude_nlc = True (the default) the excitation energies have no VV10
    kernel; the ground-state energy has the VV10 energy.'''
    mf = dft.KS(mol, xc='wb97m-v')
    mf.grids.atom_grid = (99, 590)
    mf.nlcgrids.atom_grid = (50, 194)
    if grids is not None:
        _fixed_grids(mf, grids)
    mf.conv_tol = 1e-12
    mf.kernel()
    td = mf.TDA() if tda else mf.TDDFT()
    td.singlet = singlet
    td.nstates = 3
    # The differences at h = 1e-3 need the energies to ~1e-10 Eh
    td.conv_tol = 1e-9
    td.kernel()
    e = mf.e_tot + td.e[state-1]
    if grids is not None:
        return e
    grids = [(g.coords, g.weights) for g in (mf.grids, mf.nlcgrids)]
    return e, td.nuc_grad_method().kernel(state=state), grids

def _check_vv10_grad(test, mol, tda=True, singlet=True, h=1e-3):
    '''The analytic excited-state gradient of wB97M-V against central finite
    differences of the total energy along the bond (h in Bohr) on the grids of
    the reference geometry. The excited-state gradients have no grid response:
    they are the derivatives of the energy on fixed grids. Against differences
    on grids that move with the atoms they are off by that response, which
    can be large: 6e-4 Eh/Bohr for O in the first excited state of H2O+ (UKS,
    B3LYP, (99,590) grids).'''
    e, g, grids = _wb97mv_td(mol, tda, singlet)
    x0 = mol.atom_coords()
    e_pm = []
    for s in (1, -1):
        x = x0.copy()
        x[0,2] += s * h
        e_pm.append(_wb97mv_td(mol.set_geom_(x, unit='B', inplace=False), tda, singlet,
                               grids=grids))
    test.assertAlmostEqual(g[0,2], (e_pm[0] - e_pm[1]) / (2*h), delta=1e-6)
    return g

def _water_td(xc, coords=None, tda=True, singlet=True, charge=0, nlcgrids=(26, 110),
              grid_response=False, state=1):
    '''Water (charge 1: its cation, UKS) on small grids, which move with the
    atoms: the total energy of an excited state, and without coords also its
    gradient (with grid_response)'''
    atom = [['O', (0, 0, 0)], ['H', (0, -0.757, 0.587)], ['H', (0, 0.757, 0.587)]]
    mol = gto.M(atom=atom, basis='631g', charge=charge, spin=charge, verbose=0)
    if coords is not None:
        mol = mol.set_geom_(coords, unit='B', inplace=False)
    mf = dft.KS(mol, xc=xc)
    mf.grids.atom_grid = (50, 194)
    mf.nlcgrids.atom_grid = nlcgrids
    mf.small_rho_cutoff = 0  # the same points at each geometry
    mf.conv_tol = 1e-12
    mf.kernel()
    td = mf.TDA() if tda else mf.TDDFT()
    td.singlet = singlet
    td.nstates = 3
    td.conv_tol = 1e-9
    td.kernel()
    e = mf.e_tot + td.e[state-1]
    if coords is not None:
        return e
    tdg = td.nuc_grad_method()
    tdg.grid_response = grid_response
    return e, tdg.kernel(state=state), mol.atom_coords()

def _check_ground_state_limit(test, xc, scale=1e-7):
    '''The TD gradient code with the amplitudes of the first state scaled by 1e-7
    against the ground-state gradient, both with grid_response: the terms of the
    amplitudes are bilinear in them, so what is left are the ground state's
    terms, here from two codes (water on small grids). For VV10
    functionals the ground-state code's VV10 grid response
    (grad.rks.get_nlc_vxc_full_response) gave the points below the density
    threshold of numint._vv10nlc a term that the energy does not have, 1.7e-9.'''
    atom = [['O', (0, 0, 0)], ['H', (0, -0.757, 0.587)], ['H', (0, 0.757, 0.587)]]
    mol = gto.M(atom=atom, basis='631g', verbose=0)
    mf = dft.RKS(mol, xc=xc)
    mf.grids.atom_grid = (50, 194)
    mf.nlcgrids.atom_grid = (26, 110)
    mf.small_rho_cutoff = 0
    mf.conv_tol = 1e-12
    mf.kernel()
    td = mf.TDA()
    td.nstates = 1
    td.kernel()
    x = td.xy[0][0]
    gs = mf.nuc_grad_method()
    gs.grid_response = True
    g_gs = gs.kernel()
    tdg = td.nuc_grad_method()
    tdg.grid_response = True
    g_td = tdg.grad_elec((x * scale, 0), True) + gs.grad_nuc()
    test.assertAlmostEqual(abs(g_td - g_gs).max(), 0, 11)

def _check_grid_response(test, xc, tda=True, singlet=True, charge=0, h=1e-3,
                         **kwargs):
    '''The gradient with the grid response against central differences on grids
    that move with the atoms (O z, where the response is largest), and the
    translational invariance it restores. Returns the grid response.'''
    e, g, x0 = _water_td(xc, None, tda, singlet, charge, grid_response=True, **kwargs)
    e_pm = []
    for s in (1, -1):
        x = x0.copy()
        x[0,2] += s * h
        e_pm.append(_water_td(xc, x, tda, singlet, charge, **kwargs))
    test.assertAlmostEqual(g[0,2], (e_pm[0] - e_pm[1]) / (2*h), delta=1e-6)
    test.assertAlmostEqual(abs(g.sum(axis=0)).max(), 0, 9)
    g0 = _water_td(xc, None, tda, singlet, charge, grid_response=False, **kwargs)[1]
    return g - g0

class KnownValues(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_grids = dft.radi.ATOM_SPECIFIC_TREUTLER_GRIDS
        dft.radi.ATOM_SPECIFIC_TREUTLER_GRIDS = False

    @classmethod
    def tearDownClass(cls):
        dft.radi.ATOM_SPECIFIC_TREUTLER_GRIDS = cls.original_grids

    def test_tda_singlet_lda(self):
        td = tdscf.TDA(mf_lda).run(conv_tol=1e-6, nstates=nstates)
        tdg = td.nuc_grad_method()
        g1 = tdg.kernel(td.xy[2])
        self.assertAlmostEqual(g1[0,2], -9.23916667e-02, 6)

    def test_tda_triplet_lda(self):
        td = tdscf.TDA(mf_lda).run(singlet=False, nstates=nstates)
        tdg = td.nuc_grad_method()
        g1 = tdg.kernel(state=3)
        self.assertAlmostEqual(g1[0,2], -0.3311324654, 6)

        td_solver = td.as_scanner()
        pmol = mol.copy()
        e1 = td_solver(pmol.set_geom_('H 0 0 1.805; F 0 0 0', unit='B'))
        e2 = td_solver(pmol.set_geom_('H 0 0 1.803; F 0 0 0', unit='B'))
        self.assertAlmostEqual(abs((e1[2]-e2[2])/.002 - g1[0,2]).max(), 0, 4)

    def test_tda_singlet_b88(self):
        td = tdscf.TDA(mf_gga).run(conv_tol=1e-6, nstates=nstates)
        tdg = td.nuc_grad_method()
        g1 = tdg.kernel(state=3)
        self.assertAlmostEqual(g1[0,2], -9.32506535e-02, 6)

    def test_tda_singlet_b3lyp_xcfun(self):
        if not hasattr(dft, 'xcfun'):
            raise unittest.SkipTest('PySCF not built with XCFun.')
        mf = dft.RKS(mol)
        mf.xc = 'b3lyp5'
        mf._numint.libxc = dft.xcfun
        mf.conv_tol = 1e-14
        mf.scf()

        td = mf.TDA()
        td.nstates = nstates
        e, z = td.kernel()
        tdg = td.Gradients()
        g1 = tdg.kernel(state=3)
        self.assertAlmostEqual(g1[0,2], -1.21504524e-01, 6)
# [[ 0  0  -1.21504524e-01]
#  [ 0  0   1.21505341e-01]]
        td_solver = td.as_scanner()
        pmol = mol.copy()
        e1 = td_solver(pmol.set_geom_('H 0 0 1.805; F 0 0 0', unit='B'))
        e2 = td_solver(pmol.set_geom_('H 0 0 1.803; F 0 0 0', unit='B'))
        self.assertAlmostEqual(abs((e1[2]-e2[2])/.002 - g1[0,2]).max(), 0, 4)

    def test_tda_triplet_b3lyp(self):
        mf = dft.RKS(mol)
        mf.xc = 'b3lyp5'
        mf.conv_tol = 1e-12
        mf.kernel()
        td = tdscf.TDA(mf).run(singlet=False, nstates=nstates)
        tdg = td.nuc_grad_method()
        g1 = tdg.kernel(state=3)
        self.assertAlmostEqual(g1[0,2], -0.3633375, 5)

        td_solver = td.as_scanner()
        pmol = mol.copy()
        e1 = td_solver(pmol.set_geom_('H 0 0 1.805; F 0 0 0', unit='B'))
        e2 = td_solver(pmol.set_geom_('H 0 0 1.803; F 0 0 0', unit='B'))
        self.assertAlmostEqual(abs((e1[2]-e2[2])/.002 - g1[0,2]).max(), 0, 4)

    def test_tda_singlet_mgga(self):
        mf = dft.RKS(mol)
        mf.xc = 'm06l'
        mf.conv_tol = 1e-14
        mf.kernel()
        # Converged tightly: at the default conv_tol (1e-5) the gradient
        # follows the solver's path (Davidson block 20: 2.2e-7 off the
        # reference, block = nstates 7.6e-7); at 1e-9 within 3e-8
        td = mf.TDA().run(nstates=nstates, conv_tol=1e-9)
        tdg = td.Gradients()
        g1 = tdg.kernel(state=3)
        self.assertAlmostEqual(g1[0,2], -0.1461843283, 6)

        td_solver = td.as_scanner()
        pmol = mol.copy()
        e1 = td_solver(pmol.set_geom_('H 0 0 1.805; F 0 0 0', unit='B'))
        e2 = td_solver(pmol.set_geom_('H 0 0 1.803; F 0 0 0', unit='B'))
        # FIXME: why the error is larger than 1e-4? Issue of grids response?
        self.assertAlmostEqual(abs((e1[2]-e2[2])/.002 - g1[0,2]).max(), 0, 3)

    def test_tddft_lda(self):
        td = tdscf.TDDFT(mf_lda).run(nstates=nstates, conv_tol=1e-8)
        tdg = td.nuc_grad_method()
        g1 = tdg.kernel(state=3)
        self.assertAlmostEqual(g1[0,2], -1.31315477e-01, 6)

        td_solver = td.as_scanner()
        pmol = mol.copy()
        e1 = td_solver(pmol.set_geom_('H 0 0 1.805; F 0 0 0', unit='B'))
        e2 = td_solver(pmol.set_geom_('H 0 0 1.803; F 0 0 0', unit='B'))
        self.assertAlmostEqual(abs((e1[2]-e2[2])/.002 - g1[0,2]).max(), 0, 3)

    def test_tddft_b3lyp_high_cost(self):
        if not hasattr(dft, 'xcfun'):
            raise unittest.SkipTest('PySCF not built with XCFun.')
        mf = dft.RKS(mol)
        mf.xc = 'b3lyp5'
        mf._numint.libxc = dft.xcfun
        mf.grids.prune = False
        mf.scf()
        td = tdscf.TDDFT(mf).run(nstates=nstates)
        tdg = td.nuc_grad_method()
        g1 = tdg.kernel(state=3)
        self.assertAlmostEqual(g1[0,2], -1.55778110e-01, 6)

    def test_second_grids_tda_grad(self):
        mf = dft.RKS(mol).set(xc='b3lyp', conv_tol=1e-11)
        mf.kernel()
        td = tdscf.TDA(mf).run(nstates=nstates)
        g0 = td.nuc_grad_method().kernel(state=1)

        # second_grids equal to mf.grids reproduces the default gradient
        mf.second_grids = mf.grids
        td = tdscf.TDA(mf).run(nstates=nstates)
        g1 = td.nuc_grad_method().kernel(state=1)
        self.assertAlmostEqual(abs(g1 - g0).max(), 0, 7)
        mf.second_grids = None

        # A level-1 secondary grid gives a very similar gradient
        mf.set_second_grids(1)
        td = tdscf.TDA(mf).run(nstates=nstates)
        g2 = td.nuc_grad_method().kernel(state=1)
        self.assertTrue(mf.second_grids.coords.shape[0] < mf.grids.coords.shape[0])
        self.assertAlmostEqual(abs(g2 - g0).max(), 0, 5)
        mf.second_grids = None

    def test_range_separated_high_cost(self):
        if not hasattr(dft, 'xcfun'):
            raise unittest.SkipTest('PySCF not built with XCFun.')
        mol = gto.M(atom="H; H 1 1.", basis='631g', verbose=0)
        mf = dft.RKS(mol).set(xc='CAMB3LYP')
        mf._numint.libxc = dft.xcfun
        td = mf.apply(tdscf.TDA).set(nstates=nstates)
        tdg_scanner = td.nuc_grad_method().as_scanner().as_scanner()
        g = tdg_scanner(mol, state=3)[1]
        self.assertAlmostEqual(lib.fp(g), 0.60109310253094916, 6)
        smf = td.as_scanner()
        e1 = smf(mol.set_geom_("H; H 1 1.001"))[2]
        e2 = smf(mol.set_geom_("H; H 1 0.999"))[2]
        self.assertAlmostEqual((e1-e2)/0.002*lib.param.BOHR, g[1,0], 4)

    # The gradients of VV10 functionals: the VV10 potential of the ground-state
    # Fock matrix (in the energy-weighted terms, the Z-vector equations and the
    # derivatives of the potential). These raised NotImplementedError.
    def test_tda_singlet_vv10(self):
        mol = gto.M(atom='H 0 0 1.804; F 0 0 0', unit='B', basis='631g', verbose=0)
        _check_vv10_grad(self, mol, tda=True, singlet=True)

    def test_tda_triplet_vv10(self):
        mol = gto.M(atom='H 0 0 1.804; F 0 0 0', unit='B', basis='631g', verbose=0)
        _check_vv10_grad(self, mol, tda=True, singlet=False)

    def test_tddft_vv10(self):
        mol = gto.M(atom='H 0 0 1.804; F 0 0 0', unit='B', basis='631g', verbose=0)
        _check_vv10_grad(self, mol, tda=False, singlet=True)

    # The grid response (grid_response = True): the gradients of the energy on
    # grids that move with the atoms. Without it they are those of fixed grids;
    # here O z is 2.9e-5 (B3LYP) off, the cation's state in test_tduks_grad 1e-3.
    def test_grid_response_tda_singlet(self):
        dg = _check_grid_response(self, 'b3lyp')
        self.assertAlmostEqual(dg[0,2], -2.89449e-05, 8)

    def test_grid_response_tda_triplet(self):
        dg = _check_grid_response(self, 'pbe', singlet=False)
        self.assertTrue(abs(dg[0,2]) > 1e-5)

    def test_grid_response_tddft(self):
        dg = _check_grid_response(self, 'b3lyp', tda=False)
        self.assertAlmostEqual(dg[0,2], -2.90860e-05, 8)

    def test_grid_response_vv10(self):
        # wB97M-V (meta-GGA and VV10) on a coarse VV10 grid: the VV10 terms of
        # the grid response are 1e-5 to 1e-4 there
        dg = _check_grid_response(self, 'wb97m-v', nlcgrids=(14, 50))
        self.assertTrue(abs(dg[0,2]) > 1e-5)

    def test_grid_response_scaled_vv10(self):
        # the factor of a scaled VV10 term
        dg = _check_grid_response(self, '0.5*wb97x-v', nlcgrids=(14, 50))
        self.assertTrue(abs(dg[0,2]) > 1e-5)

    def test_grid_response_ground_state_limit(self):
        _check_ground_state_limit(self, 'wb97x-v')

    def test_progress_lines(self):
        # The lines of the Krylov solver of the Z-vector equations
        # (scf.cphf._KrylovLines): with Logger.info once the solver has run for
        # PROGRESS_AFTER seconds, so none for a small molecule unless forced;
        # the gradient is the same either way
        import io
        g = {}
        text = {}
        for after in (lib.logger.PROGRESS_AFTER, 0.):
            mol1 = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', basis='6-31g',
                         verbose=0)
            mol1.stdout = io.StringIO()
            mol1.verbose = 4
            mf = dft.RKS(mol1, xc='b3lyp').run(conv_tol=1e-12)
            td = mf.TDA().set(nstates=1).run()
            mol1.stdout.seek(0)
            mol1.stdout.truncate(0)
            with lib.temporary_env(lib.logger, PROGRESS_AFTER=after):
                g[after] = td.nuc_grad_method().kernel()
            text[after] = mol1.stdout.getvalue()
        self.assertNotIn('CPHF cycle', text[lib.logger.PROGRESS_AFTER])
        self.assertIn('    CPHF cycle 1 after ', text[0.])
        self.assertIn('    CPHF done after ', text[0.])
        self.assertAlmostEqual(abs(g[0.] - g[lib.logger.PROGRESS_AFTER]).max(), 0, 12)

    def test_vv10_second_nlcgrids(self):
        # The VV10 part of the Z-vector's response on mf.second_nlcgrids
        # (set_second_nlcgrids, as the Hessians' CPHF): the excitation energies
        # leave VV10 out and the gradient's fixed-grid VV10 terms stay on
        # mf.nlcgrids, so only the Z-vector moves; within 1e-6 of the gradient
        # on mf.nlcgrids, and not the same
        mol1 = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', basis='6-31g',
                     verbose=0)
        mf = dft.RKS(mol1, xc='wb97m-v')
        mf.grids.atom_grid = (50, 194)
        mf.nlcgrids.atom_grid = (50, 194)
        mf.kernel()
        td = mf.TDA().set(nstates=2, conv_tol=1e-8).run()
        ref = td.nuc_grad_method().kernel(state=1)
        mf.set_second_nlcgrids(1)
        test = td.nuc_grad_method().kernel(state=1)
        self.assertTrue(1e-12 < abs(test - ref).max() < 1e-6)

    def test_vv10_data_kept(self):
        # The ground-state VV10 data of one gradient (_VV10HessData, kept on
        # mf.nlcgrids) serve the next gradient of the same molecule: the slot
        # AS_RINV_ORIG_ATOM of mol._env, which the derivatives of the nuclear
        # attraction set and leave set (mol.with_rinv_at_nucleus), is not part
        # of the cache's key
        mol1 = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', basis='6-31g',
                     verbose=0)
        mf = dft.RKS(mol1, xc='wb97m-v')
        mf.nlcgrids.atom_grid = (14, 50)
        mf.kernel()
        td = mf.TDA().set(nstates=1).run()
        g1 = td.nuc_grad_method().kernel()
        vv = mf.nlcgrids._vv10_hess_data
        g2 = td.nuc_grad_method().kernel()
        self.assertIs(mf.nlcgrids._vv10_hess_data, vv)
        self.assertAlmostEqual(abs(g2 - g1).max(), 0, 12)

    def test_vv10_f_t_one(self):
        # The f_t kernel of one trial density (each pair once) against that of
        # several, and its S against the f_t kernel on two copies of the points,
        # the first without trial density and without the derivatives of kappa
        # and omega (its sums then have the derivatives at the other point alone)
        import ctypes
        from pyscf.dft.numint import libdft
        from pyscf.hessian import rks as rks_hess
        mf = dft.RKS(mol, xc='wb97m-v')
        mf.nlcgrids.atom_grid = (14, 50)
        mf.kernel()
        vv = rks_hess._vv10_hess_data(mf, mol, mf.make_rdm1(), 2000)
        c = mf.mo_coeff
        nocc = mol.nelectron // 2
        dmt = numpy.outer(c[:,nocc], c[:,nocc]) - numpy.outer(c[:,nocc-1], c[:,nocc-1])
        rho1 = rks_hess._vv10_rho(mf._numint, mol, mf.nlcgrids, dmt[None], 1, 2000)[0][:,vv.mask]
        rho_t = rho1[0]
        gamma_t = 2 * numpy.einsum('xg,xg->g', vv.nabla_rho, rho1[1:4])
        f_rho_t, f_gamma_t, S = vv.f_t_one(rho_t, gamma_t)
        # (f_t takes one density to f_t_one: two copies go through its pair matrices)
        with lib.temporary_env(rks_hess, VV10_SINGLE_PRECISION=False):
            f_t_two = vv.f_t(numpy.vstack((rho_t, rho_t)), numpy.vstack((gamma_t, gamma_t)))
        for x, ref in zip((f_rho_t, f_gamma_t), f_t_two):
            self.assertTrue(abs(ref).max() > 1e-3)
            self.assertAlmostEqual(abs(x - ref[0]).max() / abs(ref).max(), 0, 12)

        n = vv.ngrids
        zero = numpy.zeros(n)
        def two(x, first=None):
            return numpy.ascontiguousarray(numpy.concatenate((x if first is None else first, x)))
        args = (numpy.vstack((vv.coords, vv.coords)), two(vv.weights), two(vv.rho),
                two(vv.omega), two(vv.kappa), two(vv.U), two(vv.W), two(vv.A), two(vv.B),
                two(vv.C), two(vv.domega_drho, zero), two(vv.domega_dgamma, zero),
                two(vv.dkappa_drho, zero), two(vv.d2omega_drho2), two(vv.d2omega_dgamma2),
                two(vv.d2omega_drho_dgamma), two(vv.d2kappa_drho2),
                numpy.vstack([two(rho_t, zero)] * 2), numpy.vstack([two(gamma_t, zero)] * 2))
        f_rho_t = numpy.empty((2, 2*n))
        f_gamma_t = numpy.empty((2, 2*n))
        libdft.VXC_vv10nlc_hessian_eval_f_t(
            f_rho_t.ctypes.data_as(ctypes.c_void_p), f_gamma_t.ctypes.data_as(ctypes.c_void_p),
            *[numpy.ascontiguousarray(x).ctypes.data_as(ctypes.c_void_p) for x in args],
            ctypes.c_int(2*n), ctypes.c_int(2), ctypes.c_int(0))
        ref = vv.rho * f_rho_t[0,:n]
        self.assertTrue(abs(ref).max() > 1e-4)
        self.assertAlmostEqual(abs(S - ref).max() / abs(ref).max(), 0, 12)

    def test_vv10_pair_motion(self):
        # The motion of the points in the pair sums E, U, W contracted in the
        # kernel (each pair once) against E, U, W of the Hessians' kernel,
        # contracted after it, for the coefficients of a trial density
        from pyscf.hessian import rks as rks_hess
        mf = dft.RKS(mol, xc='wb97m-v')
        mf.nlcgrids.atom_grid = (14, 50)
        mf.kernel()
        vv = rks_hess._vv10_hess_data(mf, mol, mf.make_rdm1(), 2000)
        c = mf.mo_coeff
        nocc = mol.nelectron // 2
        dmt = numpy.outer(c[:,nocc], c[:,nocc]) - numpy.outer(c[:,nocc-1], c[:,nocc-1])
        rho1 = rks_hess._vv10_rho(mf._numint, mol, mf.nlcgrids, dmt[None], 1, 2000)[0][:,vv.mask]
        gamma_t = 2 * numpy.einsum('xg,xg->g', vv.nabla_rho, rho1[1:4])
        al = .5 + rho1[0] / vv.rho
        dk = vv.dkappa_drho * rho1[0]
        dw = vv.domega_drho * rho1[0] + vv.domega_dgamma * gamma_t
        de = vv.pair_motion(mol.natm, al, dk, dw)
        E, U, W = vv.grid_response_pair(mol.natm)
        w_rho = vv.weights * vv.rho
        ref = (E.dot(w_rho * al) + U.dot(w_rho * dk) + W.dot(w_rho * dw)).reshape(-1,3)
        self.assertTrue(abs(ref).max() > 1e-4)
        self.assertAlmostEqual(abs(de - ref).max() / abs(ref).max(), 0, 12)

    def test_vv10_kernel_not_implemented(self):
        mf = dft.RKS(mol, xc='wb97m-v').run()
        td = mf.TDA()
        td.exclude_nlc = False
        td.kernel(nstates=3)
        with self.assertRaises(NotImplementedError):
            td.nuc_grad_method().kernel(state=1)


if __name__ == "__main__":
    print("Full Tests for TD-RKS gradients")
    unittest.main()
