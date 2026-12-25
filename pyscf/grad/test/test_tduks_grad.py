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
from pyscf.grad import tduks as tduks_grad

def setUpModule():
    global mol, pmol, mf_lda, mf_gga, nstates
    mol = gto.Mole()
    mol.verbose = 5
    mol.output = '/dev/null'
    mol.atom = [
        ['H' , (0. , 0. , 1.804)],
        ['F' , (0. , 0. , 0.)], ]
    mol.unit = 'B'
    mol.charge = 2
    mol.spin = 2
    mol.basis = '631g'
    mol.build()
    pmol = mol.copy()
    with lib.temporary_env(dft.radi, ATOM_SPECIFIC_TREUTLER_GRIDS=False):
        mf_lda = dft.UKS(mol).set(xc='LDA,', conv_tol=1e-12)
        mf_lda.kernel()
        mf_gga = dft.UKS(mol).set(xc='b88,', conv_tol=1e-12)
        mf_gga.kernel()
    nstates = 5 # to ensure the first 3 TDSCF states are converged

def tearDownModule():
    global mol, pmol, mf_lda, mf_gga
    mol.stdout.close()
    del mol, pmol, mf_lda, mf_gga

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
    differences of the total energy along z of the first atom (h in Bohr) on
    the grids of the reference geometry. The excited-state gradients have no grid response:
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
    '''As in test_tdrks_grad: the TD gradient code with the amplitudes of the
    first state of H2O+ scaled by 1e-7 against the ground-state gradient, both
    with grid_response.'''
    mol = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', basis='631g',
                charge=1, spin=1, verbose=0)
    mf = dft.UKS(mol, xc=xc)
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
    g_td = tdg.grad_elec(((x[0] * scale, x[1] * scale), (0, 0))) + gs.grad_nuc()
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

    def test_tda_lda(self):
        td = tdscf.TDA(mf_lda).run(nstates=nstates, conv_tol=1e-7)
        tdg = td.nuc_grad_method()
        g1 = tdg.kernel(td.xy[2])
        self.assertAlmostEqual(g1[0,2], -0.7944872119457362, 6)

        td_solver = td.as_scanner()
        e1 = td_solver(pmol.set_geom_('H 0 0 1.805; F 0 0 0', unit='B'))
        e2 = td_solver(pmol.set_geom_('H 0 0 1.803; F 0 0 0', unit='B'))
        self.assertAlmostEqual((e1[2]-e2[2])/.002, g1[0,2], 4)

    def test_tda_b88(self):
        td = tdscf.TDA(mf_gga).run(nstates=nstates, conv_tol=1e-7)
        tdg = td.nuc_grad_method()
        g1 = tdg.kernel(state=3)
        self.assertAlmostEqual(g1[0,2], -0.8120037135120326, 6)

        td_solver = td.as_scanner()
        e1 = td_solver(pmol.set_geom_('H 0 0 1.805; F 0 0 0', unit='B'))
        e2 = td_solver(pmol.set_geom_('H 0 0 1.803; F 0 0 0', unit='B'))
        self.assertAlmostEqual((e1[2]-e2[2])/.002, g1[0,2], 4)

    def test_tddft_lda(self):
        td = tdscf.TDDFT(mf_lda).run(nstates=nstates, conv_tol=1e-7)
        tdg = td.nuc_grad_method()
        g1 = tdg.kernel(state=3)
        self.assertAlmostEqual(g1[0,2], -0.800487816830773, 6)

        td_solver = td.as_scanner()
        e1 = td_solver(pmol.set_geom_('H 0 0 1.805; F 0 0 0', unit='B'))
        e2 = td_solver(pmol.set_geom_('H 0 0 1.803; F 0 0 0', unit='B'))
        self.assertAlmostEqual((e1[2]-e2[2])/.002, g1[0,2], 4)

    @unittest.skip('tduks-mgga has large error due to grids response')
    def test_tda_mgga(self):
        mf = dft.UKS(mol)
        mf.xc = 'm06l'
        mf.conv_tol = 1e-12
        mf.kernel()
        td = mf.TDA().run(nstates=nstates)
        tdg = td.Gradients()
        g1 = tdg.kernel(state=2)
        self.assertAlmostEqual(g1[0,2], -0.31324464083043635, 4)

        td_solver = td.as_scanner()
        pmol = mol.copy()
        e1 = td_solver(pmol.set_geom_('H 0 0 1.805; F 0 0 0', unit='B'))
        e2 = td_solver(pmol.set_geom_('H 0 0 1.803; F 0 0 0', unit='B'))
        self.assertAlmostEqual(abs((e1[2]-e2[2])/.002 - g1[0,2]).max(), 0, 4)
        self.assertAlmostEqual(abs((e1[2]-e2[2])/.002 - g1[1,2]).max(), 0, 4)

    def test_tddft_b3lyp(self):
        mf = dft.UKS(mol).set(conv_tol=1e-12)
        mf.xc = '.2*HF + .8*b88, vwn'
        mf.scf()
        td = tdscf.TDDFT(mf).run(nstates=nstates, conv_tol=1e-6)
        tdg = td.nuc_grad_method()
        g1 = tdg.kernel(state=3)
        self.assertAlmostEqual(g1[0,2], -0.80446691153291727, 6)

        td_solver = td.as_scanner()
        e1 = td_solver(pmol.set_geom_('H 0 0 1.805; F 0 0 0', unit='B'))
        e2 = td_solver(pmol.set_geom_('H 0 0 1.803; F 0 0 0', unit='B'))
        self.assertAlmostEqual((e1[2]-e2[2])/.002, g1[0,2], 4)

    def test_range_separated(self):
        mol = gto.M(atom="H; H 1 1.", basis='631g', verbose=0)
        mf = dft.UKS(mol).set(xc='CAMB3LYP')
        td = mf.apply(tdscf.TDA).set(nstates=nstates)
        tdg_scanner = td.nuc_grad_method().as_scanner()
        g = tdg_scanner(mol, state=3)[1]
        self.assertAlmostEqual(lib.fp(g), -0.46656653988919661, 6)
        smf = td.as_scanner()
        e1 = smf(mol.set_geom_("H; H 1 1.001"))[2]
        e2 = smf(mol.set_geom_("H; H 1 0.999"))[2]
        self.assertAlmostEqual((e1-e2)/0.002*lib.param.BOHR, g[1,0], 4)

    def test_custom_xc(self):
        mol = gto.Mole()
        mol.verbose = 0
        mol.atom = [
            ['H' , (0. , 0. , 1.804)],
            ['F' , (0. , 0. , 0.)], ]
        mol.unit = 'B'
        mol.basis = '631g'
        mol.charge = -2
        mol.spin = 2
        mol.build()
        mf = dft.UKS(mol).set(conv_tol=1e-14)
        mf.xc = '.2*HF + .8*b88, vwn'
        mf.grids.prune = False
        mf.kernel()

        td = mf.TDA()
        td.nstates = nstates
        e, z = td.kernel()
        tdg = td.Gradients()
        g1 = tdg.kernel(state=3)
# [[ 0  0  -1.05330714e-01]
#  [ 0  0   1.05311313e-01]]
        self.assertAlmostEqual(g1[0,2], -1.05330714e-01, 6)
        td_solver = td.as_scanner()
        e1 = td_solver(mol.set_geom_('H 0 0 1.805; F 0 0 0', unit='B'))
        e2 = td_solver(mol.set_geom_('H 0 0 1.803; F 0 0 0', unit='B'))
        self.assertAlmostEqual((e1[2]-e2[2])/.002, g1[0,2], 4)

    # The gradients of VV10 functionals, as for RKS
    # H2O+, not HF+: the 2Pi ground state of HF+ breaks symmetry in UKS, its
    # first excited state moves the hole within the pi shell, and that energy
    # jumps between geometries on the same grids (B3LYP: 4e-3 Eh/Bohr off)
    # The grid response (grid_response = True), as in test_tdrks_grad. The first
    # excited state of H2O+ (the beta 3a1 -> 1b1 excitation into the hole) has
    # a large one: O z is 1e-3 off without it.
    def test_grid_response_tda(self):
        dg = _check_grid_response(self, 'b3lyp', charge=1)
        self.assertAlmostEqual(dg[0,2], -9.90324e-04, 8)

    def test_grid_response_tddft_mgga(self):
        dg = _check_grid_response(self, 'tpss', tda=False, charge=1)
        self.assertTrue(abs(dg[0,2]) > 1e-4)

    def test_grid_response_vv10(self):
        dg = _check_grid_response(self, 'wb97m-v', charge=1, nlcgrids=(14, 50))
        self.assertTrue(abs(dg[0,2]) > 1e-4)

    def test_vv10_second_nlcgrids(self):
        # As test_tdrks_grad: the VV10 part of the Z-vector's response on
        # mf.second_nlcgrids, for the cation
        mol1 = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', basis='6-31g',
                     charge=1, spin=1, verbose=0)
        mf = dft.UKS(mol1, xc='wb97m-v')
        mf.grids.atom_grid = (50, 194)
        mf.nlcgrids.atom_grid = (50, 194)
        mf.kernel()
        td = mf.TDA().set(nstates=2, conv_tol=1e-8).run()
        ref = td.nuc_grad_method().kernel(state=1)
        mf.set_second_nlcgrids(1)
        test = td.nuc_grad_method().kernel(state=1)
        self.assertTrue(1e-12 < abs(test - ref).max() < 1e-6)

    def test_progress_lines(self):
        # The lines of the Krylov solver of the Z-vector equations (UCPHF,
        # scf.cphf._KrylovLines), as test_tdrks_grad
        import io
        g = {}
        text = {}
        for after in (lib.logger.PROGRESS_AFTER, 0.):
            mol1 = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', basis='6-31g',
                         charge=1, spin=1, verbose=0)
            mol1.stdout = io.StringIO()
            mol1.verbose = 4
            mf = dft.UKS(mol1, xc='b3lyp').run(conv_tol=1e-12)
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

    def test_grid_response_ground_state_limit(self):
        _check_ground_state_limit(self, 'wb97x-v')

    def test_tda_vv10(self):
        mol = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', basis='631g',
                    charge=1, spin=1, verbose=0)
        _check_vv10_grad(self, mol, tda=True)

    def test_tddft_vv10(self):
        mol = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', basis='631g',
                    charge=1, spin=1, verbose=0)
        _check_vv10_grad(self, mol, tda=False)


if __name__ == "__main__":
    print("Full Tests for TD-UKS gradients")
    unittest.main()
