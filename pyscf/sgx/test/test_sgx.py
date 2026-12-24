# Copyright 2014-2020 The PySCF Developers. All Rights Reserved.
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
from pyscf import gto, lib
from pyscf import scf, dft
from pyscf.sgx import sgx


class KnownValues(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_grids = dft.radi.ATOM_SPECIFIC_TREUTLER_GRIDS
        dft.radi.ATOM_SPECIFIC_TREUTLER_GRIDS = False

    @classmethod
    def tearDownClass(cls):
        dft.radi.ATOM_SPECIFIC_TREUTLER_GRIDS = cls.original_grids

    def test_reset(self):
        mol = gto.M(atom='He')
        mol1 = gto.M(atom='C')
        mf = scf.RHF(mol).COSX()
        mf.reset(mol1)
        self.assertTrue(mf.mol is mol1)
        self.assertTrue(mf.with_df.mol is mol1)
        self.assertEqual(mf.undo_sgx().__class__.__name__, 'RHF')

    def test_sgx_scf(self):
        mol = gto.Mole()
        mol.build(
            atom = [["O" , (0. , 0.     , 0.)],
                    [1   , (0. , -0.757 , 0.587)],
                    [1   , (0. , 0.757  , 0.587)] ],
            basis='ccpvdz',
            verbose=0,
        )
        mf = sgx.sgx_fit(scf.RHF(mol), 'weigend')
        mf.with_df.dfj = True
        mf.with_df.use_opt_grids = False
        mf.with_df.grids_level_f = 1
        mf.with_df._symm_ovlp_fit = False
        energy = mf.kernel()
        self.assertAlmostEqual(energy, -76.02686422219752, 9)

        mf = sgx.sgx_fit(scf.RHF(mol))
        mf.with_df.use_opt_grids = False
        mf.with_df.grids_level_f = 1
        mf.with_df.optk = False
        mf.with_df.dfj = False
        energy = mf.kernel()
        self.assertAlmostEqual(energy, -76.02673747035047, 8)

    def test_sgx_pjs(self):
        mol = gto.Mole()
        atom0 = [["O" , (0. , 0.     , 0.)],
                 [1   , (0. , -0.757 , 0.587)],
                 [1   , (0. , 0.757  , 0.587)],]
        atom = []
        for i in range(3):
            atom = atom + [[z, (c[0] + i * 5, c[1], c[2])] for z, c in atom0]
        mol.build(
            atom=atom,
            basis='sto-3g',
            verbose=0,
        )
        mf = sgx.sgx_fit(mol.RHF())
        mf.with_df.dfj = True
        mf.with_df.use_opt_grids = False
        mf.with_df.grids_level_f = 1
        mf.with_df.sgx_tol_energy = None
        mf.with_df.sgx_tol_potential = None
        energy = mf.kernel()
        mf = sgx.sgx_fit(mol.RHF())
        mf.with_df.dfj = True
        mf.with_df.use_opt_grids = False
        mf.with_df.grids_level_f = 1
        mf.with_df.sgx_tol_energy = None
        mf.with_df.sgx_tol_potential = None
        mf.with_df.sgx_tol_energy = 1e-9
        mf.with_df.sgx_tol_potential = "auto"
        energy2 = mf.kernel()
        self.assertAlmostEqual(energy, energy2, 9)

    def test_sgx_tol_pair(self):
        # the screening of shell pairs by batch (sgx_tol_pair): the energy of the unscreened K
        # within about the threshold, in about as many cycles
        mol = gto.M(atom='''O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587
                            O 3 0 0; H 3 -0.757 0.587; H 3 0.757 0.587''',
                    basis='def2-svp', verbose=0)
        mf0 = sgx.sgx_fit(dft.RKS(mol, xc='b3lyp'), pjs=True)
        mf0.with_df.sgx_tol_energy = None
        mf0.with_df.sgx_tol_potential = None
        e0 = mf0.kernel()
        mf1 = sgx.sgx_fit(dft.RKS(mol, xc='b3lyp'), pjs=True)
        mf1.with_df.sgx_tol_energy = None
        mf1.with_df.sgx_tol_potential = None
        mf1.with_df.sgx_tol_pair = 1e-8
        e1 = mf1.kernel()
        self.assertAlmostEqual(e1, e0, 7)
        self.assertLessEqual(mf1.cycles, mf0.cycles + 2)

    def test_rijcosx(self):
        mol = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', basis='def2-svp', verbose=0)
        mf = dft.RKS(mol, xc='b3lyp').RIJCOSX()
        self.assertEqual(mf.with_df.auxbasis, 'def2-universal-jfit')
        self.assertTrue(mf.with_df.dfj and mf.with_df.optk)
        self.assertEqual((mf.with_df.grids_level_i, mf.with_df.grids_level_f), (0, 1))
        self.assertEqual(mf.with_df.sgx_tol_pair, 1e-9)
        e = mf.kernel()
        # the energy of the converged density with K on level 2, the SCF's grid kept
        self.assertEqual(mf.with_df.grids_level_f, 1)
        dm = mf.make_rdm1()
        mf.with_df.build(level=2)
        mf._nsteps_direct = 0
        e2 = mf.energy_tot(dm, vhf=mf.get_veff(mol, dm))
        self.assertAlmostEqual(e, e2, 9)
        mf.with_df.grids_level_energy = None
        mf.with_df.build(level=0)
        e1 = mf.kernel()
        self.assertTrue(abs(e - e1) > 1e-7)
        # the exact SCF gives -76.3581494902
        self.assertAlmostEqual(e, -76.3582451667, 7)

    def test_rijcosx_energy_k_only(self):
        # the energy on the larger grid from the exchange alone (no XC, VV10 or J again)
        # against the whole get_veff on that grid
        from pyscf.dft import numint
        mol = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', basis='def2-svp', verbose=0)
        mol1 = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', basis='def2-svp',
                     charge=1, spin=1, verbose=0)
        for make in (lambda: dft.RKS(mol, xc='b3lyp'), lambda: dft.RKS(mol, xc='wb97m-v'),
                     lambda: dft.RKS(mol, xc='hse06'), lambda: dft.RKS(mol, xc='lrc-wpbe'),
                     lambda: dft.UKS(mol1, xc='wb97x'), lambda: dft.ROKS(mol1, xc='b3lyp')):
            mf = make().RIJCOSX()
            mf.conv_tol = 1e-10
            mf._energy_on_grid_k_only = False
            e_full = mf.kernel()
            mf = make().RIJCOSX()
            mf.conv_tol = 1e-10
            calls = []
            nr_rks, nr_uks = numint.NumInt.nr_rks, numint.NumInt.nr_uks
            def spy(fn):
                def f(*args, **kwargs):
                    calls.append(mf._sgx_last is not None)
                    return fn(*args, **kwargs)
                return f
            with lib.temporary_env(numint.NumInt, nr_rks=spy(nr_rks), nr_uks=spy(nr_uks)):
                e = mf.kernel()
            self.assertAlmostEqual(e, e_full, 10)
            # no XC integration after the SCF has ended
            self.assertTrue(len(calls) > 0 and not any(calls))
            self.assertEqual(mf.with_df.grids_level_f, 1)
        # a functional without exact exchange has nothing on the SGX grid
        mf = dft.RKS(mol, xc='pbe').RIJCOSX()
        e = mf.kernel()
        mf.with_df.grids_level_energy = None
        self.assertAlmostEqual(e, mf.kernel(), 10)

    def test_mixed_range(self):
        # hyb K + (alpha - hyb) K_LR of a range-separated hybrid from one evaluation of the
        # mixed-range integrals (qcint) against the two K builds
        from pyscf.sgx import sgx_jk
        if not sgx_jk.mixed_range_supported():
            self.skipTest('int1e_grids of this integral library has no mixed-range operator')
        mol = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', basis='def2-svp', verbose=0)
        mol1 = gto.M(atom=mol.atom, basis='def2-svp', charge=1, spin=1, verbose=0)
        mf = dft.RKS(mol, xc='wb97x').RIJCOSX()
        sdf = mf.with_df
        sdf.sgx_tol_pair = None
        sdf.build(level=1)
        self.assertTrue(sdf.mixed_range_ok())
        dm = mf.get_init_guess()
        vk = sdf.get_jk(dm, 1, None, False, True)[1]
        vklr = sdf.get_jk(dm, 1, None, False, True, omega=.3)[1]
        vj, vkm = sdf.get_jk(dm, 1, None, True, True, omega=.3, mix=(.2, .7))
        self.assertAlmostEqual(abs(vkm - (.2 * vk + .7 * vklr)).max(), 0, 11)
        self.assertAlmostEqual(abs(vj - sdf.get_jk(dm, 1, None, True, False)[0]).max(), 0, 12)
        # the range parameter and the coefficients are back to those of the molecule
        self.assertEqual(mol.omega, 0)
        self.assertEqual(abs(mol._env[[sgx_jk.PTR_RANGE_COEFF_FULL, sgx_jk.PTR_RANGE_COEFF_LR]]).max(), 0)
        for make in (lambda: dft.RKS(mol, xc='wb97x'), lambda: dft.RKS(mol, xc='cam-b3lyp'),
                     lambda: dft.UKS(mol1, xc='wb97x')):
            with lib.temporary_env(sgx_jk, MIXED_RANGE=False):
                mf0 = make().RIJCOSX()
                mf0.conv_tol = 1e-11
                e0 = mf0.kernel()
                g0 = mf0.nuc_grad_method().kernel()
            mf1 = make().RIJCOSX()
            mf1.conv_tol = 1e-11
            kcalls = []
            get_k_only = sgx_jk.get_k_only
            def spy(sgx, *args, **kwargs):
                kcalls.append(sgx.mol.omega)
                return get_k_only(sgx, *args, **kwargs)
            with lib.temporary_env(sgx_jk, get_k_only=spy):
                e1 = mf1.kernel()
            # every K build is the mixed-range one
            self.assertTrue(len(kcalls) > 0 and all(w == .3 or abs(w - .33) < 1e-12 for w in kcalls))
            # one per Fock build (the first, each cycle, the last) and the energy on the larger grid
            self.assertEqual(len(kcalls), mf1.cycles + 3)
            self.assertAlmostEqual(e1, e0, 8)
            self.assertAlmostEqual(abs(mf1.nuc_grad_method().kernel() - g0).max(), 0, 6)
        # J on the SGX grid keeps the two passes
        mf = sgx.sgx_fit(dft.RKS(mol, xc='wb97x'))
        self.assertEqual(mf.get_jk_mixed_range(mol, dm, 1, .3, .2, .7), (None, None))

    def test_rijcosx_grad(self):
        # the step on the larger grid leaves the SCF's grid and data to the gradients
        mol = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', basis='def2-svp', verbose=0)
        mf = dft.RKS(mol, xc='b3lyp').RIJCOSX()
        mf.kernel()
        g = mf.nuc_grad_method().kernel()
        mf1 = dft.RKS(mol, xc='b3lyp').RIJCOSX()
        mf1.with_df.grids_level_energy = None
        mf1.kernel()
        g1 = mf1.nuc_grad_method().kernel()
        self.assertAlmostEqual(abs(g - g1).max(), 0, 8)

    def test_grad_solvent_order(self):
        # A solvent model goes on after SGX. Applied before it, the SGX gradients
        # would come back without the solvent's terms, so that order is refused.
        from pyscf.solvent.grad.pcm import WithSolventGrad
        def model(r):
            mol = gto.M(atom=f'H 0 0 0; F 0 0 {r}', unit='Bohr', basis='sto-3g', verbose=0)
            mf = scf.RHF(mol).RIJCOSX().PCM()
            mf.with_df.grids_level_energy = None  # the energy on the gradients' grid
            mf.conv_tol = 1e-12
            return mf
        mf = model(1.8)
        mol = mf.mol
        self.assertRaises(NotImplementedError, scf.RHF(mol).PCM().RIJCOSX().nuc_grad_method)
        self.assertRaises(NotImplementedError, sgx.sgx_fit(scf.RHF(mol).PCM()).nuc_grad_method)

        mf.kernel()
        mf_grad = mf.nuc_grad_method()
        self.assertIsInstance(mf_grad, WithSolventGrad)
        g = mf_grad.kernel()
        # the solvent moves this component by 3e-3
        e1 = model(1.8 + 1e-4).kernel()
        e2 = model(1.8 - 1e-4).kernel()
        self.assertAlmostEqual(g[1,2], (e1 - e2) / 2e-4, 7)

    def test_rijcosx_rsh(self):
        # a range-separated hybrid: the long-range K on the RSH copy of the SGX object, with the
        # build's state (full density, pair threshold), and no long-range J
        from pyscf.df import df_jk
        mol = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', basis='def2-svp', verbose=0)
        omegas = []
        get_j = df_jk.get_j
        def get_j_spy(dfobj, dm, *args, **kwargs):
            omegas.append(dfobj.mol.omega)
            return get_j(dfobj, dm, *args, **kwargs)
        from pyscf.sgx import sgx_jk
        # the two K builds of a range-separated hybrid (the mixed-range operator, which
        # replaces them where the integral library has it, is in test_mixed_range)
        mixed_range = sgx_jk.MIXED_RANGE
        sgx_jk.MIXED_RANGE = False
        self.addCleanup(setattr, sgx_jk, 'MIXED_RANGE', mixed_range)
        with lib.temporary_env(df_jk, get_j=get_j_spy):
            mf = dft.RKS(mol, xc='wb97x').RIJCOSX()
            e = mf.kernel()
        self.assertTrue(mf.converged)
        self.assertTrue(len(omegas) > 0 and all(w == 0 for w in omegas))
        # the long-range copy takes the full-range object's grid and the grid's data
        sdf = mf.with_df
        (rsh,) = sdf._rsh_df.values()
        self.assertTrue(rsh.grids is sdf.grids)
        self.assertTrue(rsh._pjs_data._share is sdf._pjs_data)
        self.assertTrue(rsh._pjs_data._overlap_correction_matrix
                        is sdf._pjs_data._overlap_correction_matrix)
        self.assertTrue(getattr(rsh._pjs_data, '_ao_on_grids', None) is None)
        self.assertTrue(getattr(sdf._pjs_data, '_ao_on_grids', None) is not None)
        mf1 = dft.RKS(mol, xc='wb97x').RIJCOSX()
        mf1.with_df.sgx_tol_pair = None
        e1 = mf1.kernel()
        self.assertAlmostEqual(e, e1, 7)

    def test_uks_total_density_j(self):
        # an unrestricted model fits the J of the sum of its two densities (one fit, not
        # two), in the Fock build and in the gradient
        import numpy
        from pyscf.df import df_jk
        mol = gto.M(atom='N 0 0 0.1420; H 0 0.8010 -0.4970; H 0 -0.8010 -0.4970',
                    basis='def2-svp', spin=1, verbose=0)
        nsets = []
        get_j = df_jk.get_j
        def spy(dfobj, dm, *args, **kwargs):
            nsets.append(numpy.asarray(dm).ndim)
            return get_j(dfobj, dm, *args, **kwargs)
        with lib.temporary_env(df_jk, get_j=spy):
            mf = dft.UKS(mol, xc='wb97x').RIJCOSX().set(conv_tol=1e-10)
            mf.with_df.grids_level_energy = None
            e = mf.kernel()
        self.assertTrue(mf.converged)
        self.assertTrue(len(nsets) > 0 and all(n == 2 for n in nsets))
        dm = mf.make_rdm1()
        nao = mol.nao
        omega, alpha, hyb = mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=mol.spin)
        vj2, vk2 = mf.get_jk_mixed_range(mol, dm, 1, omega, hyb, alpha - hyb)
        vj1, vk1 = mf.get_jk_mixed_range(mol, dm, 1, omega, hyb, alpha - hyb, j_total=True)
        self.assertEqual(vj2.shape, (2, nao, nao))
        self.assertEqual(vj1.shape, (nao, nao))
        self.assertAlmostEqual(abs(vj1 - (vj2[0] + vj2[1])).max(), 0, 10)
        self.assertAlmostEqual(abs(vk1 - vk2).max(), 0, 12)
        # the J of each density is what the model gave before
        get_mixed = type(mf).get_jk_mixed_range
        def each(self, *args, j_total=False, **kwargs):
            return get_mixed(self, *args, **kwargs)
        with lib.temporary_env(type(mf), get_jk_mixed_range=each):
            mf2 = dft.UKS(mol, xc='wb97x').RIJCOSX().set(conv_tol=1e-10)
            mf2.with_df.grids_level_energy = None
            e2 = mf2.kernel()
        self.assertAlmostEqual(e, e2, 9)
        # one restricted density: as without it
        mfr = dft.RKS(mol.copy().set(spin=0, charge=-1).build(), xc='wb97x').RIJCOSX()
        mfr.build()
        dmr = mfr.get_init_guess()
        vjr = mfr.get_jk_mixed_range(mfr.mol, dmr, 1, omega, hyb, alpha - hyb, j_total=True)[0]
        self.assertAlmostEqual(abs(vjr - mfr.get_j(mfr.mol, dmr)).max(), 0, 10)

        # the gradient
        g = mf.Gradients().set(verbose=0)
        gj2, gk2 = g.get_jk_mixed_range(mol, dm, omega, hyb, alpha - hyb)
        gj1, gk1 = g.get_jk_mixed_range(mol, dm, omega, hyb, alpha - hyb, j_total=True)
        self.assertEqual(gj2.shape, (2, 3, nao, nao))
        self.assertEqual(gj1.shape, (3, nao, nao))
        self.assertAlmostEqual(abs(gj1 - (gj2[0] + gj2[1])).max(), 0, 9)
        self.assertAlmostEqual(abs(gj1.aux.sum((0,1)) - gj2.aux.sum((0,1))).max(), 0, 9)
        self.assertAlmostEqual(abs(gk1 - gk2).max(), 0, 12)
        de = g.kernel()
        get_mixed_grad = type(g).get_jk_mixed_range
        def each_grad(self, *args, j_total=False, **kwargs):
            return get_mixed_grad(self, *args, **kwargs)
        with lib.temporary_env(type(g), get_jk_mixed_range=each_grad):
            de2 = mf.Gradients().set(verbose=0).kernel()
        self.assertAlmostEqual(abs(de - de2).max(), 0, 9)

    def test_veff_no_change(self):
        # get_veff with the density of vhf_last itself (the same array): its J and K,
        # none built; another array of that density is an incremental build as before
        import numpy
        from pyscf.df import df_jk
        mol = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', basis='def2-svp', verbose=0)
        molu = gto.M(atom='N 0 0 0.1420; H 0 0.8010 -0.4970; H 0 -0.8010 -0.4970',
                     basis='def2-svp', spin=1, verbose=0)
        def no_build(*args, **kwargs):
            raise AssertionError('a J or K build')
        for mf in (dft.RKS(mol, xc='b3lyp').RIJCOSX(), dft.RKS(mol, xc='wb97x').RIJCOSX(),
                   dft.RKS(mol, xc='pbe').RIJCOSX(), dft.UKS(molu, xc='wb97x').RIJCOSX(),
                   dft.UKS(molu, xc='pbe0').RIJCOSX(), dft.UKS(molu, xc='pbe').RIJCOSX()):
            mf.build()
            dm = mf.get_init_guess()
            v0 = mf.get_veff(mf.mol, dm)
            with lib.temporary_env(type(mf.with_df), get_jk=no_build):
                with lib.temporary_env(df_jk, get_j=no_build):
                    v1 = mf.get_veff(mf.mol, dm, dm_last=dm, vhf_last=v0)
                    self.assertRaises(AssertionError, mf.get_veff, mf.mol, dm,
                                      dm_last=numpy.array(dm), vhf_last=v0)
            self.assertAlmostEqual(abs(v1 - v0).max(), 0, 12)
            self.assertAlmostEqual(v1.exc, v0.exc, 12)
            self.assertAlmostEqual(v1.ecoul, v0.ecoul, 12)
            self.assertAlmostEqual(abs(v1.vj - v0.vj).max(), 0, 14)
            self.assertTrue(v1.vj is not v0.vj)
            if v0.vk is not None:
                self.assertAlmostEqual(abs(v1.vk - v0.vk).max(), 0, 14)
            self.assertAlmostEqual(mf.energy_tot(dm, vhf=v1), mf.energy_tot(dm, vhf=v0), 11)

    def test_grad_k_blocks(self):
        # the K gradient in several blocks of the grid, the last one smaller, as in one:
        # the arrays of a block are released at its end
        from pyscf.sgx import sgx_jk
        mol = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', basis='def2-svp', verbose=0)
        molu = gto.M(atom='N 0 0 0.1420; H 0 0.8010 -0.4970; H 0 -0.8010 -0.4970',
                     basis='def2-svp', spin=1, verbose=0)
        get_loop_data = sgx_jk.SGXData.get_loop_data
        seen = []
        def small_blocks(self, *args, **kwargs):
            out = list(get_loop_data(self, *args, **kwargs))
            if kwargs.get('grad'):
                ngrids = self.grids.weights.size
                out[4] = sgx_jk.SGX_BLKSIZE * max(1, int(ngrids / 2.6) // sgx_jk.SGX_BLKSIZE)
                seen.append((ngrids, out[4]))
            return tuple(out)
        models = (dft.RKS(mol, xc='b3lyp').RIJCOSX(), dft.UKS(molu, xc='wb97x').RIJCOSX())
        for mf in models:
            mf.with_df.grids_level_energy = None
            mf.conv_tol = 1e-10
            mf.kernel()
            de0 = mf.Gradients().set(verbose=0).kernel()
            del seen[:]
            with lib.temporary_env(sgx_jk.SGXData, get_loop_data=small_blocks):
                de1 = mf.Gradients().set(verbose=0).kernel()
            self.assertTrue(len(seen) > 0 and all(n > 2 * blk for n, blk in seen))
            self.assertAlmostEqual(abs(de1 - de0).max(), 0, 9)
        # the block size counts the arrays of a block and the copies made beside them
        sgxdat = models[0].with_df._pjs_data
        nao = mol.nao
        ngrids = sgxdat.grids.weights.size
        budget = 2.  # MB
        with lib.temporary_env(lib, current_memory=lambda: (1000., 1000.)):
            with lib.temporary_env(sgxdat, max_memory=1000 + budget):
                for nset in (1, 2):
                    blk = get_loop_data(sgxdat, nset=nset, grad=True)[4]
                    self.assertLess(blk, ngrids)
                    self.assertEqual(blk % sgx_jk.SGX_BLKSIZE, 0)
                    arrays = (9 + 5 * nset) * nao * 8e-6
                    self.assertLessEqual(blk * arrays, budget)
                    self.assertGreater((blk + sgx_jk.SGX_BLKSIZE) * arrays, budget)

    def test_sgx_jk_blocks(self):
        # SGX J and K in several blocks of the grid (a small max_memory) as in one
        mol = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', basis='ccpvdz', verbose=0)
        mf = sgx.sgx_fit(scf.RHF(mol))
        mf.with_df.grids_level_f = 1
        e0 = mf.kernel()
        mf = sgx.sgx_fit(scf.RHF(mol))
        mf.with_df.grids_level_f = 1
        mf.with_df.max_memory = 1
        e1 = mf.kernel()
        self.assertAlmostEqual(e1, e0, 10)

if __name__ == "__main__":
    print("Full Tests for SGX")
    unittest.main()
