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

import unittest
import numpy
import numpy as np
from pyscf import scf, gto, solvent, mcscf, cc, dft
from pyscf.solvent import ddcosmo, pcm

def setUpModule():
    global mol, mol0, epsilon
    mol0 = gto.Mole()
    mol0.atom = '''
O       0.0000000000    -0.0000000000     0.1174000000
H      -0.7570000000    -0.0000000000    -0.4696000000
H       0.7570000000     0.0000000000    -0.4696000000
    '''
    mol0.basis = 'sto3g'
    mol0.output = '/dev/null'
    mol0.build(verbose=0)
    mol = mol0.copy()
    mol.nelectron = mol.nao * 2
    epsilon = 35.9

def diagonalize(a, b, nroots=5):
    nocc, nvir = a.shape[:2]
    nov = nocc * nvir
    a = a.reshape(nov, nov)
    b = b.reshape(nov, nov)
    h = np.block([[a        , b       ],
                  [-b.conj(),-a.conj()]])
    e, xy = np.linalg.eig(np.asarray(h))
    sorted_indices = np.argsort(e)

    e_sorted = e[sorted_indices]
    xy_sorted = xy[:, sorted_indices]

    e_sorted_final = e_sorted[e_sorted > 1e-3]
    xy_sorted = xy_sorted[:, e_sorted > 1e-3]
    return e_sorted_final[:nroots], xy_sorted[:, :nroots]

def tearDownModule():
    global mol, mol0
    mol.stdout.close()
    mol0.stdout.close()
    del mol, mol0

def _energy_with_solvent(mf, method):
    cm = pcm.PCM(mf.mol)
    cm.eps = epsilon
    cm.verbose = 0
    cm.lebedev_order = 29
    cm.method = method
    mf = mf.PCM(cm)
    e_tot = mf.kernel()
    return e_tot

class KnownValues(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_grids = dft.radi.ATOM_SPECIFIC_TREUTLER_GRIDS
        dft.radi.ATOM_SPECIFIC_TREUTLER_GRIDS = False

    @classmethod
    def tearDownClass(cls):
        dft.radi.ATOM_SPECIFIC_TREUTLER_GRIDS = cls.original_grids

    def test_surface_matrices(self):
        # S, K and R are not kept (pcm._SurfaceMatrices): the charges come from D
        # and the factors of K, and the matrices made on request are the definitions
        mol1 = gto.M(atom='O 0 0 0.12; H 0 0.76 -0.47; H 0 -0.76 -0.47; F 2.3 0.2 0.1',
                     basis='sto3g', charge=-1, verbose=0)
        numpy.random.seed(3)
        for method in ('C-PCM', 'COSMO', 'IEF-PCM', 'SS(V)PE'):
            pcmobj = pcm.PCM(mol1)
            pcmobj.method = method
            pcmobj.build()
            im = pcmobj._intermediates
            n = len(pcmobj.surface['charge_exp'])
            D0, S = pcm.get_D_S(pcmobj.surface, with_S=True, with_D=True)
            A, f = im['A'], im['f_epsilon']
            if method in ('C-PCM', 'COSMO'):
                K, R = S, -f * numpy.eye(n)
                self.assertIsNone(im['R'])
            else:
                DA = D0 * A
                DAS = DA.dot(S)
                c = f / (2 * numpy.pi)
                K = S - c * DAS if method == 'IEF-PCM' else S - c / 2 * (DAS + DAS.T)
                R = -f * (numpy.eye(n) - DA / (2 * numpy.pi))
                self.assertAlmostEqual(abs(im['D'] - D0).max(), 0, 12)
                self.assertAlmostEqual(abs(im['R'] - R).max(), 0, 12)
            self.assertAlmostEqual(abs(im['S'] - S).max(), 0, 12)
            self.assertAlmostEqual(abs(im['K'] - K).max(), 0, 11)
            x = numpy.random.rand(3, n)
            self.assertAlmostEqual(abs(pcm._R_dot(pcmobj, x) - x.dot(R.T)).max(), 0, 11)
            self.assertAlmostEqual(abs(pcm._R_dot(pcmobj, x, trans=True) - x.dot(R)).max(), 0, 11)
            self.assertAlmostEqual(abs(pcm._R_dot(pcmobj, x[0]) - R.dot(x[0])).max(), 0, 11)
            ref = numpy.linalg.solve(K, x.T).T
            self.assertAlmostEqual(abs(pcm._K_solve(pcmobj, x) - ref).max() / abs(ref).max(), 0, 9)
            ref = numpy.linalg.solve(K.T, x.T).T
            self.assertAlmostEqual(abs(pcm._K_solve(pcmobj, x, trans=True) - ref).max() / abs(ref).max(), 0, 9)
            # nothing of S, K, R among what is kept
            self.assertFalse({'S', 'K', 'R'} & set(im))
            self.assertEqual(sum(1 for v in im.values() if getattr(v, 'shape', None) == (n, n)),
                             0 if method in ('C-PCM', 'COSMO') else 1)

    def test_CPCM(self):
        e_tot = _energy_with_solvent(scf.RHF(mol), 'C-PCM')
        print(f"Energy error in RHF with C-PCM: {numpy.abs(e_tot - -71.19244927767662)}")
        assert numpy.abs(e_tot - -71.19244927767662) < 1e-5

    def test_COSMO(self):
        e_tot = _energy_with_solvent(scf.RHF(mol), 'COSMO')
        print(f"Energy error in RHF with COSMO: {numpy.abs(e_tot - -71.16259314943571)}")
        assert numpy.abs(e_tot - -71.16259314943571) < 1e-5

    def test_IEFPCM(self):
        e_tot = _energy_with_solvent(scf.RHF(mol), 'IEF-PCM')
        print(f"Energy error in RHF with IEF-PCM: {numpy.abs(e_tot - -71.19244457024647)}")
        assert numpy.abs(e_tot - -71.19244457024647) < 1e-5

    def test_SSVPE(self):
        e_tot = _energy_with_solvent(scf.RHF(mol), 'SS(V)PE')
        print(f"Energy error in RHF with SS(V)PE: {numpy.abs(e_tot - -71.13576912425178)}")
        assert numpy.abs(e_tot - -71.13576912425178) < 1e-5

    def test_uhf(self):
        e_tot = _energy_with_solvent(scf.UHF(mol), 'IEF-PCM')
        print(f"Energy error in UHF with IEF-PCM: {numpy.abs(e_tot - -71.19244457024645)}")
        assert numpy.abs(e_tot - -71.19244457024645) < 1e-5

    def test_rks(self):
        e_tot = _energy_with_solvent(dft.RKS(mol, xc='b3lyp'), 'IEF-PCM')
        print(f"Energy error in RKS with IEF-PCM: {numpy.abs(e_tot - -71.67007402042326)}")
        assert numpy.abs(e_tot - -71.67007402042326) < 1e-5

    def test_uks(self):
        e_tot = _energy_with_solvent(dft.UKS(mol, xc='b3lyp'), 'IEF-PCM')
        print(f"Energy error in UKS with IEF-PCM: {numpy.abs(e_tot - -71.67007402042326)}")
        assert numpy.abs(e_tot - -71.67007402042326) < 1e-5

    def test_dfrks(self):
        e_tot = _energy_with_solvent(dft.RKS(mol, xc='b3lyp').density_fit(), 'IEF-PCM')
        print(f"Energy error in DFRKS with IEF-PCM: {numpy.abs(e_tot - -71.67135250643568)}")
        assert numpy.abs(e_tot - -71.67135250643568) < 1e-5

    def test_dfuks(self):
        e_tot = _energy_with_solvent(dft.UKS(mol, xc='b3lyp').density_fit(), 'IEF-PCM')
        print(f"Energy error in DFUKS with IEF-PCM: {numpy.abs(e_tot - -71.67135250643567)}")
        assert numpy.abs(e_tot - -71.67135250643567) < 1e-5

    def test_reset(self):
        mol1 = gto.M(atom='H 0 0 0; H 0 0 .9', basis='cc-pvdz')
        mf = scf.RHF(mol).density_fit().PCM().newton()
        mf = mf.reset(mol1)
        self.assertTrue(mf.mol is mol1)
        self.assertTrue(mf.with_df.mol is mol1)
        self.assertTrue(mf.with_solvent.mol is mol1)
        self.assertTrue(mf._scf.with_df.mol is mol1)
        self.assertTrue(mf._scf.with_solvent.mol is mol1)

        td = mf.TDA()
        td.reset(mol1)
        assert td.mol is mol1
        assert td.with_solvent.mol is mol1
        assert td._scf.mol is mol1
        assert td._scf.with_solvent.mol is mol1

        #tdg = td.Gradients()
        #tdg.reset(mol1)
        #assert tdg.mol is mol1
        #assert tdg.base.mol is mol1
        #assert tdg.base.with_solvent.mol is mol1
        #assert tdg.base._scf.mol is mol1
        #assert tdg.base._scf.with_solvent.mol is mol1

    def test_casci(self):
        mf = scf.RHF(mol0).PCM().run()
        mc = solvent.PCM(mcscf.CASCI(mf,2,2)).run()
        assert numpy.abs(mc.e_tot - -74.97040819700919) < 1e-8

    def test_memory_blocking(self):
        # gh-3266: PCM's surface integrals must fit any memory budget. They are
        # contracted as they are made (int1e_grids through the SGX driver),
        # with no (nao, nao, ngrids) buffer, so the results do not depend on
        # max_memory; and they are the 3c-integrals of fakemol's Gaussian
        # charges.
        from pyscf import df
        mol1 = gto.M(atom='''
O  0.  0.  0.
H  0. -0.757 0.587
H  0. 0.757  0.587''', basis='sto3g')
        dm = scf.RHF(mol1).run(conv_tol=1e-9).make_rdm1()
        cm = pcm.PCM(mol1)
        cm.eps = epsilon
        cm.verbose = 0
        cm.max_memory = 0
        epcm_blk, vmat_blk = cm._get_vind(dm[None])

        cm.max_memory = 2000
        epcm_ref, vmat_ref = cm._get_vind(dm[None])
        self.assertAlmostEqual(epcm_blk, epcm_ref, 12)
        self.assertAlmostEqual(abs(vmat_blk - vmat_ref).max(), 0, 12)

        surface = cm.surface
        fakemol = gto.fakemol_for_charges(surface['grid_coords'],
                                          expnt=surface['charge_exp']**2)
        v_nj = df.incore.aux_e2(mol1, fakemol, intor='int3c2e', aosym='s1')
        v_ref = numpy.einsum('ijL,ij->L', v_nj, dm)
        self.assertAlmostEqual(abs(cm._get_v(dm[None])[0] - v_ref).max(), 0, 11)
        q = cm._intermediates['q_sym']
        vmat_ref = -numpy.einsum('ijL,L->ij', v_nj, q)
        self.assertAlmostEqual(abs(cm._get_vmat(q)[0] - vmat_ref).max(), 0, 12)

    def test_casscf(self):
        mf = scf.RHF(mol0).run()
        mc1 = solvent.PCM(mcscf.CASSCF(mf, 2, 2)).run(conv_tol=1e-9)
        e1 = mc1.e_tot
        assert numpy.abs(e1 - -74.9704130833207) < 1e-8

    def test_ccsd(self):
        mf = scf.RHF(mol0).PCM()
        mf.conv_tol = 1e-12
        mf.kernel()
        mycc = cc.CCSD(mf).PCM()
        mycc.kernel()
        assert numpy.abs(mycc.e_tot - -75.0172322934944) < 1e-8

    def test_tdhf(self):
        mol = gto.Mole(
            verbose = 5,
            output = '/dev/null',
            atom = [
            ['O', (0. , 0., 0.)],
            ['H', (0. , -0.757, 0.587)],
            ['H', (0. , 0.757, 0.587)], ],
            basis = 'def2svp')

        mf = mol.RHF().PCM()
        mf.with_solvent.method = 'C-PCM'
        mf.with_solvent.lebedev_order = 29 # 302 Lebedev grids
        mf.with_solvent.eps = 78
        mf.run(conv_tol=1e-10)

        td = mf.TDHF()
        es = td.kernel(nstates=5)[0]
        es_gound = es + mf.e_tot
        ref = np.array([-75.61072291, -75.54419399, -75.51949191, -75.45219025, -75.40975027])
        assert abs(es_gound - ref).max() < 1e-6

    def test_with_ecp(self):
        mol = gto.M(
            atom = """
                Al      0.000000    0.000000    0.000000
                F       1.650000    0.000000    0.000000
                F      -0.825000    1.428941    0.000000
                F      -0.825000   -1.428941    0.000000
            """,
            basis = "CRENBL",
            ecp = "CRENBL",
            verbose = 0,
        )

        mf = mol.RHF().PCM()
        mf.with_solvent.method = 'C-PCM'
        mf.with_solvent.lebedev_order = 3
        mf.with_solvent.eps = 78
        mf.conv_tol = 1e-10

        test_energy = mf.kernel()
        test_gradient = mf.Gradients().kernel()

        ### Q-Chem reference input
        # $rem
        # JOBTYPE force
        # METHOD HF
        # BASIS CRENBL
        # ECP CRENBL
        # ECP_FIT false
        # ECP_QUAD true
        # solvent_method          pcm
        # SYMMETRY      FALSE
        # SYM_IGNORE    TRUE
        # MAX_SCF_CYCLES 100
        # PURECART 1111
        # SCF_CONVERGENCE 10
        # THRESH        14
        # $end

        # $pcm
        # Theory CPCM
        # Method SWIG
        # Solver INVERSION
        # HeavyPoints 6
        # $end

        # $solvent
        # Dielectric 78
        # $end
        ref_energy = -73.8339216743
        ref_gradient = numpy.array([
            [ -0.006814,     -0.000000,     -0.000000],
            [ -0.006077,      0.000000,      0.000000],
            [  0.006446,     -0.013978,      0.000000],
            [  0.006446,      0.013978,      0.000000],
        ])

        assert abs(test_energy - ref_energy) < 2e-6
        assert numpy.max(numpy.abs(test_gradient - ref_gradient)) < 1e-5

    def test_iswig(self):
        mol = gto.M(
            atom = """
                H 0 0 0
                F 1 0 0.1
            """,
            basis = "6-31g",
            verbose = 0,
        )

        mf = mol.RHF().PCM()
        mf.with_solvent.method = 'C-PCM'
        mf.with_solvent.lebedev_order = 7
        mf.with_solvent.eps = 78
        mf.with_solvent.surface_discretization_method = "iswig"
        mf.conv_tol = 1e-10

        test_energy = mf.kernel()
        assert mf.converged

        ### Q-Chem reference input
        # $rem
        # JOBTYPE sp
        # METHOD HF
        # BASIS 6-31g
        # solvent_method          pcm
        # SYMMETRY      FALSE
        # SYM_IGNORE    TRUE
        # MAX_SCF_CYCLES 100
        # PURECART 1111
        # SCF_CONVERGENCE 10
        # THRESH        14
        # $end

        # $pcm
        # Theory CPCM
        # Method iSWIG
        # Solver INVERSION
        # HeavyPoints 26
        # HPoints 26
        # $end

        # $solvent
        # Dielectric 78
        # $end

        ### SWIG instead of iSWIG: -99.9889787249
        ref_energy = -99.9890988749

        assert abs(test_energy - ref_energy) < 1e-8

    def test_cartesian_basis(self):
        ### Q-Chem reference input
        # $rem
        # JOBTYPE freq
        # METHOD HF
        # BASIS def2-tzvp
        # solvent_method          pcm
        # SYMMETRY      FALSE
        # SYM_IGNORE    TRUE
        # MAX_SCF_CYCLES 100
        # PURECART 2222
        # SCF_CONVERGENCE 10
        # THRESH        14
        # $end

        # $pcm
        # Theory CPCM
        # Method SWIG
        # Solver INVERSION
        # HeavyPoints 302
        # HPoints 302
        # $end

        # $solvent
        # Dielectric 35.9
        # $end
        mol = gto.M(
            atom = """
                H 0 0 0
                F 1 0 0.1
            """,
            basis = "def2-tzvp",
            cart = 1,
            verbose = 0,
        )
        e_tot = _energy_with_solvent(scf.RHF(mol), 'C-PCM')
        assert numpy.abs(e_tot - -100.0632200433) < 1e-10

class FittedSurfaceTerms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pyscf import df
        cls.mol = gto.M(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692; F 0.3 0.2 2.1',
                        basis='def2-svp', charge=-1, verbose=0)
        # a density of the anion (in the gas phase)
        cls.dm = dft.RKS(cls.mol, xc='pbe').RIJCOSX(auxbasis=df.aug_etb(cls.mol)).run().make_rdm1()

    def _model(self, method, mol=None, xc='pbe', uks=False):
        from pyscf import df
        mol = mol or self.mol
        mf = (dft.UKS if uks else dft.RKS)(mol, xc=xc).RIJCOSX(auxbasis=df.aug_etb(mol))
        if method == 'SMD':
            mf = mf.SMD()
            mf.with_solvent.solvent = 'water'
        else:
            mf = mf.PCM()
            mf.with_solvent.method = method
            mf.with_solvent.eps = 78.3553
        mf.with_solvent.lebedev_order = 11
        return mf

    def test_terms(self):
        # The surface terms from the Coulomb fit: the exact ones within the fitting
        # error; the same numbers from the J build of a Fock build (no pass of their
        # own), from an incremental J build, and from passes of their own; the Fock
        # term is the derivative of the energy; the solvent object of the model keeps
        # its own charges
        from pyscf import lib
        from pyscf.df import df_jk
        mol = self.mol
        numpy.random.seed(7)
        x = numpy.random.random((mol.nao, mol.nao)) - .5
        x = x + x.T
        for method in ('IEF-PCM', 'C-PCM', 'SS(V)PE', 'SMD'):
            mf = self._model(method)
            ws = mf.with_solvent
            dm = self.dm
            dm2 = dm + 1e-2 * x
            e0, v0 = ws._get_vind(dm)
            q0 = ws._intermediates['q_sym'].copy()
            fitted = pcm.fitted_surface_terms(ws, mf)
            self.assertIsInstance(fitted, pcm.FittedSurfaceTerms)
            self.assertEqual(fitted.method, ws.method)
            e1, v1 = fitted._get_vind(dm)
            # the fitting error of this small basis: 2% of the energy of the term
            # (-0.127 Eh), 4e-3 of the Fock term (0.27)
            self.assertLess(abs(e1 - e0), .04 * abs(e0))
            self.assertLess(abs(v1 - v0).max(), .04 * abs(v0).max())
            self.assertLess(abs(fitted._intermediates['q_sym'] - q0).max(), .1 * abs(q0).max())
            self.assertTrue(abs(e1 - e0) > 1e-9)
            self.assertAlmostEqual(abs(ws._intermediates['q_sym'] - q0).max(), 0, 14)
            # the two spin densities: the terms of their sum
            e, v = fitted._get_vind(numpy.array([dm * .6, dm * .4]))
            self.assertAlmostEqual(e, e1, 11)
            # the derivative of the energy with the density matrix
            d = 1e-4
            e_p = pcm.fitted_surface_terms(ws, mf)._get_vind(dm + d * x)[0]
            e_m = pcm.fitted_surface_terms(ws, mf)._get_vind(dm - d * x)[0]
            self.assertAlmostEqual((e_p - e_m) / (2 * d), numpy.einsum('ij,ji', v1, x), 7)

            # within a Fock build: the J build of its density makes the terms
            passes = []
            drv, drv_many = df_jk._RIJEngineData.drv, df_jk._RIJEngineData.drv_many
            def spy(self, npass, *args):
                passes.append(npass)
                return drv(self, npass, *args)
            def spy_many(self, npass, *args):
                passes.append(npass)
                return drv_many(self, npass, *args)
            vj0 = df_jk.get_j(mf.with_df, dm, 1, mf.direct_scf_tol)
            fitted = pcm.fitted_surface_terms(ws, mf)
            with lib.temporary_env(df_jk._RIJEngineData, drv=spy, drv_many=spy_many):
                with fitted.in_j_build(dm):
                    self.assertTrue(mf.with_df._rij_engine.companion is fitted)
                    vj = df_jk.get_j(mf.with_df, dm, 1, mf.direct_scf_tol)
                self.assertIsNone(mf.with_df._rij_engine.companion)
                self.assertFalse(hasattr(mf.with_df, '_rij_companion'))
                e, v = fitted.kernel(dm)
                self.assertEqual(passes, [1, 2])
                self.assertAlmostEqual(abs(vj - vj0).max(), 0, 10)
                self.assertAlmostEqual(e, e1, 11)
                self.assertAlmostEqual(abs(v - v1).max(), 0, 10)
                # an incremental J build: the change of the density from the last build
                e_ref, v_ref = pcm.fitted_surface_terms(ws, mf)._get_vind(dm2)
                del passes[:]
                with fitted.in_j_build(dm2):
                    df_jk.get_j(mf.with_df, dm2 - dm, 1, mf.direct_scf_tol)
                e, v = fitted.kernel(dm2)
                self.assertEqual(passes, [1, 2])
                self.assertAlmostEqual(e, e_ref, 10)
                self.assertAlmostEqual(abs(v - v_ref).max(), 0, 9)
                # a build that makes no J of its density: the terms from the coefficients
                # kept for it (one pass, the Fock term) or from two passes
                del passes[:]
                with fitted.in_j_build(dm2):
                    pass
                e, v = fitted.kernel(dm2)
                self.assertEqual(passes, [2])
                self.assertAlmostEqual(e, e_ref, 11)
                del passes[:]
                with fitted.in_j_build(dm):
                    df_jk.get_j(mf.with_df, dm * .5, 1, mf.direct_scf_tol)
                e, v = fitted.kernel(dm)
                self.assertEqual(passes, [1, 2, 1, 2])
                self.assertAlmostEqual(e, e1, 11)
                self.assertAlmostEqual(abs(v - v1).max(), 0, 10)
            self.assertAlmostEqual(abs(ws._intermediates['q_sym'] - q0).max(), 0, 14)

    def test_where_not(self):
        from pyscf import lib
        mol = self.mol
        mf = self._model('IEF-PCM')
        ws = mf.with_solvent
        self.assertIsNotNone(pcm.fitted_surface_terms(ws, mf))
        # no Coulomb fit through the J-engine; a solvent that does not respond; another
        # kind of solvent model; integrals beyond their share of max_memory
        self.assertIsNone(pcm.fitted_surface_terms(ws, dft.RKS(mol, xc='pbe').PCM()))
        self.assertIsNone(pcm.fitted_surface_terms(ws, dft.RKS(mol, xc='pbe').density_fit()))
        with lib.temporary_env(mf.with_df, dfj=False):
            self.assertIsNone(pcm.fitted_surface_terms(ws, mf))
        with lib.temporary_env(ws, frozen=True):
            self.assertIsNone(pcm.fitted_surface_terms(ws, mf))
        self.assertIsNone(pcm.fitted_surface_terms(ddcosmo.DDCOSMO(mol), mf))
        with lib.temporary_env(pcm, FIT_MEMORY=1e-9):
            self.assertIsNone(pcm.fitted_surface_terms(ws, mf))
        molc = gto.M(atom=mol.atom, basis='def2-svp', charge=-1, cart=True, verbose=0)
        mfc = dft.RKS(molc, xc='pbe').RIJCOSX().PCM()
        self.assertIsNone(pcm.fitted_surface_terms(mfc.with_solvent, mfc))

    def test_two_level_scf(self):
        # The cheap model of a two-level SCF takes the surface terms from its Coulomb
        # fit: the exact surface integrals are evaluated in the model's own builds
        # only (two passes each), the solution is the model's with its exact terms,
        # and its solvent object ends with the charges of its own last build
        from pyscf import lib
        mol = self.mol
        molu = gto.M(atom='N 0 0 0.1420; H 0 0.8010 -0.4970; H 0 -0.8010 -0.4970',
                     basis='def2-svp', spin=1, verbose=0)
        calls = []
        grids_dot = pcm._int1e_grids_dot
        def counted(*args, **kwargs):
            calls.append(1)
            return grids_dot(*args, **kwargs)
        def exact(method, mol, xc, uks):
            mf = (dft.UKS if uks else dft.RKS)(mol, xc=xc)
            if method == 'SMD':
                mf = mf.SMD()
                mf.with_solvent.solvent = 'water'
            else:
                mf = mf.PCM()
                mf.with_solvent.method = method
            mf.with_solvent.lebedev_order = 11
            return mf
        for make in (lambda: self._model('SMD', xc='b3lyp'),
                     lambda: self._model('IEF-PCM', molu, 'wb97x', True),
                     lambda: exact('SMD', molu, 'pbe0', True),
                     lambda: exact('C-PCM', mol, 'wb97x', False)):
            ref = make().set(conv_tol=1e-11)
            if hasattr(ref, 'with_df'):
                ref.with_df.grids_level_energy = None
            e_ref = ref.kernel()
            g_ref = ref.Gradients().set(verbose=0).kernel()
            energies = {}
            for fit in (True, False):
                mf = make().set(conv_tol=1e-10, two_level=True, two_level_solvent_fit=fit)
                if hasattr(mf, 'with_df'):
                    mf.with_df.grids_level_energy = None
                del calls[:]
                with lib.temporary_env(pcm, _int1e_grids_dot=counted):
                    e = energies[fit] = mf.kernel()
                self.assertTrue(mf.converged)
                self.assertAlmostEqual(e, e_ref, 8)
                if fit:
                    self.assertEqual(len(calls), 2 * mf.cycles)
                else:
                    self.assertTrue(len(calls) > 2 * mf.cycles)
                # the model's solvent object: the exact charges of the density it keeps
                ws = mf.with_solvent
                self.assertIsInstance(ws, pcm.PCM)
                q = ws._intermediates['q_sym'].copy()
                ws._get_vind(ws._intermediates['dm'])
                self.assertAlmostEqual(abs(ws._intermediates['q_sym'] - q).max(), 0, 12)
                g = mf.Gradients().set(verbose=0).kernel()
                self.assertAlmostEqual(abs(g - g_ref).max(), 0, 5)
            self.assertAlmostEqual(energies[True], energies[False], 8)

    def test_released_after_scf(self):
        # The cheap model's surface terms, with their integrals, go when the SCF that
        # made them returns, without a cyclic collection: nothing that a Fock build
        # leaves behind refers to them (with a range-separated functional the SGX
        # object makes a twin of itself during the first build, which stays)
        import gc
        import weakref
        from pyscf import lib
        molu = gto.M(atom='N 0 0 0.1420; H 0 0.8010 -0.4970; H 0 -0.8010 -0.4970',
                     basis='def2-svp', spin=1, verbose=0)
        made = []
        fitted_surface_terms = pcm.fitted_surface_terms
        def recorded(*args):
            fitted = fitted_surface_terms(*args)
            if fitted is not None:
                made.append(weakref.ref(fitted))
            return fitted
        def exact():
            mf = dft.UKS(molu, xc='wb97x').PCM()
            mf.with_solvent.lebedev_order = 11
            return mf
        # a model that shares its SGX object with the cheap model, and one with exact J
        # and K, whose cheap model has an SGX object of its own
        for make in (lambda: self._model('SMD', molu, 'wb97x', True), exact):
            mf = make().set(two_level=True)
            del made[:]
            gc.collect()
            gc.disable()
            try:
                with lib.temporary_env(pcm, fitted_surface_terms=recorded):
                    mf.kernel()
                alive = [ref() is not None for ref in made]
            finally:
                gc.enable()
            self.assertTrue(mf.converged)
            self.assertEqual(alive, [False])

class NamedSolvent(unittest.TestCase):
    def test_solvent_name(self):
        # issue #3413
        cm = pcm.PCM(mol0, 'toluene')
        self.assertEqual(cm.solvent, 'toluene')
        self.assertAlmostEqual(cm.eps, 2.3741, 12)
        self.assertAlmostEqual(cm.eps_optical, 1.4961**2, 12)
        self.assertAlmostEqual(cm.get_eps_optical(), 1.4961**2, 12)

    def test_default_solvent(self):
        cm = pcm.PCM(mol0)
        self.assertEqual(cm.solvent, '')
        self.assertAlmostEqual(cm.eps, 78.3553, 12)
        self.assertIsNone(cm.eps_optical)

    def test_water_matches_default_eps(self):
        # Naming water must not change eps away from the default
        cm = pcm.PCM(mol0, 'water')
        self.assertAlmostEqual(cm.eps, ddcosmo.EPS_WATER, 12)

    def test_assign_solvent(self):
        cm = pcm.PCM(mol0)
        cm.solvent = 'acetonitrile'
        self.assertAlmostEqual(cm.eps, 35.688, 12)
        self.assertAlmostEqual(cm.eps_optical, 1.3442**2, 12)
        # eps and eps_optical can be overwritten afterwards
        cm.eps = 35.9
        self.assertAlmostEqual(cm.eps, 35.9, 12)
        self.assertEqual(cm.solvent, 'acetonitrile')

    def test_solvent_name_matching(self):
        for name, ref in (('Water', 'water'),
                          ('DMSO', 'dimethylsulfoxide'),
                          ('thf', 'tetrahydrofuran'),
                          ('hexane', 'n-hexane'),
                          ('N,N-DiMethylFormamide', 'N,N-dimethylformamide'),
                          ('carbontetrachloride', 'carbon tetrachloride')):
            self.assertEqual(pcm.PCM(mol0, name).solvent, ref)

    def test_unknown_solvent(self):
        self.assertRaises(RuntimeError, pcm.PCM, mol0, 'unobtainium')

    def test_solvent_energy(self):
        cm = pcm.PCM(mol0, 'acetonitrile')
        cm.lebedev_order = 29
        e_tot = scf.RHF(mol0).PCM(cm).kernel()

        cm_ref = pcm.PCM(mol0)
        cm_ref.eps = 35.688
        cm_ref.lebedev_order = 29
        e_ref = scf.RHF(mol0).PCM(cm_ref).kernel()
        self.assertAlmostEqual(e_tot, e_ref, 12)

    def test_solvent_name_in_constructor(self):
        e_tot = scf.RHF(mol0).PCM('acetonitrile').kernel()
        e_ref = scf.RHF(mol0).PCM(pcm.PCM(mol0, 'acetonitrile')).kernel()
        self.assertAlmostEqual(e_tot, e_ref, 12)
        e_ref = solvent.PCM(scf.RHF(mol0), 'acetonitrile').kernel()
        self.assertAlmostEqual(e_tot, e_ref, 12)

    def test_solvent_updated_after_build(self):
        cm = pcm.PCM(mol0, 'water')
        cm.build()
        f_epsilon = cm._intermediates['f_epsilon']
        cm.solvent = 'toluene'
        # The intermediates were computed for water. They have to be discarded.
        self.assertFalse(cm._intermediates)
        cm.build()
        self.assertNotAlmostEqual(cm._intermediates['f_epsilon'], f_epsilon, 6)
        eps = cm.eps
        self.assertAlmostEqual(cm._intermediates['f_epsilon'], (eps-1)/eps, 12)

if __name__ == "__main__":
    print("Full Tests for PCMs")
    unittest.main()
