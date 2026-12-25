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
from pyscf import gto
from pyscf import lib
from pyscf import scf
from pyscf import dft
from pyscf.sgx import sgx
from pyscf.sgx import sgx_jk
import os


WATER_CLUSTER = """
O       89.814000000   100.835000000   101.232000000
H       89.329200000    99.976800000   101.063000000
H       89.151600000   101.561000000   101.414000000
O       98.804000000    98.512200000    97.758100000
H       99.782100000    98.646900000    97.916700000
H       98.421800000    99.326500000    97.321300000
O      108.070300000    98.516900000   100.438000000
H      107.172800000    98.878600000   100.690000000
H      108.194000000    98.592200000    99.448100000
"""


class KnownValues(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_grids = dft.radi.ATOM_SPECIFIC_TREUTLER_GRIDS
        dft.radi.ATOM_SPECIFIC_TREUTLER_GRIDS = True

    @classmethod
    def tearDownClass(cls):
        dft.radi.ATOM_SPECIFIC_TREUTLER_GRIDS = cls.original_grids

    def test_sgx_jk(self):
        mol = gto.Mole()
        mol.build(
            verbose = 0,
            atom = [["O" , (0. , 0.     , 0.)],
                    [1   , (0. , -0.757 , 0.587)],
                    [1   , (0. , 0.757  , 0.587)] ],
            basis = 'ccpvdz',
        )
        nao = mol.nao
        #numpy.random.seed(1)
        #dm = numpy.random.random((nao,nao))
        #dm = dm + dm.T
        mf = scf.UHF(mol)
        dm = mf.get_init_guess()
        vjref, vkref = scf.hf.get_jk(mol, dm)

        sgxobj = sgx.SGX(mol)
        sgxobj.grids = sgx_jk.get_gridss(mol, 0, 1e-10)

        with lib.temporary_env(sgxobj, debug=False):
            vj, vk = sgx_jk.get_jk_favork(sgxobj, dm)
        #self.assertAlmostEqual(lib.finger(vj), -19.25235595827077,  9)
        #self.assertAlmostEqual(lib.finger(vk), -16.711443399467267, 9)
        with lib.temporary_env(sgxobj, debug=True):
            vj1, vk1 = sgx_jk.get_jk_favork(sgxobj, dm)
        self.assertAlmostEqual(abs(vj1-vj).max(), 0, 9)
        self.assertAlmostEqual(abs(vk1-vk).max(), 0, 9)
        self.assertAlmostEqual(abs(vjref-vj).max(), 0, 2)
        self.assertAlmostEqual(abs(vkref-vk).max(), 0, 2)

        with lib.temporary_env(sgxobj, debug=False):
            vj, vk = sgx_jk.get_jk_favorj(sgxobj, dm)
        #self.assertAlmostEqual(lib.finger(vj), -19.176378579757973, 9)
        #self.assertAlmostEqual(lib.finger(vk), -16.750915356787406, 9)
        with lib.temporary_env(sgxobj, debug=True):
            vj1, vk1 = sgx_jk.get_jk_favorj(sgxobj, dm)
        self.assertAlmostEqual(abs(vj1-vj).max(), 0, 9)
        self.assertAlmostEqual(abs(vk1-vk).max(), 0, 9)
        self.assertAlmostEqual(abs(vjref-vj).max(), 0, 2)
        self.assertAlmostEqual(abs(vkref-vk).max(), 0, 2)

    def test_dfj(self):
        mol = gto.Mole()
        mol.build(
            verbose = 0,
            atom = [["O" , (0. , 0.     , 0.)],
                    [1   , (0. , -0.757 , 0.587)],
                    [1   , (0. , 0.757  , 0.587)] ],
            basis = 'ccpvdz',
        )
        nao = mol.nao
        numpy.random.seed(1)
        dm = numpy.random.random((nao,nao))
        dm = dm + dm.T

        mf = sgx.sgx_fit(scf.RHF(mol), 'weigend')
        mf.with_df.grids_level_i = 0
        mf.with_df.grids_level_f = 1
        mf.with_df.use_opt_grids = False
        mf.with_df._symm_ovlp_fit = False
        mf.with_df.dfj = True
        mf.build()
        vj, vk = mf.get_jk(mol, dm)
        self.assertAlmostEqual(lib.finger(vj), -19.100356543264645, 9)
        self.assertAlmostEqual(lib.finger(vk), -16.715352176119794, 9)

    def test_rsh_get_jk(self):
        mol = gto.M(
            verbose = 0,
            atom = 'H 0 0 0; H 0 0 1',
            basis = 'ccpvdz',
        )
        nao = mol.nao_nr()
        numpy.random.seed(1)
        dm = numpy.random.random((2,nao,nao))
        sgxobj = sgx.SGX(mol)
        sgxobj.dfj = False
        sgxobj.grids = sgx_jk.get_gridss(mol, 0, 1e-7)
        vj, vk = sgxobj.get_jk(dm, hermi=0, omega=1.1)
        self.assertAlmostEqual(lib.finger(vj), 4.783036401049238, 9)
        self.assertAlmostEqual(lib.finger(vk), 8.60666152195185 , 9)

        vj1, vk1 = scf.hf.get_jk(mol, dm, hermi=0, omega=1.1)
        self.assertAlmostEqual(abs(vj-vj1).max(), 0, 2)
        self.assertAlmostEqual(abs(vk-vk1).max(), 0, 2)

    def test_sgx_dot(self):
        """
        The purpose of this test is to call the SGX dot functions
        with both localized and random density matrices and make
        sure they work in comparison to lib.einsum
        """
        mol = gto.Mole()
        mol.build(
            verbose=0,
            atom=WATER_CLUSTER,
            basis="ccpvdz",
        )
        ao_loc = mol.ao_loc_nr()
        sgxobj = sgx.SGX(mol)
        sgxobj.grids = sgx_jk.get_gridss(mol, 0, 1e-7)
        sgxobj._opt = sgx._make_opt(mol)
        sgxobj.sgx_tol_potential = 1e-13
        sgxobj._build_pjs(1e-13)
        sgxobj._pjs_data.build()
        grids = sgxobj.grids
        ao = gto.eval_gto(mol, "GTOval", grids.coords)
        wao = ao * grids.weights[:, None]
        nao = mol.nao_nr()
        numpy.random.seed(1)
        dmr = numpy.random.random((nao, nao))
        dmr = numpy.abs(dmr)
        dmr = dmr + dmr.T
        dmr = dmr[None, :]
        sgxobj.get_jk(dmr)
        mf = scf.UHF(mol)
        dm0 = mf.get_init_guess()
        ib = (grids.weights.size // 2) // sgx_jk.BLKSIZE
        im = ib * sgx_jk.BLKSIZE
        shls_slice = (0, mol.nbas)
        mask = grids.non0tab
        tmp_switch = sgx_jk.SWITCH_SIZE
        sgx_jk.SWITCH_SIZE = 0
        for dm in [dm0, dmr]:
            # pair_mask = sgx_jk._get_sgx_dm_mask(sgxobj, dm, ao_loc)
            pair_mask = sgxobj._pjs_data.get_dm_threshold_matrix(dm)
            outr = lib.einsum("gu,xuv->xvg", wao, dm)
            out = sgx_jk._sgxdot_ao_dm(wao, dm, mask, shls_slice, ao_loc)
            self.assertAlmostEqual(abs(outr - out).max(), 0, 13)
            out = sgx_jk._sgxdot_ao_dm(wao, dm, None, shls_slice, ao_loc)
            self.assertAlmostEqual(abs(outr - out).max(), 0, 13)
            out = numpy.empty_like(out)
            sgx_jk._sgxdot_ao_dm(wao, dm, mask, shls_slice, ao_loc, out)
            self.assertAlmostEqual(abs(outr - out).max(), 0, 13)
            out = sgx_jk._sgxdot_ao_dm_sparse(wao, dm, mask, pair_mask, ao_loc)
            self.assertAlmostEqual(abs(outr - out).max(), 0, 13)
            out = sgx_jk._sgxdot_ao_dm_sparse(wao, dm, mask, None, ao_loc)
            self.assertAlmostEqual(abs(outr - out).max(), 0, 13)
            out = sgx_jk._sgxdot_ao_dm_sparse(wao, dm, None, None, ao_loc)
            self.assertAlmostEqual(abs(outr - out).max(), 0, 13)
            out = numpy.empty_like(out)
            out = sgx_jk._sgxdot_ao_dm_sparse(wao, dm, mask, pair_mask, ao_loc)
            self.assertAlmostEqual(abs(outr - out).max(), 0, 13)

            gv = lib.einsum("xuv,gv->xug", dm, ao)
            outr = lib.einsum("gu,xvg->xuv", wao, gv)
            out = sgx_jk._sgxdot_ao_gv(wao, gv, mask, shls_slice, ao_loc)
            self.assertAlmostEqual(abs(outr - out).max(), 0, 13)
            sgx_jk._sgxdot_ao_gv(wao, gv, mask, shls_slice, ao_loc, out=out)
            out[:] *= 0.5
            self.assertAlmostEqual(abs(outr - out).max(), 0, 13)
            out = sgx_jk._sgxdot_ao_gv_sparse(ao, gv, grids.weights, mask, None, ao_loc)
            self.assertAlmostEqual(abs(outr - out).max(), 0, 13)
            sgx_jk._sgxdot_ao_gv_sparse(ao, gv, grids.weights, mask, None, ao_loc, out=out)
            out[:] *= 0.5
            self.assertAlmostEqual(abs(outr - out).max(), 0, 13)
        sgx_jk.SWITCH_SIZE = tmp_switch


class PJunctionScreening(unittest.TestCase):
    def test_pjs(self):
        atom0 = [["O" , (0. , 0.     , 0.)],
                 [1   , (0. , -0.757 , 0.587)],
                 [1   , (0. , 0.757  , 0.587)],]
        atom = []
        for i in range(4):
            atom = atom + [[z, (c[0] + i * 5, c[1], c[2])] for z, c in atom0]
        mol = gto.M(atom=atom, basis='def2-svp', verbose=0)

        mf = dft.RKS(mol)
        mf.xc = 'PBE'
        mf.kernel()
        mf.conv_tol = 1e-9
        dm = mf.make_rdm1()

        mf = sgx.sgx_fit(scf.RHF(mol), pjs=True)
        mf.with_df.grids_level_i = 1
        mf.with_df.grids_level_f = 1
        mf.with_df.use_opt_grids = False
        mf.with_df.sgx_tol_energy = None
        mf.with_df.sgx_tol_potential = None
        mf.direct_scf_tol = 1e-13
        mf.build()
        import time
        t0 = time.monotonic()
        en0 = mf.energy_tot(dm=dm)
        kref = mf.get_k(dm=dm)
        en0scf = mf.kernel()
        t1 = time.monotonic()

        # Turn on P-junction screening. dfj must also be true.
        mf.with_df.reset()
        mf.with_df.sgx_tol_energy = 1e-10
        mf.with_df.sgx_tol_potential = "auto"
        mf.build()
        t2 = time.monotonic()
        en1 = mf.energy_tot(dm=dm)
        en1scf = mf.kernel()
        t3 = time.monotonic()

        print("SGX Times", t3 - t2, t1 - t0)
        self.assertAlmostEqual(abs(en1-en0), 0, 10)
        self.assertAlmostEqual(abs(en1scf-en0scf), 0, 10)

        switch = sgx_jk.SWITCH_SIZE
        for _switch in [0, switch]:
            sgx_jk.SWITCH_SIZE = _switch
            mf.with_df.reset()
            mf.rebuild_nsteps = 5
            mf.with_df.sgx_tol_energy = 1e-10
            mf.with_df.sgx_tol_potential = "auto"
            mf.build()
            en1 = mf.energy_tot(dm=dm)
            k = mf.get_k(dm=dm)
            en1scf = mf.kernel()
            self.assertAlmostEqual(abs(en1-en0), 0, 10)
            self.assertAlmostEqual(abs(en1scf-en0scf), 0, 10)
            self.assertAlmostEqual(numpy.max(numpy.abs(k-kref)), 0, 5)

            mf.with_df.reset()
            mf.with_df.sgx_tol_potential = None
            mf.build()
            en1 = mf.energy_tot(dm=dm)
            k = mf.get_k(dm=dm)
            en1scf = mf.kernel()
            self.assertAlmostEqual(abs(en1-en0), 0, 10)
            self.assertAlmostEqual(abs(en1scf-en0scf), 0, 10)
            self.assertAlmostEqual(numpy.max(numpy.abs(k-kref)), 0, 5)

            mf.with_df.reset()
            mf.with_df.sgx_tol_energy = None
            mf.with_df.sgx_tol_potential = 1e-4
            mf.build()
            k = mf.get_k(dm=dm)
            self.assertAlmostEqual(numpy.max(numpy.abs(k-kref)), 0, 4)

            mf.with_df.reset()
            mf.with_df.sgx_tol_energy = 1e8
            mf.build()
            k2 = mf.get_k(dm=dm)
            self.assertAlmostEqual(numpy.max(numpy.abs(k-k2)), 0, 9)
        sgx_jk.SWITCH_SIZE = switch


class ManyDensities(unittest.TestCase):
    def test_get_k_only_many(self):
        # K of 12 dms at once (SGXnr_direct_k_many) against one dm at a time,
        # with the pair screening of RIJCOSX and with none, symmetric and not
        mol = gto.M(atom=WATER_CLUSTER, basis='def2-svp', verbose=0)
        numpy.random.seed(2)
        nao = mol.nao
        dms = numpy.random.rand(12, nao, nao) - .5
        dms_sym = dms + dms.transpose(0,2,1)
        mf = dft.RKS(mol, xc='b3lyp').RIJCOSX()
        sgx_obj = mf.with_df
        sgx_obj.build(level=1)
        mf._nsteps_direct = 0
        mf._in_scf = False
        for pair_tol in (1e-9, None):
            sgx_obj.sgx_tol_pair = pair_tol
            sgx_obj.sgx_tol_energy = None if pair_tol is None else sgx_obj.sgx_tol_energy
            sgx_obj.sgx_tol_potential = None if pair_tol is None else sgx_obj.sgx_tol_potential
            sgx_obj.reset()
            sgx_obj.build(level=1)
            for d, hermi in ((dms_sym, 1), (dms, 0)):
                nmin = sgx_jk.SGX_MANY_DM_MIN
                try:
                    # SGXnr_direct_k_drv on all dms (the same screening) and
                    # on one at a time
                    sgx_jk.SGX_MANY_DM_MIN = 10**9
                    ref = sgx_obj.get_jk(d, hermi, with_j=False)[1]
                    ref1 = numpy.asarray([sgx_obj.get_jk(x, hermi, with_j=False)[1] for x in d])
                    sgx_jk.SGX_MANY_DM_MIN = 1
                    vk = sgx_obj.get_jk(d, hermi, with_j=False)[1]
                finally:
                    sgx_jk.SGX_MANY_DM_MIN = nmin
                self.assertEqual(vk.shape, d.shape)
                self.assertAlmostEqual(abs(vk - ref).max() / abs(ref).max(), 0, 13)
                self.assertAlmostEqual(abs(vk - ref1).max() / abs(ref).max(), 0, 9)

    def test_get_k_only_transposed_dms(self):
        # Fewer dms than SGX_MANY_DM_MIN in a stack that is not C-contiguous,
        # as the RKS TDA/TDDFT response gets them from lib.einsum: vk once
        # copied their layout (zeros_like), and lib.dot refused to write it
        mol = gto.M(atom=WATER_CLUSTER, basis='def2-svp', verbose=0)
        numpy.random.seed(3)
        nao = mol.nao
        dms = (numpy.random.rand(nao, nao, 5) - .5).transpose(2, 0, 1)
        self.assertFalse(dms.flags.c_contiguous)
        mf = dft.RKS(mol, xc='b3lyp').RIJCOSX()
        sgx_obj = mf.with_df
        sgx_obj.build(level=1)
        mf._nsteps_direct = 0
        mf._in_scf = False
        for optk in (True, False):  # get_k_only, get_jk_favorj
            for hermi in (0, 1):
                d = dms
                if hermi:
                    # the same symmetric matrices, through a transposed view
                    d = numpy.ascontiguousarray(dms + dms.transpose(0, 2, 1))
                    d = d.transpose(0, 2, 1)
                self.assertFalse(d.flags.c_contiguous)
                with lib.temporary_env(sgx_obj, optk=optk):
                    vk = sgx_obj.get_jk(d, hermi, with_j=False)[1]
                    ref = sgx_obj.get_jk(numpy.ascontiguousarray(d), hermi, with_j=False)[1]
                self.assertAlmostEqual(abs(vk - ref).max(), 0, 13)

    def test_get_k_mo(self):
        # K from the factors of the dms, in the MO basis, against K of the dms
        mol = gto.M(atom=WATER_CLUSTER, basis='def2-svp', verbose=0)
        numpy.random.seed(5)
        nao = mol.nao
        nocc = mol.nelectron // 2
        mo_coeff = numpy.linalg.qr(numpy.random.rand(nao, nao))[0]
        mocc = mo_coeff[:,:nocc]
        a = numpy.random.rand(13, nao, nocc) - .5
        d = numpy.matmul(a, mocc.T)
        d = d + d.transpose(0,2,1)
        mf = dft.RKS(mol, xc='b3lyp').RIJCOSX()
        sgx_obj = mf.with_df
        for pair_tol, sym in ((1e-9, True), (1e-9, False), (None, True)):
            sgx_obj.sgx_tol_pair = pair_tol
            sgx_obj._symm_ovlp_fit = sym
            if pair_tol is None:
                sgx_obj.sgx_tol_energy = sgx_obj.sgx_tol_potential = None
            sgx_obj.reset()
            sgx_obj.build(level=1)
            for omega in (None, .3, -.3):
                nmin = sgx_jk.SGX_MANY_DM_MIN
                try:
                    sgx_jk.SGX_MANY_DM_MIN = 1
                    ref = sgx_obj.get_jk(d, 1, with_j=False, omega=omega)[1]
                    vk = sgx_obj.get_k_mo(a, mocc, mo_coeff, omega=omega)
                finally:
                    sgx_jk.SGX_MANY_DM_MIN = nmin
                ref = numpy.matmul(mo_coeff.T, numpy.matmul(ref, mocc))
                self.assertEqual(vk.shape, ref.shape)
                self.assertLess(abs(vk - ref).max() / abs(ref).max(), 1e-12,
                                (pair_tol, sym, omega))
        # too few densities, not a K of get_k_only
        self.assertIsNone(sgx_obj.get_k_mo(a[:7], mocc, mo_coeff))
        with lib.temporary_env(sgx_obj, optk=False):
            self.assertIsNone(sgx_obj.get_k_mo(a, mocc, mo_coeff))

    def test_get_k_mo_groups(self):
        # the K of two groups of densities with orbitals of their own (the spins of an unrestricted
        # response) from one evaluation of the integrals, against the K of their dms
        mol = gto.M(atom=WATER_CLUSTER, basis='def2-svp', verbose=0)
        numpy.random.seed(7)
        nao = mol.nao
        nocc = (mol.nelectron // 2 + 1, mol.nelectron // 2 - 1)
        mo_coeff = [numpy.linalg.qr(numpy.random.rand(nao, nao))[0] for s in range(2)]
        mocc = [mo_coeff[s][:,:nocc[s]] for s in range(2)]
        a = [numpy.random.rand(11, nao, nocc[s]) - .5 for s in range(2)]
        d = [numpy.matmul(a[s], mocc[s].T) for s in range(2)]
        d = numpy.array([x + x.transpose(0,2,1) for x in d])
        mf = dft.RKS(mol, xc='wb97x').RIJCOSX()
        sgx_obj = mf.with_df
        sgx_obj.build(level=1)
        for omega, mix in ((None, None), (.3, None), (.3, (.2, .8))):
            if mix is not None and not sgx_obj.mixed_range_ok():
                continue
            # the dms of both groups in one call, as the screening takes them together
            ref = sgx_obj.get_jk(d.reshape(-1,nao,nao), 1, with_j=False, omega=omega, mix=mix)[1]
            ref = ref.reshape(2, 11, nao, nao)
            vk = sgx_obj.get_k_mo(a, mocc, mo_coeff, omega=omega, mix=mix)
            self.assertEqual(len(vk), 2)
            for s in range(2):
                r = numpy.matmul(mo_coeff[s].T, numpy.matmul(ref[s], mocc[s]))
                self.assertEqual(vk[s].shape, r.shape)
                self.assertLess(abs(vk[s] - r).max() / abs(r).max(), 1e-11, (omega, mix, s))
        # one group of a list is that group alone
        one = sgx_obj.get_k_mo([a[0]], [mocc[0]], [mo_coeff[0]])
        self.assertLess(abs(one[0] - sgx_obj.get_k_mo(a[0], mocc[0], mo_coeff[0])).max(), 1e-13)
        # too few densities in all
        self.assertIsNone(sgx_obj.get_k_mo([a[0][:3], a[1][:4]], mocc, mo_coeff))

    def test_many_dms_block_memory(self):
        # F and G of a block of points are released before the next block
        # makes its own: the peak of numpy's allocations (tracemalloc) over
        # blocks of one batch of points each. A reference kept across blocks
        # holds one more array of a block.
        import tracemalloc
        mol = gto.M(atom=WATER_CLUSTER, basis='def2-svp', verbose=0)
        nao = mol.nao
        nset = 64
        numpy.random.seed(4)
        dms = numpy.random.rand(nset, nao, nao) - .5
        dms = dms + dms.transpose(0,2,1)
        mf = dft.RKS(mol, xc='b3lyp').RIJCOSX()
        sgx_obj = mf.with_df
        sgx_obj.build(level=1)
        mf._nsteps_direct = 0
        mf._in_scf = False
        sgx_jk._require_pjs(sgx_obj, 1e-13)
        # nothing left under max_memory: blocks of SGX_BLKSIZE points
        sgx_obj._pjs_data.max_memory = 0
        blksize = sgx_obj._pjs_data.get_loop_data(nset=nset, with_pair_mask=False)[-1]
        self.assertEqual(blksize, sgx_jk.SGX_BLKSIZE)
        self.assertGreater(sgx_obj.grids.weights.size, 3 * blksize)
        tracemalloc.start()
        try:
            vk = sgx_jk._get_k_only_many(sgx_obj, dms, 1, 1e-13)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertEqual(vk.shape, dms.shape)
        # F and G [points, nao, nset] of a block, beside the densities and K in
        # the layout of the products, [nao, nao, nset] each
        block = blksize * nao * nset * 8
        held = 2 * nao**2 * nset * 8
        self.assertGreater(peak, held + 1.5 * block)
        self.assertLess(peak, held + 2.5 * block)

    def test_k_mo_block_memory(self):
        # the blocks of points of K from the factors of the densities: beside the arrays that
        # get_k_mo makes before its first block they fit in what max_memory leaves, and in
        # MANY_BLOCK_MEMORY where that is less; the same K from blocks of any size
        import tracemalloc
        mol = gto.M(atom=WATER_CLUSTER, basis='def2-svp', verbose=0)
        nao = mol.nao
        nocc = (9, 7)
        nset = 24
        rng = numpy.random.default_rng(6)
        mo_coeff = [numpy.linalg.qr(rng.random((nao, nao)) - .5)[0] for _ in nocc]
        mocc = [c[:,:n].copy() for c, n in zip(mo_coeff, nocc)]
        a = [(rng.random((nset, nao, n)) - .5) * .1 for n in nocc]
        mf = dft.UKS(mol, xc='b3lyp').RIJCOSX()
        sgx_obj = mf.with_df
        sgx_obj.build(level=1)
        mf._nsteps_direct = 0
        mf._in_scf = False
        # few densities on the whole grid in one block: the AO values are kept
        sgx_obj.get_jk(numpy.eye(nao), with_j=False)
        sgxdat = sgx_obj._pjs_data
        ngrids = sgx_obj.grids.weights.size
        self.assertEqual(sgxdat._ao_on_grids.size, ngrids * nao)

        blksizes = []
        get_loop_data = sgxdat.get_loop_data
        def spy(*args, **kwargs):
            out = get_loop_data(*args, **kwargs)
            blksizes.append(out[-1])
            return out
        def k_mo(max_memory, most=4000):
            '''K, the points of a block and the peak of numpy's allocations in MB'''
            del blksizes[:]
            with lib.temporary_env(sgxdat, max_memory=max_memory, get_loop_data=spy), \
                    lib.temporary_env(sgx_jk, MANY_BLOCK_MEMORY=most), \
                    lib.temporary_env(lib, current_memory=lambda: (1000., 1000.)):
                tracemalloc.start()
                try:
                    vk = sgx_obj.get_k_mo(a, mocc, mo_coeff, 1e-13)
                    peak = tracemalloc.get_traced_memory()[1] * 1e-6
                finally:
                    tracemalloc.stop()
            self.assertEqual(len(blksizes), 1)
            return vk, blksizes[0], peak

        ref, blksize, _ = k_mo(1e6)
        self.assertEqual(blksize, ngrids)
        self.assertIsNone(sgxdat._ao_on_grids)
        batch = (2 + 2 * 2 * nset) * nao * sgx_jk.SGX_BLKSIZE * 8e-6
        self.assertGreater(ngrids, 5 * sgx_jk.SGX_BLKSIZE)
        # the least: one batch of points, also without any memory
        least = sgx_jk.k_mo_memory(mol, nset, nocc)
        for max_memory, most, nbatch in ((1000 + least, 4000, 1), (0, 4000, 1),
                                         (1000 + least + 2.1 * batch, 4000, 3),
                                         (1e6, 2.1 * batch, 2)):
            vk, blksize, peak = k_mo(max_memory, most)
            # the shell pairs above the screening are not more than those that overlap
            self.assertIn(blksize // sgx_jk.SGX_BLKSIZE, (nbatch, nbatch + 1))
            if max_memory == 1e6:
                self.assertEqual(blksize, 2 * sgx_jk.SGX_BLKSIZE)
            elif max_memory > 0:
                self.assertLess(1000 + peak, max_memory + sum(v.nbytes for v in vk) * 1e-6)
            for v, r in zip(vk, ref):
                self.assertAlmostEqual(abs(v - r).max(), 0, 12)

if __name__ == "__main__":
    print("Full Tests for sgx_jk")
    unittest.main()
