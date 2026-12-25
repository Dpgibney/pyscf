#!/usr/bin/env python
# Copyright 2014-2026 The PySCF Developers. All Rights Reserved.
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

'''The CPHF response by chunks of dms and H1 in a temporary file: the same numbers'''

import unittest
import weakref
from unittest import mock
import numpy
from pyscf import gto, dft, lib
from pyscf.dft import numint
from pyscf.scf import _response_functions, cphf
from pyscf.hessian import rhf as rhf_hess
from pyscf.hessian import rks as rks_hess
from pyscf.hessian import uhf as uhf_hess


def setUpModule():
    global mol, mf
    mol = gto.M(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692',
                basis='def2-svp', verbose=0)
    mf = dft.RKS(mol, xc='wb97m-v')
    mf.nlcgrids.level = 1
    mf.conv_tol = 1e-11
    mf.kernel()

def tearDownModule():
    global mol, mf
    del mol, mf

def _response(mf):
    nocc = (mf.mo_occ > 0).sum()
    rng = numpy.random.default_rng(5)
    x = rng.random((7, mol.nao, nocc)) - .5
    return rhf_hess.gen_vind(mf, mf.mo_coeff, mf.mo_occ)(x)

class KnownValues(unittest.TestCase):
    def test_vind_mo_exists(self):
        vresp = mf.gen_response(mf.mo_coeff, mf.mo_occ, hermi=1)
        self.assertTrue(hasattr(vresp, 'vind_mo'))

    def test_chunks(self):
        # J + K + long-range K + VV10; J + K; J only; J + long-range K alone; J + short-range K alone
        # and VV10 without any K
        for xc in ('wb97m-v', 'b3lyp', 'pbe', 'lrc-wpbe', 'hse06', 'b97m-v'):
            mf1 = dft.RKS(mol, xc=xc)
            mf1.conv_tol = 1e-11
            if xc in ('wb97m-v', 'b97m-v'):
                mf1.nlcgrids.level = 1
            mf1.kernel()
            ref = _response(mf1)
            for cheaper in (False, True):
                with mock.patch.object(numint._FusedXC, 'lowrank_cheaper', lambda *a: cheaper):
                    whole = _response(mf1)
                    with mock.patch.object(_response_functions, '_cphf_chunk', lambda *a: 2):
                        chunks = _response(mf1)
                self.assertLess(abs(chunks - whole).max(), 1e-10, (xc, cheaper))
                self.assertLess(abs(whole - ref).max(), 1e-10, (xc, cheaper))

    def test_vnlc_from_factors(self):
        # the VV10 response from the factors of the dms, with groups and batches down to one dm,
        # against the MO block of the AO matrices
        mocc = mf.mo_coeff[:,mf.mo_occ>0]
        x = numpy.random.default_rng(11).random((9, mf.mo_coeff.shape[1], mocc.shape[1])) - .5
        a = lib.einsum('pa,kai->kpi', mf.mo_coeff, x)
        dm = numpy.matmul(a, mocc.T)
        dm = dm + dm.transpose(0,2,1)
        # (the pair sums of several dms in double precision: with VV10_SINGLE_PRECISION, the default,
        # a batch of one dm, which takes the sums of one density in double precision, differs from a
        # batch of several by the rounding of their products)
        with lib.temporary_env(rks_hess, VV10_SINGLE_PRECISION=False):
            ref = rks_hess.get_vnlc_resp(mf, mol, mf.mo_coeff, mf.mo_occ, dm, 2000)
            ref = numpy.matmul(mf.mo_coeff.T, numpy.matmul(ref, mocc))
            self.assertGreater(abs(ref).max(), 1e-4)
            for max_memory in (2000, 1):
                out = rks_hess.get_vnlc_resp_mo(mf, mol, mf.mo_coeff, mf.mo_occ, a, max_memory,
                                                numpy.zeros_like(ref))
                self.assertLess(abs(out - ref).max(), 1e-11 * abs(ref).max(), max_memory)
        self.assertTrue(rks_hess.VV10_SINGLE_PRECISION)
        for max_memory in (2000, 1):
            out = rks_hess.get_vnlc_resp_mo(mf, mol, mf.mo_coeff, mf.mo_occ, a, max_memory,
                                            numpy.zeros_like(ref))
            self.assertLess(abs(out - ref).max(), 1e-6 * abs(ref).max(), max_memory)

    def test_vind_mo_vnlc_path(self):
        # vind_mo takes VV10 from the factors, and through the chunks' AO matrices where that path
        # does not apply
        with mock.patch.object(rks_hess, 'get_vnlc_resp_mo', wraps=rks_hess.get_vnlc_resp_mo) as m:
            v = _response(mf)
        self.assertEqual(m.call_count, 1)
        with mock.patch.object(rks_hess, 'get_vnlc_resp_mo', lambda *a: None):
            self.assertLess(abs(_response(mf) - v).max(), 1e-10)

    def test_second_nlcgrids(self):
        # the VV10 part of the response on mf.second_nlcgrids: the factored path and the AO path take
        # that grid, the same grid gives the same response, and a coarser one a slightly different one
        ref = _response(mf)
        try:
            grids = dft.gen_grid.Grids(mol)
            grids.level = 1
            mf.set_second_nlcgrids(grids)
            self.assertIs(mf.second_nlcgrids, grids)
            self.assertIs(rks_hess._vv10_response_grids(mf), grids)
            self.assertAlmostEqual(abs(_response(mf) - ref).max(), 0, 11)
            self.assertIsNotNone(getattr(grids, '_vv10_hess_data', None))
            mf.set_second_nlcgrids(0)
            self.assertEqual(mf.second_nlcgrids.level, 0)
            v0 = _response(mf)
            d0 = abs(v0 - ref).max()
            self.assertLess(d0, 2e-4)
            self.assertGreater(d0, 1e-9)
            # the path through the AO matrices of the dms takes the same grid
            with mock.patch.object(rks_hess, 'get_vnlc_resp_mo', return_value=None):
                self.assertAlmostEqual(abs(_response(mf) - v0).max(), 0, 10)
            # the response without VV10 differs by several times what the coarse grid changes
            nocc = (mf.mo_occ > 0).sum()
            x = numpy.random.default_rng(5).random((7, mol.nao, nocc)) - .5
            vresp = mf.gen_response(mf.mo_coeff, mf.mo_occ, hermi=1, with_nlc=False)
            self.assertGreater(abs(vresp.vind_mo(None, x*2) - ref).max(), 4 * d0)
            self.assertRaises(ValueError, mf.set_second_nlcgrids, 'sg2')
        finally:
            mf.second_nlcgrids = None
        self.assertIs(rks_hess._vv10_response_grids(mf), mf.nlcgrids)
        # the Hessian's own VV10 terms keep mf.nlcgrids
        mf1 = dft.RKS(mol, xc='wb97m-v')
        mf1.nlcgrids.level = 1
        mf1.conv_tol = 1e-11
        mf1.kernel()
        hobj = mf1.Hessian()
        hobj.cphf_residual_tol = 1e-6
        h_ref = hobj.kernel()
        mf1.set_second_nlcgrids(0)
        hobj = mf1.Hessian()
        hobj.cphf_residual_tol = 1e-6
        d = abs(hobj.kernel() - h_ref).max()
        self.assertLess(d, 5e-5)
        self.assertGreater(d, 1e-10)

    def test_h1_split(self):
        # the XC and VV10 kernel potentials of make_h1 as products with the occupied orbitals
        # (rks._make_h1_split): the same H1 mocc, and the same Hessian
        mocc = mf.mo_coeff[:,mf.mo_occ>0]
        for xc in ('lda,vwn', 'pbe', 'r2scan', 'wb97m-v'):
            mf1 = dft.RKS(mol, xc=xc)
            mf1.nlcgrids.level = 0
            mf1.conv_tol = 1e-11
            mf1.kernel()
            mocc = mf1.mo_coeff[:,mf1.mo_occ>0]
            hobj = mf1.Hessian()
            h1ao = hobj.make_h1(mf1.mo_coeff, mf1.mo_occ)
            h1ao_s, h1occ = rks_hess._make_h1_split(hobj, mf1.mo_coeff, mf1.mo_occ)
            self.assertEqual(h1occ.shape, (mol.natm, 3, mol.nao, mocc.shape[1]))
            self.assertGreater(abs(h1occ).max(), 1e-3)
            ref = lib.einsum('axpq,qi->axpi', numpy.asarray(h1ao), mocc)
            new = lib.einsum('axpq,qi->axpi', numpy.asarray(h1ao_s), mocc) + h1occ
            self.assertAlmostEqual(abs(new - ref).max(), 0, 11)
            with lib.temporary_env(rks_hess, H1_OCC=False):
                hobj = mf1.Hessian()
                hobj.cphf_residual_tol = 1e-7
                h_ref = hobj.kernel()
                self.assertIsNone(rks_hess._make_h1_split(hobj, mf1.mo_coeff, mf1.mo_occ)[1])
            hobj = mf1.Hessian()
            hobj.cphf_residual_tol = 1e-7
            self.assertAlmostEqual(abs(hobj.kernel() - h_ref).max(), 0, 10)
        # hess_elec takes the split form of the RKS make_h1 and of the solvent's, not of others
        self.assertIs(rhf_hess._MAKE_H1_SPLIT[rks_hess.make_h1], rks_hess._make_h1_split)
        mfs = dft.RKS(mol, xc='pbe').PCM()
        mfs.conv_tol = 1e-11
        mfs.kernel()
        hs = mfs.Hessian()
        self.assertIn(hs.make_h1.__func__, rhf_hess._MAKE_H1_SPLIT)
        with lib.temporary_env(rks_hess, H1_OCC=False):
            h_ref = mfs.Hessian().kernel()
        self.assertAlmostEqual(abs(hs.kernel() - h_ref).max(), 0, 9)
        self.assertNotIn(dft.RKS(mol, xc='pbe').density_fit().Hessian().make_h1.__func__,
                         rhf_hess._MAKE_H1_SPLIT)

    def test_chunk_size(self):
        chunk = _response_functions._cphf_chunk
        with mock.patch.object(_response_functions._vhf, '_direct_jk_batch',
                               lambda n_dm, nao, with_j, with_k, sym_k, rss_added=0: 82 if not with_j else 41):
            # no room under max_memory: one batch of the direct J/K call
            mf1 = mock.Mock(max_memory=1, with_df=None)
            self.assertEqual(chunk(mf1, 186, 872, True, True), 41)
            self.assertEqual(chunk(mf1, 186, 872, False, True), 82)
            # all fit
            mf1 = mock.Mock(max_memory=1e6, with_df=None)
            self.assertEqual(chunk(mf1, 186, 872, True, True), 186)
        with mock.patch.object(_response_functions._vhf, '_direct_jk_batch', lambda *a: 5):
            # the many-dm kernels of the direct J/K need 13 dms or more
            mf1 = mock.Mock(max_memory=1, with_df=None)
            self.assertEqual(chunk(mf1, 186, 2000, True, True), 16)
            self.assertEqual(chunk(mf1, 7, 2000, True, True), 7)
            # no such passes in density-fitted and SGX J/K
            mf1 = mock.Mock(max_memory=1, with_df=object())
            self.assertEqual(chunk(mf1, 186, 2000, True, True), 186)

    def test_chunk_is_one_pass(self):
        # the direct J/K sizes its batch with the chunk's dms in RSS, at n-C20H42's size 41 where
        # the chunk was sized as 46 before them: no second pass for the last 5 dms of each chunk
        chunk = _response_functions._cphf_chunk
        batch = _response_functions._vhf._direct_jk_batch
        nao = 872
        mf1 = mock.Mock(max_memory=4000, with_df=None)
        with mock.patch.object(lib.param, 'MAX_MEMORY', 4000):
            for rss in range(100, 4300, 40):
                for with_j, with_k in ((True, True), (True, False), (False, True)):
                    with mock.patch.object(lib, 'current_memory', lambda: (rss, 0)):
                        n = chunk(mf1, 186, nao, with_j, with_k)
                    rss1 = rss + n * 8 * nao**2 / 1e6
                    with mock.patch.object(lib, 'current_memory', lambda: (rss1, 0)):
                        self.assertGreaterEqual(batch(n, nao, with_j, with_k, True), n, (rss, with_j, with_k))

    def test_chunk_freed(self):
        # the J/K of a chunk is gone when the next chunk's is made
        mf1 = dft.RKS(mol, xc='pbe')
        mf1.conv_tol = 1e-9
        mf1.kernel()
        refs = []
        get_j = mf1.get_j
        def spy(*args, **kwargs):
            self.assertTrue(all(r() is None for r in refs))
            v = get_j(*args, **kwargs)
            # the array that owns the memory: v may be a view of it
            refs.append(weakref.ref(v if v.base is None else v.base))
            return v
        with mock.patch.object(mf1, 'get_j', spy), mock.patch.object(_response_functions, '_cphf_chunk', lambda *a: 2):
            _response(mf1)
        self.assertGreater(len(refs), 2)

    def test_h1ao_file(self):
        h1ao = [None, numpy.arange(12.).reshape(3,2,2)]
        f = rhf_hess._H1aoFile(h1ao)
        self.assertEqual(abs(f[1] - h1ao[1]).max(), 0)
        log = mock.Mock()
        self.assertIs(rhf_hess._h1ao_out_of_core(h1ao, 1e9, log), h1ao)
        self.assertIsInstance(rhf_hess._h1ao_out_of_core(h1ao, 1, log), rhf_hess._H1aoFile)
        # in memory where the CPHF equations of all atoms fit beside the matrices of both spins
        size = numpy.asarray([h for h in h1ao if h is not None]).nbytes * 1e-6
        with lib.temporary_env(lib, current_memory=lambda: (100., 100.)):
            for nspin in (1, 2):
                for more, cls in ((-.1, rhf_hess._H1aoFile), (.1, type(h1ao))):
                    h = rhf_hess._h1ao_out_of_core(h1ao, 100 + (5 + more) * size * nspin, log, nspin)
                    self.assertIsInstance(h, cls)

    def test_hessian_out_of_core(self):
        ref = mf.Hessian().kernel()
        mf1 = mf.copy()
        mf1.max_memory = 1
        with mock.patch.object(_response_functions, '_cphf_chunk', lambda *a: 2):
            h = mf1.Hessian().kernel()
        self.assertLess(abs(h - ref).max(), 1e-8)


    def test_vnlc_deriv1_kept_kernel_terms(self):
        # the kernel terms of the density responses that the VV10 energy's second derivative hands to
        # the VV10 Fock matrix derivative with the grid response (_VV10HessData._f_t_dA), against the
        # derivative that makes its own
        mf1 = dft.RKS(mol, xc='wb97m-v')
        mf1.nlcgrids.level = 0
        mf1.conv_tol = 1e-11
        mf1.kernel()
        hobj = mf1.Hessian()
        vv = rks_hess._vv10_hess_data(mf1, mol, mf1.make_rdm1(), 2000)
        ref = rks_hess._get_vnlc_deriv1(hobj, mf1.mo_coeff, mf1.mo_occ, 2000)
        # without the grid response the energy term's density responses are not those of the derivative
        rks_hess._get_enlc_deriv2(hobj, mf1.mo_coeff, mf1.mo_occ, 2000)
        self.assertFalse(hasattr(vv, '_f_t_dA'))
        hobj.grid_response = True
        rks_hess._get_enlc_deriv2(hobj, mf1.mo_coeff, mf1.mo_occ, 2000)
        self.assertIs(rks_hess._vv10_hess_data(mf1, mol, mf1.make_rdm1(), 2000), vv)
        self.assertEqual(vv._f_t_dA[0].shape, (mol.natm*3, vv.ngrids))
        with mock.patch.object(rks_hess._VV10HessData, 'f_t', side_effect=AssertionError):
            v = rks_hess._get_vnlc_deriv1(hobj, mf1.mo_coeff, mf1.mo_occ, 2000)
        self.assertFalse(hasattr(vv, '_f_t_dA'))
        self.assertAlmostEqual(abs(v - ref).max(), 0, 11)

class UKSKnownValues(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mol = gto.M(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692',
                        basis='def2-svp', charge=1, spin=1, verbose=0)

    def _mf(self, xc):
        mf1 = dft.UKS(self.mol, xc=xc)
        mf1.nlcgrids.level = 0
        mf1.conv_tol = 1e-11
        return mf1.run()

    def test_h1_split(self):
        # as test_h1_split for the orbitals of each spin (uks._make_h1_split), with and without the
        # grid response: the same H1 mocc, and the same Hessian
        from pyscf.hessian import uks as uks_hess
        mol = self.mol
        for xc, grid_response in (('lda,vwn', True), ('pbe', False), ('r2scan', True),
                                  ('wb97m-v', True), ('wb97m-v', False)):
            mf1 = self._mf(xc)
            mocc = [mf1.mo_coeff[s][:,mf1.mo_occ[s]>0] for s in range(2)]
            hobj = mf1.Hessian()
            hobj.grid_response = grid_response
            h1ao = hobj.make_h1(mf1.mo_coeff, mf1.mo_occ)
            h1ao_s, h1occ = uks_hess._make_h1_split(hobj, mf1.mo_coeff, mf1.mo_occ)
            for s in range(2):
                self.assertEqual(h1occ[s].shape, (mol.natm, 3, mol.nao, mocc[s].shape[1]))
                self.assertGreater(abs(h1occ[s]).max(), 1e-3)
                ref = lib.einsum('axpq,qi->axpi', numpy.asarray(h1ao[s]), mocc[s])
                new = lib.einsum('axpq,qi->axpi', numpy.asarray(h1ao_s[s]), mocc[s]) + h1occ[s]
                self.assertAlmostEqual(abs(new - ref).max(), 0, 10)
            with lib.temporary_env(rks_hess, H1_OCC=False):
                hobj = mf1.Hessian()
                hobj.grid_response = grid_response
                hobj.cphf_residual_tol = 1e-7
                h_ref = hobj.kernel()
                self.assertIsNone(uks_hess._make_h1_split(hobj, mf1.mo_coeff, mf1.mo_occ)[1])
            hobj = mf1.Hessian()
            hobj.grid_response = grid_response
            hobj.cphf_residual_tol = 1e-7
            self.assertAlmostEqual(abs(hobj.kernel() - h_ref).max(), 0, 9)
        self.assertIs(rhf_hess._MAKE_H1_SPLIT[uks_hess.make_h1], uks_hess._make_h1_split)

    def test_vind_mo_chunks(self):
        # the UKS response in the MO basis from the factors of the dms and by chunks of their AO
        # matrices, without the dms (dm1=None), against the AO matrices of all of them
        rng = numpy.random.default_rng(3)
        for xc in ('pbe', 'b3lyp', 'wb97m-v'):
            mf1 = self._mf(xc)
            mo, occ = mf1.mo_coeff, mf1.mo_occ
            mocc = [mo[s][:,occ[s]>0] for s in range(2)]
            x = [rng.random((9, mo[s].shape[1], mocc[s].shape[1])) - .5 for s in range(2)]
            dm1 = numpy.array([[mo[s] @ xk @ mocc[s].T for xk in x[s]] for s in range(2)])
            dm1 = dm1 + dm1.transpose(0,1,3,2)
            for mfr in (mf1, rhf_hess._sgx_response_scf(mf1, 1)):
                vresp = mfr.gen_response(mo, occ, hermi=1)
                v = vresp(dm1)
                ref = [numpy.array([mo[s].T @ vk @ mocc[s] for vk in v[s]]) for s in range(2)]
                for dm in (None, dm1):
                    new = vresp.vind_mo(dm, x)
                    for s in range(2):
                        self.assertAlmostEqual(abs(new[s] - ref[s]).max(), 0, 8)
                # a chunk at a time: no AO array of all dms
                with mock.patch.object(_response_functions, '_cphf_chunk', return_value=2), \
                        lib.temporary_env(mfr, max_memory=lib.current_memory()[0] + 1):
                    new = vresp.vind_mo(None, x)
                for s in range(2):
                    self.assertAlmostEqual(abs(new[s] - ref[s]).max(), 0, 8)

    def test_hcore_deriv2_blocks(self):
        # the second derivatives of the core Hamiltonian with the density, from the blocks of each
        # pair of atoms, against the matrices of hcore_generator
        mol = self.mol
        mf1 = self._mf('pbe')
        dm0 = mf1.make_rdm1().sum(axis=0)
        hobj = mf1.Hessian()
        natm = mol.natm
        e1 = numpy.zeros((natm, natm, 3, 3))
        self.assertTrue(rhf_hess._hcore_deriv2_dm_(e1, hobj, mol, dm0, range(natm)))
        hcore_deriv = hobj.hcore_generator(mol)
        for ia in range(natm):
            for ja in range(ia+1):
                ref = numpy.einsum('xypq,pq->xy', hcore_deriv(ia, ja), dm0)
                self.assertAlmostEqual(abs(e1[ia,ja] - ref).max(), 0, 10)
        # a subset of the atoms, in another order
        e1 = numpy.zeros((2, 2, 3, 3))
        rhf_hess._hcore_deriv2_dm_(e1, hobj, mol, dm0, [2, 0])
        self.assertAlmostEqual(abs(e1[1,0] - numpy.einsum('xypq,pq->xy', hcore_deriv(0, 2), dm0)).max(),
                               0, 10)
        # not with ECPs
        mol1 = gto.M(atom='Zn 0 0 0; H 0 0 1.6', basis='lanl2dz', ecp='lanl2dz', spin=1, verbose=0)
        mf2 = dft.UKS(mol1, xc='pbe')
        self.assertFalse(rhf_hess._hcore_deriv2_dm_(numpy.zeros((2,2,3,3)), mf2.Hessian(), mol1,
                                                    numpy.eye(mol1.nao), range(2)))

    def test_grid_motion_owner_mo(self):
        # the gradient-type matrices of the points of each atom times the orbitals, for all atoms in
        # one pass (numint._FusedXC.dot_terms_owner_mo), against dot_terms for each atom's points
        mol = self.mol
        mf1 = self._mf('pbe')
        grids = mf1.grids
        nao = mol.nao
        rng = numpy.random.default_rng(2)
        q = rng.random((nao, 4)) - .5
        for xctype, nwv in (('LDA', 1), ('GGA', 4), ('MGGA', 5)):
            fused = numint._fused_xc(mf1._numint, mol, grids, nao, xctype, 2000, (),
                                     match_block_loop=False)
            self.assertIsNotNone(fused)
            wv = rng.random((nwv, grids.weights.size)) * grids.weights
            terms = numint._xc_grad_terms(xctype)
            out = numpy.zeros((mol.natm, 3, nao, 4))
            fused.dot_terms_owner_mo(wv, terms, grids.atm_idx, mol.natm, q, out)
            for ia in range(mol.natm):
                v = numpy.zeros((1, 3, nao, nao))
                fused.dot_terms(0, grids.weights.size, ((grids.atm_idx == ia) * wv)[None], terms, v)
                ref = lib.einsum('xpq,qi->xpi', v[0] + v[0].transpose(0,2,1), q)
                self.assertAlmostEqual(abs(out[ia] - ref).max() / abs(ref).max(), 0, 12)


class CPHFBlocks(unittest.TestCase):
    '''The atoms whose CPHF equations are solved together (hessian.rhf._cphf_block_atoms)'''
    hexagon = [(numpy.cos(k * numpy.pi / 3), numpy.sin(k * numpy.pi / 3)) for k in range(6)]

    def test_block_atoms(self):
        # the fewest blocks that fit under max_memory, evened out
        resident = 1000.
        nao, nmos, noccs = 500, [500, 480], [60, 50]
        def fx(mo1):
            return mo1
        fx.memory = lambda nset: 200 + nset
        def memory(natm, total):
            return rhf_hess._cphf_memory(3*natm, 3*(total-natm), nao, nmos, noccs, 1e-4, fx)
        def blocks(natm, max_memory):
            log = mock.Mock()
            with lib.temporary_env(lib, current_memory=lambda: (resident, resident)):
                n = rhf_hess._cphf_block_atoms(natm, nao, nmos, noccs, 1e-4, fx, max_memory, log)
            return n, log.info.call_args
        share = rhf_hess.CPHF_MEMORY_SHARE
        for natm in (30, 57):
            seen = []
            for max_memory in range(1100, 3300, 20):
                n, line = blocks(natm, max_memory)
                nblock = -(-natm // n)
                self.assertEqual(n, -(-natm // nblock))
                fits = resident + memory(n, natm) <= share * max_memory
                self.assertTrue(fits or n <= rhf_hess.CPHF_MIN_ATOMS)
                if nblock > 1:
                    larger = -(-natm // (nblock - 1))
                    self.assertGreater(resident + memory(larger, natm), share * max_memory)
                # the line of the output, and the max_memory that it names for one block
                text = line.args[0] % line.args[1:]
                if nblock == 1:
                    self.assertIn('all %d atoms together' % natm, text)
                else:
                    self.assertIn('%d atoms in %d blocks of up to %d' % (natm, nblock, n), text)
                    self.assertEqual(blocks(natm, line.args[-1] + 1)[0], natm)
                seen.append(nblock)
            self.assertEqual(seen, sorted(seen, reverse=True))
            self.assertEqual(seen[-1], 1)
            self.assertEqual(set(seen), set(range(1, -(-natm // rhf_hess.CPHF_MIN_ATOMS) + 1)))
        # nothing fits: CPHF_MIN_ATOMS atoms or a little less
        self.assertEqual(rhf_hess.CPHF_MIN_ATOMS, 8)
        self.assertEqual(blocks(57, 1)[0], 8)
        self.assertEqual(blocks(12, 1)[0], 6)
        for natm in (0, 1, 8):
            self.assertEqual(blocks(natm, 1)[0], 8)
        # a response function that does not tell its memory: the AO matrices of all densities
        del fx.memory
        self.assertGreater(memory(10, 10), 5 * 30 * 2 * nao**2 * 8e-6)
        # a tighter tolerance takes more trial vectors
        args = 30, 0, nao, nmos, noccs
        self.assertGreater(rhf_hess._cphf_memory(*args, 1e-8, fx), rhf_hess._cphf_memory(*args, 1e-4, fx))

    def test_xc_passes(self):
        # the sets of a pass of the XC response: as few passes as half of max_memory allows,
        # and none with more sets than evenly divided they need
        nao, nq = 100, 20
        one = (numint.STREAMS_PER_THREAD * lib.num_threads() + 1) * nao * nq * 8e-6
        fused = mock.Mock(spec=['max_memory', 'nao'], nao=nao)
        chunk = numint._FusedXC.mo_chunk
        for most in (.5, 1, 7, 16, 71, 1000):
            fused.max_memory = 2 * (most + .5) * one
            for nset in (0, 1, 2, 16, 17, 72, 87, 171):
                n = chunk(fused, nset, nq)
                self.assertTrue(1 <= n <= max(1, int(most + .5)))
                passes = len(list(lib.prange(0, nset, n)))
                self.assertEqual(passes, -(-nset // max(1, int(most + .5))))
                if nset:
                    self.assertEqual(n, -(-nset // passes))
        fused.mo_chunk = lambda *args: chunk(fused, *args)
        fused.max_memory = 2 * 71.5 * one
        self.assertAlmostEqual(numint._FusedXC.mo_memory(fused, 87, nq), 44 * one, 9)

    def test_solver_memory(self):
        # _cphf_memory against the peak of numpy's allocations in solve_mo1, for a response
        # function that takes nothing but the arrays that every one has
        import tracemalloc
        atom = [['C', (2.63 * x, 2.63 * y, 0)] for x, y in self.hexagon]
        atom += [['H', (4.69 * x, 4.69 * y, 0)] for x, y in self.hexagon]
        rng = numpy.random.default_rng(2)
        for spin in (0, 1):
            mol1 = gto.M(atom=atom, unit='Bohr', basis='def2-svp', spin=spin, charge=spin, verbose=0)
            nao, natm = mol1.nao, mol1.natm
            mf1 = mol1.HF()
            c = numpy.linalg.qr(rng.random((nao, nao)) - .5)[0]
            noccs = list(mol1.nelec[:1+spin])
            occ = [(numpy.arange(nao) < n) * (2. - spin) for n in noccs]
            mo_energy = [numpy.where(o > 0, -.5, 1.) + numpy.arange(nao) * .2 for o in occ]
            # a symmetric operator on the orbitals of each spin
            m = rng.random((nao, nao)) - .5
            m = (m + m.T) * (2. / numpy.linalg.norm(m + m.T, 2))
            nov = [nao * n for n in noccs]
            def fx(mo1):
                x = (mo1 * 1.).reshape(len(mo1), -1)
                p0 = 0
                v = numpy.empty_like(x)
                for n in nov:
                    v[:,p0:p0+n] = lib.einsum('pq,xqi->xpi', m, x[:,p0:p0+n].reshape(len(x), nao, -1)
                                              ).reshape(len(x), -1)
                    p0 += n
                return v
            fx.memory = lambda nset: 0
            h1 = [rng.random((natm, 3, nao, nao)) - .5 for _ in noccs]
            h1 = [h + h.transpose(0,1,3,2) for h in h1]
            one = (lambda v: v[0]) if spin == 0 else (lambda v: v)
            module = rhf_hess if spin == 0 else uhf_hess
            for natm_blk in (natm, natm // 3):
                active = []
                def cycle_line(log, t0, cycle, r, nactive, nset):
                    active.append(nactive)
                with mock.patch.object(rhf_hess, '_cphf_block_atoms', return_value=natm_blk), \
                        mock.patch.object(cphf, '_cycle_line', cycle_line):
                    tracemalloc.start()
                    try:
                        module.solve_mo1(mf1, one(mo_energy), one([c, c]), one(occ), one(h1), fx,
                                         residual_tol=1e-4, second_order={}, verbose=0)
                        peak = tracemalloc.get_traced_memory()[1] * 1e-6
                    finally:
                        tracemalloc.stop()
                # beside the overlap derivatives in the AO basis: all of them and an atom's
                peak -= 6 * nao**2 * 8e-6
                nvec = sum(active) / (3*natm)
                self.assertTrue(3.5 < nvec < 6.5, nvec)
                args = 3*natm_blk, 3*(natm-natm_blk), nao, [nao]*len(noccs), noccs
                # 1 - log10(tol) trial vectors per perturbation: with as many as there were
                memory = rhf_hess._cphf_memory(*args, 10**(1-nvec), fx)
                self.assertTrue(.93 < memory / peak < 1.1, memory / peak)
                self.assertGreater(rhf_hess._cphf_memory(*args, 1e-4, fx), .93 * peak)

    def test_hessian_blocks(self):
        # the Hessian from several blocks of atoms, as max_memory leaves room for, and from one
        atom = 'O 0 0 0; H 0 .76 .59; H 0 -.76 .59; O 0 0 -2.9; H 0 .3 -3.8; H 0 .5 -2.2'
        for spin, xc in ((0, 'wb97m-v'), (1, 'wb97m-v'), (0, 'hf')):
            mol1 = gto.M(atom=atom, basis='6-31g', spin=spin, charge=spin, verbose=0)
            if xc == 'hf':
                mf1 = mol1.HF()
            else:
                mf1 = (dft.UKS if spin else dft.RKS)(mol1, xc=xc)
                mf1.grids.level = 0
                mf1.nlcgrids.level = 0
            mf1.conv_tol = 1e-11
            mf1.kernel()
            seen = []
            block_atoms = rhf_hess._cphf_block_atoms
            def spy(*args):
                seen.append((args[-2], block_atoms(*args)))
                return seen[-1][1]
            def hess(**kwargs):
                hobj = mf1.Hessian()
                hobj.cphf_residual_tol = 1e-8
                return hobj.hess_elec(**kwargs)
            with mock.patch.object(rhf_hess, '_cphf_block_atoms', side_effect=spy), \
                    mock.patch.object(rhf_hess, 'CPHF_MIN_ATOMS', 4):
                ref = hess()
                # by default the limit is the SCF object's
                self.assertEqual(seen.pop(), (mf1.max_memory, 6))
                with lib.temporary_env(mf1, max_memory=1):
                    h = hess()
                self.assertEqual(seen.pop(), (1, 3))
                self.assertAlmostEqual(abs(h - ref).max(), 0, 8)
                # an explicit one is taken as it is
                h = hess(max_memory=2)
                self.assertEqual(seen.pop(), (2, 3))
                self.assertAlmostEqual(abs(h - ref).max(), 0, 8)

if __name__ == '__main__':
    print('Full Tests for the memory of the CPHF response')
    unittest.main()
