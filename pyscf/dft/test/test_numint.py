#!/usr/bin/env python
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

import unittest
import numpy
from pyscf import gto
from pyscf import dft
from pyscf import lib
from pyscf.dft import numint

def setUpModule():
    numint.SWITCH_SIZE = 0
    global mol, mf, h4, mf_h4, mol1, h2o, nao, he2, mf_he2
    with lib.temporary_env(dft.radi, ATOM_SPECIFIC_TREUTLER_GRIDS=False):
        mol = gto.Mole()
        mol.verbose = 0
        mol.atom = [('h', (0,0,i*3)) for i in range(12)]
        mol.basis = 'ccpvtz'
        mol.build()
        mf = dft.RKS(mol)
        mf.grids.atom_grid = {"H": (50, 110)}
        mf.prune = None
        mf.grids.build(with_non0tab=True)
        nao = mol.nao_nr()
        ao_loc = mol.ao_loc_nr()

        h4 = gto.Mole()
        h4.verbose = 0
        h4.atom = 'H 0 0 0; H 0 0 9; H 0 9 0; H 0 9 9'
        h4.basis = 'ccpvtz'
        h4.build()
        mf_h4 = dft.RKS(h4)
        mf_h4.grids.atom_grid = {"H": (50, 110)}
        mf_h4.grids.build(with_non0tab=True)

        mol1 = gto.Mole()
        mol1.verbose = 0
        mol1.atom = [('h', (0,0,i*3)) for i in range(4)]
        mol1.basis = 'ccpvtz'
        mol1.build()

        h2o = gto.Mole()
        h2o.verbose = 5
        h2o.output = '/dev/null'
        h2o.atom = [
            ["O" , (0. , 0.     , 0.)],
            [1   , (0. , -0.757 , 0.587)],
            [1   , (0. , 0.757  , 0.587)] ]

        h2o.basis = {"H": '6-31g', "O": '6-31g',}
        h2o.build()

        he2 = gto.Mole()
        he2.verbose = 0
        he2.atom = 'He 0.0 0.0 0.0; He 0.0 0.0 20.0'
        he2.basis = 'aug-pc-4'
        he2.build()
        mf_he2 = dft.RKS(he2)
        mf_he2.grids.level = 0
        mf_he2.grids.build(with_non0tab=True)

def tearDownModule():
    numint.SWITCH_SIZE = 800
    global mol, mf, h4, mf_h4, mol1, h2o
    h2o.stdout.close()
    del mol, mf, h4, mf_h4, mol1, h2o

def _not_sparse(mask):
    return False

def _sparse(mask):
    return True

def _fill_zero_blocks(mat, ao_loc, mask):
    nrow, nbas = mask.shape
    BLKSIZE = dft.numint.BLKSIZE
    for ib in range(nbas):
        for ig in range(nrow):
            if not mask[ig,ib]:
                mat[ig*BLKSIZE:(ig+1)*BLKSIZE,ao_loc[ib]:ao_loc[ib+1]] = 0
    return mat

class KnownValues(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_grids = dft.radi.ATOM_SPECIFIC_TREUTLER_GRIDS
        dft.radi.ATOM_SPECIFIC_TREUTLER_GRIDS = False

    @classmethod
    def tearDownClass(cls):
        dft.radi.ATOM_SPECIFIC_TREUTLER_GRIDS = cls.original_grids

    def test_dot_ao_dm(self):
        dm = mf_h4.get_init_guess(key='minao')
        ao_loc = h4.ao_loc_nr()
        ao = mf_h4._numint.eval_ao(h4, mf_h4.grids.coords).copy() + 0j
        nao = ao.shape[1]
        v1 = dft.numint._dot_ao_dm(h4, ao, dm, mf_h4.grids.non0tab, (0,h4.nbas), ao_loc)
        v2 = dft.numint._dot_ao_dm(h4, ao, dm, None, None, None)
        self.assertAlmostEqual(abs(v1-v2).max(), 0, 9)

        dm = mf_he2.get_init_guess(key='minao')
        ao_loc = he2.ao_loc_nr()
        ao = mf_he2._numint.eval_ao(he2, mf_he2.grids.coords).copy()
        v1 = dft.numint._dot_ao_dm(he2, ao, dm, mf_he2.grids.non0tab, (0,he2.nbas), ao_loc)
        v2 = dft.numint._dot_ao_dm(he2, ao, dm, None, None, None)
        self.assertAlmostEqual(abs(v1-v2).max(), 0, 9)

    def test_dot_ao_dm_high_cost(self):
        non0tab = mf._numint.make_mask(mol, mf.grids.coords)
        ao = dft.numint.eval_ao(mol, mf.grids.coords)
        numpy.random.seed(1)
        nao = ao.shape[1]
        ao_loc = mol.ao_loc_nr()
        dm = numpy.random.random((nao,nao))
        dm = dm + dm.T
        pair_mask = mol.get_overlap_cond() < -numpy.log(numint.CUTOFF)
        res0 = lib.dot(ao, dm)
        res1 = dft.numint._dot_ao_dm_sparse(
            ao, dm, dft.gen_grid.NBINS, non0tab, pair_mask, ao_loc=ao_loc)
        res0 = _fill_zero_blocks(res0, ao_loc, non0tab)
        res1 = _fill_zero_blocks(res1, ao_loc, non0tab)
        rho0 = dft.numint._contract_rho(res0, ao)
        rho1 = dft.numint._contract_rho_sparse(res1, ao, non0tab, ao_loc)
        self.assertAlmostEqual(abs(rho0 - rho1).max(), 0, 9)

    def test_dot_ao_ao(self):
        dm = mf_h4.get_init_guess(key='minao')
        ao_loc = h4.ao_loc_nr()
        ao = mf_h4._numint.eval_ao(h4, mf_h4.grids.coords).copy() + 0j
        nao = h4.nao_nr()
        v1 = dft.numint._dot_ao_ao(h4, ao, ao, mf_h4.grids.non0tab, (0,h4.nbas), ao_loc)
        v2 = dft.numint._dot_ao_ao(h4, ao, ao, None, None, None)
        self.assertAlmostEqual(abs(v1-v2).max(), 0, 9)

        dm = mf_he2.get_init_guess(key='minao')
        ao_loc = he2.ao_loc_nr()
        ao = mf_he2._numint.eval_ao(he2, mf_he2.grids.coords).copy()
        nao = he2.nao_nr()
        v1 = dft.numint._dot_ao_ao(he2, ao, ao, mf_he2.grids.non0tab, (0,he2.nbas), ao_loc)
        v2 = dft.numint._dot_ao_ao(he2, ao, ao, None, None, None)
        self.assertAlmostEqual(abs(v1-v2).max(), 0, 9)

    def test_scale_ao(self):
        ao = numpy.random.rand(8, 20).T
        wv = numpy.random.rand(20)
        self.assertAlmostEqual(abs(numpy.einsum('pi,p->pi', ao, wv) -
                                   numint._scale_ao(ao, wv)).max(), 0, 12)
        ao = numpy.random.rand(3, 8, 20).transpose(0,2,1)
        wv = numpy.random.rand(3, 20) + numpy.random.rand(3, 20) * 1j
        self.assertAlmostEqual(abs(numpy.einsum('npi,np->pi', ao, wv) -
                                   numint._scale_ao(ao, wv)).max(), 0, 12)
        ao = (numpy.random.rand(8, 20) + numpy.random.rand(8, 20) * 1j).T
        wv = numpy.random.rand(20)
        self.assertAlmostEqual(abs(numpy.einsum('pi,p->pi', ao, wv) -
                                   numint._scale_ao(ao, wv)).max(), 0, 12)
        ao = (numpy.random.rand(3, 8, 20) +
              numpy.random.rand(3, 8, 20) * 1j).transpose(0,2,1)
        wv = numpy.random.rand(3, 20) + numpy.random.rand(3, 20) * 1j
        self.assertAlmostEqual(abs(numpy.einsum('npi,np->pi', ao, wv) -
                                   numint._scale_ao(ao, wv)).max(), 0, 12)

    def test_dot_ao_ao_high_cost(self):
        non0tab = mf.grids.make_mask(mol, mf.grids.coords)
        ao = dft.numint.eval_ao(mol, mf.grids.coords, deriv=1)
        nao = ao.shape[1]
        ao_loc = mol.ao_loc_nr()
        cutoff = mf.grids.cutoff * 1e2
        cutoff2 = numint.CUTOFF * 1e2
        nbins = numint.NBINS * 2 - int(numint.NBINS * numpy.log(cutoff)
                                       / numpy.log(mf.grids.cutoff))
        pair_mask = mol.get_overlap_cond() < -numpy.log(cutoff2)
        wv = numpy.ones(ao.shape[1])
        res0 = lib.dot(ao[0].T, ao[1])
        res1 = dft.numint._dot_ao_ao(mol, ao[0], ao[1], non0tab,
                                     shls_slice=(0,mol.nbas), ao_loc=ao_loc)
        res2 = dft.numint._dot_ao_ao_sparse(ao[0], ao[1], wv, nbins,
                                            non0tab, pair_mask, ao_loc,
                                            hermi=0)
        self.assertAlmostEqual(abs(res0 - res1).max(), 0, 9)
        self.assertAlmostEqual(abs(res0 - res2).max(), 0, 9)

    def test_eval_rho(self):
        numpy.random.seed(10)
        ngrids = 500
        coords = numpy.random.random((ngrids,3))*20
        dm = numpy.random.random((nao,nao))
        dm = dm + dm.T
        ao = dft.numint.eval_ao(mol, coords, deriv=2)

        e, mo_coeff = numpy.linalg.eigh(dm)
        mo_occ = numpy.ones(nao)
        mo_occ[-2:] = -1
        dm = numpy.einsum('pi,i,qi->pq', mo_coeff, mo_occ, mo_coeff)

        rho0 = numpy.zeros((6,ngrids))
        rho0[0] = numpy.einsum('pi,ij,pj->p', ao[0], dm, ao[0].conj())
        rho0[1] = numpy.einsum('pi,ij,pj->p', ao[1], dm, ao[0].conj()) + numpy.einsum('pi,ij,pj->p', ao[0], dm, ao[1].conj())
        rho0[2] = numpy.einsum('pi,ij,pj->p', ao[2], dm, ao[0].conj()) + numpy.einsum('pi,ij,pj->p', ao[0], dm, ao[2].conj())
        rho0[3] = numpy.einsum('pi,ij,pj->p', ao[3], dm, ao[0].conj()) + numpy.einsum('pi,ij,pj->p', ao[0], dm, ao[3].conj())
        rho0[4]+= numpy.einsum('pi,ij,pj->p', ao[0], dm, ao[4].conj()) + numpy.einsum('pi,ij,pj->p', ao[4], dm, ao[0].conj())
        rho0[4]+= numpy.einsum('pi,ij,pj->p', ao[0], dm, ao[7].conj()) + numpy.einsum('pi,ij,pj->p', ao[7], dm, ao[0].conj())
        rho0[4]+= numpy.einsum('pi,ij,pj->p', ao[0], dm, ao[9].conj()) + numpy.einsum('pi,ij,pj->p', ao[9], dm, ao[0].conj())
        rho0[5]+= numpy.einsum('pi,ij,pj->p', ao[1], dm, ao[1].conj())
        rho0[5]+= numpy.einsum('pi,ij,pj->p', ao[2], dm, ao[2].conj())
        rho0[5]+= numpy.einsum('pi,ij,pj->p', ao[3], dm, ao[3].conj())
        rho0[4]+= rho0[5]*2
        rho0[5] *= .5

        ni = dft.numint.NumInt()
        rho1 = ni.eval_rho (mol, ao, dm, xctype='MGGA')
        rho2 = ni.eval_rho2(mol, ao, mo_coeff, mo_occ, xctype='MGGA')
        self.assertAlmostEqual(abs(rho0 - rho1).max(), 0, 9)
        self.assertAlmostEqual(abs(rho0 - rho2).max(), 0, 9)

    def test_eval_mat(self):
        numpy.random.seed(10)
        ngrids = 500
        coords = numpy.random.random((ngrids,3))*20
        rho = numpy.random.random((6,ngrids))
        vxc = numpy.random.random((4,ngrids))
        weight = numpy.random.random(ngrids)
        ao = dft.numint.eval_ao(mol, coords, deriv=2)

        mat0 = numpy.einsum('pi,p,pj->ij', ao[0].conj(), weight*vxc[0], ao[0])
        mat1 = dft.numint.eval_mat(mol, ao[0], weight, rho, vxc[0], xctype='LDA')
        self.assertAlmostEqual(abs(mat0 - mat1).max(), 0, 9)
        # UKS
        mat2 = dft.numint.eval_mat(mol, ao[0], weight, rho, [vxc[0]]*2, xctype='LDA', spin=1)
        self.assertAlmostEqual(abs(mat0 - mat2).max(), 0, 9)

        vrho, vsigma = vxc[:2]
        wv = weight * vsigma * 2
        mat0  = numpy.einsum('pi,p,pj->ij', ao[0].conj(), weight*vrho, ao[0])
        mat0 += numpy.einsum('pi,p,pj->ij', ao[0].conj(), rho[1]*wv, ao[1]) + numpy.einsum('pi,p,pj->ij', ao[1].conj(), rho[1]*wv, ao[0])
        mat0 += numpy.einsum('pi,p,pj->ij', ao[0].conj(), rho[2]*wv, ao[2]) + numpy.einsum('pi,p,pj->ij', ao[2].conj(), rho[2]*wv, ao[0])
        mat0 += numpy.einsum('pi,p,pj->ij', ao[0].conj(), rho[3]*wv, ao[3]) + numpy.einsum('pi,p,pj->ij', ao[3].conj(), rho[3]*wv, ao[0])
        mat1 = dft.numint.eval_mat(mol, ao, weight, rho, vxc[:4], xctype='GGA')
        self.assertAlmostEqual(abs(mat0 - mat1).max(), 0, 9)
        # UKS
        ngrids = weight.size
        vxc_1 = [vxc[0], numpy.vstack((vxc[1], numpy.zeros(ngrids))).T]
        mat2 = dft.numint.eval_mat(mol, ao, weight, [rho[:4]]*2, vxc_1, xctype='GGA', spin=1)
        self.assertAlmostEqual(abs(mat0 - mat2).max(), 0, 9)

        vrho, vsigma, _, vtau = vxc
        vxc = (vrho, vsigma, None, vtau)
        wv = weight * vtau * .5
        mat2  = numpy.einsum('pi,p,pj->ij', ao[1].conj(), wv, ao[1])
        mat2 += numpy.einsum('pi,p,pj->ij', ao[2].conj(), wv, ao[2])
        mat2 += numpy.einsum('pi,p,pj->ij', ao[3].conj(), wv, ao[3])
        mat0 += mat2
        mat1 = dft.numint.eval_mat(mol, ao, weight, rho, vxc, xctype='MGGA')
        self.assertAlmostEqual(abs(mat0 - mat1).max(), 0, 9)
        # UKS
        ngrids = weight.size
        vxc_1 = [vxc[0],
                 numpy.vstack((vxc[1], numpy.zeros(ngrids))).T,
                 None,
                 numpy.vstack((vxc[3], numpy.zeros(ngrids))).T]
        mat2 = dft.numint.eval_mat(mol, ao, weight, [rho]*2, vxc_1, xctype='MGGA', spin=1)
        self.assertAlmostEqual(abs(mat0 - mat2).max(), 0, 9)

    def test_eval_ao_unwritten_screened(self):
        coords = mf.grids.coords[:dft.gen_grid.BLKSIZE*40]
        mask = mf.grids.non0tab
        for deriv in (0, 1, 2):
            ref = numint.eval_ao(mol, coords, deriv, non0tab=mask)
            out = numpy.full(ref.size, numpy.nan)
            ao = numint.eval_ao(mol, coords, deriv, non0tab=mask, out=out,
                                zero_screened=False)
            unwritten = numpy.isnan(ao)
            self.assertTrue(unwritten.any())
            self.assertFalse(ref[unwritten].any())
            self.assertTrue(numpy.array_equal(ao[~unwritten], ref[~unwritten]))

    def test_screened_ao_unread(self):
        # nr_rks, nr_uks and the fxc contractions leave the AO values of screened
        # shells unwritten. Set them to NaN to check that they are not read.
        nan_count = [0]
        def nan_eval_ao(mol, coords, deriv=0, shls_slice=None, non0tab=None,
                        cutoff=None, out=None, verbose=None, zero_screened=True):
            ao = numint.eval_ao(mol, coords, deriv, shls_slice, non0tab, cutoff,
                                out, verbose, zero_screened)
            if not zero_screened:
                shl = numpy.repeat(numpy.arange(mol.nbas), numpy.diff(mol.ao_loc_nr()))
                screened = numpy.repeat(non0tab[:,shl] == 0, dft.gen_grid.BLKSIZE,
                                        axis=0)[:len(coords)]
                ao[...,screened] = numpy.nan
                nan_count[0] += numpy.count_nonzero(screened)
            return ao

        numpy.random.seed(2)
        nao = mol.nao_nr()
        dm = numpy.random.random((nao,nao)) * .1
        dm = dm + dm.T
        dm1 = numpy.random.random((2,nao,nao)) * .1
        def xc_mats():
            ni = numint.NumInt()
            grids = mf.grids
            out = [ni.nr_rks(mol, grids, xc, dm)[2] for xc in ('lda,vwn', 'pbe', 'r2scan')]
            out.append(ni.nr_uks(mol, grids, 'pbe', (dm, dm*.5))[2])
            for xc in ('lda,vwn', 'pbe', 'r2scan'):
                out.append(ni.nr_rks_fxc(mol, grids, xc, dm, dm1, hermi=0))
            out.append(ni.nr_uks_fxc(mol, grids, 'pbe', (dm, dm*.5), (dm1, dm1*.5)))
            return out
        # the block_loop path, not the kernels that compute AO values in place
        with lib.temporary_env(numint, FUSED_XC=False,
                               _sparse_reader_kw=lambda ni, *dms: {}):
            ref = xc_mats()
        # Not lib.temporary_env: getattr would restore the bare function, not the
        # staticmethod
        stock_eval_ao = numint.NumInt.__dict__['eval_ao']
        numint.NumInt.eval_ao = staticmethod(nan_eval_ao)
        try:
            with lib.temporary_env(numint, FUSED_XC=False):
                out = xc_mats()
        finally:
            numint.NumInt.eval_ao = stock_eval_ao
        self.assertTrue(nan_count[0] > 0)
        for a, b in zip(ref, out):
            self.assertTrue(numpy.array_equal(a, b))

    def test_fused_xc(self):
        # The kernels that compute the AO values in place (numint._FusedXC) give
        # the results of the block_loop path bit for bit, except for dms that carry
        # orbitals: their density path is chosen by flop count, and the GGA gradient
        # from the orbitals sums in another order, so those agree to rounding
        numpy.random.seed(4)
        nao = mol.nao_nr()
        grids = mf.grids
        mo = numpy.linalg.qr(numpy.random.random((nao,nao)))[0]
        occ = numpy.zeros(nao)
        occ[:6] = 2
        dm = numpy.einsum('pi,i,qi->pq', mo, occ, mo)
        dm_mo = lib.tag_array(dm, mo_coeff=mo, mo_occ=occ)
        dmu = lib.tag_array(numpy.asarray((dm, dm*.5)), mo_coeff=numpy.asarray((mo, mo)),
                            mo_occ=numpy.asarray((occ*.5, occ*.25)))
        dm1 = numpy.random.random((2,nao,nao)) * .1
        self.assertIsNotNone(numint._fused_xc(numint.NumInt(), mol, grids, nao, 'GGA',
                                              2000, (dm,)))
        def flatten(x):
            if isinstance(x, (tuple, list)):
                return [a for y in x for a in flatten(y)]
            return [numpy.asarray(x)]
        def xc_results():
            ni = numint.NumInt()
            exact = []
            with_mo = []
            for xc in ('lda,vwn', 'pbe', 'r2scan'):
                with_mo.append(ni.nr_rks(mol, grids, xc, dm_mo))
                exact.append(ni.nr_rks(mol, grids, xc, dm1, hermi=0))
                with_mo.append(ni.nr_uks(mol, grids, xc, dmu))
                exact.append(ni.nr_rks_fxc(mol, grids, xc, dm, dm1, hermi=0))
                exact.append(ni.nr_uks_fxc(mol, grids, xc, (dm, dm*.5), (dm1, dm1*.5)))
                with_mo.append(ni.cache_xc_kernel(mol, grids, xc, mo, occ))
                with_mo.append(ni.cache_xc_kernel(mol, grids, xc, (mo, mo), (occ*.5, occ*.25),
                                                  spin=1))
            return flatten(exact), flatten(with_mo)
        with lib.temporary_env(numint, FUSED_XC=False):
            ref, ref_mo = xc_results()
        for env in ({}, {'RADIAL_CACHE_FRACTION': 0}):
            grids._fused_ao_data = None
            with lib.temporary_env(numint, **env):
                out, out_mo = xc_results()
            self.assertEqual(grids._fused_ao_data.radial is None, bool(env))
            for a, b in zip(ref, out):
                self.assertTrue(numpy.array_equal(a, b))
            for a, b in zip(ref_mo, out_mo):
                self.assertAlmostEqual(abs(a - b).max() / max(abs(a).max(), 1), 0, 13)

    def test_dot_sets_aow_ao(self):
        numpy.random.seed(5)
        coords = mf.grids.coords[:dft.gen_grid.BLKSIZE*20]
        ngrids = len(coords)
        mask = mf.grids.non0tab
        ao = numint.eval_ao(mol, coords, 1, non0tab=mask)
        for nwv in (1, 4, 5):
            wv = numpy.random.random((3,nwv,ngrids)) - .5
            out = numpy.random.random((3,nao,nao))
            ref = out.copy()
            nw = min(nwv, 4)
            for k in range(3):
                ref[k] += numpy.einsum('xgi,xg->gi', ao[:nw], wv[k,:nw]).T.dot(ao[0])
                if nwv == 5:
                    ref[k] += numpy.einsum('xgi,g,xgj->ij', ao[1:4], wv[k,4], ao[1:4])
            numint._dot_sets_aow_ao(out, ao, wv, mask, mol.ao_loc_nr())
            self.assertAlmostEqual(abs(out - ref).max(), 0, 12)

    def test_fxc_lowrank(self):
        # The fxc contraction of the CPHF-type dms mo x_k mocc^T + h.c. from their
        # factors (numint._FusedXC.rks_fxc_mo, one kernel and two kernels),
        # against nr_rks_fxc projected on the orbitals
        numpy.random.seed(6)
        nao = mol.nao_nr()
        grids = mf.grids
        mo = numpy.linalg.qr(numpy.random.random((nao,nao)))[0]
        occ = numpy.zeros(nao)
        occ[:6] = 2
        mocc = mo[:,:6]
        x = numpy.random.random((3,nao,6)) - .5
        dm1 = lib.einsum('pa,kai,qi->kpq', mo, x, mocc)
        dm1 = dm1 + dm1.transpose(0,2,1)
        ni = numint.NumInt()
        for xc in ('lda,vwn', 'pbe', 'r2scan'):
            xctype = ni._xc_type(xc)
            fxc = ni.cache_xc_kernel(mol, grids, xc, mo, occ)[2]
            v1 = ni.nr_rks_fxc(mol, grids, xc, None, dm1, hermi=1, fxc=fxc)
            ref = lib.einsum('pa,kpq,qi->kai', mo, v1, mocc)
            # max_memory 1e-3: one dm per pass over the grids, blocks of one GEMM
            # group (two kernels)
            for max_memory in (2000, 1e-3):
                fused = numint._fused_xc(ni, mol, grids, nao, xctype, max_memory, (mo,),
                                         match_block_loop=False)
                for one_pass in (True, False):
                    out = numpy.zeros_like(ref)
                    fused.rks_fxc_mo(ni, xctype, fxc, lib.einsum('pa,kai->kpi', mo, x),
                                     mocc, mo, mocc, out, one_pass=one_pass)
                    self.assertAlmostEqual(abs(out - ref).max() / abs(ref).max(), 0, 13)

    def test_fxc_lowrank_single(self):
        # rks_fxc_mo and uks_fxc_mo with their matrix products in single precision (single): against
        # double precision for all AO rows rounded, for none, and for those that
        # single_precision_rows leaves; factors and potentials beyond the range of single precision
        import copy
        numpy.random.seed(8)
        nao = mol.nao_nr()
        grids = mf.grids
        mo = numpy.linalg.qr(numpy.random.random((nao,nao)))[0]
        occ = numpy.zeros(nao)
        occ[:6] = 2
        mocc = numpy.asarray(mo[:,:6], order='C')
        a = lib.einsum('pa,kai->kpi', mo, numpy.random.random((9,nao,6)) - .5)
        ni = numint.NumInt()
        some = numpy.zeros(nao, dtype=numpy.uint8)
        some[::3] = 1
        for xc in ('lda,vwn', 'pbe', 'r2scan'):
            xctype = ni._xc_type(xc)
            fxc = ni.cache_xc_kernel(mol, grids, xc, mo, occ)[2]
            fused = numint._fused_xc(ni, mol, grids, nao, xctype, 2000, (mo,), match_block_loop=False)
            def run(single, a=a, fused=fused):
                out = numpy.zeros((len(a), nao, 6))
                fused.rks_fxc_mo(ni, xctype, fxc, a, mocc, mo, mocc, out, single=single)
                return out
            ref = run(None)
            scale = abs(ref).max()
            # all rows by SGEMM, a third of them by DGEMM, all by DGEMM (the densities alone from
            # rounded values)
            err = [abs(run(single) - ref).max() / scale
                   for single in (True, some, numpy.ones(nao, dtype=numpy.uint8))]
            self.assertTrue(all(0 < e < 2e-6 for e in err), err)
            self.assertLess(err[2], 3e-7)
            # single_sets: the densities that single applies to; the others by the kernel in
            # double precision
            def run_sets(sets):
                out = numpy.zeros((len(a), nao, 6))
                fused.rks_fxc_mo(ni, xctype, fxc, a, mocc, mo, mocc, out, single=some,
                                 single_sets=sets)
                return out
            sets = numpy.arange(len(a)) % 3 != 1
            out = run_sets(sets)
            self.assertAlmostEqual(abs(out[~sets] - ref[~sets]).max() / scale, 0, 13)
            self.assertAlmostEqual(abs(out[sets] - run(some)[sets]).max() / scale, 0, 13)
            self.assertAlmostEqual(abs(run_sets(sets & False) - ref).max() / scale, 0, 13)
            self.assertAlmostEqual(abs(run_sets(sets | True) - run(some)).max() / scale, 0, 13)
            # a factor beyond the range: the kernel in double precision
            big = a.copy()
            big[0,0,0] = 1e20
            self.assertEqual(abs(run(True, big) - run(None, big)).max(), 0)
            # potentials beyond the range are scaled into it (weights of 1e30)
            heavy = copy.copy(grids)
            heavy.weights = grids.weights * 1e30
            fused1 = numint._fused_xc(ni, mol, heavy, nao, xctype, 2000, (mo,), match_block_loop=False)
            self.assertAlmostEqual(abs(run(True, fused=fused1) * 1e-30 - ref).max() / scale, 0, 5)
            self.assertLess(abs(run(True, fused=fused1) - run(None, fused=fused1)).max() / (scale * 1e30),
                            2e-6)

        # both spins: the kernel of nr_uks_fxc
        mo_u = (mo, numpy.linalg.qr(numpy.random.random((nao,nao)))[0])
        occ_u = numpy.zeros((2,nao))
        occ_u[0,:6] = 1
        occ_u[1,:5] = 1
        mocc_u = [numpy.asarray(mo_u[0][:,:6], order='C'), numpy.asarray(mo_u[1][:,:5], order='C')]
        a_u = [lib.einsum('pa,kai->kpi', mo_u[s], numpy.random.random((9,nao,mocc_u[s].shape[1])) - .5)
               for s in range(2)]
        for xc in ('lda,vwn', 'pbe', 'r2scan'):
            xctype = ni._xc_type(xc)
            fxc = ni.cache_xc_kernel(mol, grids, xc, mo_u, occ_u, spin=1)[2]
            fused = numint._fused_xc_mo(ni, mol, grids, xctype, 2000, spin=1)
            def run_u(single):
                out = [numpy.zeros((9, nao, m.shape[1])) for m in mocc_u]
                fused.uks_fxc_mo(ni, xctype, fxc, a_u, mocc_u, mo_u, mocc_u, out, single=single)
                return numpy.concatenate(out, axis=2)
            ref = run_u(None)
            for single in (True, some):
                err = abs(run_u(single) - ref).max() / abs(ref).max()
                self.assertTrue(0 < err < 2e-6, err)
            sets = numpy.arange(9) % 3 != 1
            out = [numpy.zeros((9, nao, m.shape[1])) for m in mocc_u]
            fused.uks_fxc_mo(ni, xctype, fxc, a_u, mocc_u, mo_u, mocc_u, out, single=some,
                             single_sets=sets)
            out = numpy.concatenate(out, axis=2)
            self.assertAlmostEqual(abs(out[~sets] - ref[~sets]).max() / abs(ref).max(), 0, 13)
            self.assertAlmostEqual(abs(out[sets] - run_u(some)[sets]).max() / abs(ref).max(), 0, 13)

    def test_single_precision_rows(self):
        # The AO rows that stay in double precision under single: none for orthonormal orbitals, and
        # the rows of the largest norms until the others' mean squared norm is within the bound
        numpy.random.seed(9)
        q = numpy.linalg.qr(numpy.random.random((30,30)))[0]
        self.assertEqual(numint.single_precision_rows(q).sum(), 0)
        p = q.copy()
        p[[3,17]] *= 1000
        p[8] *= 30
        rows = numint.single_precision_rows(p, 8)
        self.assertEqual(sorted(numpy.nonzero(rows)[0]), [3, 17])
        self.assertEqual(rows.dtype, numpy.uint8)
        self.assertEqual(sorted(numpy.nonzero(numint.single_precision_rows(p, 4))[0]), [3, 8, 17])
        self.assertLessEqual((p[rows == 0]**2).sum(), 8**2 * (rows == 0).sum())
        # the spins of an unrestricted reference: their mean
        self.assertEqual(sorted(numpy.nonzero(numint.single_precision_rows([q, p], 8))[0]), [3, 17])
        self.assertEqual(numint.single_precision_rows(p, 1e-3).sum(), 30)

        # The densities that single applies to: those whose factor has AO coefficients of at
        # most FXC_SINGLE_VECTOR_FACTOR times the bound times its orbital coefficients
        factor = numint.FXC_SINGLE_VECTOR_FACTOR
        x = numpy.random.random((7, 30, 4)) - .5
        x[2] = 0
        x[2,3] = 1
        a = lib.einsum('pa,kai->kpi', p, x)
        ratio = numpy.sqrt((a**2).sum(axis=(1,2)) / (x**2).sum(axis=(1,2)))
        self.assertGreater(ratio.max(), 2 * ratio.min())
        for amp in (ratio.min() * .99 / factor, numpy.median(ratio) * 1.001 / factor,
                    ratio.max() * 1.01 / factor):
            sets = numint.single_precision_sets(a, x, amp)
            self.assertEqual(sets.dtype, bool)
            self.assertEqual(list(sets), list(ratio <= factor * amp))
        self.assertEqual(numint.single_precision_sets(a, x, ratio.min() * .99 / factor).sum(), 0)
        # orthonormal orbitals: the two norms are the same
        self.assertTrue(numint.single_precision_sets(lib.einsum('pa,kai->kpi', q, x), x, 1).all())
        # the spins of an unrestricted response: one norm of each kind for both
        y = numpy.random.random((7, 30, 3)) - .5
        b = lib.einsum('pa,kai->kpi', q, y)
        both = numpy.sqrt(((a**2).sum(axis=(1,2)) + (b**2).sum(axis=(1,2)))
                          / ((x**2).sum(axis=(1,2)) + (y**2).sum(axis=(1,2))))
        amp = numpy.median(both) * 1.001 / factor
        self.assertEqual(list(numint.single_precision_sets([a, b], [x, y.reshape(7, -1)], amp)),
                         list(both <= factor * amp))

    def test_fused_xc_deriv(self):
        # The XC terms of gradients and of the Hessian's AO-diagonal part with the
        # AO values computed in the kernels (numint._FusedXC.dot_terms)
        from pyscf.grad import rks as rks_grad
        from pyscf.hessian import rks as rks_hess
        water = gto.M(atom='O 0 0 0; H 0 .757 .587; H 0 -.757 .587',
                      basis='def2-svp', verbose=0)
        for xc in ('lda,vwn', 'pbe', 'r2scan'):
            mf1 = dft.RKS(water, xc=xc).run(conv_tol=1e-6)
            dm = mf1.make_rdm1()
            hobj = mf1.Hessian()
            self.assertIsNotNone(numint._fused_xc(mf1._numint, water, mf1.grids, water.nao,
                                                  'GGA', 2000, (dm,)))
            def xc_terms():
                return (rks_grad.get_vxc(mf1._numint, water, mf1.grids, xc, dm)[1],
                        rks_hess._get_vxc_diag(hobj, mf1.mo_coeff, mf1.mo_occ, 2000))
            with lib.temporary_env(numint, FUSED_XC=False):
                ref = xc_terms()
            for a, b in zip(ref, xc_terms()):
                self.assertAlmostEqual(abs(a - b).max(), 0, 12)

    def test_fused_nlc(self):
        # VV10 (nr_nlc_vxc, and the gradient's grad.rks.get_nlc_vxc) with the AO
        # values computed in the kernels, which keep no radial parts on the NLC
        # grids, against the block_loop path: bit for bit from a dm, to rounding
        # from orbitals
        from pyscf.grad import rks as rks_grad
        numpy.random.seed(7)
        nao = mol.nao_nr()
        grids = dft.gen_grid.Grids(mol)
        grids.atom_grid = {'H': (20, 50)}
        grids.build(with_non0tab=True)
        mo = numpy.linalg.qr(numpy.random.random((nao,nao)))[0]
        occ = numpy.zeros(nao)
        occ[:6] = 2
        dm = numpy.einsum('pi,i,qi->pq', mo, occ, mo)
        dm_mo = lib.tag_array(dm, mo_coeff=mo, mo_occ=occ)
        ni = numint.NumInt()
        self.assertIsNotNone(numint._fused_xc(ni, mol, grids, nao, 'GGA', 2000, (dm,),
                                              radial_cache=False))
        def nlc_results():
            return (ni.nr_nlc_vxc(mol, grids, 'wb97m_v', dm),
                    ni.nr_nlc_vxc(mol, grids, 'wb97m_v', dm_mo),
                    rks_grad.get_nlc_vxc(ni, mol, grids, 'wb97m_v', dm_mo)[1])
        with lib.temporary_env(numint, FUSED_XC=False):
            ref = nlc_results()
        out = nlc_results()
        self.assertIsNone(grids._fused_ao_data.radial)
        for a, b in zip(ref[0], out[0]):
            self.assertTrue(numpy.array_equal(a, b))
        for a, b in zip(ref[1] + ref[2:], out[1] + out[2:]):
            a = numpy.asarray(a)
            self.assertAlmostEqual(abs(a - b).max() / max(abs(a).max(), 1), 0, 13)

    def test_rks_vxc(self):
        numpy.random.seed(10)
        nao = mol.nao_nr()
        dms = numpy.random.random((2,nao,nao))
        v = mf._numint.nr_vxc(mol, mf.grids, 'B88,', dms, spin=0, hermi=0)[2]
        self.assertAlmostEqual(lib.fp(v), -0.70124686853021512, 8)

        v = mf._numint.nr_vxc(mol, mf.grids, 'HF', dms, spin=0, hermi=0)[2]
        self.assertAlmostEqual(abs(v).max(), 0, 9)
        v = mf._numint.nr_vxc(mol, mf.grids, '', dms, spin=0, hermi=0)[2]
        self.assertAlmostEqual(abs(v).max(), 0, 9)

    def test_uks_vxc(self):
        numpy.random.seed(10)
        nao = h2o.nao_nr()
        dms = numpy.random.random((2,nao,nao))
        grids = dft.gen_grid.Grids(h2o)
        v = mf._numint.nr_vxc(h2o, grids, 'B88,', dms, spin=1)[2]
        self.assertAlmostEqual(lib.fp(v), -7.7508525240447348, 8)

        v = mf._numint.nr_vxc(h2o, grids, 'HF', dms, spin=1)[2]
        self.assertAlmostEqual(abs(v).max(), 0, 9)
        v = mf._numint.nr_vxc(h2o, grids, '', dms, spin=1)[2]
        self.assertAlmostEqual(abs(v).max(), 0, 9)

    def test_uks_vxc_high_cost(self):
        numpy.random.seed(10)
        nao = mol.nao_nr()
        dms = numpy.random.random((2,nao,nao))
        v = mf._numint.nr_vxc(mol, mf.grids, 'B88,', dms, spin=1)[2]
        self.assertAlmostEqual(lib.fp(v), -0.73803886056633594, 8)

        v = mf._numint.nr_vxc(mol, mf.grids, 'HF', dms, spin=1)[2]
        self.assertAlmostEqual(abs(v).max(), 0, 9)
        v = mf._numint.nr_vxc(mol, mf.grids, '', dms, spin=1)[2]
        self.assertAlmostEqual(abs(v).max(), 0, 9)

    def test_rks_fxc(self):
        numpy.random.seed(10)
        nao = mol1.nao_nr()
        dm0 = numpy.random.random((nao,nao))
        _, mo_coeff = numpy.linalg.eigh(dm0)
        mo_occ = numpy.ones(nao)
        mo_occ[-2:] = -1
        dm0 = numpy.einsum('pi,i,qi->pq', mo_coeff, mo_occ, mo_coeff)
        dms = numpy.random.random((2,nao,nao))
        ni = dft.numint.NumInt()
        grids = dft.Grids(mol1)
        with lib.temporary_env(numint, _sparse_enough=_not_sparse):
            v = ni.nr_fxc(mol1, grids, 'B88,', dm0, dms, spin=0, hermi=0)
        self.assertAlmostEqual(lib.fp(v), -7.571122737701957, 8)

        with lib.temporary_env(numint, _sparse_enough=_sparse):
            v = ni.nr_fxc(mol1, grids, 'B88,', dm0, dms, spin=0, hermi=0)
        self.assertAlmostEqual(lib.fp(v), -7.571122737701957, 8)

        # test cache_kernel
        rvf = ni.cache_xc_kernel(mol1, grids, 'B88,', mo_coeff, mo_occ, spin=0)
        v1 = dft.numint.nr_fxc(mol1, grids, 'B88,', dm0, dms, spin=0, hermi=0,
                               rho0=rvf[0], vxc=rvf[1], fxc=rvf[2])
        self.assertAlmostEqual(abs(v-v1).max(), 0, 8)

        with lib.temporary_env(numint, _sparse_enough=_not_sparse):
            v = ni.nr_fxc(mol1, grids, 'LDA,', dm0, dms[0], spin=0, hermi=0)
        self.assertAlmostEqual(lib.fp(v), -3.0008266036125315, 8)
        with lib.temporary_env(numint, _sparse_enough=_sparse):
            v = ni.nr_fxc(mol1, grids, 'LDA,', dm0, dms[0], spin=0, hermi=0)
        self.assertAlmostEqual(lib.fp(v), -3.0008266036125315, 8)

        # test cache_kernel
        rvf = ni.cache_xc_kernel(mol1, grids, 'LDA,', mo_coeff, mo_occ, spin=0)
        v1 = dft.numint.nr_fxc(mol1, grids, 'LDA,', dm0, dms[0], spin=0, hermi=0,
                               rho0=rvf[0], vxc=rvf[1], fxc=rvf[2])
        self.assertAlmostEqual(abs(v-v1).max(), 0, 8)

        v = ni.nr_fxc(mol1, grids, 'HF', dm0, dms, spin=0, hermi=0)
        self.assertAlmostEqual(abs(v).max(), 0, 9)
        v = ni.nr_fxc(mol1, grids, '', dm0, dms, spin=0, hermi=0)
        self.assertAlmostEqual(abs(v).max(), 0, 9)

        with lib.temporary_env(numint, _sparse_enough=_not_sparse):
            v = dft.numint.nr_fxc(mol1, grids, 'm06l,', dm0, dms)
        self.assertAlmostEqual(lib.fp(v), -11.138947264441164, 8)
        with lib.temporary_env(numint, _sparse_enough=_sparse):
            v = dft.numint.nr_fxc(mol1, grids, 'm06l,', dm0, dms)
        self.assertAlmostEqual(lib.fp(v), -11.138947264441164, 8)

        rvf = ni.cache_xc_kernel(mol1, grids, 'm06l,', mo_coeff, mo_occ, spin=0)
        v1 = dft.numint.nr_fxc(mol1, grids, 'm06l,', dm0, dms,
                               rho0=rvf[0], vxc=rvf[1], fxc=rvf[2])
        self.assertAlmostEqual(abs(v-v1).max(), 0, 8)

    def test_rks_fxc_st(self):
        numpy.random.seed(10)
        nao = mol1.nao_nr()
        dm0 = numpy.random.random((nao,nao))
        _, mo_coeff = numpy.linalg.eigh(dm0)
        mo_occ = numpy.ones(nao)
        mo_occ[-2:] = -1
        dm0 = numpy.einsum('pi,i,qi->pq', mo_coeff, mo_occ, mo_coeff)
        dms = numpy.random.random((2,nao,nao))
        ni = dft.numint.NumInt()
        grids = dft.Grids(mol1)
        rvf = ni.cache_xc_kernel(mol1, grids, 'B88,', [mo_coeff,mo_coeff],
                                 [mo_occ*.5]*2, spin=1)
        with lib.temporary_env(numint, _sparse_enough=_not_sparse):
            v = ni.nr_rks_fxc_st(mol1, grids, 'B88,', dm0, dms, singlet=True)
        self.assertAlmostEqual(lib.fp(v), -7.571122737701957*2, 8)
        with lib.temporary_env(numint, _sparse_enough=_sparse):
            v = ni.nr_rks_fxc_st(mol1, grids, 'B88,', dm0, dms, singlet=True)
        self.assertAlmostEqual(lib.fp(v), -7.571122737701957*2, 8)
        v1 = ni.nr_rks_fxc_st(mol1, grids, 'B88,', dm0, dms, singlet=True,
                              rho0=rvf[0], vxc=rvf[1], fxc=rvf[2])
        self.assertAlmostEqual(abs(v-v1).max(), 0, 8)
        self.assertAlmostEqual(lib.fp(v1), -7.571122737701957*2, 8)

        v = ni.nr_rks_fxc_st(mol1, grids, 'B88,', dm0, dms, singlet=False)
        v1 = ni.nr_rks_fxc_st(mol1, grids, 'B88,', dm0, dms, singlet=False,
                              rho0=rvf[0], vxc=rvf[1], fxc=rvf[2])
        self.assertAlmostEqual(abs(v-v1).max(), 0, 8)
        self.assertAlmostEqual(lib.fp(v1), -7.571122737701957*2, 8)

        with lib.temporary_env(numint, _sparse_enough=_not_sparse):
            rvf = ni.cache_xc_kernel(mol1, grids, 'LDA,', [mo_coeff,mo_coeff],
                                     [mo_occ*.5]*2, spin=1)
            v = ni.nr_rks_fxc_st(mol1, grids, 'LDA,', dm0, dms[0], singlet=True)
            v1 = ni.nr_rks_fxc_st(mol1, grids, 'LDA,', dm0, dms[0], singlet=True,
                                  rho0=rvf[0], vxc=rvf[1], fxc=rvf[2])
        self.assertAlmostEqual(abs(v-v1).max(), 0, 8)
        self.assertAlmostEqual(lib.fp(v1), -3.0008266036125315*2, 8)
        with lib.temporary_env(numint, _sparse_enough=_sparse):
            v1 = ni.nr_rks_fxc_st(mol1, grids, 'LDA,', dm0, dms[0], singlet=True,
                                  rho0=rvf[0], vxc=rvf[1], fxc=rvf[2])
        self.assertAlmostEqual(lib.fp(v1), -3.0008266036125315*2, 8)

        with lib.temporary_env(numint, _sparse_enough=_not_sparse):
            v = ni.nr_rks_fxc_st(mol1, grids, 'LDA,', dm0, dms[0], singlet=False)
        self.assertAlmostEqual(lib.fp(v), -3.0008266036125315*2, 8)
        with lib.temporary_env(numint, _sparse_enough=_sparse):
            v = ni.nr_rks_fxc_st(mol1, grids, 'LDA,', dm0, dms[0], singlet=False)
        self.assertAlmostEqual(lib.fp(v), -3.0008266036125315*2, 8)
        v1 = ni.nr_rks_fxc_st(mol1, grids, 'LDA,', dm0, dms[0], singlet=False,
                              rho0=rvf[0], vxc=rvf[1], fxc=rvf[2])
        self.assertAlmostEqual(abs(v-v1).max(), 0, 8)

        with lib.temporary_env(numint, _sparse_enough=_not_sparse):
            v = ni.nr_rks_fxc_st(mol1, grids, 'm06l,', dm0, dms, singlet=True)
            rvf = ni.cache_xc_kernel(mol1, grids, 'm06l,', [mo_coeff,mo_coeff],
                                     [mo_occ*.5]*2, spin=1)
            v1 = ni.nr_rks_fxc_st(mol1, grids, 'm06l,', dm0, dms, singlet=True,
                                  rho0=rvf[0], vxc=rvf[1], fxc=rvf[2])
        self.assertAlmostEqual(abs(v-v1).max(), 0, 8)
        self.assertAlmostEqual(lib.fp(v1), -11.138947264441164*2, 8)
        with lib.temporary_env(numint, _sparse_enough=_sparse):
            v1 = ni.nr_rks_fxc_st(mol1, grids, 'm06l,', dm0, dms, singlet=True,
                                  rho0=rvf[0], vxc=rvf[1], fxc=rvf[2])
        self.assertAlmostEqual(lib.fp(v1), -11.138947264441164*2, 8)

        v = ni.nr_rks_fxc_st(mol1, grids, 'm06l,', dm0, dms, singlet=False)
        rvf = ni.cache_xc_kernel(mol1, grids, 'm06l,', [mo_coeff,mo_coeff],
                                 [mo_occ*.5]*2, spin=1)
        v1 = ni.nr_rks_fxc_st(mol1, grids, 'm06l,', dm0, dms, singlet=False,
                              rho0=rvf[0], vxc=rvf[1], fxc=rvf[2])
        self.assertAlmostEqual(abs(v-v1).max(), 0, 8)
        self.assertAlmostEqual(lib.fp(v1), -11.138947264441164*2, 8)

    def test_uks_fxc(self):
        numpy.random.seed(10)
        nao = mol1.nao_nr()
        dm0 = numpy.random.random((2,nao,nao))
        e, mo_coeff = numpy.linalg.eigh(dm0)
        mo_occ = numpy.ones((2,nao))
        mo_occ[:,-2:] = -1
        dm0 = numpy.einsum('xpi,xi,xqi->xpq', mo_coeff, mo_occ, mo_coeff)
        dms = numpy.random.random((2,nao,nao))
        ni = dft.numint.NumInt()
        grids = dft.Grids(mol1)
        with lib.temporary_env(numint, _sparse_enough=_not_sparse):
            v = ni.nr_fxc(mol1, grids, 'B88,', dm0, dms, spin=1)
        self.assertAlmostEqual(lib.fp(v), -10.316735149305348, 8)
        with lib.temporary_env(numint, _sparse_enough=_sparse):
            v = ni.nr_fxc(mol1, grids, 'B88,', dm0, dms, spin=1)
        self.assertAlmostEqual(lib.fp(v), -10.316735149305348, 8)
        # test cache_kernel
        rvf = ni.cache_xc_kernel(mol1, grids, 'B88,', mo_coeff, mo_occ, spin=1)
        v1 = dft.numint.nr_fxc(mol1, grids, 'B88,', dm0, dms, hermi=0, spin=1,
                               rho0=rvf[0], vxc=rvf[1], fxc=rvf[2])
        self.assertAlmostEqual(abs(v-v1).max(), 0, 8)

        with lib.temporary_env(numint, _sparse_enough=_not_sparse):
            v = ni.nr_fxc(mol1, grids, 'LDA,', dm0, dms[0], spin=1)
        self.assertAlmostEqual(lib.fp(v), -5.646254460347009, 8)
        with lib.temporary_env(numint, _sparse_enough=_sparse):
            v = ni.nr_fxc(mol1, grids, 'LDA,', dm0, dms[0], spin=1)
        self.assertAlmostEqual(lib.fp(v), -5.646254460347009, 8)
        # test cache_kernel
        rvf = ni.cache_xc_kernel(mol1, grids, 'LDA,', mo_coeff, mo_occ, spin=1)
        v1 = dft.numint.nr_fxc(mol1, grids, 'LDA,', dm0, dms[0], hermi=0, spin=1,
                               rho0=rvf[0], vxc=rvf[1], fxc=rvf[2])
        self.assertAlmostEqual(abs(v-v1).max(), 0, 8)

        with lib.temporary_env(numint, _sparse_enough=_not_sparse):
            v = ni.nr_fxc(mol1, grids, 'm06l', dm0, dms[0], spin=1)
        self.assertAlmostEqual(lib.fp(v), -7.004513546383883, 8)
        with lib.temporary_env(numint, _sparse_enough=_sparse):
            v = ni.nr_fxc(mol1, grids, 'm06l', dm0, dms[0], spin=1)
        self.assertAlmostEqual(lib.fp(v), -7.004513546383883, 8)
        # test cache_kernel
        rvf = ni.cache_xc_kernel(mol1, grids, 'm06l', mo_coeff, mo_occ, spin=1)
        v1 = dft.numint.nr_fxc(mol1, grids, 'm06l', dm0, dms[0], hermi=0, spin=1,
                               rho0=rvf[0], vxc=rvf[1], fxc=rvf[2])
        self.assertAlmostEqual(abs(v-v1).max(), 0, 8)

    def test_vv10nlc(self):
        numpy.random.seed(10)
        rho = numpy.random.random((4,20))
        coords = (numpy.random.random((20,3))-.5)*3
        vvrho = numpy.random.random((4,60))
        vvweight = numpy.random.random(60)
        vvcoords = (numpy.random.random((60,3))-.5)*3
        nlc_pars = .8, .3
        v = dft.numint._vv10nlc(rho, coords, vvrho, vvweight, vvcoords, nlc_pars)
        self.assertAlmostEqual(lib.fp(v[0]), 0.15894647203764295, 9)
        self.assertAlmostEqual(lib.fp(v[1]), 0.20500922537924576, 9)

    def test_nr_uks_vxc_vv10(self):
        method = dft.UKS(h2o)
        dm = method.get_init_guess()
        grids = dft.gen_grid.Grids(h2o)
        grids.atom_grid = {'H': (20, 50), 'O': (20,50)}
        ni = dft.numint.NumInt()
        n, e, v = dft.numint.nr_nlc_vxc(ni, h2o, grids, 'wB97M_V', dm[0]*2, hermi=0)
        self.assertAlmostEqual(n, 9.987377839393485, 8)
        self.assertAlmostEqual(e, 0.04237199619089385, 8)
        self.assertAlmostEqual(lib.fp([v, v]), 0.02293399033256055, 8)

    def test_uks_gga_wv1(self):
        numpy.random.seed(1)
        rho0 = [numpy.random.random((4,5))]*2
        rho1 = [numpy.random.random((4,5))]*2
        weight = numpy.ones(5)

        exc, vxc, fxc, kxc = dft.libxc.eval_xc('b88,', rho0, 1, 0, 3)
        wva, wvb = dft.numint._uks_gga_wv1(rho0, rho1, vxc, fxc, weight)
        exc, vxc, fxc, kxc = dft.libxc.eval_xc('b88,', rho0[0]+rho0[1], 0, 0, 3)
        wv = dft.numint._rks_gga_wv1(rho0[0]+rho0[1], rho1[0]+rho1[1], vxc, fxc, weight)
        self.assertAlmostEqual(abs(1 - wv/wva).max(), 0, 12)
        self.assertAlmostEqual(abs(1 - wv/wvb).max(), 0, 12)

    def test_uks_gga_wv2(self):
        numpy.random.seed(1)
        rho0 = [numpy.random.random((4,5))]*2
        rho1 = [numpy.random.random((4,5))]*2
        weight = numpy.ones(5)

        exc, vxc, fxc, kxc = dft.libxc.eval_xc('b88,', rho0, 1, 0, 3)
        wva, wvb = dft.numint._uks_gga_wv2(rho0, rho1, fxc, kxc, weight)
        exc, vxc, fxc, kxc = dft.libxc.eval_xc('b88,', rho0[0]+rho0[1], 0, 0, 3)
        wv = dft.numint._rks_gga_wv2(rho0[0]+rho0[1], rho1[0]+rho1[1], fxc, kxc, weight)
        self.assertAlmostEqual(abs(1 - wv/wva).max(), 0, 12)
        self.assertAlmostEqual(abs(1 - wv/wvb).max(), 0, 12)

    def test_complex_dm(self):
        mf = dft.RKS(h2o)
        mf.xc = 'b3lyp5'
        nao = h2o.nao
        numpy.random.seed(1)
        dm = (numpy.random.random((nao,nao)) +
              numpy.random.random((nao,nao))*1j)
        dm = dm + dm.conj().T
        v = mf.get_veff(h2o, dm)
        self.assertAlmostEqual(lib.fp(v), 30.543789621782576-0.23207622637751305j, 9)

    def test_rsh_omega(self):
        rho0 = numpy.array([1., 1., 0.1, 0.1]).reshape(-1,1)
        ni = dft.numint.NumInt()
        ni.omega = 0.4
        omega = 0.2
        exc, vxc, fxc, kxc = ni.eval_xc('ITYH,', rho0, 0, 0, 1, omega)
        self.assertAlmostEqual(float(exc[0]), -0.6359945579326314, 7)
        self.assertAlmostEqual(float(vxc[0][0]), -0.8712041561251518, 7)
        self.assertAlmostEqual(float(vxc[1][0]), -0.003911167644579979, 7)

        exc, vxc, fxc, kxc = ni.eval_xc('ITYH,', rho0, 0, 0, 1)
        self.assertAlmostEqual(float(exc[0]), -0.5406095865415561, 7)
        self.assertAlmostEqual(float(vxc[0][0]), -0.772123720263471, 7)
        self.assertAlmostEqual(float(vxc[1][0]), -0.00301639097170439, 7)

    def test_cache_xc_kernel(self):
        mf = dft.RKS(h2o)
        mf.grids.atom_grid = {"H": (50, 194), "O": (50, 194),}
        mf.small_rho_cutoff = 1e-7
        mf.run()

        mf.xc = 'WB97XD'
        mf.omega = 0.9
        with lib.temporary_env(numint, _sparse_enough=_not_sparse):
            rho, vxc, fxc = mf._numint.cache_xc_kernel(mf.mol, mf.grids, mf.xc, mf.mo_coeff, mf.mo_occ)
        self.assertAlmostEqual(rho[0].dot(mf.grids.weights), 10, 4)
        self.assertAlmostEqual(numpy.einsum('g,g,ig->', mf.grids.weights, rho[0], rho), 81.04275692925363, 5)
        self.assertAlmostEqual(numpy.einsum('g,xg,xyg->', mf.grids.weights, rho, fxc), -6.194969637088992, 5)

        with lib.temporary_env(numint, _sparse_enough=_sparse):
            rho, vxc, fxc = mf._numint.cache_xc_kernel(mf.mol, mf.grids, mf.xc, mf.mo_coeff, mf.mo_occ)
        self.assertAlmostEqual(rho[0].dot(mf.grids.weights), 10, 4)
        self.assertAlmostEqual(numpy.einsum('g,g,ig->', mf.grids.weights, rho[0], rho), 81.04275692925363, 5)
        self.assertAlmostEqual(numpy.einsum('g,xg,xyg->', mf.grids.weights, rho, fxc), -6.194969637088992, 5)

        if hasattr(dft, 'xcfun'):
            mf.xc = 'camb3lyp'
            mf.omega = 0.9
            rho1, vxc1, fxc1 = mf._numint.cache_xc_kernel(mf.mol, mf.grids, mf.xc, mf.mo_coeff, mf.mo_occ)

            mf.xc = 'camb3lyp'
            mf._numint.libxc = dft.xcfun
            mf.omega = 0.9
            rho2, vxc2, fxc2 = mf._numint.cache_xc_kernel(mf.mol, mf.grids, mf.xc, mf.mo_coeff, mf.mo_occ)

            self.assertAlmostEqual(abs(fxc1*rho1[0] - fxc2*rho2[0]).max(), 0, 4)

    def test_get_rho_mo_input(self):
        mol = gto.M(
            atom = """
                O 0 0 0
                H 1 0 0
                H -0.5 0.5 0
            """,
            basis = '6-31g',
            verbose = 0,
        )
        mf = mol.RKS(xc = 'r2scan').density_fit(auxbasis = "def2-universal-jkfit")
        mf.grids.atom_grid = (3,6)
        mf.conv_tol = 1e-10
        mf.kernel()
        assert mf.converged

        dm = mf.make_rdm1()
        assert getattr(dm, "mo_coeff", None) is not None
        assert getattr(dm, "mo_occ", None) is not None
        test_rho = mf._numint.get_rho(mf.mol, dm, mf.grids)

        ref_rho = numint.get_rho_naive(mol, dm, mf.grids)

        assert test_rho.shape == ref_rho.shape
        assert numpy.max(numpy.abs(test_rho - ref_rho)) < 1e-12

    def test_get_rho_dm_input(self):
        mol = gto.M(
            atom = """
                O 0 0 0
                H 1 0 0
                H -0.5 0.5 0
            """,
            basis = '6-31g',
            verbose = 0,
        )
        mf = mol.RKS(xc = 'PBE0')
        mf.grids.atom_grid = (50,194)
        mf.conv_tol = 1e-10
        mf.kernel()
        assert mf.converged

        dm = mf.make_rdm1()
        dm = dm.copy() # Remove attached fields
        assert getattr(dm, "mo_coeff", None) is None
        assert getattr(dm, "mo_occ", None) is None
        test_rho = mf._numint.get_rho(mf.mol, dm, mf.grids)

        ref_rho = numint.get_rho_naive(mol, dm, mf.grids)

        assert test_rho.shape == ref_rho.shape
        assert numpy.max(numpy.abs(test_rho - ref_rho)) < 1e-12

    def test_get_rho_with_derivatives_restricted_mo_input(self):
        mol = gto.M(
            atom = """
                O 0 0 0
                H 1 0 0
                H -0.5 0.5 0
            """,
            basis = '6-31g',
            verbose = 0,
        )
        mf = mol.RKS(xc = 'PBE').density_fit(auxbasis = "def2-universal-jkfit")
        mf.grids.atom_grid = (50,194)
        mf.conv_tol = 1e-10
        mf.kernel()
        assert mf.converged

        dm = mf.make_rdm1()
        assert getattr(dm, "mo_coeff", None) is not None
        assert getattr(dm, "mo_occ", None) is not None

        test_rho = mf._numint.get_rho_with_derivatives(mf.mol, dm, mf.grids)

        ref_rho = numint.get_rho_with_derivatives_naive(mol, dm, mf.grids)

        assert test_rho.shape == (1, 5, mf.grids.coords.shape[0])
        assert  ref_rho.shape == (1, 5, mf.grids.coords.shape[0])
        assert numpy.max(numpy.abs(test_rho - ref_rho)) < 2e-11

    def test_get_rho_with_derivatives_restricted_dm_input(self):
        mol = gto.M(
            atom = """
                O 0 0 0
                H 1 0 0
                H -0.5 0.5 0
            """,
            basis = '6-31g',
            verbose = 0,
        )
        mf = mol.RKS(xc = 'r2scan').density_fit(auxbasis = "def2-universal-jkfit")
        mf.grids.atom_grid = (3,6)
        mf.conv_tol = 1e-10
        mf.kernel()
        assert mf.converged

        dm = mf.make_rdm1()
        dm = dm.copy() # Remove attached fields
        assert getattr(dm, "mo_coeff", None) is None
        assert getattr(dm, "mo_occ", None) is None

        test_rho = mf._numint.get_rho_with_derivatives(mf.mol, dm, mf.grids, "PBE")

        ref_rho = numint.get_rho_with_derivatives_naive(mol, dm, mf.grids, "PBE")

        assert test_rho.shape == (1, 4, mf.grids.coords.shape[0])
        assert  ref_rho.shape == (1, 4, mf.grids.coords.shape[0])
        assert numpy.max(numpy.abs(test_rho - ref_rho)) < 1e-11

    def test_get_rho_with_derivatives_unrestricted_mo_input(self):
        mol = gto.M(
            atom = """
                O 0 0 0
                H 1 0 0
                H -0.5 0.5 0
            """,
            basis = '6-31g',
            charge = 1,
            spin = 1,
            verbose = 0,
        )
        mf = mol.UKS(xc = 'LDA').density_fit(auxbasis = "def2-universal-jkfit")
        mf.grids.level = 0
        mf.conv_tol = 1e-10
        mf.kernel()
        assert mf.converged

        dm = mf.make_rdm1()
        assert dm.shape == (2, mol.nao, mol.nao)
        assert getattr(dm, "mo_coeff", None) is not None
        assert getattr(dm, "mo_occ", None) is not None

        test_rho = mf._numint.get_rho_with_derivatives(mf.mol, dm, mf.grids)

        ref_rho = numint.get_rho_with_derivatives_naive(mol, dm, mf.grids)

        assert test_rho.shape == (2, 5, mf.grids.coords.shape[0])
        assert  ref_rho.shape == (2, 5, mf.grids.coords.shape[0])
        assert numpy.max(numpy.abs(test_rho - ref_rho)) < 1e-11

    def test_get_rho_with_derivatives_unrestricted_dm_input(self):
        mol = gto.M(
            atom = """
                O 0 0 0
                H 1 0 0
                H -0.5 0.5 0
            """,
            basis = '6-31g',
            charge = 1,
            spin = 1,
            verbose = 0,
        )
        mf = mol.UKS(xc = 'wB97X').density_fit(auxbasis = "def2-universal-jkfit")
        mf.grids.level = 3
        mf.conv_tol = 1e-10
        mf.kernel()
        assert mf.converged

        dm = mf.make_rdm1()
        dm = dm.copy() # Remove attached fields
        assert dm.shape == (2, mol.nao, mol.nao)
        assert getattr(dm, "mo_coeff", None) is None
        assert getattr(dm, "mo_occ", None) is None

        test_rho = mf._numint.get_rho_with_derivatives(mf.mol, dm, mf.grids)

        ref_rho = numint.get_rho_with_derivatives_naive(mol, dm, mf.grids)

        assert test_rho.shape == (2, 5, mf.grids.coords.shape[0])
        assert  ref_rho.shape == (2, 5, mf.grids.coords.shape[0])
        assert numpy.max(numpy.abs(test_rho - ref_rho)) < 1e-11


if __name__ == "__main__":
    print("Test numint")
    unittest.main()
