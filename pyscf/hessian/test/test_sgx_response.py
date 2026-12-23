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

'''Hessian.sgx_response and Hessian.cphf_residual_tol, and the solver behind them'''

import unittest
from unittest import mock
import numpy
from pyscf import gto, scf, dft, lib
from pyscf.scf import cphf, ucphf, _response_functions
from pyscf.sgx import sgx, sgx_jk
from pyscf.hessian import rhf as rhf_hess


def setUpModule():
    global mol, mf, h_ref
    mol = gto.M(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692',
                basis='def2-svp', verbose=0)
    mf = dft.RKS(mol, xc='b3lyp')
    mf.conv_tol = 1e-11
    mf.kernel()
    hobj = mf.Hessian()
    hobj.cphf_residual_tol = 1e-9
    h_ref = hobj.kernel()

def tearDownModule():
    global mol, mf, h_ref
    del mol, mf, h_ref

def _toy_problem(nset=3, nocc=3, nvir=5, seed=7):
    '''The equations of a small random system whose exact solution is a dense solve'''
    rng = numpy.random.default_rng(seed)
    nmo = nocc + nvir
    ndim = nmo * nocc
    a = rng.random((ndim, ndim))
    k = (a + a.T) * .03
    mo_energy = numpy.append(numpy.sort(-1 - rng.random(nocc)), numpy.sort(.5 + 3*rng.random(nvir)))
    mo_occ = numpy.array([2]*nocc + [0]*nvir)
    h1 = rng.random((nset, nmo, nocc)) - .5
    s1 = rng.random((nset, nmo, nocc)) - .5
    s1[:,:nocc] = s1[:,:nocc] + s1[:,:nocc].transpose(0,2,1)
    def fvind(x):
        n = len(x.reshape(-1, ndim))
        return numpy.dot(x.reshape(n, ndim), k).reshape(n, nmo, nocc)
    e_i = mo_energy[:nocc]
    e_ai = (mo_energy[nocc:,None] - e_i).ravel()
    oo = numpy.arange(nocc*nocc)
    vo = numpy.arange(nocc*nocc, ndim)
    # the occupied rows come first in the flattened (nmo,nocc)
    xoo = -s1[:,:nocc].reshape(nset, nocc*nocc) * .5
    hs = h1 - s1 * e_i
    rhs = -hs[:,nocc:].reshape(nset, nvir*nocc) - numpy.dot(xoo, k[oo[0]:oo[-1]+1,vo[0]:])
    xvo = numpy.linalg.solve(numpy.diag(e_ai) + k[vo[0]:,vo[0]:], rhs.T).T
    x = numpy.hstack((xoo, xvo)).reshape(nset, nmo, nocc)
    v = fvind(x)
    e1 = (hs + v)[:,:nocc] + x[:,:nocc] * (e_i[:,None] - e_i)
    return fvind, mo_energy, mo_occ, h1, s1, x, e1

def _toy_problem_uhf(nset=3, nocc=(3, 2), nvir=(5, 6), seed=11):
    '''The equations of a small random system of two spins, with a symmetric coupling of all blocks'''
    rng = numpy.random.default_rng(seed)
    nmo = [nocc[k] + nvir[k] for k in range(2)]
    ndim = sum(nmo[k] * nocc[k] for k in range(2))
    a = rng.random((ndim, ndim))
    kmat = (a + a.T) * .03
    mo_energy = [numpy.append(numpy.sort(-1 - rng.random(nocc[k])), numpy.sort(.5 + 3*rng.random(nvir[k])))
                 for k in range(2)]
    mo_occ = [numpy.array([1]*nocc[k] + [0]*nvir[k]) for k in range(2)]
    h1 = [rng.random((nset, nmo[k], nocc[k])) - .5 for k in range(2)]
    s1 = [rng.random((nset, nmo[k], nocc[k])) - .5 for k in range(2)]
    for k in range(2):
        s1[k][:,:nocc[k]] = s1[k][:,:nocc[k]] + s1[k][:,:nocc[k]].transpose(0,2,1)
    def fvind(x):
        return numpy.dot(numpy.asarray(x).reshape(-1, ndim), kmat)
    return fvind, mo_energy, mo_occ, h1, s1, ndim

def _symmetric(n, seed):
    b = numpy.random.default_rng(seed).random((n, n)) - .5
    return b + b.T

class KnownValues(unittest.TestCase):
    def test_solve_residual_start(self):
        # raw: the orbitals before their last update and fvind of them. From there with v0: no
        # fvind at all, and the same orbitals and energies
        fvind, mo_energy, mo_occ, h1, s1, x, e1 = _toy_problem()
        ref = cphf.solve_residual(fvind, mo_energy, mo_occ, h1, s1, tol=1e-6)
        mo1, v1 = cphf.solve_residual(fvind, mo_energy, mo_occ, h1, s1, tol=1e-6, raw=True)
        self.assertLess(abs(v1 - fvind(mo1)).max(), 1e-13)
        out = cphf.solve_residual(None, mo_energy, mo_occ, h1, s1, tol=1e-6, x0=mo1, v0=v1)
        self.assertLess(abs(out[0] - ref[0]).max(), 1e-13)
        self.assertLess(abs(out[1] - ref[1]).max(), 1e-13)
        # a start without its response, and short of the tolerance
        out = cphf.solve_residual(fvind, mo_energy, mo_occ, h1, s1, tol=1e-10, x0=mo1)
        self.assertLess(abs(out[0] - x).max(), 1e-9)
        self.assertLess(abs(out[1] - e1).max(), 1e-9)

        fvind, mo_energy, mo_occ, h1, s1, ndim = _toy_problem_uhf()
        ref = ucphf.solve_residual(fvind, mo_energy, mo_occ, h1, s1, tol=1e-6)
        mo1, v1 = ucphf.solve_residual(fvind, mo_energy, mo_occ, h1, s1, tol=1e-6, raw=True)
        packed = numpy.hstack([m.reshape(len(m), -1) for m in mo1])
        self.assertLess(abs(numpy.hstack([v.reshape(len(v), -1) for v in v1]) - fvind(packed)).max(), 1e-13)
        out = ucphf.solve_residual(None, mo_energy, mo_occ, h1, s1, tol=1e-6, x0=mo1, v0=v1)
        for k in range(2):
            self.assertLess(abs(out[0][k] - ref[0][k]).max(), 1e-13)
            self.assertLess(abs(out[1][k] - ref[1][k]).max(), 1e-13)

    def test_solve_two_level(self):
        # the equations of fvind through those of a cheaper response function: fvind is not
        # evaluated where the two differ by less than the tolerance, and the solution is fvind's
        # where they differ by more
        fvind, mo_energy, mo_occ, h1, s1, x, e1 = _toy_problem()
        nset, nmo, nocc = h1.shape
        b = _symmetric(nmo*nocc, 3)
        for eps, needed in ((1e-13, False), (3e-3, True)):
            def diff(m):
                return numpy.dot(m.reshape(len(m), -1), b * eps).reshape(len(m), nmo, nocc)
            calls = []
            def f(m):
                calls.append(len(m))
                return fvind(m)
            mo1, mo_e1 = cphf.solve_two_level(f, lambda m: fvind(m) - diff(m), diff, mo_energy, mo_occ,
                                              h1, s1, tol=1e-10, cheap_tol=5e-11)
            self.assertEqual(bool(calls), needed)
            self.assertLess(abs(mo1 - x).max(), 1e-9)
            self.assertLess(abs(mo_e1 - e1).max(), 1e-9)

        fvind, mo_energy, mo_occ, h1, s1, ndim = _toy_problem_uhf()
        ref = ucphf.solve_residual(fvind, mo_energy, mo_occ, h1, s1, tol=1e-11)
        b = _symmetric(ndim, 3)
        for eps, needed in ((1e-13, False), (3e-3, True)):
            def diff(m):
                return numpy.dot(numpy.asarray(m).reshape(-1, ndim), b * eps)
            calls = []
            def f(m):
                calls.append(len(m))
                return fvind(m)
            mo1, mo_e1 = ucphf.solve_two_level(f, lambda m: fvind(m) - diff(m), diff, mo_energy, mo_occ,
                                               h1, s1, tol=1e-10, cheap_tol=5e-11)
            self.assertEqual(bool(calls), needed)
            for k in range(2):
                self.assertLess(abs(mo1[k] - ref[0][k]).max(), 1e-9)
                self.assertLess(abs(mo_e1[k] - ref[1][k]).max(), 1e-9)

    def test_second_order_term(self):
        # What a Hessian takes from the orbitals of two perturbations A and B,
        # 4 [(h1 - s1 e)_A mo1_B - s1oo_A mo_e1_B / 2], is off by 4 (x_A - x0_A) r_B at first order
        # in the residuals r: nothing for the plain solver, whose r is orthogonal to x - x0, and
        # the error of the solution of a cheaper model within the tolerance
        fvind, mo_energy, mo_occ, h1, s1, x, e1 = _toy_problem(nset=6)
        nset, nmo, nocc = h1.shape
        hs = h1 - s1 * mo_energy[:nocc]
        def terms(mo1, mo_e1):
            return 4 * (numpy.einsum('api,bpi->ab', hs, mo1)
                        - .5 * numpy.einsum('aij,bij->ab', s1[:,:nocc], mo_e1))
        ref = terms(x, e1)
        kept = []
        out = cphf.solve_residual(fvind, mo_energy, mo_occ, h1, s1, tol=1e-4, second_order=kept)
        d, r = kept[0]
        self.assertLess(abs(d.dot(r.T)).max(), 1e-14)
        self.assertLess(abs(terms(*out) - ref).max(), 1e-8)

        b = _symmetric(nmo*nocc, 3) * 1e-5
        def diff(m):
            return numpy.dot(m.reshape(len(m), -1), b).reshape(len(m), nmo, nocc)
        kept = []
        out = cphf.solve_two_level(None, lambda m: fvind(m) - diff(m), diff, mo_energy, mo_occ, h1, s1,
                                   tol=1e-4, cheap_tol=5e-5, second_order=kept)
        d, r = kept[0]
        first = abs(terms(*out) - ref).max()
        self.assertGreater(first, 1e-7)
        self.assertLess(abs(terms(*out) - 4 * d.dot(r.T) - ref).max(), 1e-8)
        # hessian.rhf._second_order_term: that term as hess_elec adds it, [natm,natm,3,3], from the
        # blocks of atoms of a solve
        w = rhf_hess._second_order_term([(d[:3], r[:3]), (d[3:], r[3:])], 2, 4.)
        self.assertLess(abs(w.transpose(0,2,1,3).reshape(6,6) + 4 * d.dot(r.T)).max(), 1e-15)
        # the plain solver on two blocks of perturbations, as hessian.rhf.solve_mo1 solves the atoms
        # that do not fit in one: the terms between the blocks need it too
        kept = []
        outs = [cphf.solve_residual(fvind, mo_energy, mo_occ, h1[k:k+3], s1[k:k+3], tol=1e-4,
                                    second_order=kept) for k in (0, 3)]
        got = terms(numpy.vstack([o[0] for o in outs]), numpy.vstack([o[1] for o in outs]))
        w = rhf_hess._second_order_term(kept, 2, 4.).transpose(0,2,1,3).reshape(6,6)
        low = numpy.tril(numpy.ones((6,6), dtype=bool))
        self.assertGreater(abs(got - ref)[low].max(), 1e-7)     # 3.2e-7, between the blocks
        self.assertLess(abs(got + w - ref)[low].max(), 1e-8)    # 2.5e-9

        # unrestricted: 2 (x_A - x0_A) r_B, the vectors those of both spins
        fvind, mo_energy, mo_occ, h1, s1, ndim = _toy_problem_uhf()
        nocc = [h1[k].shape[2] for k in range(2)]
        hs = [h1[k] - s1[k] * mo_energy[k][:nocc[k]] for k in range(2)]
        def uterms(mo1, mo_e1):
            return 2 * sum(numpy.einsum('api,bpi->ab', hs[k], mo1[k])
                           - .5 * numpy.einsum('aij,bij->ab', s1[k][:,:nocc[k]], mo_e1[k]) for k in range(2))
        ref = uterms(*ucphf.solve_residual(fvind, mo_energy, mo_occ, h1, s1, tol=1e-11))
        b = _symmetric(ndim, 3) * 1e-5
        def udiff(m):
            return numpy.dot(numpy.asarray(m).reshape(-1, ndim), b)
        kept = []
        out = ucphf.solve_two_level(None, lambda m: fvind(m) - udiff(m), udiff, mo_energy, mo_occ, h1, s1,
                                    tol=1e-4, cheap_tol=5e-5, second_order=kept)
        d, r = kept[0]
        self.assertGreater(abs(uterms(*out) - ref).max(), 1e-7)
        self.assertLess(abs(uterms(*out) - 2 * d.dot(r.T) - ref).max(), 1e-8)

    def test_solve_residual_against_dense(self):
        fvind, mo_energy, mo_occ, h1, s1, x, e1 = _toy_problem()
        mo1, mo_e1 = cphf.solve_residual(fvind, mo_energy, mo_occ, h1, s1, tol=1e-10)
        self.assertLess(abs(mo1 - x).max(), 1e-9)
        self.assertLess(abs(mo_e1 - e1).max(), 1e-9)

    def test_solve_residual_fewer_vectors_when_loose(self):
        fvind, mo_energy, mo_occ, h1, s1, x, e1 = _toy_problem(nset=2)
        nvec = []
        for tol in (1e-1, 1e-8):
            count = [0]
            def f(m):
                count[0] += len(m)
                return fvind(m)
            cphf.solve_residual(f, mo_energy, mo_occ, h1, s1, tol=tol)
            nvec.append(count[0])
        self.assertLess(nvec[0], nvec[1])

    def test_solve_residual_max_cycle(self):
        fvind, mo_energy, mo_occ, h1, s1, x, e1 = _toy_problem()
        with self.assertRaises(RuntimeError):
            cphf.solve_residual(fvind, mo_energy, mo_occ, h1, s1, tol=1e-14, max_cycle=1)

    def test_solve_residual_level_shift(self):
        # only the preconditioner changes
        fvind, mo_energy, mo_occ, h1, s1, x, e1 = _toy_problem()
        mo1 = cphf.solve_residual(fvind, mo_energy, mo_occ, h1, s1, tol=1e-10, level_shift=.1)[0]
        self.assertLess(abs(mo1 - x).max(), 1e-9)

    def test_solve_residual_scale_trials(self):
        # fvind is linear: the same solution, and fvind sees smaller vectors after the first cycle
        fvind, mo_energy, mo_occ, h1, s1, x, e1 = _toy_problem()
        norms = []
        def f(m):
            norms.append(numpy.linalg.norm(m.reshape(len(m), -1), axis=1).max())
            return fvind(m)
        mo1, mo_e1 = cphf.solve_residual(f, mo_energy, mo_occ, h1, s1, tol=1e-10, scale_trials=True)
        self.assertLess(abs(mo1 - x).max(), 1e-9)
        self.assertLess(abs(mo_e1 - e1).max(), 1e-9)
        self.assertLess(norms[-1], 1e-2)

    def test_scale_trials_exact_response_only(self):
        used = []
        solver = cphf.solve_residual
        def record(*args, **kwargs):
            used.append(kwargs['scale_trials'])
            return solver(*args, **kwargs)
        cphf.solve_residual = record
        try:
            hobj = mf.Hessian()
            hobj.cphf_residual_tol = 1e-4
            h = hobj.kernel()
            hobj = mf.Hessian()
            hobj.sgx_response = True
            hobj.kernel()
        finally:
            cphf.solve_residual = solver
        self.assertEqual(used, [True, False])
        self.assertLess(abs(h - h_ref).max(), 1e-6)

    def test_residual_tol_against_stock(self):
        # cphf.solve stops short for DFT, here by 7.5e-6 from the converged Hessian
        self.assertLess(abs(mf.Hessian().kernel() - h_ref).max(), 3e-5)
        hobj = mf.Hessian()
        hobj.cphf_residual_tol = 1e-4
        self.assertLess(abs(hobj.kernel() - h_ref).max(), 1e-6)

    def test_sgx_response(self):
        hobj = mf.Hessian()
        hobj.sgx_response = True
        hobj.sgx_response_level = 0
        h0 = hobj.kernel()
        d0 = abs(h0 - h_ref).max()
        hobj = mf.Hessian()
        hobj.sgx_response = True
        # level 1 is the default
        self.assertEqual(hobj.sgx_response_level, 1)
        d1 = abs(hobj.kernel() - h_ref).max()
        # the approximation shows, and shrinks with the grid
        self.assertLess(d0, 1e-3)
        self.assertGreater(d0, 1e-7)
        self.assertLess(d1, d0)

    def test_sgx_response_auxbasis(self):
        # RI-J for the response's J: the even-tempered fitting basis stays close to direct J,
        # the SCF's Coulomb-fitting basis less so; the J-engine takes the dms together
        from pyscf.df import df_jk
        hobj = mf.Hessian()
        hobj.sgx_response = True
        h_direct = hobj.kernel()
        err = {}
        for auxbasis in ('aug_etb', 'def2-universal-jfit'):
            hobj = mf.Hessian()
            hobj.sgx_response = True
            hobj.sgx_response_auxbasis = auxbasis
            calls = []
            drv_many = df_jk._RIJEngineData.drv_many
            def spy(self, npass, out, *args):
                calls.append(len(out))
                return drv_many(self, npass, out, *args)
            with lib.temporary_env(df_jk._RIJEngineData, drv_many=spy):
                err[auxbasis] = abs(hobj.kernel() - h_direct).max()
            self.assertTrue(len(calls) > 0 and max(calls) > 1)
        self.assertLess(err['aug_etb'], 2e-5)
        self.assertLess(err['aug_etb'], err['def2-universal-jfit'])
        self.assertGreater(err['def2-universal-jfit'], 1e-6)
        mf_sgx = rhf_hess._sgx_response_scf(mf, 1, 'aug_etb')
        self.assertTrue(mf_sgx.with_df.dfj and not mf_sgx.with_df.direct_j)
        mf_sgx = rhf_hess._sgx_response_scf(mf, 1)
        self.assertTrue(mf_sgx.with_df.direct_j and not mf_sgx.with_df.dfj)

    def test_sgx_response_k_from_factors(self):
        # the K of the response from the factors of the dms in the MO basis, and direct J by
        # chunks, against K and J of the dms: plain, range-separated (long- and short-range K
        # as well), and only long-range or short-range exchange
        for xc in ('b3lyp', 'wb97m-v', 'lrc-wpbe', 'hse06'):
            mf1 = dft.RKS(mol, xc=xc)
            mf1.conv_tol = 1e-11
            if xc == 'wb97m-v':
                mf1.nlcgrids.level = 1
            mf1.kernel()
            hobj = mf1.Hessian()
            hobj.sgx_response = True
            used = []
            get_k_mo = sgx.SGX.get_k_mo
            def count(self, *args, **kwargs):
                v = get_k_mo(self, *args, **kwargs)
                used.append(v is not None)
                return v
            with lib.temporary_env(sgx_jk, SGX_MANY_DM_MIN=1):
                with mock.patch.object(sgx.SGX, 'get_k_mo', count), \
                        mock.patch.object(_response_functions, '_cphf_chunk', lambda *a: 2):
                    h = hobj.kernel()
                with mock.patch.object(sgx.SGX, 'get_k_mo', lambda *a, **k: None):
                    ref = hobj.kernel()
            self.assertTrue(used and all(used), xc)
            self.assertLess(abs(h - ref).max(), 1e-10, xc)

    def test_default_solver(self):
        # cphf.solve_residual to 1e-4 is the default: the Hessian is 5.6e-8 from the converged one, the Krylov
        # solver's at the default conv_tol_cpscf 7.5e-6
        from pyscf.eph import rhf as eph_rhf, uhf as eph_uhf, rks as eph_rks, uks as eph_uks
        self.assertEqual(rhf_hess.HessianBase.cphf_residual_tol, 1e-4)
        calls = []
        solve_residual = cphf.solve_residual
        def counted(*args, **kwargs):
            calls.append(kwargs.get('tol'))
            return solve_residual(*args, **kwargs)
        with mock.patch.object(cphf, 'solve_residual', counted):
            h = mf.Hessian().kernel()
        self.assertEqual(calls, [1e-4])
        self.assertLess(abs(h - h_ref).max(), 2e-7)
        hobj = mf.Hessian()
        hobj.cphf_residual_tol = None
        with mock.patch.object(cphf, 'solve_residual', side_effect=AssertionError):
            h = hobj.kernel()
        self.assertLess(abs(h - h_ref).max(), 1e-4)
        # a conv_tol_cpscf of the user is not used by the default solver: said so, once per solve
        mf1 = mf.copy()
        mf1.conv_tol_cpscf = 1e-10
        for tol, warned in ((1e-4, True), (None, False)):
            hobj = mf1.Hessian()
            hobj.cphf_residual_tol = tol
            with mock.patch.object(rhf_hess.logger, 'warn') as warn:
                self.assertEqual(rhf_hess._cphf_residual_tol(hobj), tol)
            self.assertEqual(warn.called, warned)
        with mock.patch.object(rhf_hess.logger, 'warn') as warn:
            self.assertEqual(rhf_hess._cphf_residual_tol(mf.Hessian()), 1e-4)
            hobj = mf.Hessian()
            hobj.cphf_residual_tol = None
            hobj.sgx_response = True
            self.assertEqual(rhf_hess._cphf_residual_tol(hobj), rhf_hess.SGX_RESPONSE_RESIDUAL_TOL)
        self.assertFalse(warn.called)
        # the electron-phonon matrix is linear in the solution: its classes keep cphf.solve
        for mod in (eph_rhf, eph_uhf, eph_rks, eph_uks):
            self.assertIsNone(mod.EPH.cphf_residual_tol)

    def test_sgx_response_rhf(self):
        mf1 = scf.RHF(mol)
        mf1.conv_tol = 1e-11
        mf1.kernel()
        hobj = mf1.Hessian()
        hobj.cphf_residual_tol = 1e-8
        ref = hobj.kernel()
        hobj = mf1.Hessian()
        hobj.sgx_response = True
        self.assertLess(abs(hobj.kernel() - ref).max(), 1e-3)

    def test_uhf_and_not_implemented(self):
        molu = mol.copy()
        molu.charge = 1
        molu.spin = 1
        molu.build(0, 0)
        # UHF: the residual solver against itself converged, SGX's K on a fine grid
        # against the exact response
        mfu = scf.UHF(molu).run(conv_tol=1e-11)
        def hess(**kwargs):
            hobj = mfu.Hessian()
            hobj.set(**kwargs)
            return hobj.kernel()
        href = hess(cphf_residual_tol=1e-9)
        self.assertAlmostEqual(abs(hess(cphf_residual_tol=1e-5) - href).max(), 0, 8)
        self.assertAlmostEqual(abs(hess(sgx_response=True, sgx_response_level=3) - href).max(), 0, 5)
        mfd = scf.RHF(mol).density_fit().run()
        hobj = mfd.Hessian()
        hobj.sgx_response = True
        with self.assertRaises(NotImplementedError):
            hobj.solve_mo1(mfd.mo_energy, mfd.mo_coeff, mfd.mo_occ, None)


if __name__ == '__main__':
    print('Full Tests for sgx_response and cphf_residual_tol')
    unittest.main()
