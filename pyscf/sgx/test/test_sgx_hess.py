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

import unittest
import numpy
from pyscf import gto, dft, lib
from pyscf.hessian import rhf as rhf_hess
from pyscf.sgx import sgx_hess, sgx_jk


def setUpModule():
    global mol, mf, mocc, molu, mfu, moccu
    mol = gto.M(atom='O 0 0.7 -0.1; O 0 -0.7 -0.1; H 0.8 0.9 0.5; H -0.7 -0.95 0.6',
                basis='def2-svp', verbose=0)
    mf = dft.RKS(mol, xc='wb97x')
    mf.grids.level = 1
    mf.conv_tol = 1e-10
    mf.kernel()
    mocc = mf.mo_coeff[:,mf.mo_occ>0]
    molu = gto.M(atom='N 0 0 0.1; H 0.95 0 -0.3; H -0.4 0.85 -0.35', basis='def2-svp',
                 spin=1, verbose=0)
    mfu = dft.UKS(molu, xc='wb97x')
    mfu.grids.level = 1
    mfu.conv_tol = 1e-10
    mfu.kernel()
    moccu = [mfu.mo_coeff[s][:,mfu.mo_occ[s]>0] for s in range(2)]

def tearDownModule():
    global mol, mf, mocc, molu, mfu, moccu
    del mol, mf, mocc, molu, mfu, moccu


def exact_terms(mol, mos, omega=None):
    '''ek of hess_jk_energy with k_fac = 2 and dK/dR [nspin,natm,3,nao,nao] of the densities
    C C^T of each mos, from the derivatives of the four-index integrals'''
    dms = [c.dot(c.T) for c in mos]
    natm, nao = mol.natm, mol.nao
    aoslices = mol.aoslice_by_atom()
    dk = numpy.zeros((len(dms), natm, 3, nao, nao))
    with mol.with_range_coulomb(omega):
        ek = rhf_hess.hess_jk_energy(mol, None, dms, 2)[1]
        for ia in range(natm):
            shl0, shl1, p0, p1 = aoslices[ia]
            for s, dm in enumerate(dms):
                v1, v2 = rhf_hess._get_jk(mol, 'int2e_ip1', 3, 's2kl',
                                          ['li->s1kj', -dm[:,p0:p1], 'jk->s1il', -dm],
                                          shls_slice=(shl0, shl1) + (0, mol.nbas)*3)
                v1[:,p0:p1] += v2
                dk[s,ia] = v1 + v1.transpose(0,2,1)
    return ek, dk

def make_sgx(mf, level, **kwargs):
    sgx = rhf_hess._sgx_response_scf(mf, level).with_df
    if kwargs:
        for k, v in kwargs.items():
            setattr(sgx, k, v)
        sgx._pjs_data = None
    return sgx


class KnownValues(unittest.TestCase):
    def test_exact_limit(self):
        # the terms approach those of the four-index integrals with the grid
        ek0, dk0 = exact_terms(mol, [mocc])
        errs = []
        for level in (1, 3):
            ek, kocc, kao = sgx_hess.get_k_deriv(make_sgx(mf, level), [mocc], with_kocc=False,
                                                 with_ao=True)
            self.assertIsNone(kocc)
            errs.append((abs(ek - ek0).max(), abs(kao[0] - dk0[0]).max()))
        self.assertLess(errs[1][0], errs[0][0] * .3)
        self.assertLess(errs[1][1], errs[0][1] * .3)
        self.assertLess(errs[1][0], 2e-6)
        self.assertLess(errs[1][1], 2e-5)
        self.assertAlmostEqual(abs(ek - ek.transpose(1,0,3,2)).max(), 0, 12)
        # translational invariance, but for the antisymmetric part of the sum over the other
        # atoms, which is quadrature error and is left out of the block of an atom with itself
        t = ek.sum(axis=1)
        self.assertAlmostEqual(abs(t + t.transpose(0,2,1)).max(), 0, 12)
        self.assertLess(abs(t).max(), 1e-6)

    def test_range_separated(self):
        omega = .3
        ek_f, dk_f = exact_terms(mol, [mocc])
        ek_l, dk_l = exact_terms(mol, [mocc], omega)
        sgx = make_sgx(mf, 3)
        ek, _, kao = sgx_hess.get_k_deriv(sgx, [mocc], omega, with_ao=True)
        self.assertLess(abs(ek - ek_l).max(), 2e-6)
        self.assertLess(abs(kao[0] - dk_l[0]).max(), 2e-5)
        # c_full / r12 + c_lr erf(omega r12) / r12 in one evaluation of the integrals
        mix = (.2, .7)
        ek, _, kao = sgx_hess.get_k_deriv(sgx, [mocc], omega, mix, with_ao=True)
        self.assertLess(abs(ek - mix[0] * ek_f - mix[1] * ek_l).max(), 2e-6)
        self.assertLess(abs(kao[0] - mix[0] * dk_f[0] - mix[1] * dk_l[0]).max(), 2e-5)
        if sgx_jk.mixed_range_supported():
            # and from one evaluation for each operator
            with lib.temporary_env(sgx_jk, mixed_range_supported=lambda: False):
                ek2, _, kao2 = sgx_hess.get_k_deriv(sgx, [mocc], omega, mix, with_ao=True)
            # the shell pairs are screened with the bounds of each operator
            self.assertAlmostEqual(abs(ek2 - ek).max(), 0, 8)
            self.assertAlmostEqual(abs(kao2[0] - kao[0]).max(), 0, 8)

    def test_products_with_orbitals(self):
        sgx = make_sgx(mf, 1)
        ek, kocc, kao = sgx_hess.get_k_deriv(sgx, [mocc])
        self.assertIsNone(kao)
        ek1, kocc1, kao = sgx_hess.get_k_deriv(sgx, [mocc], with_ek=False, with_kocc=False, with_ao=True)
        self.assertIsNone(ek1)
        self.assertIsNone(kocc1)
        self.assertAlmostEqual(abs(kocc[0] - lib.einsum('axpq,qi->axpi', kao[0], mocc)).max(), 0, 11)
        self.assertAlmostEqual(abs(kao[0] - kao[0].transpose(0,1,3,2)).max(), 0, 12)
        # each part by itself, and in small blocks of points
        kocc1 = sgx_hess.get_k_deriv(sgx, [mocc], with_ek=False)[1]
        self.assertAlmostEqual(abs(kocc1[0] - kocc[0]).max(), 0, 11)
        ek1 = sgx_hess.get_k_deriv(sgx, [mocc], with_kocc=False)[0]
        self.assertAlmostEqual(abs(ek1 - ek).max(), 0, 11)
        with lib.temporary_env(sgx_hess, BLOCK_BATCHES=1):
            ek1, kocc1, _ = sgx_hess.get_k_deriv(sgx, [mocc])
        self.assertAlmostEqual(abs(ek1 - ek).max(), 0, 11)
        self.assertAlmostEqual(abs(kocc1[0] - kocc[0]).max(), 0, 11)

    def test_two_spins(self):
        sgx = make_sgx(mfu, 3)
        ek, kocc, kao = sgx_hess.get_k_deriv(sgx, moccu)
        ek0, dk0 = exact_terms(molu, moccu)
        self.assertLess(abs(ek - ek0).max(), 2e-6)
        for s in range(2):
            self.assertLess(abs(kocc[s] - lib.einsum('axpq,qi->axpi', dk0[s], moccu[s])).max(), 2e-5)
        # the spins one at a time
        eka, kocca, _ = sgx_hess.get_k_deriv(sgx, moccu[:1])
        ekb, koccb, _ = sgx_hess.get_k_deriv(sgx, moccu[1:])
        self.assertAlmostEqual(abs(eka + ekb - ek).max(), 0, 7)
        self.assertAlmostEqual(abs(kocca[0] - kocc[0]).max(), 0, 7)
        self.assertAlmostEqual(abs(koccb[0] - kocc[1]).max(), 0, 7)

    def test_screening_and_fit(self):
        ek0, dk0 = exact_terms(mol, [mocc])
        ref = sgx_hess.get_k_deriv(make_sgx(mf, 2, sgx_tol_pair=None, sgx_tol_energy=None,
                                            sgx_tol_potential=None), [mocc], with_ao=True)
        # SGX's screening of the shell pairs by batch of points
        out = sgx_hess.get_k_deriv(make_sgx(mf, 2), [mocc], with_ao=True)
        self.assertLess(abs(out[0] - ref[0]).max(), 1e-6)
        self.assertLess(abs(out[2][0] - ref[2][0]).max(), 1e-6)
        # without the overlap fitting
        with lib.temporary_env(sgx_hess, OVLP_FIT=False):
            out = sgx_hess.get_k_deriv(make_sgx(mf, 2), [mocc], with_ao=True)
        self.assertGreater(abs(out[2][0] - ref[2][0]).max(), 1e-6)
        self.assertLess(abs(out[0] - ek0).max(), 2e-5)
        self.assertLess(abs(out[2][0] - dk0[0]).max(), 2e-4)
        out = sgx_hess.get_k_deriv(make_sgx(mf, 2, fit_ovlp=False), [mocc], with_ao=True)
        self.assertLess(abs(out[2][0] - dk0[0]).max(), 2e-4)


if __name__ == "__main__":
    print("Full Tests for the seminumerical exchange terms of Hessians")
    unittest.main()
