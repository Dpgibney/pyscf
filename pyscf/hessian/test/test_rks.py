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

def finite_diff_rows(mf, ia, steps=(5e-4, 1e-3)):
    '''The rows [natm,3,3] of atom ia of the Hessian: central differences of the gradient with grid_response,
    extrapolated over the two steps'''
    mol = mf.mol
    g = mf.Gradients().set(grid_response=True)
    if hasattr(g, 'auxbasis_response'):
        g.auxbasis_response = True
    gs = g.as_scanner()
    x0 = mol.atom_coords()
    rows = []
    for h in steps:
        r = numpy.empty((mol.natm,3,3))
        for x in range(3):
            de = []
            for s in (h, -h):
                xs = x0.copy()
                xs[ia,x] += s
                de.append(gs(mol.set_geom_(xs, unit='Bohr', inplace=False))[1])
            r[:,x] = (de[0] - de[1]) / (2*h)
        rows.append(r)
    return (4 * rows[0] - rows[1]) / 3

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
        # With grid_response the Hessian is the derivative of the gradient with grid_response: the rows of the
        # Cl atom against central differences of that gradient (Richardson extrapolation of two steps), on
        # coarse grids where the terms of the grids are large (up to 30 here without them); LDA, GGA, meta-GGA,
        # VV10, and density fitting
        mol1 = gto.M(atom='O 0 0 0.1; H 0 .76 .58; Cl 0.3 -1.2 -0.4', basis='def2-svp', verbose=0)
        for xc, df in (('lda,vwn', False), ('pbe', True), ('tpss', False), ('wb97m-v', False)):
            with self.subTest(xc=xc, df=df):
                mf = dft.RKS(mol1, xc=xc)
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
                ref = finite_diff_rows(mf, 2)
                self.assertAlmostEqual(abs(hess[2] - ref).max(), 0, 6)
                self.assertAlmostEqual(abs(hess.sum(axis=0)).max(), 0, 8)
                hess0 = mf.Hessian().set(cphf_residual_tol=1e-8).kernel()
                self.assertTrue(abs(hess0[2] - ref).max() > 1e-2)

    def test_becke_weight_derivs(self):
        # The first and second derivatives of the Becke weights against central differences of the weights
        # of the points, which move with their atoms
        from pyscf.hessian import rks as rks_hess
        mol1 = gto.M(atom='O 0 0 0; H 0 .76 .58; H 0 -.8 .5; Cl 1.9 0.2 0.1', basis='sto-3g', charge=1,
                     verbose=0)
        def build(m):
            g = dft.gen_grid.Grids(m)
            g.atom_grid = (20, 50)
            g.alignment = 0
            return g.build(sort_grids=False)
        grids = build(mol1)
        eps = numpy.random.default_rng(1).standard_normal(grids.weights.size)
        dw, d2 = rks_hess._becke_weight_derivs(mol1, grids, eps=eps)
        x0 = mol1.atom_coords()
        h = 1e-4
        for ia in (0, 3):
            for x in range(3):
                w, d = [], []
                for s in (h, -h):
                    xs = x0.copy()
                    xs[ia,x] += s
                    m = mol1.set_geom_(xs, unit='Bohr', inplace=False)
                    g = build(m)
                    w.append(g.weights)
                    d.append(numpy.einsum('Byg,g->By', rks_hess._becke_weight_derivs(m, g)[0], eps))
                fd1 = (w[0] - w[1]) / (2*h)
                fd2 = (d[0] - d[1]) / (2*h)
                self.assertAlmostEqual(abs(dw[ia,x] - fd1).max() / abs(fd1).max(), 0, 7)
                self.assertAlmostEqual(abs(d2[ia,:,x] - fd2).max() / abs(fd2).max(), 0, 6)
        self.assertAlmostEqual(abs(d2 - d2.transpose(1,0,3,2)).max(), 0, 10)
        self.assertAlmostEqual(abs(d2.sum(axis=0)).max(), 0, 9)

    def test_grid_response_kernels(self):
        # The sums over the AOs of the grid response on a block of points: the density and its orbital response
        # against numpy, and the motion of the points applied to the orbital response against central
        # differences of it; for all the AOs and for a part of them, with the density matrix as its factors
        # and as it is, for points of several owners and of none
        from pyscf.hessian import rks as rks_hess
        mol1 = gto.M(atom='O 0 0 0; H 0 .76 .58; H 0.1 -.8 .5; F 1.9 0.2 0.1', basis='6-31g*', charge=1,
                     verbose=0)
        rng = numpy.random.default_rng(3)
        nao, natm, ng, nocc = mol1.nao, mol1.natm, 300, 7
        coords = rng.uniform(-2.5, 4, (ng, 3))
        R = rng.standard_normal((nao, nocc)) * .3
        L = R * rng.uniform(.5, 2, nocc)
        dm = L @ R.T
        ao_atm = numpy.repeat(numpy.arange(natm), numpy.diff(mol1.aoslice_by_atom()[:,2:]).ravel())
        D2 = rks_hess._D2

        def reference(ao, X, xctype, atm):
            ncomp = {'LDA': 1, 'GGA': 4, 'MGGA': 5}[xctype]
            rho = numpy.zeros((ncomp, ng))
            out = numpy.zeros((natm, 3, ncomp, ng))
            rho[0] = numpy.einsum('mg,mg->g', ao[0], X[0])
            for x in range(3):
                if ncomp > 1:
                    rho[1+x] = 2 * numpy.einsum('mg,mg->g', ao[1+x], X[0])
                if ncomp > 4:
                    rho[4] += .5 * numpy.einsum('mg,mg->g', ao[1+x], X[1+x])
            for A in range(natm):
                m = atm == A
                for D in range(3):
                    out[A,D,0] = -2 * numpy.einsum('mg,mg->g', ao[1+D][m], X[0][m])
                    for x in range(3):
                        if ncomp > 1:
                            out[A,D,1+x] = -2 * numpy.einsum('mg,mg->g', ao[D2[D][x]][m], X[0][m])
                            out[A,D,1+x] -= 2 * numpy.einsum('mg,mg->g', ao[1+D][m], X[1+x][m])
                        if ncomp > 4:
                            out[A,D,4] -= numpy.einsum('mg,mg->g', ao[D2[D][x]][m], X[1+x][m])
            return rho, out

        for idx in (numpy.arange(nao), numpy.hstack([numpy.arange(3, 9), numpy.arange(15, nao - 2)])):
            seg = rks_hess._AtomSegments(ao_atm[idx], natm)
            for xctype in ('LDA', 'GGA', 'MGGA'):
                with self.subTest(naos=idx.size, xctype=xctype):
                    ncomp = {'LDA': 1, 'GGA': 4, 'MGGA': 5}[xctype]
                    nX = 4 if xctype == 'LDA' else 10
                    def at(c):
                        ao = mol1.eval_gto('GTOval_sph_deriv%d' % (2 if xctype == 'LDA' else 3), c)
                        ao_s = rks_hess._block_aos(ao, idx)
                        self.assertEqual(abs(ao_s - ao[:,:,idx].transpose(0,2,1)).max(), 0)
                        X = rks_hess._ao_dm_products(ao_s, (L, R), idx, nX)
                        ref = numpy.einsum('cgm,mn->cng', ao[:,:,idx][:nX], dm[idx[:,None],idx])
                        self.assertAlmostEqual(abs(X - ref).max() / abs(ref).max(), 0, 13)
                        X1 = rks_hess._ao_dm_products(ao_s, (dm, None), idx, nX)
                        self.assertAlmostEqual(abs(X1 - ref).max() / abs(ref).max(), 0, 13)
                        return ao_s, X
                    ao_s, X = at(coords)
                    rho = numpy.empty((ncomp, ng))
                    O = numpy.empty((natm, 3, ncomp, ng))
                    rks_hess._grid_orbital_response(ao_s, X, xctype, seg, rho, O)
                    rho_ref, O_ref = reference(ao_s, X, xctype, ao_atm[idx])
                    self.assertAlmostEqual(abs(rho - rho_ref).max() / abs(rho_ref).max(), 0, 13)
                    self.assertAlmostEqual(abs(O - O_ref).max() / abs(O_ref).max(), 0, 13)

                    u = rng.standard_normal((ncomp, ng))
                    own = rng.integers(-1, 3, ng)
                    own[own == 1] = 3
                    atoms, owner = rks_hess._block_owners(own)
                    self.assertEqual(list(atoms), [0, 2, 3])
                    self.assertTrue(numpy.array_equal(owner < 0, own < 0))
                    self.assertTrue(numpy.array_equal(atoms[owner[own >= 0]], own[own >= 0]))
                    Q = rks_hess._grid_d2rho_dot(ao_s, X, u, owner, atoms.size, xctype, seg)
                    h = 1e-4
                    ref = numpy.zeros_like(Q)
                    for d in range(3):
                        Os = []
                        for step in (h, -h, 2*h, -2*h):
                            c = coords.copy()
                            c[:,d] += step
                            Os.append(reference(*at(c), xctype, ao_atm[idx])[1])
                        v = numpy.einsum('BDkg,kg->BDg', (8*(Os[0] - Os[1]) - (Os[2] - Os[3])) / (12*h), u)
                        for k, G in enumerate(atoms):
                            ref[k,:,:,d] = v[:,:,own == G].sum(axis=-1)
                    self.assertAlmostEqual(abs(Q - ref).max() / abs(ref).max(), 0, 8)

        mo = rng.standard_normal((nao, nao))
        occ = numpy.zeros(nao)
        occ[:5] = 2
        dm = 2 * mo[:,:5] @ mo[:,:5].T
        f = rks_hess._density_factors(mo, occ)
        self.assertAlmostEqual(abs(f[0] @ f[1].T - dm).max(), 0, 12)
        self.assertTrue(rks_hess._density_factors(mo, occ, dm)[1] is not None)
        f = rks_hess._density_factors(mo, occ, .5 * dm)
        self.assertTrue(f[1] is None and abs(f[0] - .5 * dm).max() == 0)

    def test_exc_deriv2(self):
        # The terms of the AOs' motion in the XC second derivatives at fixed orbitals, from one pass over the
        # grid without AO matrices, against the AO matrices of _get_vxc_diag and _get_vxc_deriv2_dm contracted
        # with the density matrix: LDA, GGA and meta-GGA, for two molecules apart on small blocks of points
        # (blocks without the AOs of some atoms), alone and with the grid response from the same pass
        from pyscf.hessian import rks as rks_hess
        mol1 = gto.M(atom='O 0 0 0.1; H 0 .76 .58; H 0.1 -.8 .5; O 0 9 0.1; H .7 9.6 0; H -.7 9.6 0.3',
                     basis='6-31g*', verbose=0)
        natm = mol1.natm
        for xc in ('lda,vwn', 'pbe', 'tpss'):
            with self.subTest(xc=xc):
                mf = dft.RKS(mol1, xc=xc)
                mf.grids.atom_grid = (30, 110)
                mf.kernel()
                hobj = mf.Hessian()
                mo_coeff, mo_occ = mf.mo_coeff, mf.mo_occ
                dm0 = mf.make_rdm1()
                diag = rks_hess._get_vxc_diag(hobj, mo_coeff, mo_occ, 2000)
                pair = rks_hess._get_vxc_deriv2_dm(hobj, mo_coeff, mo_occ, 2000)
                ref = numpy.zeros((natm,natm,3,3))
                for ia, (p0, p1) in enumerate(mol1.aoslice_by_atom()[:,2:]):
                    ref[ia,ia] += numpy.einsum('xypq,pq->xy', diag[:,:,p0:p1], dm0[p0:p1]) * 2
                    for ja in range(ia+1):
                        ref[ia,ja] += pair[ia,ja] * 2
                    for ja in range(ia):
                        ref[ja,ia] = ref[ia,ja].T
                for mem in (2000, 1e-3):
                    e2, eg = rks_hess._get_exc_deriv2(hobj, mo_coeff, mo_occ, mem, grid_response=False)
                    self.assertTrue(eg is None)
                    self.assertAlmostEqual(abs(e2 - ref).max(), 0, 10)
                    self.assertAlmostEqual(abs(e2 - e2.transpose(1,0,3,2)).max(), 0, 14)
                e2g, eg = rks_hess._get_exc_deriv2(hobj, mo_coeff, mo_occ, 2000, grid_response=True)
                self.assertAlmostEqual(abs(e2g - ref).max(), 0, 10)
                eg0 = rks_hess._get_exc_deriv2_grid_response(hobj, mo_coeff, mo_occ, 2000)
                self.assertAlmostEqual(abs(eg - eg0).max(), 0, 12)
                self.assertTrue(abs(eg).max() > 1e-4)

    def test_exc_deriv2_kernels(self):
        # The sums of test_exc_deriv2 on a block of points against numpy: the kernel applied to the density
        # responses, the terms with both derivatives on one AO, and those with one on each AO of a pair
        # (signed squares of the orbitals' derivatives by atom, for potentials of both signs and of zero
        # gradient, several batches of orbitals and a last chunk of points that is not full), for all the AOs
        # and for a part of them
        from pyscf.hessian import rks as rks_hess
        mol1 = gto.M(atom=[['He', (.9*i, .3*(i % 3), .2*(i % 2))] for i in range(30)], basis='6-31g',
                     verbose=0)
        rng = numpy.random.default_rng(5)
        nao, natm, ng, nocc = mol1.nao, mol1.natm, 77, 26
        coords = rng.uniform(-1, 1, (ng, 3)) + numpy.array([13., .3, .1]) * rng.uniform(0, 2, (ng, 1))
        C = rng.standard_normal((nao, nocc)) * .3
        ao_all = numpy.asarray(mol1.eval_gto('GTOval_sph_deriv3', coords).transpose(0,2,1), order='C')
        ao_atm = numpy.repeat(numpy.arange(natm), numpy.diff(mol1.aoslice_by_atom()[:,2:]).ravel())
        D2 = rks_hess._D2
        D3 = (((10, 11, 12), (11, 13, 14), (12, 14, 15)),
              ((11, 13, 14), (13, 16, 17), (14, 17, 18)),
              ((12, 14, 15), (14, 17, 18), (15, 18, 19)))

        O = rng.standard_normal((2, 4, 3, 5, ng))
        wf = rng.standard_normal((2, 5, 2, 5, ng))
        self.assertAlmostEqual(abs(rks_hess._grid_fxc_dot(O, wf) -
                                   numpy.einsum('sAxkg,sktlg->tAxlg', O, wf)).max(), 0, 12)

        for xctype, ncomp in (('LDA', 1), ('GGA', 4), ('MGGA', 5)):
            u = rng.standard_normal((ncomp, ng))
            u[:,:5] = 0
            u[1:4,5:9] = 0
            u[0,9:12] = 0
            u[4:,12:15] = 0
            u[1:3,15:18] = 0
            for idx in (numpy.arange(nao), numpy.sort(rng.choice(nao, 41, replace=False))):
                with self.subTest(xctype=xctype, naos=idx.size):
                    ao = numpy.asarray(ao_all[:,idx], order='C')
                    orb = numpy.asarray(C[idx], order='C')
                    seg = rks_hess._AtomSegments(ao_atm[idx], natm)
                    nseg = seg.atoms.size
                    X = numpy.einsum('pi,qi,cqg->cpg', orb, orb, ao[:4])
                    runs = [slice(seg.loc[k], seg.loc[k+1]) for k in range(nseg)]
                    G = numpy.array([[numpy.einsum('pg,pi->ig', ao[1+x][r], orb[r]) for x in range(3)]
                                     for r in runs])
                    P = 2 * numpy.einsum('g,sxig,tyig->sxty', u[0], G, G)
                    Dg = numpy.zeros((nseg,3,3))
                    for k, r in enumerate(runs):
                        for x in range(3):
                            for y in range(3):
                                Dg[k,x,y] = 2 * numpy.einsum('pg,g,pg', ao[D2[x][y]][r], u[0], X[0][r])
                    if ncomp > 1:
                        H = numpy.array([[[numpy.einsum('pg,pi->ig', ao[D2[c][x]][r], orb[r])
                                           for x in range(3)] for c in range(3)] for r in runs])
                        P += 2 * numpy.einsum('cg,sxig,tcyig->sxty', u[1:4], G, H)
                        P += 2 * numpy.einsum('cg,scxig,tyig->sxty', u[1:4], H, G)
                        for k, r in enumerate(runs):
                            for x in range(3):
                                for y in range(3):
                                    for c in range(3):
                                        Dg[k,x,y] += 2 * numpy.einsum('pg,g,pg', ao[D2[x][y]][r], u[1+c],
                                                                      X[1+c][r])
                                        Dg[k,x,y] += 2 * numpy.einsum('pg,g,pg', ao[D3[x][y][c]][r], u[1+c],
                                                                      X[0][r])
                    if ncomp > 4:
                        P += numpy.einsum('g,scxig,tcyig->sxty', u[4], H, H)
                        for k, r in enumerate(runs):
                            for x in range(3):
                                for y in range(3):
                                    for c in range(3):
                                        Dg[k,x,y] += numpy.einsum('pg,g,pg', ao[D3[x][y][c]][r], u[4],
                                                                  X[1+c][r])
                    scale = abs(P).max()
                    self.assertAlmostEqual(abs(rks_hess._grid_d2_pair(ao, orb, u, xctype, seg) - P).max()
                                           / scale, 0, 12)
                    nX = 1 if xctype == 'LDA' else 4
                    Xk = numpy.asarray(X[:nX], order='C')
                    self.assertAlmostEqual(abs(rks_hess._grid_d2_diag(ao, Xk, u, xctype, seg) - Dg).max()
                                           / abs(Dg).max(), 0, 12)

    def test_cphf_xc_lowrank(self):
        # The CPHF operator with the XC response from the factors of the dms
        # (vind_mo of the response function, either path) against the one from
        # the dms
        from pyscf.dft import numint
        from pyscf.hessian import rhf as rhf_hess
        numpy.random.seed(2)
        for xc in ('lda,vwn', 'b3lyp', 'r2scan'):
            mf = dft.RKS(mol, xc=xc).run(conv_tol=1e-8)
            mo, occ = mf.mo_coeff, mf.mo_occ
            mo1 = numpy.random.random((6, mo.shape[1], (occ > 0).sum())) - .5
            self.assertTrue(hasattr(mf.gen_response(mo, occ, hermi=1), 'vind_mo'))
            with lib.temporary_env(numint, FUSED_XC=False):
                ref = rhf_hess.gen_vind(mf, mo, occ)(mo1)
            for cheaper in (True, False):
                with lib.temporary_env(numint._FusedXC,
                                       lowrank_cheaper=lambda *args: cheaper):
                    v = rhf_hess.gen_vind(mf, mo, occ)(mo1)
                self.assertAlmostEqual(abs(v - ref).max() / abs(ref).max(), 0, 13)

    def test_cphf_xc_single(self):
        # The XC response of the CPHF's trial vectors with matrix products in single precision
        # (cphf_xc_single, on by default: with the residual solver at a tolerance of 1e-5 or more)
        from pyscf import scf
        from pyscf.dft import numint
        from pyscf.hessian import rhf as rhf_hess
        numpy.random.seed(3)
        for xc in ('lda,vwn', 'b3lyp', 'r2scan'):
            mf = dft.RKS(mol, xc=xc).run(conv_tol=1e-9)
            mo, occ = mf.mo_coeff, mf.mo_occ
            mo1 = numpy.random.random((6, mo.shape[1], (occ > 0).sum())) - .5
            with lib.temporary_env(numint._FusedXC, lowrank_cheaper=lambda *args: True):
                ref = rhf_hess.gen_vind(mf, mo, occ)(mo1)
                v = rhf_hess.gen_vind(mf, mo, occ, xc_single=True)(mo1)
                # no AO row in double precision
                with lib.temporary_env(numint, FXC_SINGLE_AMPLIFICATION=1e9):
                    v_all = rhf_hess.gen_vind(mf, mo, occ, xc_single=True)(mo1)
                # a bound that no density meets: all of them by the kernel in double precision
                with lib.temporary_env(numint, FXC_SINGLE_AMPLIFICATION=1e-9):
                    v_none = rhf_hess.gen_vind(mf, mo, occ, xc_single=True)(mo1)
            for x in (v, v_all):
                err = abs(x - ref).max() / abs(ref).max()
                self.assertTrue(0 < err < 1e-6, err)
            self.assertAlmostEqual(abs(v_none - ref).max() / abs(ref).max(), 0, 13)
        hobj = mf.Hessian()
        self.assertTrue(hobj.cphf_xc_single)
        self.assertTrue(rhf_hess._cphf_xc_single(hobj, 1e-4))
        self.assertTrue(rhf_hess._cphf_xc_single(hobj, rhf_hess.CPHF_XC_SINGLE_MIN_TOL))
        # not for a tolerance that the rounding errors are not far below, not for cphf.solve,
        # not without an XC response
        self.assertFalse(rhf_hess._cphf_xc_single(hobj, 1e-6))
        self.assertFalse(rhf_hess._cphf_xc_single(hobj, None))
        self.assertFalse(rhf_hess._cphf_xc_single(scf.RHF(mol).Hessian(), 1e-4))
        self.assertFalse(rhf_hess._cphf_xc_single(mf.Hessian().set(cphf_xc_single=False), 1e-4))
        # the Hessian: what its CPHF passes to the kernel, and what that changes
        real = numint._FusedXC.rks_fxc_mo
        seen = []
        def spy(self, *args, **kwargs):
            seen.append(kwargs.get('single'))
            return real(self, *args, **kwargs)
        def hess(**kwargs):
            del seen[:]
            return mf.Hessian().set(**kwargs).kernel()
        with lib.temporary_env(numint._FusedXC, lowrank_cheaper=lambda *args: True,
                               rks_fxc_mo=spy):
            ref = hess(cphf_xc_single=False)
            self.assertTrue(seen and all(s is None for s in seen))
            h = hess()
            self.assertTrue(any(isinstance(s, numpy.ndarray) for s in seen))
            self.assertTrue(0 < abs(h - ref).max() < 1e-8, abs(h - ref).max())
            # at a tight tolerance the response stays in double precision
            h = hess(cphf_residual_tol=1e-7)
            self.assertTrue(seen and all(s is None for s in seen))
            self.assertAlmostEqual(abs(h - ref).max(), 0, 6)

    def test_cphf_two_level(self):
        # Two-level CPHF (cphf_two_level, on by default): the trial vectors take the VV10 response
        # on coarse grids, and the solution takes it once on the grids of the model. The Hessian
        # is the plain solver's where both are converged, and at the default tolerance as close
        # to it as the plain solver's.
        from unittest import mock
        from pyscf.scf import cphf
        from pyscf.hessian import rhf as rhf_hess
        mol1 = gto.M(atom='O 0 0 0.12; H 0 0.76 -0.47; H 0.1 -0.76 -0.47', basis='def2-svp', verbose=0)
        mf1 = dft.RKS(mol1, xc='wb97x-v')
        mf1.grids.level = 1
        mf1.nlcgrids.level = 1
        mf1.conv_tol = 1e-11
        mf1.kernel()
        def hess(mf=mf1, **kwargs):
            hobj = mf.Hessian()
            hobj.set(**kwargs)
            return hobj.kernel()
        self.assertTrue(mf1.Hessian().cphf_two_level)
        self.assertEqual(mf1.Hessian().cphf_two_level_nlcgrids_level, 0)
        ref = hess(cphf_two_level=False, cphf_residual_tol=1e-9)
        # the response function of the model itself: only where the solution of the cheap one
        # is short of the tolerance
        own = []
        call = rhf_hess._LazyVind.__call__
        def counted(self, mo1):
            own.append(len(mo1))
            return call(self, mo1)
        with mock.patch.object(rhf_hess._LazyVind, '__call__', counted):
            self.assertAlmostEqual(abs(hess(cphf_residual_tol=1e-9) - ref).max(), 0, 9)
            self.assertTrue(own)
            del own[:]
            h = hess()
            self.assertFalse(own)
        self.assertLess(abs(h - ref).max(), 1e-7)       # 2.1e-8, the plain solver's the same
        self.assertLess(abs(hess(cphf_two_level=False) - ref).max(), 1e-7)

        # the orbitals of solve_mo1 given to hess_elec: with what solve_mo1 keeps for them
        hobj = mf1.Hessian()
        mo_energy, mo_coeff, mo_occ = mf1.mo_energy, mf1.mo_coeff, mf1.mo_occ
        h1ao = hobj.make_h1(mo_coeff, mo_occ)
        mo1, mo_e1 = hobj.solve_mo1(mo_energy, mo_coeff, mo_occ, h1ao)
        for _ in range(2):
            e2 = hobj.hess_elec(mo_energy, mo_coeff, mo_occ, mo1=mo1, mo_e1=mo_e1, h1ao=h1ao)
            self.assertAlmostEqual(abs(e2 + hobj.hess_nuc() - h).max(), 0, 9)
        # other arrays of the same values: without it
        e2 = hobj.hess_elec(mo_energy, mo_coeff, mo_occ, mo1=[x.copy() for x in mo1], mo_e1=mo_e1,
                            h1ao=h1ao)
        self.assertGreater(abs(e2 + hobj.hess_nuc() - h).max(), 1e-8)     # 2e-7
        self.assertAlmostEqual(abs(e2 + hobj.hess_nuc() - h).max(), 0, 5)

        # the plain solver: when switched off, without a level, for grids that are not coarser
        # than those of the response, and without a VV10 term
        with mock.patch.object(cphf, 'solve_two_level', side_effect=AssertionError):
            hess(cphf_two_level=False)
            hess(cphf_two_level_nlcgrids_level=None)
            mf2 = mf1.copy()
            mf2.set_second_nlcgrids(0)
            hess(mf2)
            hess(dft.RKS(mol1, xc='pbe').run())
        solve_two_level = cphf.solve_two_level
        with mock.patch.object(cphf, 'solve_two_level', side_effect=solve_two_level) as counted:
            hess()
            self.assertEqual(counted.call_count, 1)
            self.assertAlmostEqual(counted.call_args.kwargs['cheap_tol'], .9e-4, 12)
            # the cheap model's equations are not solved further than the two responses
            # differ: a tighter tolerance is left to the model's own cycles
            h6 = hess(cphf_residual_tol=1e-6)
            self.assertAlmostEqual(counted.call_args.kwargs['cheap_tol'], .9e-4, 12)
            self.assertLess(abs(h6 - ref).max(), 1e-9)
            hess(cphf_residual_tol=1e-3)
            self.assertAlmostEqual(counted.call_args.kwargs['cheap_tol'], .9e-3, 12)
            self.assertEqual(counted.call_count, 3)
            # coarse grids of the user's
            coarse = dft.gen_grid.Grids(mol1)
            coarse.atom_grid = (15, 86)
            h = hess(cphf_two_level_nlcgrids_level=coarse)
            self.assertEqual(counted.call_count, 4)
        self.assertLess(abs(h - ref).max(), 1e-7)

    def test_rks_hess_atmlst(self):
        mf = dft.RKS(mol)
        mf.xc = 'pbe0'
        mf.conv_tol = 1e-14
        e0 = mf.kernel()

        atmlst = [0, 1]
        hess_1 = mf.Hessian().kernel()[atmlst][:, atmlst]
        hess_2 = mf.Hessian().kernel(atmlst=atmlst)
        self.assertAlmostEqual(abs(hess_1-hess_2).max(), 0.0, 4)

    def test_finite_diff_lda_hess(self):
        mf = dft.RKS(mol)
        mf.conv_tol = 1e-14
        e0 = mf.kernel()
        hess = mf.Hessian().kernel()
        self.assertAlmostEqual(lib.fp(hess), -0.7828771346902333, 4)

        g_scanner = mf.nuc_grad_method().as_scanner()
        pmol = mol.copy()
        e1 = g_scanner(pmol.set_geom_('O  0. 0. 0.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        e2 = g_scanner(pmol.set_geom_('O  0. 0. -.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        #FIXME: errors seems too big
        self.assertAlmostEqual(abs(hess[0,:,2] - (e1-e2)/2e-4*lib.param.BOHR).max(), 0, 3)

    def test_second_grids_hess(self):
        mf = dft.RKS(mol)
        mf.xc = 'b3lyp5'
        mf.conv_tol = 1e-14
        mf.kernel()
        hess = mf.Hessian().kernel()

        # second_grids == grids reproduces the default hessian
        mf.second_grids = mf.grids
        hess1 = mf.Hessian().kernel()
        self.assertAlmostEqual(abs(hess - hess1).max(), 0, 7)
        mf.second_grids = None

        # A coarse (level-1) secondary grid changes the CPHF response only
        mf.set_second_grids(1)
        hess2 = mf.Hessian().kernel()
        self.assertAlmostEqual(abs(hess - hess2).max(), 0, 4)
        mf.second_grids = None

    def test_finite_diff_b3lyp_hess(self):
        mf = dft.RKS(mol)
        mf.conv_tol = 1e-14
        mf.xc = 'b3lyp5'
        e0 = mf.kernel()
        hess = mf.Hessian().kernel()
        self.assertAlmostEqual(lib.fp(hess), -0.7590878171493624, 4)

        g_scanner = mf.nuc_grad_method().as_scanner()
        pmol = mol.copy()
        e1 = g_scanner(pmol.set_geom_('O  0. 0. 0.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        e2 = g_scanner(pmol.set_geom_('O  0. 0. -.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        #FIXME: errors seems too big
        self.assertAlmostEqual(abs(hess[0,:,2] - (e1-e2)/2e-4*lib.param.BOHR).max(), 0, 3)

    @unittest.skipIf(dftd3 is None, "requires the dftd3 library")
    def test_finite_diff_b3lyp_d3_hess_high_cost(self):
        mf = dft.RKS(mol)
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

    @unittest.skipIf(dftd3 is None, "requires the dftd3 library")
    def test_consistency_b3lyp_d3_hess(self):
        mf1 = dft.RKS(mol)
        mf1.conv_tol = 1e-14
        mf1.xc = 'b3lyp'
        mf1.disp = 'd3bj'
        mf1.kernel()
        hess1 = mf1.Hessian().kernel()

        mf2 = dft.RKS(mol)
        mf2.conv_tol = 1e-14
        mf2.xc = 'b3lyp-d3bj'
        mf2.kernel()
        hess2 = mf2.Hessian().kernel()
        self.assertAlmostEqual(lib.fp(hess1), lib.fp(hess2), 4)

    @unittest.skipIf(dftd4 is None, "requires the dftd4 library")
    def test_finite_diff_b3lyp_d4_hess(self):
        mf = dft.RKS(mol)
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
        mf = dft.RKS(mol)
        mf.conv_tol = 1e-14
        mf.xc = 'wb97x'
        e0 = mf.kernel()
        hess = mf.Hessian().kernel()
        self.assertAlmostEqual(lib.fp(hess), -0.7637876979690904, 4)

        g_scanner = mf.nuc_grad_method().as_scanner()
        pmol = mol.copy()
        e1 = g_scanner(pmol.set_geom_('O  0. 0. 0.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        e2 = g_scanner(pmol.set_geom_('O  0. 0. -.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        #FIXME: errors seems too big
        self.assertAlmostEqual(abs(hess[0,:,2] - (e1-e2)/2e-4*lib.param.BOHR).max(), 0, 2)

    def test_finite_diff_m06l_hess_high_cost(self):
        mf = dft.RKS(mol)
        mf.conv_tol = 1e-14
        mf.xc = 'm06l'
        # Note MGGA hessian is sensitive to grids level
        mf.grids.level = 4
        e0 = mf.kernel()
        hess = mf.Hessian().kernel()
        self.assertAlmostEqual(lib.fp(hess), -0.7671113269563008, 6)

        g_scanner = mf.nuc_grad_method().as_scanner()
        pmol = mol.copy()
        e1 = g_scanner(pmol.set_geom_('O  0. 0. 0.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        e2 = g_scanner(pmol.set_geom_('O  0. 0. -.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))[1]
        #FIXME: errors seems too big
        self.assertAlmostEqual(abs(hess[0,:,2] - (e1-e2)/2e-4*lib.param.BOHR).max(), 0, 2)

    def test_finite_diff_lda_hess_high_cost(self):
        mf = dft.RKS(h4)
        mf.grids.level = 4
        mf.xc = 'lda,vwn'
        mf.conv_tol = 1e-14
        mf.kernel()
        e2 = mf.Hessian().kernel()
        self.assertAlmostEqual(lib.fp(e2), 0.5586931702431067, 6)
        e2ref = finite_diff(mf)
        self.assertAlmostEqual(abs(e2-e2ref).max(), 0, 3)

    def test_finite_diff_b3lyp_hess_high_cost(self):
        mf = dft.RKS(h4)
        mf.grids.level = 4
        mf.xc = 'b3lyp5'
        mf.conv_tol = 1e-14
        mf.kernel()
        e2 = mf.Hessian().kernel()
        self.assertAlmostEqual(lib.fp(e2), 0.5755856712112237, 6)
        e2ref = finite_diff(mf)
        self.assertAlmostEqual(abs(e2-e2ref).max(), 0, 4)

    def test_finite_diff_m06l_hess_high_cost(self):
        mf = dft.RKS(h4)
        mf.grids.level = 4
        mf.xc = 'm06l'
        mf.conv_tol = 1e-14
        mf.kernel()
        e2 = mf.Hessian().kernel()
        self.assertAlmostEqual(lib.fp(e2), 0.5479869865170132, 6)
        e2ref = finite_diff(mf)
        self.assertAlmostEqual(abs(e2-e2ref).max(), 0, 3)

    def test_finite_diff_lda_partial_hess_high_cost(self):
        mf = dft.RKS(h4)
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
        mf = dft.RKS(h4)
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
        mf = dft.RKS(h4)
        mf.grids.level = 4
        mf.xc = 'm06l'
        mf.conv_tol = 1e-14
        mf.kernel()
        hobj = mf.Hessian()
        e2 = hobj.partial_hess_elec(mf.mo_energy, mf.mo_coeff, mf.mo_occ)
        e2 += hobj.hess_nuc(h4)
        e2ref = finite_partial_diff(mf)
        self.assertAlmostEqual(abs(e2-e2ref).max(), 0, 6)


    def test_progress_lines(self):
        # The progress lines of the steps that take long (lib.logger.Progress, the CPHF cycles): with
        # Logger.info, once a step has run for PROGRESS_AFTER seconds, so none for a small molecule
        # unless forced; the Hessian is the same either way
        import io
        hess = {}
        text = {}
        for after in (lib.logger.PROGRESS_AFTER, 0.):
            mol1 = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', basis='6-31g', verbose=0)
            mol1.stdout = io.StringIO()
            mol1.verbose = 4
            mf = dft.RKS(mol1, xc='b3lyp').run(conv_tol=1e-12)
            mol1.stdout.truncate(0)
            with lib.temporary_env(lib.logger, PROGRESS_AFTER=after):
                hess[after] = mf.Hessian().kernel()
            text[after] = mol1.stdout.getvalue()
        self.assertNotIn('% of the', text[lib.logger.PROGRESS_AFTER])
        self.assertNotIn('CPHF cycle', text[lib.logger.PROGRESS_AFTER])
        self.assertIn('    J and K Fock matrix derivatives: 33% of the atoms after ', text[0.])
        self.assertIn('    J and K Fock matrix derivatives: done in ', text[0.])
        self.assertIn('    CPHF cycle 0 after ', text[0.])
        self.assertAlmostEqual(abs(hess[0.] - hess[lib.logger.PROGRESS_AFTER]).max(), 0, 12)


class SemiDirect(unittest.TestCase):
    def test_release_for_hessian(self):
        # The integrals that the SCF stores (SCF.semi_direct) stay through a
        # Hessian only if what it takes fits under max_memory beside them. For
        # DFT that counts what the XC terms take at the least.
        from pyscf import scf
        from pyscf.hessian import rhf as rhf_hess
        mol = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', basis='sto-3g', verbose=0)
        nset = 3 * mol.natm
        margin = 300

        def stored(mf):
            return getattr(mf._opt.get(None), 'semi_direct_eri', None) is not None

        for mf, xc_share in ((scf.RHF(mol), 0), (dft.RKS(mol, xc='pbe'), rhf_hess.XC_MIN_MEMORY)):
            mf._is_mem_enough = lambda: False
            mf.max_memory = lib.current_memory()[0] + 4000
            mf.run()
            self.assertTrue(mf.semi_direct and stored(mf))
            # all of it fits: kept
            mf.max_memory = lib.current_memory()[0] + xc_share + margin
            with rhf_hess._without_semi_direct(mf, nset):
                self.assertTrue(mf.semi_direct and stored(mf))
            # the XC terms' share does not (DFT), or the Hessian's arrays (HF): released for
            # the duration, and the next SCF stores them again
            mf.max_memory = lib.current_memory()[0] + xc_share - margin
            with rhf_hess._without_semi_direct(mf, nset):
                self.assertFalse(mf.semi_direct or stored(mf))
                mf.get_jk()
                self.assertFalse(stored(mf))
            self.assertTrue(mf.semi_direct)
            self.assertFalse(stored(mf))
            mf.max_memory = lib.current_memory()[0] + 4000
            mf.get_jk()
            self.assertTrue(stored(mf))

if __name__ == "__main__":
    print("Full Tests for RKS Hessian")
    unittest.main()
