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
from pyscf.dft import radi, gen_grid, numint
from pyscf.grad import rks
try:
    from pyscf.dispersion import dftd3, dftd4
except (ImportError, OSError):
    dftd3 = dftd4 = None


RCUT_LKO = 5.0
MC_LKO = 12

def fcut(x, xc, mc):
    cut = 0
    for m in range(1,mc+1):
        cut += (x/xc)**m / m
    return xc * (1 - numpy.exp(-cut))

def dfcut(x, xc, mc):
    cut = 0
    dcut = 0
    for m in range(1,mc+1):
        cut += (x/xc)**m / m
        dcut += (x/xc)**(m-1)
    return numpy.exp(-cut) * dcut

def grids_response(grids, lko=False):
    # JCP 98, 5612 (1993); DOI:10.1063/1.464906
    mol = grids.mol
    atom_grids_tab = grids.gen_atomic_grids(mol, grids.atom_grid,
                                            grids.radi_method,
                                            grids.level, grids.prune)
    atm_coords = numpy.asarray(mol.atom_coords() , order='C')
    atm_dist = gto.mole.inter_distance(mol, atm_coords)
    # the distances R of the atoms; the partition takes f(R) of LKO in their place,
    # whose derivatives with respect to the atoms' positions are f'(R) (R_a - R_b) / R
    atm_r = atm_dist + numpy.eye(mol.natm)
    if lko:
        atm_dist = fcut(atm_dist, RCUT_LKO, MC_LKO)

    def _radii_adjust(mol, atomic_radii):
        charges = mol.atom_charges()
        if grids.radii_adjust == radi.treutler_atomic_radii_adjust:
            rad = numpy.sqrt(atomic_radii[charges]) + 1e-200
        elif grids.radii_adjust == radi.becke_atomic_radii_adjust:
            rad = atomic_radii[charges] + 1e-200
        else:
            fadjust = lambda i, j, g: g
            gadjust = lambda *args: 1
            return fadjust, gadjust

        rr = rad.reshape(-1,1) * (1./rad)
        a = .25 * (rr.T - rr)
        a[a<-.5] = -.5
        a[a>0.5] = 0.5

        def fadjust(i, j, g):
            return g + a[i,j]*(1-g**2)

        #: d[g + a[i,j]*(1-g**2)] /dg = 1 - 2*a[i,j]*g
        def gadjust(i, j, g):
            return 1 - 2*a[i,j]*g
        return fadjust, gadjust

    fadjust, gadjust = _radii_adjust(mol, grids.atomic_radii)

    def gen_grid_partition(coords, atom_id):
        ngrids = coords.shape[0]
        grid_dist = numpy.empty((mol.natm,ngrids))
        for ia in range(mol.natm):
            dc = coords - atm_coords[ia]
            grid_dist[ia] = numpy.linalg.norm(dc,axis=1) + 1e-200

        pbecke = numpy.ones((mol.natm,ngrids))
        for i in range(mol.natm):
            for j in range(i):
                g = 1/atm_dist[i,j] * (grid_dist[i]-grid_dist[j])
                if lko:
                    g = numpy.minimum(g, 1.0)
                    g = numpy.maximum(g, -1.0)
                g = fadjust(i, j, g)
                g = (3 - g**2) * g * .5
                g = (3 - g**2) * g * .5
                g = (3 - g**2) * g * .5
                pbecke[i] *= .5 * (1-g + 1e-200)
                pbecke[j] *= .5 * (1+g + 1e-200)

        dpbecke = numpy.zeros((mol.natm,mol.natm,ngrids,3))
        for ia in range(mol.natm):
            for ib in range(mol.natm):
                if ib != ia:
                    g = 1/atm_dist[ia,ib] * (grid_dist[ia]-grid_dist[ib])
                    if lko:
                        cond = numpy.logical_or(g >= 1, g <= -1)
                        g = numpy.minimum(g, 1.0)
                        g = numpy.maximum(g, -1.0)
                    p0 = gadjust(ia, ib, g)
                    g = fadjust(ia, ib, g)
                    p1 = (3 - g **2) * g  * .5
                    p2 = (3 - p1**2) * p1 * .5
                    p3 = (3 - p2**2) * p2 * .5
                    s_uab = .5 * (1 - p3 + 1e-200)
                    t_uab = -27./16 * (1-p2**2) * (1-p1**2) * (1-g**2)
                    if lko:
                        t_uab[cond] = 0
                    t_uab /= s_uab
                    t_uab *= p0

# * When grid is on atom ia/ib, ua/ub == 0, d_uba/d_uab may have huge error
#   How to remove this error?
# * JCP 98, 5612 (1993); (B8) (B10) miss many terms
                    uab = atm_coords[ia] - atm_coords[ib]
                    if ia == atom_id:  # dA PA: dA~ib, PA~ia
                        ua = atm_coords[ib] - coords
                        d_uab = ua/grid_dist[ib,:,None]/atm_dist[ia,ib]
                        v = (grid_dist[ia]-grid_dist[ib])/(atm_dist[ia,ib]**2 * atm_r[ia,ib])
                        if lko:
                            v[cond] = 0
                            v *= dfcut(atm_r[ia,ib], RCUT_LKO, MC_LKO)
                        d_uab-= v[:,None] * uab
                        dpbecke[ia,ia] += (pbecke[ia]*t_uab).reshape(-1,1) * d_uab
                    else:  # dB PB: dB~ib, PB~ia
                        ua = atm_coords[ia] - coords
                        d_uab = ua/grid_dist[ia,:,None]/atm_dist[ia,ib]
                        v = (grid_dist[ia]-grid_dist[ib])/(atm_dist[ia,ib]**2 * atm_r[ia,ib])
                        if lko:
                            v[cond] = 0
                            v *= dfcut(atm_r[ia,ib], RCUT_LKO, MC_LKO)
                        d_uab-= v[:,None] * uab
                        dpbecke[ia,ia] += (pbecke[ia]*t_uab).reshape(-1,1) * d_uab

                        if ib != atom_id:  # dA PB: dA~atom_id PB~ia D~ib
                            ua_ub = ((coords-atm_coords[ia])/grid_dist[ia,:,None] -
                                     (coords-atm_coords[ib])/grid_dist[ib,:,None])
                            ua_ub /= atm_dist[ia,ib]
                            dpbecke[atom_id,ia] += (pbecke[ia]*t_uab)[:,None] * ua_ub

                    uba = atm_coords[ib] - atm_coords[ia]
                    if ib == atom_id:  # dA PB: dA~ib PB~ia
                        ub = atm_coords[ia] - coords
                        d_uba = ub/grid_dist[ia,:,None]/atm_dist[ia,ib]
                        v = (grid_dist[ib]-grid_dist[ia])/(atm_dist[ia,ib]**2 * atm_r[ia,ib])
                        if lko:
                            v[cond] = 0
                            v *= dfcut(atm_r[ia,ib], RCUT_LKO, MC_LKO)
                        d_uba-= v[:,None] * uba
                        dpbecke[ib,ia] += -(pbecke[ia]*t_uab).reshape(-1,1) * d_uba
                    else:  # dB PC: dB~ib, PC~ia and dB PA: dB~ib, PA~ia
                        ub = atm_coords[ib] - coords
                        d_uba = ub/grid_dist[ib,:,None]/atm_dist[ia,ib]
                        v = (grid_dist[ib]-grid_dist[ia])/(atm_dist[ia,ib]**2 * atm_r[ia,ib])
                        if lko:
                            v[cond] = 0
                            v *= dfcut(atm_r[ia,ib], RCUT_LKO, MC_LKO)
                        d_uba-= v[:,None] * uba
                        dpbecke[ib,ia] += -(pbecke[ia]*t_uab).reshape(-1,1) * d_uba
        return pbecke, dpbecke

    ngrids = 0
    for ia in range(mol.natm):
        coords, vol = atom_grids_tab[mol.atom_symbol(ia)]
        ngrids += vol.size

    coords_all = numpy.zeros((ngrids,3))
    w0 = numpy.zeros((ngrids))
    w1 = numpy.zeros((mol.natm,ngrids,3))
    p1 = 0
    for ia in range(mol.natm):
        coords, vol = atom_grids_tab[mol.atom_symbol(ia)]
        coords = coords + atm_coords[ia]
        p0, p1 = p1, p1 + vol.size
        coords_all[p0:p1] = coords
        pbecke, dpbecke = gen_grid_partition(coords, ia)
        z = pbecke.sum(axis=0)
        for ib in range(mol.natm):  # derivative wrt to atom_ib
            dz = dpbecke[ib].sum(axis=0)
            w1[ib,p0:p1] = dpbecke[ib,ia]/z[:,None] - (pbecke[ia]/z**2)[:,None]*dz
            w1[ib,p0:p1] *= vol[:,None]

        w0[p0:p1] = vol * pbecke[ia] / z
    return coords_all, w0, w1

def setUpModule():
    global mol, mf, mf2
    mol = gto.Mole()
    mol.verbose = 5
    mol.output = '/dev/null'
    mol.atom.extend([
        ["O" , (0. , 0.     , 0.)],
        [1   , (0. , -0.757 , 0.587)],
        [1   , (0. , 0.757  , 0.587)] ])
    mol.basis = '6-31g'
    mol.build()
    mf = dft.RKS(mol)
    mf.conv_tol = 1e-14

    mf2 = dft.RKS(mol)
    mf2.grids.becke_scheme = gen_grid.becke_lko
    mf2.conv_tol = 1e-14
    mf2.kernel()

def tearDownModule():
    global mol, mf, mf2
    mol.stdout.close()
    del mol, mf, mf2

class KnownValues(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_grids = dft.radi.ATOM_SPECIFIC_TREUTLER_GRIDS
        dft.radi.ATOM_SPECIFIC_TREUTLER_GRIDS = False
        mf.kernel()

    @classmethod
    def tearDownClass(cls):
        dft.radi.ATOM_SPECIFIC_TREUTLER_GRIDS = cls.original_grids

    def test_finite_diff_rks_grad(self):
#[[ -4.20040265e-16  -6.59462771e-16   2.10150467e-02]
# [  1.42178271e-16   2.81979579e-02  -1.05137653e-02]
# [  6.34069238e-17  -2.81979579e-02  -1.05137653e-02]]
        g = mf.nuc_grad_method().kernel()
        self.assertAlmostEqual(lib.fp(g), -0.049887866191414401, 5)

# O     0.0000000000    -0.0000000000     0.0210225191
# H     0.0000000000     0.0281984036    -0.0105112595
# H    -0.0000000000    -0.0281984036    -0.0105112595
        g = mf.nuc_grad_method().set(grid_response=True).kernel()
        self.assertAlmostEqual(lib.fp(g), -0.049891265876709084, 5)

        mol1 = mol.copy()
        mf_scanner = mf.as_scanner()
        e1 = mf_scanner(mol1.set_geom_('O  0. 0. 0.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))
        e2 = mf_scanner(mol1.set_geom_('O  0. 0. -.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))
        self.assertAlmostEqual(g[0,2], (e1-e2)/2e-4*lib.param.BOHR, 5)

    @unittest.skipIf(dftd3 is None, "requires the dftd3 library")
    def test_finite_diff_rks_d3_grad(self):
        mol1 = mol.copy()
        mf = dft.RKS(mol, xc='b3lyp')
        mf.conv_tol = 1e-14
        mf.kernel()
        g = mf.nuc_grad_method().set(grid_response=True).kernel()

        mf_scanner = mf.as_scanner()
        e1 = mf_scanner(mol1.set_geom_('O  0. 0. 0.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))
        e2 = mf_scanner(mol1.set_geom_('O  0. 0. -.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))
        self.assertAlmostEqual(g[0,2], (e1-e2)/2e-4*lib.param.BOHR, 5)

    @unittest.skipIf(dftd4 is None, "requires the dftd4 library")
    def test_finite_diff_rks_d4_grad(self):
        mol1 = mol.copy()
        mf = dft.RKS(mol, xc='b3lyp')
        mf.conv_tol = 1e-14
        mf.kernel()
        g = mf.nuc_grad_method().set(grid_response=True).kernel()

        mf_scanner = mf.as_scanner()
        e1 = mf_scanner(mol1.set_geom_('O  0. 0. 0.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))
        e2 = mf_scanner(mol1.set_geom_('O  0. 0. -.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))
        self.assertAlmostEqual(g[0,2], (e1-e2)/2e-4*lib.param.BOHR, 5)

    def test_finite_diff_rks_grad_lko(self):
        g = mf2.nuc_grad_method().set(grid_response=True).kernel()
        mol1 = mol.copy()
        mf_scanner = mf2.as_scanner()
        e1 = mf_scanner(mol1.set_geom_('O  0. 0. 0.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))
        e2 = mf_scanner(mol1.set_geom_('O  0. 0. -.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))
        self.assertAlmostEqual(g[0,2], (e1-e2)/2e-4*lib.param.BOHR, 6)

    def test_finite_diff_df_rks_grad(self):
        mf1 = mf.density_fit ().run ()
        g = mf1.nuc_grad_method ().set (grid_response=True).kernel ()
        self.assertAlmostEqual(lib.fp(g), -0.04990623577718451, 5)

        mol1 = mol.copy()
        mf_scanner = mf1.as_scanner()
        e1 = mf_scanner(mol1.set_geom_('O  0. 0. 0.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))
        e2 = mf_scanner(mol1.set_geom_('O  0. 0. -.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))
        self.assertAlmostEqual(g[0,2], (e1-e2)/2e-4*lib.param.BOHR, 5)

    @unittest.skipIf(dftd3 is None, "requires the dftd3 library")
    def test_finite_diff_df_rks_d3_grad(self):
        mf1 = dft.RKS(mol, xc='b3lyp').density_fit ()
        mf1.disp = 'd3bj'
        mf1.kernel()
        g = mf1.nuc_grad_method ().set (grid_response=True).kernel ()

        mol1 = mol.copy()
        mf_scanner = mf1.as_scanner()
        e1 = mf_scanner(mol1.set_geom_('O  0. 0. 0.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))
        e2 = mf_scanner(mol1.set_geom_('O  0. 0. -.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))
        self.assertAlmostEqual(g[0,2], (e1-e2)/2e-4*lib.param.BOHR, 5)

    @unittest.skipIf(dftd3 is None, "requires the dftd3 library")
    def test_consistency_df_rks_d3_grad(self):
        mf1 = dft.RKS(mol, xc='b3lyp').density_fit ()
        mf1.disp = 'd3bj'
        mf1.kernel()
        g1 = mf1.nuc_grad_method ().set (grid_response=True).kernel ()

        mf2 = dft.RKS(mol, xc='b3lyp-d3bj').density_fit ()
        mf2.kernel()
        g2 = mf2.nuc_grad_method ().set (grid_response=True).kernel ()
        self.assertAlmostEqual(lib.fp(g1), lib.fp(g2), 5)

    @unittest.skipIf(dftd4 is None, "requires the dftd4 library")
    def test_finite_diff_df_rks_d4_grad(self):
        mf1 = dft.RKS(mol, xc='b3lyp').density_fit ()
        mf1.disp = 'd4'
        mf1.kernel()
        g = mf1.nuc_grad_method ().set (grid_response=True).kernel ()

        mol1 = mol.copy()
        mf_scanner = mf1.as_scanner()
        e1 = mf_scanner(mol1.set_geom_('O  0. 0. 0.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))
        e2 = mf_scanner(mol1.set_geom_('O  0. 0. -.0001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))
        self.assertAlmostEqual(g[0,2], (e1-e2)/2e-4*lib.param.BOHR, 5)

    def test_rks_grad_lda(self):
        mol_hf = gto.Mole()
        mol_hf.atom = [
            ['H' , (0. , 0. , 1.804)],
            ['F' , (0. , 0. , 0.   )], ]
        mol_hf.unit = 'B'
        mol_hf.basis = '631g'
        mol_hf.build()

#[[ 0  0  -2.68934738e-03]
# [ 0  0   2.69333577e-03]]
        mf = dft.RKS(mol_hf).run(conv_tol=1e-14)
        self.assertAlmostEqual(lib.fp(mf.Gradients().kernel()), 0.0018831588319051444, 6)

#[[ 0  0  -2.68931547e-03]
# [ 0  0   2.68911282e-03]]
        mf.grids.prune = None
        mf.grids.level = 6
        mf.run(conv_tol=1e-14)
        self.assertAlmostEqual(lib.fp(mf.Gradients().kernel()), 0.0018819497229394144, 6)

    def test_finite_diff_rks_grad_gga(self):
#[[ -3.59411142e-16  -2.68753987e-16   1.21557501e-02]
# [  4.04977877e-17   2.11112794e-02  -6.08181640e-03]
# [  1.52600378e-16  -2.11112794e-02  -6.08181640e-03]]
        mf = mol.RKS().run(xc='b3lypg', conv_tol=1e-12)
        g = mf.nuc_grad_method().set().kernel()
        self.assertAlmostEqual(lib.fp(g), -0.035613964330885352, 5)

#[[ -8.20194970e-16  -2.04319288e-15   2.44405835e-02]
# [  4.36709255e-18   2.73690416e-02  -1.22232039e-02]
# [  3.44483899e-17  -2.73690416e-02  -1.22232039e-02]]
        mf = mol.RKS().run(xc='b88,p86', conv_tol=1e-12)
        g = mf.nuc_grad_method().kernel()
        self.assertAlmostEqual(lib.fp(g), -0.050382923259300716, 5)

        g = mf.nuc_grad_method().set(grid_response=True).kernel()
        self.assertAlmostEqual(lib.fp(g), -0.05036316927480719, 5)

        mol1 = mol.copy()
        mf_scanner = mf.as_scanner()
        e1 = mf_scanner(mol1.set_geom_('O  0. 0. 0.001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))
        e2 = mf_scanner(mol1.set_geom_('O  0. 0. -.001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))
        self.assertAlmostEqual(g[0,2], (e1-e2)/2e-3*lib.param.BOHR, 5)

    def test_finite_diff_rks_grad_nlc(self):
#[[ 2.91036539e-16  1.22693574e-15  2.45978284e-02]
# [ 2.83888198e-17  2.66388957e-02 -1.23039325e-02]
# [ 1.17327811e-16 -2.66388957e-02 -1.23039325e-02]]
        mf = mol.RKS()
        mf.set(xc='VV10', nlc='VV10', conv_tol=1e-12)
        mf.nlcgrids.level = 1
        mf.kernel()
        g = mf.nuc_grad_method().set().kernel()
        self.assertAlmostEqual(lib.fp(g), -0.049431714073528615, 5)

        mf.nlcgrids.level = 0
        mf.kernel()
        g = mf.nuc_grad_method().set(grid_response=True).kernel()

        mol1 = mol.copy()
        mf_scanner = mf.as_scanner()
        e1 = mf_scanner(mol1.set_geom_('O  0. 0. 0.001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))
        e2 = mf_scanner(mol1.set_geom_('O  0. 0. -.001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))
        self.assertAlmostEqual(g[0,2], (e1-e2)/2e-3*lib.param.BOHR, 5)

        mf.set(xc='wb97m-v', nlc='', conv_tol=1e-12)
        mf.kernel()
        g = mf.nuc_grad_method().set().kernel()
        self.assertAlmostEqual(lib.fp(g), -0.032453247110454116, 5)

        mf.set(xc='wb97m-v', nlc=False, conv_tol=1e-12)
        mf.kernel()
        g = mf.nuc_grad_method().set().kernel()
        self.assertAlmostEqual(lib.fp(g), -0.03202508099735074, 5)

    def test_scaled_nlc(self):
        # The factor of a scaled VV10 term (0.5*wb97x-v): the VV10 terms against
        # those of wb97x-v at the same density and grids, and the gradient with
        # the grid response against differences of the energy, for RKS and UKS
        mf = mol.RKS(xc='wb97x-v')
        mf.nlcgrids.level = 0
        mf.kernel()
        dm = mf.make_rdm1()
        def terms(xc):
            args = mf._numint, mol, mf.nlcgrids, xc, dm
            res = [rks.get_nlc_vxc(*args)[1], rks.get_nlc_vxc_dm(*args, mf.mo_coeff, mf.mo_occ),
                   *rks.get_nlc_vxc_full_response(*args)]
            with lib.temporary_env(numint, SWITCH_SIZE=0):  # the fused kernels
                return res + [rks.get_nlc_vxc(*args)[1]]
        for x, y in zip(terms('0.5*wb97x-v'), terms('wb97x-v')):
            self.assertTrue(abs(y).max() > 1e-5)
            self.assertAlmostEqual(abs(x - .5*y).max(), 0, 14)

        for charge in (0, 1):
            mol1 = mol.copy()
            mol1.build(False, False, charge=charge, spin=charge)
            mf = mol1.KS(xc='0.5*wb97x-v').set(conv_tol=1e-12)
            mf.nlcgrids.level = 0
            mf.kernel()
            g = mf.nuc_grad_method().set(grid_response=True).kernel()
            mf_scanner = mf.as_scanner()
            e1 = mf_scanner(mol1.set_geom_('O  0. 0. 0.001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))
            e2 = mf_scanner(mol1.set_geom_('O  0. 0. -.001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))
            self.assertAlmostEqual(g[0,2], (e1-e2)/2e-3*lib.param.BOHR, 5)

    def test_finite_diff_rks_grad_mgga(self):
        mf = mol.RKS().run(xc='m06l', conv_tol=1e-12)
        g = mf.nuc_grad_method().set(grid_response=True).kernel()
        self.assertAlmostEqual(lib.fp(g), -0.02804214421452781, 6)

        mol1 = mol.copy()
        mf_scanner = mf.as_scanner()
        e1 = mf_scanner(mol1.set_geom_('O  0. 0. 0.001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))
        e2 = mf_scanner(mol1.set_geom_('O  0. 0. -.001; 1  0. -0.757 0.587; 1  0. 0.757 0.587'))
        self.assertAlmostEqual(g[0,2], (e1-e2)/2e-3*lib.param.BOHR, 5)

    def test_different_grids_for_grad(self):
        grids1 = dft.gen_grid.Grids(mol)
        grids1.level = 1
        g = mf.nuc_grad_method().set(grids=grids1).kernel()
        self.assertAlmostEqual(lib.fp(g), -0.049837230292484727, 6)

    def test_grid_response(self):
        mol1 = gto.Mole()
        mol1.verbose = 0
        mol1.atom = '''
            H   0.   0  -0.50001
            C   0.   1    .1
            O   0.   0   0.5
            F   1.   .3  0.5'''
        mol1.unit = 'B'
        mol1.build()
        grids1 = dft.gen_grid.Grids(mol1)
        c, w0b, w1b = grids_response(grids1)

        mol = gto.Mole()
        mol.verbose = 0
        mol.atom = '''
            H   0.   0  -0.5
            C   0.   1    .1
            O   0.   0   0.5
            F   1.   .3  0.5'''
        mol.unit = 'B'
        mol.build()
        grids = dft.gen_grid.Grids(mol)
        c, w0a, w1a = grids_response(grids)
        self.assertAlmostEqual(lib.fp(w1a.transpose(0,2,1)), -13.101186585274547, 10)

        mol0 = gto.Mole()
        mol0.verbose = 0
        mol0.atom = '''
            H   0.   0  -0.49999
            C   0.   1    .1
            O   0.   0   0.5
            F   1.   .3  0.5'''
        mol0.unit = 'B'
        mol0.build()
        grids0 = dft.gen_grid.Grids(mol0)
        c, w0a      = grids_response(grids0)[:2]
        dw = (w0a-w0b) / .00002
        self.assertTrue(abs(dw-w1a[0,:,2]).max() < 1e-5)
        # the same for the LKO partition, with atoms further apart (f(R) of LKO and R
        # differ more there), of the reference and of VXCgen_grid_lko_deriv
        for g in (grids0, grids1):
            g.becke_scheme = gen_grid.becke_lko
        w0b = grids_response(grids1, lko=True)[1]
        w0c = grids_response(grids0, lko=True)[1]
        mol2 = mol.copy()
        grids2 = dft.gen_grid.Grids(mol2)
        grids2.becke_scheme = gen_grid.becke_lko
        c2, w0l, w1l = grids_response(grids2, lko=True)
        dw = (w0c-w0b) / .00002
        self.assertTrue(abs(dw-w1l[0,:,2]).max() < 1e-5)
        atm_idx2 = numpy.concatenate([numpy.full(grids2.gen_atomic_grids(
            mol2, grids2.atom_grid, grids2.radi_method, grids2.level, grids2.prune)[
            mol2.atom_symbol(ia)][1].size, ia, dtype=numpy.int32) for ia in range(mol2.natm)])
        w1c = rks.get_dw_partition_sorted(mol2, atm_idx2, c2, w0l, grids2.radii_adjust, grids2.atomic_radii)
        self.assertAlmostEqual(abs(w1c.transpose(1,2,0) - w1l).max(), 0, 9)
        for g in (grids0, grids1):
            g.becke_scheme = gen_grid.original_becke

        coords = []
        w0 = []
        w1 = []
        atm_idx = []
        ia = 0
        for c_a, w0_a, w1_a in rks.grids_response_cc(grids):
            coords.append(c_a)
            w0.append(w0_a)
            w1.append(w1_a)
            atm_idx.append(ia * numpy.ones(w0_a.size, dtype=numpy.int32))
            ia += 1
        coords = numpy.vstack(coords)
        w0 = numpy.hstack(w0)
        w1 = numpy.concatenate(w1, axis=2)
        atm_idx = numpy.concatenate(atm_idx)
        self.assertAlmostEqual(lib.fp(w1), -13.101186585274547, 10)
        # The explicit partition cutoff differs slightly from the epsilon reference.
        self.assertAlmostEqual(abs(w1-w1a.transpose(0,2,1)).max(), 0, 11)

        grids.becke_scheme = gen_grid.becke_lko
        grids.build()
        c, w0a, w1a = grids_response(grids, lko=True)
        coords = []
        w0 = []
        w1 = []
        for c_a, w0_a, w1_a in rks.grids_response_cc(grids):
            coords.append(c_a)
            w0.append(w0_a)
            w1.append(w1_a)
        coords = numpy.vstack(coords)
        w0 = numpy.hstack(w0)
        w1 = numpy.concatenate(w1, axis=2)
        self.assertAlmostEqual(lib.finger(w1-w1a.transpose(0,2,1)), 0, 9)

        w1b = rks.get_dw_partition_sorted(mol, atm_idx, coords, w0,
                                          grids.radii_adjust, grids.atomic_radii)
        self.assertAlmostEqual(lib.fp(w1), lib.fp(w1b.transpose(1, 0, 2)), 9)

        grids.becke_scheme = gen_grid.original_becke
        grids.build()
        grids.radii_adjust = radi.becke_atomic_radii_adjust
        coords = []
        w0 = []
        w1 = []
        for c_a, w0_a, w1_a in rks.grids_response_cc(grids):
            coords.append(c_a)
            w0.append(w0_a)
            w1.append(w1_a)
        coords = numpy.vstack(coords)
        w0 = numpy.hstack(w0)
        w1 = numpy.concatenate(w1, axis=2)
        self.assertAlmostEqual(lib.fp(w1), -163.85086096365865, 9)

    def test_grid_response_stratmann(self):
        mol0 = gto.M(
            atom = '''
            H   0.   0  -0.49999
            C   0.   1    .1
            O   0.   0   0.5
            F   1.   .3  0.5''',
            unit = 'B',
            basis = "6-31g**"
        )
        grids0 = dft.gen_grid.Grids(mol0)
        grids0.becke_scheme = gen_grid.stratmann

        coords = []
        w0 = []
        w1 = []
        for c_a, w0_a, w1_a in rks.grids_response_cc(grids0):
            coords.append(c_a)
            w0.append(w0_a)
            w1.append(w1_a)
        coords = numpy.vstack(coords)
        w0 = numpy.hstack(w0)
        w1 = numpy.concatenate(w1, axis=2)

        n_grid = w0.shape[0]
        numerical_dwdA = numpy.empty([mol0.natm, 3, n_grid])

        def get_w(mol):
            grids = dft.gen_grid.Grids(mol)
            grids.becke_scheme = gen_grid.stratmann
            w0 = []
            for c_a, w0_a in rks.grids_noresponse_cc(grids):
                w0.append(w0_a)
            w0 = numpy.hstack(w0)
            return w0

        dx = 5e-6
        mol_copy = mol0.copy()
        for i_atom in range(mol0.natm):
            for i_xyz in range(3):
                xyz_p = mol0.atom_coords()
                xyz_p[i_atom, i_xyz] += dx
                mol_copy.set_geom_(xyz_p, unit='Bohr')
                mol_copy.build()
                w_p = get_w(mol_copy)

                xyz_m = mol0.atom_coords()
                xyz_m[i_atom, i_xyz] -= dx
                mol_copy.set_geom_(xyz_m, unit='Bohr')
                mol_copy.build()
                w_m = get_w(mol_copy)

                numerical_dwdA[i_atom, i_xyz] = (w_p - w_m) / (2 * dx)
        assert numpy.max(numpy.abs(w1 - numerical_dwdA)) < 5e-7

        ### Test grids_response_cc() above, integrated test below

        mol = gto.M(
            atom = '''
            Na 0 0 0
            F 1 0 0.1''',
            basis = "def2-svp",
            verbose = 0,
        )
        mf = mol.RKS(xc = "r2scan")
        mf.grids.atom_grid = (2,6)
        mf.grids.prune = None
        mf.grids.becke_scheme = gen_grid.stratmann
        mf.small_rho_cutoff = 1e-30
        mf.conv_tol = 1e-12
        mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        gobj.grid_response = True
        test_gradient = gobj.kernel()

        # ref_gradient = numpy.empty([mol.natm, 3])

        # def get_e(mol):
        #     mf = mol.RKS(xc = "r2scan")
        #     mf.grids.atom_grid = (2,6)
        #     mf.grids.prune = None
        #     mf.grids.becke_scheme = gen_grid.stratmann
        #     mf.small_rho_cutoff = 1e-30
        #     mf.conv_tol = 1e-12
        #     e = mf.kernel()
        #     assert mf.converged
        #     return e

        # dx = 4e-5
        # mol_copy = mol.copy()
        # for i_atom in range(mol.natm):
        #     for i_xyz in range(3):
        #         xyz_p = mol.atom_coords()
        #         xyz_p[i_atom, i_xyz] += dx
        #         mol_copy.set_geom_(xyz_p, unit='Bohr')
        #         mol_copy.build()
        #         e_p = get_e(mol_copy)

        #         xyz_m = mol.atom_coords()
        #         xyz_m[i_atom, i_xyz] -= dx
        #         mol_copy.set_geom_(xyz_m, unit='Bohr')
        #         mol_copy.build()
        #         e_m = get_e(mol_copy)

        #         ref_gradient[i_atom, i_xyz] = (e_p - e_m) / (2 * dx)
        # print(repr(ref_gradient))

        ref_gradient = numpy.array([
            [ 7.16039474e-01,  7.10542736e-10,  1.39348132e-01],
            [-7.16039471e-01,  1.42108547e-09, -1.39348131e-01],
        ])

        assert numpy.max(numpy.abs(test_gradient - ref_gradient)) < 1e-7

    def test_grid_response_no_radii_adjustment(self):
        mol0 = gto.M(
            atom = '''
            H   0.   0  -0.49999
            C   0.   1    .1
            O   0.   0   0.5
            F   1.   .3  0.5''',
            unit = 'B',
            basis = "6-31g**"
        )
        grids0 = dft.gen_grid.Grids(mol0)
        grids0.radii_adjust = None
        grids0.becke_scheme = gen_grid.stratmann

        coords = []
        w0 = []
        w1 = []
        for c_a, w0_a, w1_a in rks.grids_response_cc(grids0):
            coords.append(c_a)
            w0.append(w0_a)
            w1.append(w1_a)
        coords = numpy.vstack(coords)
        w0 = numpy.hstack(w0)
        w1 = numpy.concatenate(w1, axis=2)

        n_grid = w0.shape[0]
        numerical_dwdA = numpy.empty([mol0.natm, 3, n_grid])

        def get_w(mol):
            grids = dft.gen_grid.Grids(mol)
            grids.radii_adjust = None
            grids.becke_scheme = gen_grid.stratmann
            w0 = []
            for c_a, w0_a in rks.grids_noresponse_cc(grids):
                w0.append(w0_a)
            w0 = numpy.hstack(w0)
            return w0

        dx = 5e-6
        mol_copy = mol0.copy()
        for i_atom in range(mol0.natm):
            for i_xyz in range(3):
                xyz_p = mol0.atom_coords()
                xyz_p[i_atom, i_xyz] += dx
                mol_copy.set_geom_(xyz_p, unit='Bohr')
                mol_copy.build()
                w_p = get_w(mol_copy)

                xyz_m = mol0.atom_coords()
                xyz_m[i_atom, i_xyz] -= dx
                mol_copy.set_geom_(xyz_m, unit='Bohr')
                mol_copy.build()
                w_m = get_w(mol_copy)

                numerical_dwdA[i_atom, i_xyz] = (w_p - w_m) / (2 * dx)
        assert numpy.max(numpy.abs(w1 - numerical_dwdA)) < 5e-7

        ### Test grids_response_cc() above, integrated test below

        mol = gto.M(
            atom = '''
            Na 0 0 0
            F 1 0 0.1''',
            basis = "def2-svp",
            verbose = 0,
        )
        mf = mol.RKS(xc = "r2scan")
        mf.grids.atom_grid = (2,6)
        mf.grids.prune = None
        mf.grids.becke_scheme = gen_grid.stratmann
        mf.grids.radii_adjust = None
        mf.small_rho_cutoff = 1e-30
        mf.conv_tol = 1e-12
        mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        gobj.grid_response = True
        test_gradient = gobj.kernel()

        # ref_gradient = numpy.empty([mol.natm, 3])

        # def get_e(mol):
        #     mf = mol.RKS(xc = "r2scan")
        #     mf.grids.atom_grid = (2,6)
        #     mf.grids.prune = None
        #     mf.grids.becke_scheme = gen_grid.stratmann
        #     mf.grids.radii_adjust = None
        #     mf.small_rho_cutoff = 1e-30
        #     mf.conv_tol = 1e-12
        #     e = mf.kernel()
        #     assert mf.converged
        #     return e

        # dx = 4e-5
        # mol_copy = mol.copy()
        # for i_atom in range(mol.natm):
        #     for i_xyz in range(3):
        #         xyz_p = mol.atom_coords()
        #         xyz_p[i_atom, i_xyz] += dx
        #         mol_copy.set_geom_(xyz_p, unit='Bohr')
        #         mol_copy.build()
        #         e_p = get_e(mol_copy)

        #         xyz_m = mol.atom_coords()
        #         xyz_m[i_atom, i_xyz] -= dx
        #         mol_copy.set_geom_(xyz_m, unit='Bohr')
        #         mol_copy.build()
        #         e_m = get_e(mol_copy)

        #         ref_gradient[i_atom, i_xyz] = (e_p - e_m) / (2 * dx)
        # print(repr(ref_gradient))

        ref_gradient = numpy.array([
            [ 5.08364680e-01,  7.81597009e-09, -2.20383702e-01],
            [-5.08364678e-01,  0.00000000e+00,  2.20383701e-01],
        ])

        assert numpy.max(numpy.abs(test_gradient - ref_gradient)) < 1e-7

    def test_get_vxc(self):
        mol = gto.Mole()
        mol.verbose = 0
        mol.atom = [
            ['O' , (0. , 0.     , 0.)],
            [1   , (0. , -0.757 , 0.587)],
            [1   , (0. ,  0.757 , 0.587)] ]
        mol.basis = '631g'
        mol.build()
        mf = dft.RKS(mol)
        mf.conv_tol = 1e-12
        mf.grids.radii_adjust = radi.becke_atomic_radii_adjust
        mf.scf()
        g = rks.Gradients(mf)
        g.grid_response = True
        g0 = g.kernel()
        dm0 = mf.make_rdm1()

        mol0 = gto.Mole()
        mol0.verbose = 0
        mol0.atom = [
            ['O' , (0. , 0.     ,-0.00001)],
            [1   , (0. , -0.757 , 0.587)],
            [1   , (0. ,  0.757 , 0.587)] ]
        mol0.basis = '631g'
        mol0.build()
        mf0 = dft.RKS(mol0)
        mf0.grids.radii_adjust = radi.becke_atomic_radii_adjust
        mf0.conv_tol = 1e-12
        e0 = mf0.scf()

        denom = 1/.00002 * lib.param.BOHR
        mol1 = gto.Mole()
        mol1.verbose = 0
        mol1.atom = [
            ['O' , (0. , 0.     , 0.00001)],
            [1   , (0. , -0.757 , 0.587)],
            [1   , (0. ,  0.757 , 0.587)] ]
        mol1.basis = '631g'
        mol1.build()
        mf1 = dft.RKS(mol1)
        mf1.grids.radii_adjust = radi.becke_atomic_radii_adjust
        mf1.conv_tol = 1e-12
        e1 = mf1.scf()
        self.assertAlmostEqual((e1-e0)*denom, g0[0,2], 6)

        # grids response have non-negligible effects for small grids
        grids = dft.gen_grid.Grids(mol)
        grids.atom_grid = (20,86)
        grids.build(with_non0tab=False)
        grids0 = dft.gen_grid.Grids(mol0)
        grids0.atom_grid = (20,86)
        grids0.build(with_non0tab=False)
        grids1 = dft.gen_grid.Grids(mol1)
        grids1.atom_grid = (20,86)
        grids1.build(with_non0tab=False)
        xc = 'lda,'
        exc0 = dft.numint.nr_rks(mf0._numint, mol0, grids0, xc, dm0)[1]
        exc1 = dft.numint.nr_rks(mf1._numint, mol1, grids1, xc, dm0)[1]

        grids0_w = grids0.copy()
        grids0_w.weights = grids1.weights
        grids0_c = grids0.copy()
        grids0_c.coords = grids1.coords
        exc0_w = dft.numint.nr_rks(mf0._numint, mol0, grids0_w, xc, dm0)[1]
        exc0_c = dft.numint.nr_rks(mf1._numint, mol1, grids0_c, xc, dm0)[1]

        dexc_t = (exc1 - exc0) * denom
        dexc_c = (exc0_c - exc0) * denom
        dexc_w = (exc0_w - exc0) * denom
        self.assertAlmostEqual(dexc_t, dexc_c+dexc_w, 4)

        vxc = rks.get_vxc(mf._numint, mol, grids, xc, dm0)[1]
        ev1, vxc1 = rks.get_vxc_full_response(mf._numint, mol, grids, xc, dm0)
        p0, p1 = mol.aoslice_by_atom()[0][2:]
        exc1_approx = numpy.einsum('xij,ij->x', vxc[:,p0:p1], dm0[p0:p1])*2
        exc1_full = numpy.einsum('xij,ij->x', vxc1[:,p0:p1], dm0[p0:p1])*2 + ev1[0]
        self.assertAlmostEqual(dexc_t, exc1_approx[2], 3)
        self.assertAlmostEqual(dexc_t, exc1_full[2], 7)

        xc = 'pbe,'
        exc0 = dft.numint.nr_rks(mf0._numint, mol0, grids0, xc, dm0)[1]
        exc1 = dft.numint.nr_rks(mf1._numint, mol1, grids1, xc, dm0)[1]

        grids0_w = grids0.copy()
        grids0_w.weights = grids1.weights
        grids0_c = grids0.copy()
        grids0_c.coords = grids1.coords
        exc0_w = dft.numint.nr_rks(mf0._numint, mol0, grids0_w, xc, dm0)[1]
        exc0_c = dft.numint.nr_rks(mf1._numint, mol1, grids0_c, xc, dm0)[1]

        dexc_t = (exc1 - exc0) * denom
        dexc_c = (exc0_c - exc0) * denom
        dexc_w = (exc0_w - exc0) * denom
        self.assertAlmostEqual(dexc_t, dexc_c+dexc_w, 4)

        vxc = rks.get_vxc(mf._numint, mol, grids, xc, dm0)[1]
        ev1, vxc1 = rks.get_vxc_full_response(mf._numint, mol, grids, xc, dm0)
        p0, p1 = mol.aoslice_by_atom()[0][2:]
        exc1_approx = numpy.einsum('xij,ij->x', vxc[:,p0:p1], dm0[p0:p1])*2
        exc1_full = numpy.einsum('xij,ij->x', vxc1[:,p0:p1], dm0[p0:p1])*2 + ev1[0]
        self.assertAlmostEqual(dexc_t, exc1_approx[2], 2)
        self.assertAlmostEqual(dexc_t, exc1_full[2], 7)

        xc = 'pbe0'
        grids.radii_adjust = None
        grids0.radii_adjust = None
        grids1.radii_adjust = None
        exc0 = dft.numint.nr_rks(mf0._numint, mol0, grids0, xc, dm0)[1]
        exc1 = dft.numint.nr_rks(mf1._numint, mol1, grids1, xc, dm0)[1]

        grids0_w = grids0.copy()
        grids0_w.weights = grids1.weights
        grids0_c = grids0.copy()
        grids0_c.coords = grids1.coords
        exc0_w = dft.numint.nr_rks(mf0._numint, mol0, grids0_w, xc, dm0)[1]
        exc0_c = dft.numint.nr_rks(mf1._numint, mol1, grids0_c, xc, dm0)[1]

        dexc_t = (exc1 - exc0) * denom
        dexc_c = (exc0_c - exc0) * denom
        dexc_w = (exc0_w - exc0) * denom
        self.assertAlmostEqual(dexc_t, dexc_c+dexc_w, 4)

        vxc = rks.get_vxc(mf._numint, mol, grids, xc, dm0)[1]
        ev1, vxc1 = rks.get_vxc_full_response(mf._numint, mol, grids, xc, dm0)
        p0, p1 = mol.aoslice_by_atom()[0][2:]
        exc1_approx = numpy.einsum('xij,ij->x', vxc[:,p0:p1], dm0[p0:p1])*2
        exc1_full = numpy.einsum('xij,ij->x', vxc1[:,p0:p1], dm0[p0:p1])*2 + ev1[0]
        self.assertAlmostEqual(dexc_t, exc1_approx[2], 1)
        self.assertAlmostEqual(dexc_t, exc1_full[2], 7)

        xc = 'm06l,'
        exc0 = dft.numint.nr_rks(mf0._numint, mol0, grids0, xc, dm0)[1]
        exc1 = dft.numint.nr_rks(mf1._numint, mol1, grids1, xc, dm0)[1]

        grids0_w = grids0.copy()
        grids0_w.weights = grids1.weights
        grids0_c = grids0.copy()
        grids0_c.coords = grids1.coords
        exc0_w = dft.numint.nr_rks(mf0._numint, mol0, grids0_w, xc, dm0)[1]
        exc0_c = dft.numint.nr_rks(mf1._numint, mol1, grids0_c, xc, dm0)[1]

        dexc_t = (exc1 - exc0) * denom
        dexc_c = (exc0_c - exc0) * denom
        dexc_w = (exc0_w - exc0) * denom
        self.assertAlmostEqual(dexc_t, dexc_c+dexc_w, 4)

        vxc = rks.get_vxc(mf._numint, mol, grids, xc, dm0)[1]
        ev1, vxc1 = rks.get_vxc_full_response(mf._numint, mol, grids, xc, dm0)
        p0, p1 = mol.aoslice_by_atom()[0][2:]
        exc1_approx = numpy.einsum('xij,ij->x', vxc[:,p0:p1], dm0[p0:p1])*2
        exc1_full = numpy.einsum('xij,ij->x', vxc1[:,p0:p1], dm0[p0:p1])*2 + ev1[0]
        self.assertAlmostEqual(dexc_t, exc1_approx[2], 1)
        self.assertAlmostEqual(dexc_t, exc1_full[2], 7)

    def test_vxc_dm(self):
        # the XC and VV10 terms contracted with the density on the grid (get_vxc_dm,
        # get_nlc_vxc_dm) against their matrices contracted afterwards
        from pyscf.grad import rks as rks_grad
        mol1 = gto.M(atom='O 0 0 0.12; H 0 0.76 -0.47; H 0.1 -0.76 -0.47; N 2.5 0.3 0.1; '
                          'H 2.6 1.2 0.5; H 3.3 0.1 -0.5; H 2.4 -0.4 0.8', basis='def2-svp', verbose=0)
        for xc in ('lda,vwn', 'pbe', 'r2scan', 'wb97m-v'):
            mf1 = dft.RKS(mol1, xc=xc)
            mf1.nlcgrids.level = 0
            mf1.conv_tol = 1e-10
            mf1.kernel()
            ni = mf1._numint
            dm = mf1.make_rdm1()
            v = rks_grad.get_vxc(ni, mol1, mf1.grids, xc, dm)[1]
            g = rks_grad.get_vxc_dm(ni, mol1, mf1.grids, xc, mf1.mo_coeff, mf1.mo_occ)
            self.assertAlmostEqual(abs(g - numpy.einsum('xij,ij->xi', v, dm)).max(), 0, 12)
            if mf1.do_nlc():
                v = rks_grad.get_nlc_vxc(ni, mol1, mf1.nlcgrids, xc, dm)[1]
                g = rks_grad.get_nlc_vxc_dm(ni, mol1, mf1.nlcgrids, xc, dm, mf1.mo_coeff, mf1.mo_occ)
                self.assertAlmostEqual(abs(g - numpy.einsum('xij,ij->xi', v, dm)).max(), 0, 13)
            # the gradients: direct, density-fitted and RI-J + SGX-K take the same path
            for fit in (lambda m: m, lambda m: m.density_fit(), lambda m: m.RIJCOSX()):
                mf2 = dft.RKS(mol1, xc=xc)
                mf2.nlcgrids.level = 0
                mf2 = fit(mf2)
                mf2.conv_tol = 1e-10
                mf2.kernel()
                with lib.temporary_env(rks_grad, XC_DM=False):
                    g_ref = mf2.nuc_grad_method().kernel()
                taken = []
                get_vxc_de = rks_grad._get_vxc_de
                def spy(*args, **kwargs):
                    de = get_vxc_de(*args, **kwargs)
                    taken.append(de is not None)
                    return de
                with lib.temporary_env(rks_grad, _get_vxc_de=spy):
                    g1 = mf2.nuc_grad_method().kernel()
                self.assertEqual(taken, [True])
                self.assertAlmostEqual(abs(g1 - g_ref).max(), 0, 11)
        # not with the grid response, nor for a density without orbitals
        gobj = mf1.nuc_grad_method()
        dm = lib.tag_array(mf1.make_rdm1(), mo_coeff=mf1.mo_coeff, mo_occ=mf1.mo_occ)
        self.assertIsNotNone(rks_grad._get_vxc_de(gobj, mol1, dm))
        self.assertIsNone(rks_grad._get_vxc_de(gobj, mol1, mf1.make_rdm1() * 1.))
        gobj.grid_response = True
        self.assertIsNone(rks_grad._get_vxc_de(gobj, mol1, dm))
        with lib.temporary_env(rks_grad, XC_DM=False):
            g_ref = gobj.kernel()
        self.assertAlmostEqual(abs(gobj.kernel() - g_ref).max(), 0, 12)

    def test_range_separated(self):
        mf = dft.RKS(mol)
        mf.conv_tol = 1e-14
        mf.xc = 'wb97x'
        mf.kernel()
        self.assertAlmostEqual(mf.e_tot, -76.36324548001258, 8)

        g = mf.nuc_grad_method().kernel()
        self.assertAlmostEqual(lib.fp(g), -0.0270988199051937, 5)

        mol1 = gto.M(atom="H; H 1 1.", basis='ccpvdz', verbose=0)
        mf = dft.RKS(mol1)
        mf.xc = 'wb97x'
        mf.kernel()
        g = mf.nuc_grad_method().kernel()
        self.assertAlmostEqual(lib.fp(g), -0.17166479488374434, 5)

        smf = mf.as_scanner()
        mol1 = gto.M(atom="H; H 1 1.001", basis='ccpvdz')
        mol2 = gto.M(atom="H; H 1 0.999", basis='ccpvdz')
        dx = (mol1.atom_coord(1) - mol2.atom_coord(1))[0]
        e1 = smf(mol1)
        e2 = smf(mol2)
        self.assertAlmostEqual((e1-e2)/dx, g[1,0], 5)

    def test_rks_grid_no_response_one_atom(self):
        mol = gto.M(
            atom = "Na 10 100 1000",
            basis = "def2-svp",
            charge = 1,
            verbose = 0,
        )

        mf = dft.RKS(mol, xc = 'wB97M-V').density_fit(auxbasis = "def2-universal-jkfit")
        mf.grids.atom_grid = (2,6)
        mf.nlcgrids.atom_grid = (2,6)
        mf.conv_tol = 1e-12

        ref_gradient = numpy.zeros((1,3))

        mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        # gobj.grid_response = True
        test_gradient = gobj.kernel()

        assert numpy.abs(numpy.max(test_gradient - ref_gradient)) < 1e-9

    def test_rks_grid_response_one_atom(self):
        mol = gto.M(
            atom = "Na 10 100 1000",
            basis = "def2-svp",
            charge = 1,
            verbose = 0,
        )

        mf = dft.RKS(mol, xc = 'wB97M-V').density_fit(auxbasis = "def2-universal-jkfit")
        mf.grids.atom_grid = (2,6)
        mf.nlcgrids.atom_grid = (2,6)
        mf.conv_tol = 1e-12

        ref_gradient = numpy.zeros((1,3))

        mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        gobj.grid_response = True
        test_gradient = gobj.kernel()

        assert numpy.abs(numpy.max(test_gradient - ref_gradient)) < 1e-9


if __name__ == "__main__":
    print("Full Tests for RKS Gradients")
    unittest.main()
