#!/usr/bin/env python
# Copyright 2018-2026 The PySCF Developers. All Rights Reserved.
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

'''
Pseudo-spectral methods (COSX, PS, SN-K)
'''

import numpy
import contextlib
import weakref
import threading
from pyscf import lib
from pyscf import gto
from pyscf import scf
from pyscf import mcscf
from pyscf.scf import _vhf
from pyscf.lib import logger
from pyscf.sgx import sgx_jk
from pyscf.df import df_jk
from pyscf import __config__

def sgx_fit(mf, auxbasis=None, with_df=None, pjs=False):
    '''For the given SCF object, update the J, K matrix constructor with
    corresponding SGX or density fitting integrals.

    Args:
        mf : an SCF object

    Kwargs:
        auxbasis : str or basis dict
            Same format to the input attribute mol.basis.  If auxbasis is
            None, optimal auxiliary basis based on AO basis (if possible) or
            even-tempered Gaussian basis will be used.
        with_df : SGX
            Existing SGX object for the system.
        pjs : bool
            If True, the SGX object is set up to screen negligible integrals
            using the density matrix (i.e. P-junction screening), and density
            fitting is used for the J-matrix. If False, no P-junction
            screening is performed, and SGX is used for the J-matrix.
            Screening settings can also be adjusted after initialization.
            See dfj, optk, sgx_tol_energy, and sgx_tol_potential for details.

    Returns:
        An SCF object with a modified J, K matrix constructor which uses density
        fitting and seminumerical integrals to compute J and K

    Examples:

    >>> mol = gto.M(atom='H 0 0 0; F 0 0 1', basis='ccpvdz', verbose=0)
    >>> mf = sgx_fit(scf.RHF(mol))
    >>> mf.scf()
    -100.00978770917165

    >>> mol.symmetry = 1
    >>> mol.build(0, 0)
    >>> mf = sgx_fit(scf.UHF(mol))
    >>> mf.scf()
    -100.00978770951018
    '''
    from pyscf.df.addons import predefined_auxbasis
    assert (isinstance(mf, scf.hf.SCF))

    if with_df is None:
        mol = mf.mol
        if auxbasis is None:
            if isinstance(mf, scf.hf.KohnShamDFT):
                xc = mf.xc
            else:
                xc = 'HF'
            if xc == 'LDA,VWN':
                # This is likely the default xc setting of a KS instance.
                # Postpone the auxbasis assignment to with_df.build().
                auxbasis = None
            else:
                auxbasis = predefined_auxbasis(mol, mol.basis, xc)
        with_df = SGX(mol, auxbasis=auxbasis)
        with_df.max_memory = mf.max_memory
        with_df.stdout = mf.stdout
        with_df.verbose = mf.verbose

    if pjs:
        with_df.optk = True
        with_df.dfj = True
    else:
        with_df.optk = False
        with_df.dfj = False

    if isinstance(mf, _SGXHF):
        mf = mf.copy()
        mf.with_df = with_df
        return mf

    dfmf = _SGXHF(mf, with_df, auxbasis)
    return lib.set_class(dfmf, (_SGXHF, mf.__class__))


def rijcosx(mf, auxbasis='def2-universal-jfit', with_df=None):
    '''RI-J and seminumerical K set up as ORCA's RIJCOSX: J fitted in a Coulomb
    fitting basis (def2-universal-jfit, ORCA's def2/J, by default), K by SGX with
    P-junction screening on grid level 0 in the first cycles and 1 after the
    switch (ORCA's GRIDX1 and GRIDX2), and the energy of the converged density
    with K once more on level 2 (GRIDX3). The shell pairs of K are screened by
    batch (sgx_tol_pair 1e-9), which moves the energy by about that much.

    Examples:

    >>> mol = gto.M(atom='O 0 0 0; H 0 .757 .587; H 0 -.757 .587', basis='def2-tzvp')
    >>> mf = dft.RKS(mol, xc='b3lyp').RIJCOSX()
    >>> mf.kernel()
    '''
    mf = sgx_fit(mf, auxbasis=auxbasis, with_df=with_df, pjs=True)
    sgx = mf.with_df
    sgx.grids_level_i = 0
    sgx.grids_level_f = 1
    sgx.grids_level_energy = 2
    sgx.sgx_tol_pair = 1e-9
    return mf


def _exchange_energy(dm, vk):
    '''The energy of the exchange matrix vk (with its coefficients) of the density
    matrix dm: -1/4 tr(D K) for a total density, -1/2 sum_s tr(D_s K_s) for spin
    densities'''
    dm = numpy.asarray(dm)
    vk = numpy.asarray(vk)
    if dm.ndim == 2:
        return -.25 * numpy.einsum('ij,ji', dm, vk).real
    return -.5 * numpy.einsum('sij,sji', dm, vk).real


# A tag to label the derived SCF class
class _SGXHF:

    __name_mixin__ = 'SGX'

    _keys = {
        'auxbasis', 'with_df', 'rebuild_nsteps'
    }

    def __init__(self, mf, df=None, auxbasis=None):
        self.__dict__.update(mf.__dict__)
        self._eri = None
        self.auxbasis = auxbasis
        self.with_df = df

        # Set rebuild_nsteps to control how many direct SCF steps
        # are taken between resets of the SGX JK matrix. Default 5
        self.rebuild_nsteps = 5
        self._in_scf = False
        self._ctx_lock = None

    def undo_sgx(self):
        obj = lib.view(self, lib.drop_class(self.__class__, _SGXHF))
        del obj.auxbasis
        del obj.with_df
        del obj.rebuild_nsteps
        del obj._in_scf
        return obj

    def build(self, mol=None, **kwargs):
        self._nsteps_direct = 0
        self._in_scf = False
        self._sgx_ehist = []
        self.with_df.build(level=self.with_df.grids_level_i)
        return super().build(mol, **kwargs)

    def energy_tot(self, dm=None, h1e=None, vhf=None):
        e_tot = super().energy_tot(dm, h1e, vhf)
        # for the threshold of the pair screening of the next incremental build
        ehist = getattr(self, '_sgx_ehist', [])
        self._sgx_ehist = ehist[-1:] + [e_tot]
        return e_tot

    def _sgx_near_convergence(self):
        '''Whether the last change of the energy is under 1000 conv_tol'''
        ehist = getattr(self, '_sgx_ehist', [])
        return len(ehist) == 2 and abs(ehist[1] - ehist[0]) < 1e3 * self.conv_tol

    def reset(self, mol=None):
        self._nsteps_direct = 0
        self._in_scf = False
        self.with_df.reset(mol)
        return super().reset(mol)

    def pre_kernel(self, envs):
        if self.with_df.grids_level_i != self.with_df.grids_level_f:
            self._in_scf = True

    def get_jk_mixed_range(self, mol=None, dm=None, hermi=1, omega=None,
                           c_full=1, c_lr=0, with_j=True, j_total=False):
        '''(J, c_full K + c_lr K_LR) for the long-range K of omega: the J and the
        exchange of a range-separated hybrid, K from one evaluation of the
        seminumerical integrals with the mixed-range operator instead of one
        for each K. (None, None) where that is not available (SGX.mixed_range_ok).

        j_total: for the two spin densities of an unrestricted model, J is the
        one matrix of their sum where it is fitted (dfj), from the fit of one
        density instead of two; otherwise the two matrices as without it.'''
        if not (self.with_df and self.with_df.mixed_range_ok()):
            return None, None
        if (j_total and with_j and self.with_df.dfj
                and isinstance(dm, numpy.ndarray) and dm.ndim == 3 and len(dm) == 2):
            if mol is None: mol = self.mol
            vk = self.get_jk(mol, dm, hermi, False, True, omega, (c_full, c_lr))[1]
            vj = df_jk.get_j(self.with_df, dm[0] + dm[1], hermi, self.direct_scf_tol)
            return vj, vk
        return self.get_jk(mol, dm, hermi, with_j, True, omega, (c_full, c_lr))

    def get_jk(self, mol=None, dm=None, hermi=1, with_j=True, with_k=True,
               omega=None, mix=None):
        if dm is None: dm = self.make_rdm1()
        if mol is None: mol = self.mol
        with_df = self.with_df
        if not with_df:
            return super().get_jk(self, mol, dm, hermi, with_j, with_k, omega)
        # the optimizer of direct J: the full-range one for the mixed-range K
        omega_j = None if mix is not None else omega
        if (self._opt.get(omega_j) is None and
            self.with_df.direct_j and (not self.with_df.dfj)):
            with mol.with_range_coulomb(omega_j):
                self._opt[omega_j] = self.init_direct_scf(mol)
        vhfopt = self._opt.get(omega_j)

        if (
                self._in_scf
                and with_df.grids_level_f != with_df.grids_level_i
                and self._grids_reset
        ):
            # only reset if grids_level_f and grids_level_i differ
            logger.debug(self, 'Switching SGX grids')
            with_df.build(level=with_df.grids_level_f)
            self._nsteps_direct = 0
            self._in_scf = False

        # The pair screening (sgx_tol_pair) of an incremental build drops parts of the change of
        # K, which shift the energy at first order while the SCF's energy changes at second order
        # near convergence: its threshold is at most a hundredth of the last change of the energy,
        # so that it does not stall the convergence.
        with_df._pair_tol_now = None
        ehist = getattr(self, '_sgx_ehist', [])
        if (with_df.sgx_tol_pair is not None and with_df._full_dm is not None
                and len(ehist) == 2):
            with_df._pair_tol_now = min(with_df.sgx_tol_pair, .01 * abs(ehist[1] - ehist[0]))
        try:
            vj, vk = with_df.get_jk(dm, hermi, vhfopt, with_j, with_k,
                                    self.direct_scf_tol, omega, mix)
        finally:
            with_df._pair_tol_now = None
        # a mixed-range build stands for the two calls (J and K, then the long-range K) it
        # replaces, so that the full rebuilds come in the same cycles
        for step in range(1 if mix is None else 2):
            self._nsteps_direct += 1
            if self.rebuild_nsteps > 0 and self._nsteps_direct >= self.rebuild_nsteps:
                self._nsteps_direct = 0

        return vj, vk

    # whether the last get_veff was a full build (not an incremental one on the last potential):
    # for scf.two_level, which then has no need to build the potential of that density again
    _veff_full_build = None

    def get_veff(self, mol=None, dm=None, dm_last=None, vhf_last=None, hermi=1):
        with self.with_full_dm(dm, dm_last) as will_reset:
            if will_reset:
                dm_last = None
                vhf_last = None
            veff = super().get_veff(
                mol=mol, dm=dm, dm_last=dm_last, vhf_last=vhf_last, hermi=hermi
            )
            self._veff_full_build = bool(will_reset)
        return veff

    @contextlib.contextmanager
    def with_full_dm(self, dm, dm_last):
        '''
        This context manager yields whether the density matrix should
        be reset, and it also saves the full density matrix dm
        to the SGX object so it can be used for energy screening
        if needed.
        '''
        haslock = self._ctx_lock
        sgx = self.with_df
        if haslock is None:
            self._ctx_lock = threading.RLock()

        with self._ctx_lock:
            try:
                will_reset = False
                self._grids_reset = False
                if dm_last is not None and dm_last is dm:
                    # no change of the density: J and K are vhf_last's, whatever the state
                    # of the incremental builds (scf.two_level, a cheap model with the J
                    # and K of its model at a reference density)
                    pass
                elif (sgx.grids_level_f != sgx.grids_level_i and
                    self._in_scf and
                    dm_last is not None and numpy.linalg.norm(dm - dm_last) < sgx.grids_switch_thrd):
                    self._grids_reset = True
                    will_reset = True
                elif self._nsteps_direct == 0:
                    will_reset = True
                elif sgx.sgx_tol_pair is not None and self._sgx_near_convergence():
                    # The pair screening of an incremental build moves the energy by an
                    # amount that differs from build to build (n-C20H42/def2-TZVP wB97M-V:
                    # ~3e-8 Eh), so near convergence every build is a full one, whose
                    # screening error is the same each cycle.
                    will_reset = True
                if will_reset:
                    sgx._full_dm = None
                else:
                    sgx._full_dm = dm
                yield will_reset
            finally:
                sgx._full_dm = None
                if haslock is None:
                    self._ctx_lock = None

    def post_kernel(self, envs):
        self._in_scf = False
        self._sgx_last = (envs.get('dm'), envs.get('vhf'), envs.get('scf_conv'))

    def scf(self, dm0=None, **kwargs):
        self._sgx_last = None
        e_tot = super().scf(dm0, **kwargs)
        level = self.with_df.grids_level_energy
        if level is not None and self._sgx_last is not None and self._sgx_last[0] is not None:
            e_tot = self.e_tot = self._sgx_energy_on_grid(level, *self._sgx_last[:2])
        self._sgx_last = None
        return e_tot

    kernel = lib.alias(scf, alias_name='kernel')

    def _sgx_exchange(self, dm):
        '''The exchange matrix of the model as it enters the energy, on the current
        SGX grid: K for Hartree-Fock, and for a Kohn-Sham functional its full-,
        long- or short-range K with their coefficients (as get_veff combines
        them); None without exact exchange.'''
        mol = self.mol
        if not isinstance(self, scf.hf.KohnShamDFT):
            return self.get_k(mol, dm, 1)
        ni = self._numint
        if not ni.libxc.is_hybrid_xc(self.xc):
            return None
        omega, alpha, hyb = ni.rsh_and_hybrid_coeff(self.xc, spin=mol.spin)
        if omega == 0:
            vk = self.get_k(mol, dm, 1) * hyb
        elif alpha == 0:  # LR=0, only SR exchange
            vk = self.get_k(mol, dm, 1, omega=-omega) * hyb
        elif hyb == 0:  # SR=0, only LR exchange
            vk = self.get_k(mol, dm, 1, omega=omega) * alpha
        else:  # SR and LR exchange with different ratios
            vk = self.get_jk_mixed_range(mol, dm, 1, omega, hyb, alpha - hyb, with_j=False)[1]
            if vk is None:
                vk = self.get_k(mol, dm, 1) * hyb
                vk += self.get_k(mol, dm, 1, omega=omega) * (alpha - hyb)
        return vk

    # The energy on the larger grid (grids_level_energy) from the exchange alone
    # where only it depends on the SGX grid; False: from a whole get_veff
    _energy_on_grid_k_only = True

    def _sgx_energy_on_grid(self, level, dm, vhf):
        '''The energy of dm with K on SGX grid level, J and XC as in the SCF.

        For a Kohn-Sham model whose J does not come from the SGX grid (dfj or
        direct_j), only the exchange is evaluated again: vhf, the potential of dm
        at the end of the SCF, carries the exchange matrix its energy was made
        with, and the new energy is the SCF's with that exchange energy
        replaced. XC, VV10 and J, which do not depend on the SGX grid, are not
        computed again. Otherwise the whole get_veff is.'''
        t0 = (logger.process_clock(), logger.perf_counter())
        with_df = self.with_df
        level_scf = with_df.grids_level_f
        e_scf = self.e_tot
        vk_scf = getattr(vhf, 'vk', None)
        k_only = (self._energy_on_grid_k_only and isinstance(self, scf.hf.KohnShamDFT)
                  and (with_df.dfj or with_df.direct_j))
        if k_only and vk_scf is None:
            # no exact exchange: nothing of this energy is on the SGX grid
            return e_scf
        # what follows (gradients, properties) keeps the SCF's grid and data, and those of
        # the range-separated copies
        keys = ('grids', '_opt', '_pjs_data', '_overlap_correction_matrix', '_sgx_block_cond')
        rsh = dict(with_df._rsh_df) if with_df._rsh_df else {}
        saved = [(obj, {k: getattr(obj, k) for k in keys}) for obj in [with_df] + list(rsh.values())]
        try:
            with_df.build(level=level)
            self._nsteps_direct = 0
            if k_only:
                vk = self._sgx_exchange(dm)
                e_tot = e_scf + _exchange_energy(dm, vk) - _exchange_energy(dm, vk_scf)
            else:
                vhf = self.get_veff(self.mol, dm)
                e_tot = self.energy_tot(dm, vhf=vhf)
            npoints = with_df.grids.weights.size
        finally:
            for obj, state in saved:
                for k, v in state.items():
                    setattr(obj, k, v)
            if with_df._rsh_df:
                for key in list(with_df._rsh_df):
                    if key not in rsh:
                        del with_df._rsh_df[key]
            self._nsteps_direct = 0
        logger.info(self, 'SGX energy on grid level %d (%d points): %.15g (on level %d: %.15g, '
                    'change %.3g)', level, npoints, e_tot, level_scf, e_scf, e_tot - e_scf)
        logger.timer(self, 'SGX energy on the larger grid', *t0)
        return e_tot

    def to_gpu(self):
        raise NotImplementedError

    def method_not_implemented(self, *args, **kwargs):
        raise NotImplementedError

    def nuc_grad_method(self):
        from pyscf.sgx.grad import rhf, uhf, rks, uks
        if self.istype('_Solvation'):
            raise NotImplementedError(
                'Gradients of solvent are not computed. '
                'Solvent must be applied after SGX, e.g.\n'
                'mf = sgx_fit(mol.RKS()).PCM()'
            )
        if isinstance(self, (scf.uhf.UHF, scf.rohf.ROHF)):
            if isinstance(self, scf.hf.KohnShamDFT):
                return uks.Gradients(self)
            else:
                return uhf.Gradients(self)
        elif isinstance(self, scf.rhf.RHF):
            if isinstance(self, scf.hf.KohnShamDFT):
                return rks.Gradients(self)
            else:
                return rhf.Gradients(self)
        else:
            raise NotImplementedError

    Gradients = nuc_grad_method

    Hessian = method_not_implemented
    NMR = method_not_implemented
    NSR = method_not_implemented
    Polarizability = method_not_implemented
    RotationalGTensor = method_not_implemented
    MP2 = method_not_implemented
    CISD = method_not_implemented
    CCSD = method_not_implemented
    CASCI = method_not_implemented
    CASSCF = method_not_implemented


scf.hf.SCF.COSX = sgx_fit
scf.hf.SCF.RIJCOSX = rijcosx
mcscf.casci.CASBase.COSX = sgx_fit


def _make_opt(mol, grad=False,
              direct_scf_tol=getattr(__config__, 'scf_hf_SCF_direct_scf_tol', 1e-13)):
    '''Optimizer to generate 3-center 2-electron integrals'''
    if grad:
        intor_name = 'int1e_grids_ip'
    else:
        intor_name = 'int1e_grids'
    vhfopt = _vhf._VHFOpt(mol, intor_name, 'SGXnr_ovlp_prescreen',
                          direct_scf_tol=direct_scf_tol)
    vhfopt.init_cvhf_direct(mol, 'int1e_ovlp', 'SGXnr_q_cond')
    return vhfopt


class SGX(lib.StreamObject):
    r'''
    Object to perform seminumerical evaluation of J/K matrix.

    Basic attributes:
        grids_thrd : float
            Remove grids with small weights using this threshold.
            Default is 1e-10.
        grids_level_i : int
            Initial grids level (coarse grid for early SCF iterations).
            Default is 2.
        grids_level_f : int
            Final grids level (dense grid for final SCF iterations).
            Default is 2.
        use_opt_grids : bool
            Use optimized grids for SGX based on ORCA. Default is True.
        fit_ovlp : bool
            Numerically fit overlap matrix to improve numerical precision.
            Default is True.
        grids_switch_thrd : float
            Threshold of density matrix convergence to switch from the coarse
            initial grid (grids_level_i) to the denser final grid
            (grids_level_f). Ignored if grids_level_i == grids_level_f.
            Default is 0.03.
        dfj : bool
            Compute J matrix using DF and K matrix using SGX, like in the
            RIJCOSX method in ORCA. Default is True.

    Optimized SGX-K Attributes:
        optk : bool
            Turn on optimization for evaluating the K-matrix with SGX.
            Only has an effect if dfj is True. Default is True.
        sgx_tol_energy : float or str
            DM screening error tolerance for the energy. "auto" means
            set automatically using direct_scf_tol. Default="auto".
        sgx_tol_potential : float or str
            DM screening error tolerance for the potential (K-matrix).
            "auto" means set to sqrt(sgx_tol_energy), or sqrt(direct_scf_tol)
            if sgx_tol_energy is None. Default="auto".
        bound_algo : str
            Bound algo determines how the three-center integral upper bounds
            are estimated. Default is "sample_pos".
        sgx_tol_pair : float or None
            If set, each shell pair is screened on each batch of grid
            points by itself: it is evaluated if the estimate of its
            share of the exchange energy (or of its change in an
            incremental build) exceeds sgx_tol_pair, or, if
            sgx_tol_potential is set, its share of the potential exceeds
            that. sgx_tol_energy and sgx_tol_potential otherwise split a
            total tolerance over all batches and shells, which the
            estimates (upper bounds) far exceed, so that few pairs are
            skipped. Requires bound_algo "sample_pos". Default None.

        grids_level_energy : int or None
            If set, the energy of the converged density is evaluated once
            more with K on the SGX grid of this level, which is larger than
            that of the SCF, without changing the orbitals (as ORCA's RIJCOSX
            recomputes the exchange energy on GRIDX3). The orbitals, and the
            gradients, stay those of the SCF grid. Default None.

    If (sgx_tol_energy, sgx_tol_potential) is
        (float/"auto", float/"auto"): Bound energy and potential error;
        (float/"auto", None): Bound energy error only;
        (None, float/"auto"): Bound potential error only;
        (None, None): Turn off DM screening (no energy or potential error).
    It is recommended to bound both energy and potential error
    for numerical stability.

    Attribute bound_algo can be
        "ovlp":
            Screen integrals based on overlap of
            orbital pairs. Overlap serves as a rough
            approximation of the maximum ESP integral.
        "sample":
            Provide an approximate but accurate
            upper bound for the ESP integrals by sampling
            _nquad points for each shell pair.
        "sample_pos":
            Same as sample, but the ESP
            bounds are position-dependent, which gives
            a slight speed increase for large systems
            and a significant speed increase for
            short-range hybrids.
    Default is "sample_pos" and is recommended for most cases.

    Debugging Attributes:
        debug : bool
            Whether to use debug mode. Default is False.
        blockdim : int
            Max block size for grids when debug=True. Default 1200.
        direct_j : bool
            Run the calculation with direct integral J-matrix. Default False.
        _symm_ovlp_fit: bool
            Default True. Perform a "symmetric" overlap fit when optk is True.
            When fit_ovlp=True, _symm_ovlp_fit=True is required for exact
            analytical gradients. Note that symmetric overlap fitting is not
            "exact" overlap fitting. It fits the overlap correctly to
            first order in the difference between the exact and numerical
            overlap matrix. This difference is quite small for any reasonable
            grid, so this approximation typically works well. Set to False
            (not typically recommended) to obtain "exact" overlap fitting
            and abandon exact analytical gradients.
    '''

    _keys = {
        'mol', 'grids_thrd', 'grids_level_i', 'grids_level_f',
        'grids_switch_thrd', 'dfj', 'direct_j', 'debug', 'grids',
        'blockdim', 'auxmol', 'sgx_tol_potential',
        'sgx_tol_energy', 'use_opt_grids', 'fit_ovlp', 'bound_algo',
        'sgx_tol_pair', 'grids_level_energy'
    }

    def __init__(self, mol, auxbasis=None):
        self.mol = mol
        self.stdout = mol.stdout
        self.verbose = mol.verbose
        self.max_memory = mol.max_memory

        # BASIC SGX SETTINGS
        self.grids_thrd = 1e-10
        self.grids_level_i = 2
        self.grids_level_f = 2
        self.use_opt_grids = True
        self.fit_ovlp = True
        self.grids_switch_thrd = 0.03
        self.dfj = True

        # OPTIMIZED SGX-K SETTINGS
        self.optk = True
        self.sgx_tol_energy = "auto"
        self.sgx_tol_potential = "auto"
        self.bound_algo = "sample_pos"
        self.sgx_tol_pair = None
        self.grids_level_energy = None

        # Do not set these. They are set by the SGX algorithm.
        self.grids = None
        self.auxmol = None

        # DEBUGGING SETTINGS
        self.debug = False
        self.blockdim = 1200
        self.direct_j = False
        self._symm_ovlp_fit = True

        # Private attributes. The user should not set these.
        self._auxbasis = auxbasis
        self._vjopt = None
        self._opt = None
        self._rsh_df = {}  # Range separated Coulomb DF objects
        self._overlap_correction_matrix = None
        self._sgx_block_cond = None
        self._full_dm = None
        self._pjs_data = None
        self._pair_tol_now = None

    @property
    def auxbasis(self):
        return self._auxbasis

    @auxbasis.setter
    def auxbasis(self, x):
        if self._auxbasis != x:
            self._auxbasis = x
            self.auxmol = None

    def dump_flags(self, verbose=None):
        log = logger.new_logger(self, verbose)
        log.info('******** %s ********', self.__class__)
        log.info('max_memory = %s', self.max_memory)
        log.info('grids_level_i = %s', self.grids_level_i)
        log.info('grids_level_f = %s', self.grids_level_f)
        log.info('grids_thrd = %s', self.grids_thrd)
        log.info('grids_switch_thrd = %s', self.grids_switch_thrd)
        if self.grids_level_energy is not None:
            log.info('grids_level_energy = %s', self.grids_level_energy)
        if self.sgx_tol_pair is not None:
            log.info('sgx_tol_pair = %s', self.sgx_tol_pair)
        log.info('dfj = %s', self.dfj)
        log.info('auxbasis = %s', self.auxbasis)
        return self

    # To mimic DF object, so that SGX can be used as in DF-SCF method by setting
    # mf.with_df = SGX(mol)
    @property
    def _cderi(self):
        return self.grids

    def build(self, level=None):
        self._overlap_correction_matrix = None
        self._sgx_block_cond = None
        if level is None:
            level = self.grids_level_f
        self.grids = sgx_jk.get_gridss(
            self.mol, level, self.grids_thrd, self.use_opt_grids
        )
        self._opt = _make_opt(self.mol)
        self._pjs_data = None

        # In the RSH-integral temporary treatment, the SGX objects in _rsh_df
        # take this grid (the same points for every operator).
        if self._rsh_df:
            for v in self._rsh_df.values():
                v._share_grid_of(self)
        return self

    def _share_grid_of(self, parent):
        '''Take parent's grid and its optimizer (the overlap's shell-pair
        bounds and int1e_grids' optimizer, used at omega = 0 only, so the same
        for every operator). The P-junction data are made again on that grid
        with this object's integral bounds, the grid's parts from parent's.'''
        self.grids = parent.grids
        self._opt = parent._opt
        self._pjs_data = None
        self._overlap_correction_matrix = None
        self._sgx_block_cond = None
        self._grids_parent = weakref.ref(parent)

    def _build_pjs(self, direct_scf_tol):
        assert self._opt is not None
        share = None
        ref = getattr(self, '_grids_parent', None)
        parent = ref() if ref is not None else None
        if parent is not None and parent.grids is self.grids:
            share = parent._pjs_data
        self._pjs_data = sgx_jk.SGXData(
            self.mol,
            self.grids,
            fit_ovlp=self.fit_ovlp,
            sym_ovlp=self._symm_ovlp_fit,
            max_memory=self.max_memory,
            direct_scf_tol=direct_scf_tol,
            vtol=self.sgx_tol_potential,
            etol=self.sgx_tol_energy,
            hermi=1,
            bound_algo=self.bound_algo,
            sgxopt=self._opt,
            pair_tol=self.sgx_tol_pair,
            share=share,
        )
        self._pjs_data.build()

    def kernel(self, *args, **kwargs):
        return self.build(*args, **kwargs)

    def reset(self, mol=None):
        '''Reset mol and clean up relevant attributes for scanner mode'''
        if mol is not None:
            self.mol = mol
        self.grids = None
        self.auxmol = None
        self._vjopt = None
        self._opt = None
        self._pjs_data = None
        self._rsh_df = {}
        self._overlap_correction_matrix = None
        self._sgx_block_cond = None
        return self

    def mixed_range_ok(self):
        '''Whether this object can build c_full K + c_lr K_LR, the exchange of a
        range-separated hybrid, from one evaluation of its integrals with the
        mixed-range operator (get_jk and get_k_mo with mix): the K-only path
        with J from elsewhere, and an integral library that has the operator.'''
        return bool(self.optk and (self.dfj or self.direct_j)
                    and sgx_jk.mixed_range_supported())

    @contextlib.contextmanager
    def _with_rsh_df(self, omega, mix=None):
        '''This object's copy for the range parameter omega, for the duration;
        with mix = (c_full, c_lr), its copy for the mixed-range operator
        c_full/r12 + c_lr erf(omega r12)/r12.'''
        # A temporary treatment for RSH integrals
        key = '%.6f' % omega
        if mix is not None:
            key += ' %.10f %.10f' % tuple(mix)
        if key in self._rsh_df:
            rsh_df = self._rsh_df[key]
        else:
            rsh_df = self.copy()
            rsh_df._rsh_df = None  # to avoid circular reference
            # Not all attributes need to be reset. Resetting _vjopt
            # because it is used by get_j method of regular DF object.
            rsh_df._vjopt = None
            # this grid, P-junction data of its own operator
            rsh_df._share_grid_of(self)
            self._rsh_df[key] = rsh_df
            logger.info(self, 'Create RSH-SGX object %s for omega=%s', rsh_df, omega)
        if rsh_df.grids is not self.grids:
            rsh_df._share_grid_of(self)

        # the build's state lives on this object, for the call: the full density of an
        # incremental build (for the energy screening) and the threshold of the pair screening
        rsh_df._full_dm = self._full_dm
        rsh_df._pair_tol_now = self._pair_tol_now
        env = rsh_df.mol._env
        coeffs = env[[sgx_jk.PTR_RANGE_COEFF_FULL, sgx_jk.PTR_RANGE_COEFF_LR]]
        try:
            with rsh_df.mol.with_range_coulomb(omega):
                if mix is not None:
                    env = rsh_df.mol._env
                    env[sgx_jk.PTR_RANGE_COEFF_FULL] = mix[0]
                    env[sgx_jk.PTR_RANGE_COEFF_LR] = mix[1]
                try:
                    yield rsh_df
                finally:
                    env = rsh_df.mol._env
                    env[[sgx_jk.PTR_RANGE_COEFF_FULL, sgx_jk.PTR_RANGE_COEFF_LR]] = coeffs
        finally:
            rsh_df._full_dm = None
            rsh_df._pair_tol_now = None

    def get_k_mo(self, a, mocc, mo_coeff,
                 direct_scf_tol=getattr(__config__, 'scf_hf_SCF_direct_scf_tol', 1e-13),
                 omega=None, mix=None):
        '''mo_coeff^T K mocc [nset,nmo,nocc] for the K of get_jk (hermi=1) of the
        symmetric density matrices a[x] mocc^T + mocc a[x]^T, a[nset,nao,nocc],
        made without the AO matrices of the densities or of K (sgx_jk.get_k_mo).
        None if K is not one that this path can make.'''
        if not self.optk:
            return None
        if mix is not None:
            # c_full K + c_lr K_LR from the mixed-range integrals
            if not self.mixed_range_ok():
                return None
            with self._with_rsh_df(omega, mix) as rsh_df:
                return rsh_df.get_k_mo(a, mocc, mo_coeff, direct_scf_tol)
        if omega is not None:
            with self._with_rsh_df(omega) as rsh_df:
                return rsh_df.get_k_mo(a, mocc, mo_coeff, direct_scf_tol)
        return sgx_jk.get_k_mo(self, a, mocc, mo_coeff, direct_scf_tol)

    def get_jk(self, dm, hermi=1, vhfopt=None, with_j=True, with_k=True,
               direct_scf_tol=getattr(__config__, 'scf_hf_SCF_direct_scf_tol', 1e-13),
               omega=None, mix=None):
        '''J and K. With mix = (c_full, c_lr) and omega: the full-range J, and
        c_full K + c_lr K_LR (the long-range K of omega) from one evaluation of
        the mixed-range integrals; needs mixed_range_ok().'''
        if mix is not None:
            assert self.mixed_range_ok()
            vj = vk = None
            if with_j:
                vj = self.get_jk(dm, hermi, vhfopt, True, False, direct_scf_tol)[0]
            if with_k:
                with self._with_rsh_df(omega, mix) as rsh_df:
                    vk = rsh_df.get_jk(dm, hermi, None, with_j=False, with_k=True,
                                       direct_scf_tol=direct_scf_tol)[1]
            return vj, vk
        if omega is not None:
            with self._with_rsh_df(omega) as rsh_df:
                return rsh_df.get_jk(dm, hermi, vhfopt, with_j=with_j, with_k=with_k,
                                     direct_scf_tol=direct_scf_tol)

        if with_j and (self.dfj or self.direct_j):
            if self.dfj:
                vj = df_jk.get_j(self, dm, hermi, direct_scf_tol)
            elif vhfopt is None:
                vj, _ = _vhf.direct(dm, self.mol._atm, self.mol._bas, self.mol._env,
                                    None, hermi, self.mol.cart, True, False)
            else:
                # the screening for J alone, as in SCF.get_jk
                with lib.temporary_env(vhfopt, prescreen='CVHFnrs8_vj_prescreen'):
                    vj, _ = _vhf.direct(dm, self.mol._atm, self.mol._bas, self.mol._env,
                                        vhfopt, hermi, self.mol.cart, True, False)
            if with_k:
                if self.optk:
                    vk = sgx_jk.get_k_only(self, dm, hermi, direct_scf_tol)
                else:
                    vk = sgx_jk.get_jk(self, dm, hermi, False, with_k, direct_scf_tol)[1]
            else:
                vk = None
        else:
            if (not with_j) and with_k and self.optk:
                vj = None
                vk = sgx_jk.get_k_only(self, dm, hermi, direct_scf_tol)
            else:
                vj, vk = sgx_jk.get_jk(self, dm, hermi, with_j, with_k, direct_scf_tol)
        return vj, vk

    to_gpu = lib.to_gpu
