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

'''
Two-level SCF: the SCF solution of a model from a few of its own Fock builds.

The Fock matrix of an expensive model (exact J and K, fine XC and VV10 grids)
and that of a cheap one of the same Hamiltonian (RI-J, seminumerical K, coarse
grids) differ by a matrix that changes little with the density: J and K are
linear in it, and the grid errors of the XC terms are smooth. With the
expensive potential V[D_ref] of a reference density, the SCF iterates on

    F[D] = h + V[D_ref] + (V_cheap[D] - V_cheap[D_ref])

whose builds are the cheap model's; its error is the difference of the two
models applied to D - D_ref, second order. The reference is the converged
density of the cheap model first, then that of each such iteration; every
reference costs one expensive build, which also gives the energy and the
orbital gradient of the expensive model there, the tests of its convergence.
The solution is the expensive model's own, to its convergence thresholds.

    >>> mf = dft.RKS(mol, xc='wb97m-v')
    >>> mf.two_level = True
    >>> mf.kernel()

Caffeine, wB97M-V/def2-TZVPD with XC grid (99,590) and VV10 grid (50,194): the
energy of the plain SCF to 1e-10 Eh with 2 Fock builds of the model instead of
15, 170 s against 451 s; for mf.RIJCOSX(), where only the grids of the cheap
model differ, 126 s against 176 s. The cheap model's grids are of levels 1 (XC)
and 0 (VV10): with level 0 for XC a third build is needed, with levels 2 and 1
the cheap SCF costs more (202 and 158 s).
'''

import numpy
from pyscf import lib
from pyscf.lib import logger
from pyscf.scf import hf, chkfile
from pyscf.scf import diis as scf_diis

# The micro cycles stop when the predicted energy changes by less than this
# fraction of conv_tol and the orbital gradient is below this fraction of
# conv_tol_grad. The reference build that follows tests conv_tol and
# conv_tol_grad themselves on the energy and the gradient of the model, and it
# finds the gradient the micro cycles predicted to a few percent: the margin
# here is for that, not for a tighter solution (.1 and .3 before: one to three
# more cheap builds per SCF for a gradient three times below the threshold).
MICRO_ETOL = 1.
MICRO_GTOL = .6
# The reference build passes on the energy by one of two tests: the energy of
# the model within conv_tol of the predicted one, which the micro cycles do
# not control (it depends on how far the cheap SCF ended from the model's
# solution: 1e-13 to 9e-10 Eh off at conv_tol 1e-9, a hundred times more in
# one SCF of a search than in the one before), or the second-order bound
# 2 |g|^2 / gap below conv_tol (SECOND_ORDER_TEST), which they do. Where a
# miss costs a J and K build of the model's own (a model with exact J and K:
# four to nine cheap builds at 16 to 57 atoms), and after any reference that
# missed, the micro cycles go on until that bound of their gradient is below
# this fraction of conv_tol, so that the reference passes by it. None: never
# asked for.
MICRO_E2TOL = .8
# A model that takes J and K from the cheap build of the density (_shares_jk)
# pays its XC and solvent terms for a miss (one and a half to two cheap
# builds at 16 to 57 atoms), where the bound cost one more cheap build in
# the SCFs that had not met it: its first micro cycles stop by the two
# thresholds alone where the prediction can be trusted with the energy test,
# its error taken as this fraction of what the micro cycles lowered the
# energy by being below conv_tol (the error was 2e-6 to 4e-4 of it in the
# SCFs of search steps of 16 to 57 atoms; 4e-3 in SCFs of a radical from
# scratch, whose micro cycles met the bound by the thresholds). 0: always
# trusted; numpy.inf: never, those micro cycles are asked for the bound like
# the others.
MICRO_PRED_REL = 5e-4
# The cheap model's potential of a reference density is the last one it built
# where that is known: the last micro build, and at the first reference the
# last build of the cheap SCF if that was a full one (an SGX model on its final
# grid). False: built again at every reference.
REUSE_BUILDS = True
# The DIIS of the first micro cycles starts from the last cycles of the cheap
# SCF, at most this many (and one less than diis_space; those an SGX model made
# on its final grid; held in at most SEED_MEMORY of max_memory): their Fock
# matrices with the same shift as the micro cycles'. 0: from the reference
# alone, at the second micro cycle.
SEED_DIIS = 8
SEED_MEMORY = .05
# A cheap model whose J is fitted takes the solvent's two terms (the potential
# of the density at the surface, the Fock term of the surface charges) from
# that fit as well, within the J build (solvent.pcm.fitted_surface_terms), in
# place of two passes over the surface integrals per build. The model's own
# term is exact; mf.two_level_solvent_fit = False keeps it for the cheap model.
# The model is also converged at a reference density where 2 |g|^2 / gap, a
# bound of the energy left in its orbital gradient g at second order (twice
# that of orbital-energy denominators no smaller than the gap), is below
# conv_tol. False: only by the energy predicted for that density.
SECOND_ORDER_TEST = True


def _energy_left(norm_gorb, mo_energy, mo_occ):
    '''2 |g|^2 / gap for the orbital gradient norm of get_grad (twice the Fock
    matrix elements for restricted orbitals: the bound is four times theirs),
    numpy.inf where the occupations leave no gap (open shells of ROHF,
    fractional occupations)'''
    mo_energy = numpy.asarray(mo_energy)
    mo_occ = numpy.asarray(mo_occ)
    if mo_energy.ndim == 1:
        mo_energy = mo_energy[None]
        mo_occ = mo_occ[None]
    gap = numpy.inf
    for e, occ in zip(mo_energy, mo_occ):
        filled = occ > 0
        empty = occ < occ.max()
        if filled.any() and empty.any():
            gap = min(gap, e[empty].min() - e[filled].max())
    if not 1e-3 < gap < numpy.inf:
        return numpy.inf
    return 2 * norm_gorb**2 / gap


def cheap_scf(mf):
    '''The cheap model of mf for the two-level SCF: a copy with the grids of
    levels two_level_grids_level and two_level_nlcgrids_level (where mf's are
    finer, see hf._pre_scf_grids) and, unless mf fits its integrals already,
    RI-J in two_level_auxbasis with seminumerical K (sgx.rijcosx, without its
    step on the larger grid). None if nothing of mf can be made cheaper this
    way: it is fitted already and has no finer grids, or is not a real
    restricted or unrestricted model.
    '''
    from pyscf.scf import ghf, dhf
    if isinstance(mf, (ghf.GHF, dhf.DHF)):
        return None
    mol = mf.mol
    cheap = mf.copy()
    cheap._eri = None
    cheap._opt = {None: None}
    cheap.diis = True
    cheap.diis_file = None
    cheap.chkfile = None
    cheap.callback = None
    cheap.scf_summary = {}
    cheap.conv_check = False
    cheap.two_level = False
    cheaper = False
    for key, level in (('grids', mf.two_level_grids_level),
                       ('nlcgrids', mf.two_level_nlcgrids_level)):
        grids = getattr(mf, key, None)
        if grids is None:
            continue
        g = hf._pre_scf_grids(grids, mol, level)
        setattr(cheap, key, g)
        if g.level != grids.level or g.atom_grid != grids.atom_grid:
            cheaper = True
    if getattr(cheap, 'with_df', None) is None:
        from pyscf.sgx import sgx
        auxbasis = mf.two_level_auxbasis
        if isinstance(auxbasis, str) and auxbasis.lower().replace('-', '_') == 'aug_etb':
            from pyscf.df import addons
            auxbasis = addons.aug_etb(mol)
        cheap = sgx.rijcosx(cheap, auxbasis=auxbasis)
        cheap.with_df.grids_level_energy = None
        cheaper = True
    if not cheaper:
        return None
    return cheap


def _fit_solvent(cheap, mf):
    '''Gives the cheap model made for mf the solvent's surface terms through
    its Coulomb fit (solvent.pcm.fitted_surface_terms), where it has such a
    fit and a solvent model with these terms; otherwise it keeps the solvent
    object of mf'''
    with_solvent = getattr(mf, 'with_solvent', None)
    if (with_solvent is None or getattr(cheap, 'with_solvent', None) is not with_solvent
            or getattr(cheap, 'with_df', None) is None):
        return cheap
    from pyscf.solvent import pcm
    fitted = pcm.fitted_surface_terms(with_solvent, cheap)
    if fitted is not None:
        cheap.with_solvent = fitted
    return cheap


def _veff(mf, mol, dm):
    '''The potential of dm from a full build of mf'''
    if hasattr(mf, '_nsteps_direct'):
        # an SGX object: no incremental state, the fixed pair threshold
        mf._nsteps_direct = 0
    return mf.get_veff(mol, dm)


def _veff_at_reference(cheap, mf, mol, dm, vref):
    '''The cheap model's potential of the reference density dm, where the
    potential of mf is vref. A cheap model that shares the density fitting
    or SGX object of mf (a model fitted already: only the grids differ) has
    the J and K of vref: get_veff's incremental build with no change of the
    density takes them from there and evaluates the XC terms only.'''
    with_df = getattr(mf, 'with_df', None)
    if (with_df is not None and getattr(cheap, 'with_df', None) is with_df
            and getattr(vref, 'vj', None) is not None
            and getattr(cheap, 'xc', None) == getattr(mf, 'xc', None)
            and cheap._eri is None and cheap.direct_scf):
        if hasattr(cheap, '_nsteps_direct'):
            cheap._nsteps_direct = 0
        return cheap.get_veff(mol, dm, dm_last=dm, vhf_last=vref)
    return _veff(cheap, mol, dm)


def _shares_jk(mf, cheap):
    '''Whether mf takes J and K from the cheap model's build of a density
    (_veff_at_cheap_build): it is fitted already, with the fitting or SGX
    object and the functional of the cheap model, which differs in its grids'''
    with_df = getattr(mf, 'with_df', None)
    return bool(REUSE_BUILDS and with_df is not None
                and getattr(cheap, 'with_df', None) is with_df
                and getattr(cheap, 'xc', None) == getattr(mf, 'xc', None)
                and mf._eri is None and mf.direct_scf)


def _veff_at_cheap_build(mf, cheap, mol, dm, vx):
    '''The potential of mf at the density dm, of which vx is the cheap model's
    potential from a full build (None: no such build is at hand). A model
    that shares its density fitting or SGX object with the cheap one (it is
    fitted already: only the grids differ) has the J and K of vx: get_veff
    with no change of the density takes them from there and evaluates the XC
    terms only; the solvent term as well where the two share the solvent
    object. Otherwise a full build.'''
    if not (vx is not None and getattr(vx, 'vj', None) is not None
            and _shares_jk(mf, cheap)):
        return _veff(mf, mol, dm)
    if hasattr(mf, '_nsteps_direct'):
        mf._nsteps_direct = 0
    with_solvent = getattr(mf, 'with_solvent', None)
    if (with_solvent is not None and getattr(cheap, 'with_solvent', None) is with_solvent
            and not with_solvent.frozen and getattr(vx, 'v_solvent', None) is not None):
        with lib.temporary_env(with_solvent, frozen=True, e=vx.e_solvent, v=vx.v_solvent):
            return mf.get_veff(mol, dm, dm_last=dm, vhf_last=vx)
    return mf.get_veff(mol, dm, dm_last=dm, vhf_last=vx)


def _tagged(v, like, vs_shift=None):
    '''The array v with the solvent terms of the potential like, which
    get_fock and energy_elec of a solvated model read from the potential;
    vs_shift is added to its solvent potential (the difference of the two
    models' solvent terms at the reference, where they differ)'''
    tags = {key: getattr(like, key) for key in ('e_solvent', 'v_solvent')
            if getattr(like, key, None) is not None}
    if vs_shift is not None and 'v_solvent' in tags:
        tags['v_solvent'] = tags['v_solvent'] + vs_shift
    if tags:
        return lib.tag_array(v, **tags)
    return v


class _CheapCycles:
    '''The last cycles of the cheap SCF, from its callback: the density and the
    potential of each (copies without what the SCF attaches to them but the
    solvent terms, see _tagged; nseed of them and the last one, in at most
    max_memory MB) and for an SGX model its grid level; of the last cycle also
    the density and the potential as built, and whether that was a full build
    on the final SGX grid.'''
    def __init__(self, cheap, nseed, max_memory):
        self.cheap = cheap
        self.nseed = nseed
        self.max_memory = max_memory
        self.cycles = []
        self.dm = self.vhf = None
        self.full = False
        self.callback = cheap.callback

    def _level(self):
        with_df = getattr(self.cheap, 'with_df', None)
        if getattr(with_df, 'grids_level_f', None) is None:
            return None
        return getattr(getattr(with_df, 'grids', None), 'level', None)

    def __call__(self, envs):
        dm, vhf = envs['dm'], envs['vhf']
        level = self._level()
        if self.nseed > 0 and not self.cycles:
            size = (numpy.size(dm) + numpy.size(vhf)
                    + numpy.size(getattr(vhf, 'v_solvent', None))) * 8e-6
            self.nseed = max(0, min(self.nseed, int(self.max_memory / max(size, 1e-9)) - 1))
        if self.nseed > 0:
            self.cycles.append((numpy.array(dm), _tagged(numpy.array(vhf), vhf), level))
            del self.cycles[:-self.nseed-1]
        self.dm, self.vhf = dm, vhf
        with_df = getattr(self.cheap, 'with_df', None)
        self.full = (bool(getattr(self.cheap, '_veff_full_build', None)) and level is not None
                     and level == with_df.grids_level_f)
        if callable(self.callback):
            self.callback(envs)

    def at_reference(self, dm):
        '''The potential the cheap SCF built for dm, the density it ended with,
        if that was a full build (else None), and the densities and potentials
        of the cycles before it that are of the same kind (for an SGX model: on
        the grid it has now)'''
        same = (self.dm is not None
                and abs(numpy.asarray(self.dm) - numpy.asarray(dm)).max() < 1e-10)
        vhf = self.vhf if same and self.full else None
        cycles = self.cycles[:-1] if same else self.cycles
        level = self._level()
        self.dm = self.vhf = self.cycles = None
        return vhf, [(d, v) for d, v, lev in cycles if lev == level]


def kernel(mf, conv_tol=1e-10, conv_tol_grad=None, dump_chk=True, dm0=None,
           callback=None, conv_check=True, **kwargs):
    '''The SCF of mf by the two-level scheme, with the arguments and the
    return values of hf.kernel: (converged, e_tot, mo_energy, mo_coeff, mo_occ).
    mf.cycles counts the Fock builds of mf itself.

    Converged when, at a reference density, the orbital gradient of mf is below
    conv_tol_grad and either the energy of mf is within conv_tol of the one
    predicted for that density from the previous reference (its energy there,
    the change of the cheap model's energy, and the first-order term of the
    difference of the two potentials), or the energy left in that gradient at
    second order is below conv_tol (_energy_left): the reference build gives
    the energy and the gradient of mf itself, so a density that fails the
    first test by its prediction alone needs no further build. With conv_check the orbitals returned are those of the
    last Fock matrix of mf, without DIIS; unlike hf.kernel, no further build
    follows them, and e_tot is the energy of the density that Fock matrix was
    built from.
    '''
    if mf.max_cycle <= 0:
        return hf.kernel(mf, conv_tol, conv_tol_grad, dump_chk, dm0, callback,
                         conv_check, **kwargs)
    cheap = mf.two_level_scf
    if cheap is None:
        cheap = cheap_scf(mf)
        if cheap is not None and mf.two_level_solvent_fit:
            _fit_solvent(cheap, mf)
    if cheap is None:
        logger.info(mf, 'two-level SCF: no cheaper model of this one, the plain SCF instead')
        return hf.kernel(mf, conv_tol, conv_tol_grad, dump_chk, dm0, callback,
                         conv_check, **kwargs)

    cput0 = (logger.process_clock(), logger.perf_counter())
    log = logger.new_logger(mf)
    if conv_tol_grad is None:
        conv_tol_grad = numpy.sqrt(conv_tol)
        log.info('Set gradient conv threshold to %g', conv_tol_grad)
    mol = mf.mol

    # the cheap model's solution
    # (a looser SCF of the cheap model saves nothing: its last cycles come back as micro
    # cycles, and SGX's incremental K builds stop 1000 conv_tol from convergence)
    cheap.conv_tol = conv_tol * mf.two_level_conv_factor
    cheap.conv_tol_grad = None
    # A model that is RIJCOSX already shares its SGX object with the cheap one,
    # whose energy on the larger SGX grid nothing uses (one more K build)
    with_df = getattr(cheap, 'with_df', None)
    level_energy = getattr(with_df, 'grids_level_energy', None)
    if level_energy is not None:
        with_df.grids_level_energy = None
    # its last cycles: the potential of its solution and the start of the micro cycles' DIIS
    recorded = None
    if REUSE_BUILDS or SEED_DIIS > 0:
        recorded = _CheapCycles(cheap, min(SEED_DIIS, mf.diis_space - 1),
                                SEED_MEMORY * mf.max_memory)
        cheap.callback = recorded
    try:
        cheap.kernel(dm0=dm0)
    finally:
        if level_energy is not None:
            with_df.grids_level_energy = level_energy
        if recorded is not None:
            cheap.callback = recorded.callback
    if not cheap.converged:
        log.warn('two-level SCF: the cheap model did not converge')
    dm = cheap.make_rdm1()
    mo_energy, mo_coeff, mo_occ = cheap.mo_energy, cheap.mo_coeff, cheap.mo_occ
    cput1 = log.timer('two-level SCF: the cheap model, %d cycles' % cheap.cycles, *cput0)

    s1e = mf.get_ovlp(mol)
    h1e = mf.get_hcore(mol)
    x_orth = mf.check_linear_dependency(s1e, log)
    if dump_chk and mf.chkfile:
        chkfile.save_mol(mol, mf.chkfile)
    mf.pre_kernel(locals())
    # An SGX model goes from its initial grid to the final one when the density
    # changes little, which the cheap model's thresholds do not guarantee:
    # from here every build is on the final grid (mf's own, where it shares
    # the SGX object).
    for obj in (cheap, mf):
        sgx = getattr(obj, 'with_df', None)
        level = getattr(sgx, 'grids_level_f', None)
        if level is not None and getattr(getattr(sgx, 'grids', None), 'level', level) != level:
            log.info('two-level SCF: SGX grid of level %d from here', level)
            sgx.build(level=level)
        if hasattr(obj, '_in_scf'):
            obj._in_scf = False
    # the cheap model's potential of dm where it is at hand, and the cycles before it
    vx_next, seeds = None, []
    if recorded is not None:
        vx_next, seeds = recorded.at_reference(dm)
        recorded = None
        if not REUSE_BUILDS:
            vx_next = None

    def gnorm(fock):
        return numpy.linalg.norm(mf.get_grad(mo_coeff, mo_occ, fock))

    scf_conv = False
    e_pred = None
    e_tot = 0
    ncheap = 0
    mf.cycles = 0
    for cycle in range(mf.max_cycle):
        # a reference: the potential, energy and orbital gradient of mf itself
        # (vx_next: the cheap model's build of this density, whose J and K a model
        # that is fitted already shares)
        vref = _veff_at_cheap_build(mf, cheap, mol, dm, vx_next)
        last_hf_e = e_tot
        e_tot = mf.energy_tot(dm, h1e, vref)
        fock = mf.get_fock(h1e, s1e, vref, dm)  # = h1e + vref, no DIIS
        norm_gorb = gnorm(fock)
        mf.cycles = cycle + 1
        e_left = _energy_left(norm_gorb, mo_energy, mo_occ) if SECOND_ORDER_TEST else numpy.inf
        if e_pred is None:
            log.info('reference %d  E= %.15g  |g|= %4.3g  (2 |g|^2/gap= %4.3g)',
                     cycle+1, e_tot, norm_gorb, e_left)
        else:
            log.info('reference %d  E= %.15g  E - predicted= %4.3g  |g|= %4.3g  '
                     '(2 |g|^2/gap= %4.3g, %d cheap builds)', cycle+1, e_tot, e_tot-e_pred,
                     norm_gorb, e_left, ncheap)
        if norm_gorb < conv_tol_grad and (
                e_left < conv_tol or (e_pred is not None and abs(e_tot-e_pred) < conv_tol)):
            scf_conv = True
        if dump_chk and mf.chkfile:
            mf.dump_chk(locals())
        if callable(callback):
            callback(locals())
        cput1 = log.timer('reference %d' % (cycle+1), *cput1)
        if scf_conv:
            break

        # micro cycles on h + V[D_ref] + (V_cheap[D] - V_cheap[D_ref])
        if vx_next is not None:
            vx = vx_next
        else:
            vx = _veff_at_reference(cheap, mf, mol, dm, vref)
            ncheap += 1
        ex_ref = cheap.energy_tot(dm, h1e, vx)
        dm_ref = dm
        vref_a = numpy.asarray(vref)
        vx_ref = numpy.asarray(vx)
        dv = vref_a - vx_ref
        # The solvent terms, which get_fock adds to the potential: the cheap model's
        # of the current density where the two models have the same (the solvent
        # object of mf), otherwise shifted like the rest of the potential, to that
        # of mf at the reference
        vs_shift = None
        if getattr(cheap, 'with_solvent', None) is not getattr(mf, 'with_solvent', None):
            vs_ref = getattr(vref, 'v_solvent', None)
            vsx_ref = getattr(vx, 'v_solvent', None)
            if vs_ref is not None and vsx_ref is not None:
                vs_shift = numpy.asarray(vs_ref) - numpy.asarray(vsx_ref)
                dv = dv + vs_shift
        mf_diis = scf_diis.SCF_DIIS(mf, None)
        mf_diis.space = mf.diis_space
        mf_diis.rollback = mf.diis_space_rollback
        mf_diis.damp = mf.diis_damp
        mf_diis.Corth = x_orth
        diis_start = None
        if seeds:
            # the cheap SCF's last cycles as the history of this DIIS, which then acts from
            # the first micro cycle, the reference, on
            for dm_k, vx_k in seeds:
                v = _tagged(vref_a + (numpy.asarray(vx_k) - vx_ref), vx_k, vs_shift)
                mf.get_fock(h1e, s1e, v, dm_k, 0, mf_diis, diis_start_cycle=0)
            log.debug('  DIIS of the micro cycles from the last %d cycles of the cheap SCF',
                      len(seeds))
            diis_start = 0
            seeds = v = None
        e_micro = e_tot
        vhf = _tagged(vref_a, vx, vs_shift)
        # whether these micro cycles go on to the second-order bound (MICRO_E2TOL),
        # and whether they may stop short of it on the prediction (MICRO_PRED_REL)
        ask_e2 = SECOND_ORDER_TEST and MICRO_E2TOL is not None
        on_prediction = cycle == 0 and _shares_jk(mf, cheap)
        for micro in range(mf.two_level_micro_cycles):
            f = mf.get_fock(h1e, s1e, vhf, dm, micro, mf_diis, diis_start_cycle=diis_start)
            mo_energy, mo_coeff = mf.eig(f, s1e, x=x_orth)
            mo_occ = mf.get_occ(mo_energy, mo_coeff)
            dm = mf.make_rdm1(mo_coeff, mo_occ)
            vx = _veff(cheap, mol, dm)
            ncheap += 1
            vhf = _tagged(vref_a + (numpy.asarray(vx) - vx_ref), vx, vs_shift)
            # the energy of mf predicted for dm: that of the reference, the change of the cheap
            # model's, and the first order of the difference of the two models
            e_last = e_micro
            e_micro = (e_tot + cheap.energy_tot(dm, h1e, vx) - ex_ref
                       + (dv * (numpy.asarray(dm) - dm_ref).swapaxes(-1, -2)).sum().real)
            g = gnorm(mf.get_fock(h1e, s1e, vhf, dm))
            log.debug('  micro %d  E(predicted)= %.15g  delta_E= %4.3g  |g|= %4.3g',
                      micro+1, e_micro, e_micro-e_last, g)
            if abs(e_micro-e_last) < conv_tol * MICRO_ETOL and g < conv_tol_grad * MICRO_GTOL:
                if not ask_e2:
                    break
                e2 = _energy_left(g, mo_energy, mo_occ)
                # (no gap: the reference cannot pass by this bound either)
                if e2 < conv_tol * MICRO_E2TOL or e2 == numpy.inf:
                    break
                if on_prediction and MICRO_PRED_REL * abs(e_micro - e_tot) < conv_tol:
                    break
        e_pred = e_micro
        # the last micro build is the cheap model's potential of the next reference
        vx_next = vx if REUSE_BUILDS else None
        cput1 = log.timer('micro cycles of reference %d' % (cycle+1), *cput1)

    if scf_conv and conv_check:
        # the orbitals of mf's own Fock matrix at the converged density, without DIIS
        mo_energy, mo_coeff = mf.eig(fock, s1e, x=x_orth)
        mo_occ = mf.get_occ(mo_energy, mo_coeff)
        if dump_chk and mf.chkfile:
            mf.dump_chk(locals())
    log.info('two-level SCF: %d Fock builds of the model, %d of the cheap one after its SCF '
             'of %d cycles', mf.cycles, ncheap, cheap.cycles)
    log.timer('two-level scf_cycle', *cput0)
    # for the hooks that read the potential of the final density (SGX's energy on its larger grid)
    vhf = vref if scf_conv else None
    mf.post_kernel(locals())
    return scf_conv, e_tot, mo_energy, mo_coeff, mo_occ
