"""Test the bartz module."""
import numpy as np
import pytest
import scipy.constants as csp

from supporting_funcs.physics.bartz import (
    BartzParamClass,
    BartzStations,
    WallCatalysis,
    calc_hg_bartz,
    create_bartz_param_class,
)
from supporting_funcs.physics.cea_wrapper import Propellent, PropellentMixture

# Representative throat-region inputs (SI)
_D_THROAT = 0.05  # [m]
_MU_0 = 9.5e-5  # [Pa*s]
_CP_0 = 2200.0  # [J/(kg*K)]
_PR_0 = 0.55  # [1]
_P_C = 7e6  # [Pa]
_C_STAR = 1780.0  # [m/s]
_R_CURVE = 0.05  # [m]
_TEMP_WALL = 800.0  # [K]
_TEMP_0 = 3600.0  # [K]


def _bartz_si(d_t: float, mu0: float, cp0: float, pr0: float, pc: float, cstar: float,
              rc: float, tw: float, t0: float, temp_stag_ratio: float, at_a: float,
              omega: float = 0.6) -> float:
    """Independent all-SI Bartz correlation (consistent units, so no g_c).

    Parameters
    ----------
    d_t: [m]
        Throat diameter
    mu0: [Pa*s]
        Stagnation viscosity
    cp0: [J/(kg*K)]
        Stagnation specific heat
    pr0: [1]
        Stagnation Prandtl number
    pc: [Pa]
        Chamber pressure
    cstar: [m/s]
        Characteristic velocity
    rc: [m]
        Throat radius of curvature
    tw: [K]
        Wall temperature
    t0: [K]
        Stagnation temperature
    temp_stag_ratio: [1]
        T_0 / T_static
    at_a: [1]
        Astar / A
    omega: [1]
        Viscosity temperature exponent

    Returns
    -------
    hg: [W/(m^2*K)]
        Heat transfer coefficient
    """
    sigma = 1 / ((0.5 * tw / t0 * temp_stag_ratio + 0.5) ** (0.8 - omega / 5)
                 * temp_stag_ratio ** (omega / 5))
    return (0.026 / d_t**0.2 * mu0**0.2 * cp0 / pr0**0.6 * (pc / cstar)**0.8
            * (d_t / rc)**0.1 * at_a**0.9 * sigma)


def _param_class(wall_temps: np.ndarray, wall_enthalpies: np.ndarray,
                 temp_stag_ratio: float = 1.2, enthalpy_stag: float = _CP_0 * _TEMP_0,
                 enthalpy_static: float | None = None, area_rat: float = 1.0,
                 eta_c_star: float = 1.0) -> BartzParamClass:
    """Build a BartzParamClass with the module test inputs.

    Parameters
    ----------
    wall_temps: [K]
        Wall-enthalpy table temperatures
    wall_enthalpies: [J/kg]
        Wall-enthalpy table values
    temp_stag_ratio: [1]
        T_0 / T_static
    enthalpy_stag: [J/kg]
        Stagnation enthalpy
    enthalpy_static: [J/kg]
        Static enthalpy; defaults to the calorically perfect value
    area_rat: [1]
        A / Astar
    eta_c_star: [1]
        c* efficiency

    Returns
    -------
    bartz_params: [-]
        BartzParamClass instance
    """
    if enthalpy_static is None:
        enthalpy_static = _CP_0 * _TEMP_0 / temp_stag_ratio
    return BartzParamClass(d_throat=_D_THROAT, mu_0=_MU_0, c_p_0=_CP_0, pran_0=_PR_0, Pc=_P_C,
                           c_star=_C_STAR, r_throat_curve=_R_CURVE, T_0=_TEMP_0,
                           temp_stag_ratio=temp_stag_ratio, area_rat=area_rat,
                           enthalpy_stag=enthalpy_stag, enthalpy_static=enthalpy_static,
                           wall_temps=wall_temps, wall_enthalpies=wall_enthalpies,
                           eta_c_star=eta_c_star)


_TABLE_TEMPS = np.linspace(200.0, _TEMP_0, 200)


@pytest.mark.parametrize(("temp_stag_ratio", "inv_area_rat"),
                         [(1.1, 1.0), (1.65, 1 / 6.0), (1.01, 1 / 3.0)])
def test_calc_hg_bartz_matches_si(temp_stag_ratio: float, inv_area_rat: float) -> None:
    """Imperial-unit implementation matches an independent SI implementation."""
    hg = calc_hg_bartz(d_throat=_D_THROAT, mu_0=_MU_0, c_p_stag=_CP_0, pran_0=_PR_0, P_c=_P_C,
                       c_star=_C_STAR, r_throat_curve=_R_CURVE, temp_wall=_TEMP_WALL,
                       temp_0=_TEMP_0, temp_stag_ratio=temp_stag_ratio,
                       inv_area_rat=inv_area_rat)
    ref = _bartz_si(_D_THROAT, _MU_0, _CP_0, _PR_0, _P_C, _C_STAR, _R_CURVE, _TEMP_WALL,
                    _TEMP_0, temp_stag_ratio, inv_area_rat)
    np.testing.assert_allclose(hg, ref, rtol=1e-10)


def test_perfect_gas_reduces_to_temperature_form() -> None:
    """With H = cp*T the enthalpy form equals hg * (T_aw - T_w), T_aw = T + r (T_0 - T)."""
    temp_stag_ratio = 1.2
    params = _param_class(_TABLE_TEMPS, _CP_0 * _TABLE_TEMPS, temp_stag_ratio=temp_stag_ratio)
    temp_static = _TEMP_0 / temp_stag_ratio
    recovery = _PR_0 ** (1 / 3)
    temp_aw = temp_static + recovery * (_TEMP_0 - temp_static)
    np.testing.assert_allclose(params.temp_adiabatic_wall, temp_aw, rtol=1e-12)

    temp_wall = np.array([300.0, 800.0, 1500.0])
    np.testing.assert_allclose(params.heat_flux(temp_wall),
                               params.hg(temp_wall) * (temp_aw - temp_wall), rtol=1e-12)
    assert temp_static < params.temp_adiabatic_wall < _TEMP_0


def test_heat_flux_zero_at_adiabatic_wall() -> None:
    """Heat flux vanishes at T_aw for a curved (reacting-like) enthalpy table."""
    enthalpies = _CP_0 * _TABLE_TEMPS + 0.3 * _TABLE_TEMPS**2  # cp rising with T
    h_0 = float(_CP_0 * _TEMP_0 + 0.3 * _TEMP_0**2)
    params = _param_class(_TABLE_TEMPS, enthalpies, enthalpy_stag=h_0,
                          enthalpy_static=0.7 * h_0)
    temp_r = params.temp_recovery
    assert temp_r == params.temp_adiabatic_wall
    assert abs(params.heat_flux(temp_r)) < 1e-9 * params.alpha(temp_r) * h_0
    assert params.heat_flux(temp_r - 100.0) > 0.0 > params.heat_flux(temp_r + 100.0)


def test_wall_enthalpy_extrapolates_linearly() -> None:
    """Outside the table, H_w continues with the end slope (continuous, linear)."""
    temps = np.linspace(300.0, 3000.0, 50)
    params = _param_class(temps, _CP_0 * temps + 0.2 * temps**2)
    below = params.enthalpy_wall(np.array([100.0, 200.0, 300.0]))
    above = params.enthalpy_wall(np.array([3000.0, 3100.0, 3200.0]))
    np.testing.assert_allclose(np.diff(below, 2), 0.0, atol=1e-6 * abs(below).max())
    np.testing.assert_allclose(np.diff(above, 2), 0.0, atol=1e-6 * abs(above).max())
    np.testing.assert_allclose(params.enthalpy_wall(300.0), _CP_0 * 300.0 + 0.2 * 300.0**2)
    assert params.wall_temp_range == (300.0, 3000.0)


@pytest.mark.parametrize(("kwargs", "match"), [
    (dict(area_rat=0.5), "area_rat"),
    (dict(temp_stag_ratio=0.9), "temp_stag_ratio"),
    (dict(enthalpy_stag=1.0, enthalpy_static=2.0), "enthalpy_stag"),
])
def test_invalid_inputs_raise(kwargs: dict, match: str) -> None:
    """Unphysical station inputs are rejected."""
    with pytest.raises(ValueError, match=match):
        _param_class(_TABLE_TEMPS, _CP_0 * _TABLE_TEMPS, **kwargs)


@pytest.mark.parametrize("eta_c_star", [0.9, 0.97, 1.0])
def test_eta_c_star_follows_sp8087(eta_c_star: float) -> None:
    """SP-8087 Table X items 1 and 3: q = hg (T_r - T_w), T_r = eta^2 T_aw; hg unchanged."""
    temp_stag_ratio = 1.2
    params = _param_class(_TABLE_TEMPS, _CP_0 * _TABLE_TEMPS, temp_stag_ratio=temp_stag_ratio,
                          eta_c_star=eta_c_star)
    params_ideal = _param_class(_TABLE_TEMPS, _CP_0 * _TABLE_TEMPS,
                                temp_stag_ratio=temp_stag_ratio)
    temp_static = _TEMP_0 / temp_stag_ratio
    temp_r = eta_c_star**2 * (temp_static + _PR_0 ** (1 / 3) * (_TEMP_0 - temp_static))
    np.testing.assert_allclose(params.temp_recovery, temp_r, rtol=1e-12)

    temp_wall = np.array([300.0, 800.0, 1500.0])
    np.testing.assert_allclose(params.hg(temp_wall), params_ideal.hg(temp_wall), rtol=1e-14)
    np.testing.assert_allclose(params.heat_flux(temp_wall),
                               params.hg(temp_wall) * (temp_r - temp_wall), rtol=1e-12)


@pytest.mark.parametrize("eta_c_star", [0.0, 1.1])
def test_eta_c_star_out_of_range_raises(eta_c_star: float) -> None:
    """c* efficiency must lie in (0, 1]."""
    with pytest.raises(ValueError, match="eta_c_star"):
        _param_class(_TABLE_TEMPS, _CP_0 * _TABLE_TEMPS, eta_c_star=eta_c_star)


def test_non_monotone_table_raises() -> None:
    """A wall-enthalpy table that is not strictly increasing is rejected."""
    enthalpies = _CP_0 * _TABLE_TEMPS
    enthalpies[10] = enthalpies[9]
    with pytest.raises(ValueError, match="strictly increasing"):
        _param_class(_TABLE_TEMPS, enthalpies)


def test_adiabatic_wall_outside_table_raises() -> None:
    """T_aw is not extrapolated."""
    temps = np.linspace(200.0, 1000.0, 20)
    with pytest.raises(ValueError, match="outside the wall-enthalpy table"):
        _param_class(temps, _CP_0 * temps)


def _stations() -> BartzStations:
    """Build a three-station BartzStations from perfect-gas tables.

    Returns
    -------
    stations: [-]
        Stations with T_0/T = 1.05, 1.2, 1.8 and A/A* = 1, 2, 10
    """
    return BartzStations([_param_class(_TABLE_TEMPS, _CP_0 * _TABLE_TEMPS,
                                       temp_stag_ratio=ratio, area_rat=area)
                          for ratio, area in [(1.05, 1.0), (1.2, 2.0), (1.8, 10.0)]])


def test_stations_evaluate_station_wise() -> None:
    """Entry i of temp_wall is evaluated with station i."""
    stations = _stations()
    temp_wall = np.array([300.0, 600.0, 900.0])
    expected = [station.heat_flux(float(temp))
                for station, temp in zip(stations.stations, temp_wall, strict=True)]
    np.testing.assert_allclose(stations.heat_flux(temp_wall), expected, rtol=1e-14)
    np.testing.assert_allclose(stations.temp_recovery,
                               [station.temp_recovery for station in stations.stations])
    assert len(stations) == 3
    assert stations[1] is stations.stations[1]


def test_stations_scalar_and_2d_wall_temperature() -> None:
    """A scalar applies to every station; a 2-D array gives each station its own row."""
    stations = _stations()
    np.testing.assert_allclose(stations.hg(600.0), stations.hg(np.full(3, 600.0)))
    temp_grid = np.array([[300.0, 400.0], [500.0, 600.0], [700.0, 800.0]])
    q_grid = stations.heat_flux(temp_grid)
    assert q_grid.shape == (3, 2)
    np.testing.assert_allclose(q_grid[2], stations[2].heat_flux(temp_grid[2]), rtol=1e-14)
    assert stations.wall_temp_range.shape == (3, 2)


def test_stations_wrong_length_raises() -> None:
    """temp_wall must have one entry per station."""
    with pytest.raises(ValueError, match="one per station"):
        _stations().heat_flux(np.array([300.0, 600.0]))


@pytest.fixture(scope="module")
def mixture() -> PropellentMixture:
    """Solved MON-3 / MMH mixture with throat and supersonic stations.

    Returns
    -------
    mixture: [-]
        Solved PropellentMixture (stations: chamber, throat, A/A* = 2, 10)
    """
    mixture = PropellentMixture(
        oxidizers=[Propellent(name="N2O4(L)", percent_mass=0.97),
                   Propellent(name="NO", percent_mass=0.03)],
        fuels=[Propellent(name="CH6N2(L)", percent_mass=1.0)],
        o_f_ratio=1.65)
    mixture.solve(p_c=150 * csp.psi, ae_at=np.array([2.0, 10.0]))
    return mixture


class TestBartzWithCEA:
    """Integration tests against the CEA binding (MON-3 / MMH, 150 psia)."""

    @pytest.mark.parametrize("wall", ['catalytic', 'non_catalytic'])
    @pytest.mark.parametrize("station_idx", [1, 2, 3])
    def test_physical_bounds(self, mixture: PropellentMixture, wall: WallCatalysis,
                             station_idx: int) -> None:
        """Self-checks pass; T_aw is bounded; q falls with T_w and is zero at T_aw."""
        params = create_bartz_param_class(mixture, d_throat=0.02, r_throat_curve=0.02,
                                          station_idx=station_idx, wall=wall)
        temp_0 = mixture.solution.temperature[0]
        temp_e = mixture.solution.temperature[station_idx]
        temp_aw = params.temp_adiabatic_wall
        assert temp_e < temp_aw
        if wall == 'catalytic':
            assert temp_aw <= temp_0
        temp_wall = np.linspace(300.0, 0.9 * temp_aw, 20)
        q_wall = params.heat_flux(temp_wall)
        assert np.all(q_wall > 0.0)
        assert np.all(np.diff(q_wall) < 0.0)
        assert abs(params.heat_flux(temp_aw)) < 1e-6 * q_wall[0]

    def test_catalytic_exceeds_non_catalytic(self, mixture: PropellentMixture) -> None:
        """Recombination at a catalytic wall adds heat flux."""
        q_cat = create_bartz_param_class(mixture, d_throat=0.02, r_throat_curve=0.02,
                                         station_idx=1, wall='catalytic').heat_flux(600.0)
        q_non = create_bartz_param_class(mixture, d_throat=0.02, r_throat_curve=0.02,
                                         station_idx=1, wall='non_catalytic').heat_flux(600.0)
        assert q_cat >= q_non > 0.0

    def test_eta_c_star_on_recovery(self, mixture: PropellentMixture) -> None:
        """c* efficiency scales T_r by eta^2 and leaves hg unchanged (SP-8087 Table X, p. 60)."""
        eta = 0.95
        ideal = create_bartz_param_class(mixture, d_throat=0.02, r_throat_curve=0.02,
                                         station_idx=1)
        real = create_bartz_param_class(mixture, d_throat=0.02, r_throat_curve=0.02,
                                        station_idx=1, eta_c_star=eta)
        np.testing.assert_allclose(real.hg(600.0), ideal.hg(600.0), rtol=1e-14)
        np.testing.assert_allclose(real.temp_recovery, eta**2 * ideal.temp_adiabatic_wall,
                                   rtol=1e-12)
        assert 0.0 < real.heat_flux(600.0) < ideal.heat_flux(600.0)
        assert abs(real.heat_flux(real.temp_recovery)) < 1e-6 * real.heat_flux(600.0)

    def test_array_station_idx(self, mixture: PropellentMixture) -> None:
        """An array of stations matches building each station on its own."""
        stations = create_bartz_param_class(mixture, d_throat=0.02, r_throat_curve=0.02,
                                            station_idx=np.array([1, 2, 3]))
        assert isinstance(stations, BartzStations)
        temp_wall = np.array([300.0, 600.0, 900.0])
        for idx, temp in zip([1, 2, 3], temp_wall, strict=True):
            single = create_bartz_param_class(mixture, d_throat=0.02, r_throat_curve=0.02,
                                              station_idx=idx)
            np.testing.assert_allclose(stations.heat_flux(temp_wall)[idx - 1],
                                       single.heat_flux(float(temp)), rtol=1e-12)
        with pytest.raises(TypeError, match="integers"):
            create_bartz_param_class(mixture, d_throat=0.02, r_throat_curve=0.02,
                                     station_idx=np.array([1.0, 2.0]))  # type: ignore[call-overload]

    def test_chamber_station_raises(self, mixture: PropellentMixture) -> None:
        """The infinite-area chamber station has no finite A/A*."""
        with pytest.raises(ValueError, match="infinite-area chamber"):
            create_bartz_param_class(mixture, d_throat=0.02, r_throat_curve=0.02,
                                     station_idx=0)

    def test_module_continuity(self, mixture: PropellentMixture) -> None:
        """The Bartz module is continuous package versions.

        WIP until the baseline values are established;
        this test is a placeholder for future regression testing.
        """
        params = create_bartz_param_class(mixture, d_throat=0.02, r_throat_curve=0.02,
                                              station_idx=np.array([1, 2, 3]))
        # Baseline q_wall [W/m^2] for stations (throat, A/A*=2, A/A*=10) at T_w = 300, 600,
        # 900 K; catalytic wall, eta_c* = 1. Reasonableness checks, 2026-12-04:
        # 1. Independent hand calculation: frozen, temperature-form Bartz, q = hg (T_aw - T_w),
        #    with this run's CEA values (mu_0 = 9.533e-5 Pa*s, cp_fr = 2159 J/(kg*K),
        #    Pr_fr = 0.623, c* = 1745 m/s, T_0 = 3066 K) gives 17.2, ~7.2 (A/A*=2 with an
        #    approximate constant-gamma T_0/T = 1.29), and 1.09 MW/m^2. The baselines are
        #    8-14% higher, consistent with recombination heat at a catalytic wall
        #    (Bartz 1965, NASA NTRS 19650013685, p. 40).
        # 2. Hardware: the Shuttle OMS engine (NTO/MMH, MR 1.65, Pc = 125 psia; NASA NTRS
        #    19910014943, Table I) has a nominal throat heat flux of 2.8 Btu/(in^2*s) =
        #    4.58 MW/m^2 at a 640-680 degF wall (NASA NTRS 19740018134, pp. 3, 31). Scaling
        #    this model by Pc^0.8 * D*^-0.2 to OMS conditions (D* ~ 145 mm, estimated from
        #    6000 lbf with C_F ~ 1.87; T_w ~ 620 K) gives ~9.2 MW/m^2, about 2x the OMS
        #    value. Expected: the OMS demonstrator used film cooling (NASA NTRS 19750002095,
        #    Figs. 7-8, 41), and measured NTO thruster heat transfer is generally below the
        #    simplified Bartz equation (NASA NTRS 19980000464).
        # These are a regression baseline, not a validation of absolute accuracy.
        old_vals = np.array([19_286_216.88, 8_187_228.72, 1_172_472.85])
        new_vals = params.heat_flux(temp_wall=np.array([300.0, 600.0, 900.0]))
        np.testing.assert_allclose(new_vals, old_vals, rtol=1e-3)
