"""Bartz convective heat transfer for rocket thrust chambers and nozzles.

The heat transfer coefficient is the Bartz correlation [1]_ (pp. 49-51),

    hg = 0.026 / D*^0.2 * (mu^0.2 cp / Pr^0.6)_0 * (pc g / c*)^0.8 * (D* / Rc)^0.1
         * (A* / A)^0.9 * sigma,

with sigma the property-variation factor of [1]_. The driving potential is enthalpy based
([2]_ Eq. 66, p. 40; [3]_ Table X item 7, p. 60),

    q_wall = (hg / cp_0) * (H_r - H_w(T_w)),

where H_r is the wall-model enthalpy at the recovery temperature T_r. T_r is the temperature at
which the wall-model enthalpy equals the adiabatic-wall enthalpy H_aw = H_e + Pr_0^(1/3)
(H_0 - H_e) ([2]_ Eqs. 64-65, p. 39), scaled by (c*_act / c*_th)^2 ([3]_ Table X item 3,
p. 60). For a calorically perfect gas this is exactly [3]_ Table X item 1, p. 60:
q = hg (T_r - T_w).

Wall enthalpy models
--------------------
catalytic
    H_w is the equilibrium enthalpy at (T_w, p_e), gas phase only. Recombination releases its
    energy to the wall ([2]_ p. 40). With a Lewis number of one the heat flux does not depend
    on the transport mechanism or reaction rates ([2]_ Eq. 73, p. 42), and a frozen boundary
    layer on a catalytic wall gives the same enthalpy driving potential ([2]_ Eqs. 74-75,
    pp. 42-43; [4]_ Summary, p. 1). Appropriate for metallic walls.
non_catalytic
    H_w is the enthalpy of the boundary-layer-edge composition, frozen, at T_w. In a frozen
    boundary layer on a non-catalytic wall, chemistry has no effect on heat transfer ([2]_
    p. 40; [4]_ Summary, p. 1).

Assumptions without a cited source: Lewis number of one (the Le^0.6 chemical recovery factor
of [2]_ p. 44 is not applied); condensed species omitted from the catalytic wall equilibrium;
wall pressure equal to edge static pressure; sigma evaluated with the theoretical T_0.

References
----------
.. [1] Bartz, D. R., "A Simple Equation for Rapid Estimation of Rocket Nozzle Convective
   Heat Transfer Coefficients," Jet Propulsion, vol. 27, 1957, pp. 49-51.
.. [2] Bartz, D. R., "Turbulent Boundary-Layer Heat Transfer from Rapidly Accelerating Flow
   of Rocket Combustion Gases and of Heated Air," Jet Propulsion Laboratory, December 1963,
   NASA NTRS 19650013685. Published in Advances in Heat Transfer, vol. 2, 1965. Page numbers
   are those printed in the NTRS document.
.. [3] Van Huff, N. E., and Fairchild, D. A., "Liquid Rocket Engine Fluid-Cooled Combustion
   Chambers," NASA SP-8087, April 1972.
.. [4] Chung, P. M., and Anderson, A. D., "Heat Transfer to Surfaces of Finite Catalytic
   Activity in Frozen Dissociated Hypersonic Flow," NASA TN D-350, January 1961.
"""
from collections.abc import Sequence
from copy import deepcopy
from types import SimpleNamespace
from typing import Literal, overload

import cea
import scipy.constants as csp
from numpy import all as np_all
from numpy import array, asarray, broadcast_to, clip, diff, empty, integer, linspace, ndim, where
from numpy import exp as np_exp
from numpy import log as np_log
from numpy import polyfit as np_polyfit
from scipy.interpolate import PchipInterpolator
from scipy.optimize import root_scalar

from supporting_funcs.coding.type_hints import FloatArray, FloatOrArray, IntArray
from supporting_funcs.physics.cea_wrapper import PropellentMixture
from supporting_funcs.physics.compressible_flow import get_recovery_scalar

_G0 = csp.g  # [m/s^2] standard gravity
_G0_FT_S2 = _G0 / csp.foot  # [ft/s^2] standard gravity, numerically g_c in lbm*ft/(lbf*s^2)
_BTU_IN2_S_R = csp.Btu / (csp.inch**2 * csp.degree_Fahrenheit)  # [W/(m^2*K)] per Btu/(in^2*s*R)
_DEFAULT_OMEGA = 0.6  # Default temperature exponent of viscosity equation
_TEMP_WALL_MIN_DEFAULT = 200.0  # [K] lower limit of the NASA thermodynamic fits used by CEA
_TEMP_FIT_MAX = 6000.0  # [K] upper limit of the CEA thermo fits for most combustion species
_N_TABLE_DEFAULT = 200  # Number of wall-enthalpy table points
_ENTHALPY_CHECK_RTOL = 1e-4  # Self-check tolerance, relative to cp_fr * T at the check point

WallCatalysis = Literal['catalytic', 'non_catalytic']


#region Bartz coefficient (imperial core, SI wrappers)
_ImpTerms = tuple[FloatOrArray, FloatOrArray, float, FloatOrArray]


@overload
def bartz_gen_temp_variables_imp(d_throat_in: float,
                                 mu_0_lbm_in_s: float,
                                 c_p_0_btu_lbm_R: float, #pylint: disable=C0103 #noqa: N803
                                 pran_0: float,
                                 P_c_psi: float, #pylint: disable=C0103 #noqa: N803
                                 c_star_ft_s: float,
                                 r_throat_curve_in: float,
                                 temp_0_R: float, #pylint: disable=C0103 #noqa: N803
                                 temp_stag_ratio: float,
                                 inv_area_ratio: float,
                                 omega: float = ...,
                                 ) -> tuple[float, float, float, float]: ...
@overload
def bartz_gen_temp_variables_imp(d_throat_in: float,
                                 mu_0_lbm_in_s: float,
                                 c_p_0_btu_lbm_R: float, #pylint: disable=C0103 #noqa: N803
                                 pran_0: float,
                                 P_c_psi: float, #pylint: disable=C0103 #noqa: N803
                                 c_star_ft_s: float,
                                 r_throat_curve_in: float,
                                 temp_0_R: float, #pylint: disable=C0103 #noqa: N803
                                 temp_stag_ratio: FloatArray,
                                 inv_area_ratio: FloatOrArray,
                                 omega: float = ...,
                                 ) -> tuple[FloatArray, FloatArray, float, FloatArray]: ...
@overload
def bartz_gen_temp_variables_imp(d_throat_in: float,
                                 mu_0_lbm_in_s: float,
                                 c_p_0_btu_lbm_R: float, #pylint: disable=C0103 #noqa: N803
                                 pran_0: float,
                                 P_c_psi: float, #pylint: disable=C0103 #noqa: N803
                                 c_star_ft_s: float,
                                 r_throat_curve_in: float,
                                 temp_0_R: float, #pylint: disable=C0103 #noqa: N803
                                 temp_stag_ratio: float,
                                 inv_area_ratio: FloatArray,
                                 omega: float = ...,
                                 ) -> tuple[float, FloatArray, float, FloatArray]: ...
def bartz_gen_temp_variables_imp(d_throat_in: float,
                                 mu_0_lbm_in_s: float,
                                 c_p_0_btu_lbm_R: float, #pylint: disable=C0103 #noqa: N803
                                 pran_0: float,
                                 P_c_psi: float, #pylint: disable=C0103 #noqa: N803
                                 c_star_ft_s: float,
                                 r_throat_curve_in: float,
                                 temp_0_R: float, #pylint: disable=C0103 #noqa: N803
                                 temp_stag_ratio: FloatOrArray,
                                 inv_area_ratio: FloatOrArray,
                                 omega: float = _DEFAULT_OMEGA,
                                 ) -> _ImpTerms:
    """
    Generate the wall-temperature-independent terms of the Bartz equation (imperial units).

    Parameters
    ----------
    d_throat_in: [in]
        Throat diameter
    mu_0_lbm_in_s: [lb/(in*s)]
        Stagnation viscosity
    c_p_0_btu_lbm_R: [Btu/(lb*R)]
        Stagnation specific heat
    pran_0: [1]
        Stagnation Prandtl number (mu * cp / k)
    P_c_psi: [psi]
        Chamber pressure
    c_star_ft_s: [ft/s]
        Characteristic velocity (delivered)
    r_throat_curve_in: [in]
        Radius of curvature of the nozzle contour at the throat
    temp_0_R: [R]
        Stagnation temperature
    temp_stag_ratio: [1]
        T_0 / T_static at the station
    inv_area_ratio: [1]
        Inverse area ratio (Astar / A)
    omega: [1]
        Temperature exponent of viscosity equation

    Returns
    -------
    sigma_a_mult_imp: [1/R]
        0.5 * (T_0 / T) / T_0
    sigma_b_mult_imp: [1]
        (T_0 / T) ** (omega / 5)
    sigma_c_exp_imp: [1]
        0.8 - omega / 5
    hg_term_imp: [Btu/(in^2*s*R)]
        Bartz coefficient without sigma

    References
    ----------
    Bartz (1957), pp. 49-51 (correlation and sigma); module reference [1].
    """
    sigma_a_mult_imp = 0.5 * (1 / temp_0_R) * temp_stag_ratio
    sigma_b_mult_imp = temp_stag_ratio ** (omega / 5)
    sigma_c_exp_imp = 0.8 - omega / 5
    hg_term_imp = ((0.026 / (d_throat_in ** 0.2))
                   * ((mu_0_lbm_in_s ** 0.2) * c_p_0_btu_lbm_R / (pran_0 ** 0.6))
                   * ((P_c_psi * _G0_FT_S2 / c_star_ft_s) ** 0.8)
                   * (d_throat_in / r_throat_curve_in) ** 0.1
                   * inv_area_ratio**0.9)
    return sigma_a_mult_imp, sigma_b_mult_imp, sigma_c_exp_imp, hg_term_imp


def bartz_with_temp_variables_imp(temp_wall_R: FloatOrArray, #noqa: N803
                                  sigma_a_mult_imp: FloatOrArray,
                                  sigma_b_mult_imp: FloatOrArray,
                                  sigma_c_exp_imp: FloatOrArray,
                                  hg_term_imp: FloatOrArray
                                  ) -> FloatOrArray:
    """
    Calculate the Bartz heat transfer coefficient from pre-calculated terms (imperial units).

    Parameters
    ----------
    temp_wall_R: [R]
        Wall temperature
    sigma_a_mult_imp: [1/R]
        0.5 * (T_0 / T) / T_0
    sigma_b_mult_imp: [1]
        (T_0 / T) ** (omega / 5)
    sigma_c_exp_imp: [1]
        0.8 - omega / 5
    hg_term_imp: [Btu/(in^2*s*R)]
        Bartz coefficient without sigma

    Returns
    -------
    hg: [Btu/(in^2*s*R)]
        Heat transfer coefficient

    References
    ----------
    Bartz (1957), pp. 49-51 (correlation and sigma); module reference [1].
    """
    sigma = 1 / ((temp_wall_R * sigma_a_mult_imp + 0.5) ** sigma_c_exp_imp * sigma_b_mult_imp)
    return hg_term_imp * sigma


def bartz_gen_temp_variables(d_throat: float,
                             mu_0: float,
                             c_p_0: float,
                             pran_0: float,
                             P_c: float, #pylint: disable=C0103 #noqa: N803
                             c_star: float,
                             r_throat_curve: float,
                             temp_stag: float,
                             temp_stag_ratio: FloatOrArray,
                             inv_area_ratio: FloatOrArray,
                             omega: float = _DEFAULT_OMEGA
                             ) -> _ImpTerms:
    """
    Generate the wall-temperature-independent Bartz terms from SI inputs.

    Parameters
    ----------
    d_throat: [m]
        Throat diameter
    mu_0: [Pa*s]
        Stagnation viscosity
    c_p_0: [J/(kg*K)]
        Stagnation specific heat
    pran_0: [1]
        Stagnation Prandtl number
    P_c: [Pa]
        Chamber pressure
    c_star: [m/s]
        Characteristic velocity (delivered)
    r_throat_curve: [m]
        Radius of curvature of the nozzle contour at the throat
    temp_stag: [K]
        Stagnation temperature
    temp_stag_ratio: [1]
        T_0 / T_static at the station
    inv_area_ratio: [1]
        Inverse area ratio (Astar / A)
    omega: [1]
        Temperature exponent of viscosity equation

    Returns
    -------
    sigma_a_mult_imp: [1/R]
        0.5 * (T_0 / T) / T_0
    sigma_b_mult_imp: [1]
        (T_0 / T) ** (omega / 5)
    sigma_c_exp_imp: [1]
        0.8 - omega / 5
    hg_term_imp: [Btu/(in^2*s*R)]
        Bartz coefficient without sigma

    References
    ----------
    Bartz (1957), pp. 49-51 (correlation and sigma); module reference [1].
    """
    return bartz_gen_temp_variables_imp(
        d_throat_in=d_throat / csp.inch,
        mu_0_lbm_in_s=mu_0 / (csp.lb / csp.inch),
        c_p_0_btu_lbm_R=c_p_0 / (csp.Btu / (csp.lb * csp.degree_Fahrenheit)),
        pran_0=pran_0,
        P_c_psi=P_c / csp.psi,
        c_star_ft_s=c_star / csp.foot,
        r_throat_curve_in=r_throat_curve / csp.inch,
        temp_0_R=temp_stag / csp.degree_Fahrenheit,
        temp_stag_ratio=temp_stag_ratio,
        inv_area_ratio=inv_area_ratio,
        omega=omega)


def calc_hg_bartz_imp(d_throat_in: float,
                      mu_0_lbm_in_s: float,
                      c_p_0_btu_lbm_R: float, #pylint: disable=C0103 #noqa: N803
                      pran_0: float,
                      P_c_psi: float, #pylint: disable=C0103 #noqa: N803
                      c_star_ft_s: float,
                      r_throat_curve_in: float,
                      temp_wall_R: FloatOrArray, #pylint: disable=C0103 #noqa: N803
                      temp_0_R: float, #pylint: disable=C0103 #noqa: N803
                      temp_stag_ratio: FloatOrArray,
                      inv_area_rat: FloatOrArray,
                      omega: float = _DEFAULT_OMEGA
                      ) -> FloatOrArray:
    """
    Calculate the Bartz heat transfer coefficient (imperial units).

    Parameters
    ----------
    d_throat_in: [in]
        Throat diameter
    mu_0_lbm_in_s: [lb/(in*s)]
        Stagnation viscosity
    c_p_0_btu_lbm_R: [Btu/(lb*R)]
        Stagnation specific heat
    pran_0: [1]
        Stagnation Prandtl number (mu * cp / k)
    P_c_psi: [psi]
        Chamber pressure
    c_star_ft_s: [ft/s]
        Characteristic velocity (delivered)
    r_throat_curve_in: [in]
        Radius of curvature of the nozzle contour at the throat
    temp_wall_R: [R]
        Wall temperature
    temp_0_R: [R]
        Stagnation temperature
    temp_stag_ratio: [1]
        T_0 / T_static at the station
    inv_area_rat: [1]
        Inverse area ratio (Astar / A)
    omega: [1]
        Temperature exponent of viscosity equation

    Returns
    -------
    hg_btu_in2_s_R: [Btu/(in^2*s*R)]
        Heat transfer coefficient

    References
    ----------
    Bartz (1957), pp. 49-51 (correlation and sigma); module reference [1].
    """
    terms = bartz_gen_temp_variables_imp(d_throat_in=d_throat_in,
                                         mu_0_lbm_in_s=mu_0_lbm_in_s,
                                         c_p_0_btu_lbm_R=c_p_0_btu_lbm_R,
                                         pran_0=pran_0,
                                         P_c_psi=P_c_psi,
                                         c_star_ft_s=c_star_ft_s,
                                         r_throat_curve_in=r_throat_curve_in,
                                         temp_0_R=temp_0_R,
                                         temp_stag_ratio=temp_stag_ratio,
                                         inv_area_ratio=inv_area_rat,
                                         omega=omega)
    return bartz_with_temp_variables_imp(temp_wall_R, *terms)


def calc_hg_bartz(d_throat: float,
                  mu_0: float,
                  c_p_stag: float,
                  pran_0: float,
                  P_c: float, #pylint: disable=C0103 #noqa: N803
                  c_star: float,
                  r_throat_curve: float,
                  temp_wall: FloatOrArray,
                  temp_0: float,
                  temp_stag_ratio: FloatOrArray,
                  inv_area_rat: FloatOrArray,
                  omega: float = _DEFAULT_OMEGA
                  ) -> FloatOrArray:
    """
    Calculate the Bartz heat transfer coefficient from SI inputs.

    This is the coefficient only. For a reacting gas use BartzParamClass, which applies it to
    an enthalpy driving potential.

    Parameters
    ----------
    d_throat: [m]
        Throat diameter
    mu_0: [Pa*s]
        Stagnation viscosity
    c_p_stag: [J/(kg*K)]
        Stagnation specific heat
    pran_0: [1]
        Stagnation Prandtl number
    P_c: [Pa]
        Chamber pressure
    c_star: [m/s]
        Characteristic velocity (delivered)
    r_throat_curve: [m]
        Radius of curvature of the nozzle contour at the throat
    temp_wall: [K]
        Wall temperature
    temp_0: [K]
        Stagnation temperature
    temp_stag_ratio: [1]
        T_0 / T_static at the station
    inv_area_rat: [1]
        Inverse area ratio (Astar / A)
    omega: [1]
        Temperature exponent of viscosity equation

    Returns
    -------
    hg: [W/(m^2*K)]
        Heat transfer coefficient

    References
    ----------
    Bartz (1957), pp. 49-51 (correlation and sigma); module reference [1].
    """
    terms = bartz_gen_temp_variables(d_throat=d_throat, mu_0=mu_0, c_p_0=c_p_stag,
                                     pran_0=pran_0, P_c=P_c, c_star=c_star,
                                     r_throat_curve=r_throat_curve, temp_stag=temp_0,
                                     temp_stag_ratio=temp_stag_ratio,
                                     inv_area_ratio=inv_area_rat, omega=omega)
    hg_imp = bartz_with_temp_variables_imp(temp_wall / csp.degree_Fahrenheit, *terms)
    return hg_imp * _BTU_IN2_S_R
#endregion


#region Enthalpy driving potential
class _MonotoneTable:
    """Monotone (PCHIP) interpolation, linearly extrapolated with the end slopes."""

    def __init__(self, x: FloatArray, y: FloatArray) -> None:
        """Build the interpolant.

        Parameters
        ----------
        x: [-]
            Strictly increasing abscissae
        y: [-]
            Strictly increasing ordinates
        """
        x = asarray(x, dtype=float)
        y = asarray(y, dtype=float)
        if x.ndim != 1 or x.size < 2 or x.shape != y.shape:
            raise ValueError("Table needs matching 1-D arrays of at least two points.")
        if not (np_all(diff(x) > 0) and np_all(diff(y) > 0)):
            raise ValueError("Table must be strictly increasing in both x and y.")
        self._pchip = PchipInterpolator(x, y, extrapolate=False)
        slope = self._pchip.derivative()
        self.x_min, self.x_max = float(x[0]), float(x[-1])
        self.y_min, self.y_max = float(y[0]), float(y[-1])
        self._slope_min = float(slope(self.x_min))
        self._slope_max = float(slope(self.x_max))

    def __call__(self, x_q: FloatOrArray) -> FloatOrArray:
        """Evaluate the table.

        Parameters
        ----------
        x_q: [-]
            Query abscissae

        Returns
        -------
        y_q: [-]
            Interpolated, or linearly extrapolated, ordinates
        """
        x_arr = asarray(x_q, dtype=float)
        inside = self._pchip(clip(x_arr, self.x_min, self.x_max))
        y_q = where(x_arr < self.x_min,
                    self.y_min + self._slope_min * (x_arr - self.x_min),
                    where(x_arr > self.x_max,
                          self.y_max + self._slope_max * (x_arr - self.x_max),
                          inside))
        if ndim(x_q) == 0:
            return float(y_q)
        return y_q


class BartzParamClass:
    """Bartz heat transfer at one nozzle station, with an enthalpy driving potential.

    q_wall = (hg / c_p_0) * (H_r - H_w(T_w))

    H_aw = H_e + Pr_0^(1/3) (H_0 - H_e); T_aw solves H_w(T_aw) = H_aw;
    T_r = (c*_act / c*_th)^2 T_aw; H_r = H_w(T_r).

    Methods
    -------
    hg
        Bartz heat transfer coefficient [W/(m^2*K)] on the c_p_0 basis
    alpha
        Enthalpy-based coefficient hg / c_p_0 [kg/(m^2*s)]
    enthalpy_wall
        Wall enthalpy [J/kg] from the wall table
    heat_flux
        Heat flux into the wall [W/m^2]

    References
    ----------
    Bartz (1957), pp. 49-51: hg and sigma; module reference [1].
    Bartz (1965), Eqs. 64-65, p. 39: recovery factor Pr^(1/3) for turbulent flow; Eqs. 66-67,
    p. 40: enthalpy driving potential, hg / cp replacing cp * delta-T; module reference [2].
    NASA SP-8087, Table X, p. 60: item 1 heat flux, item 3 recovery temperature with
    (c*_act / c*_th)^2, item 7 enthalpies when dissociation is significant; module
    reference [3].
    Applying the (c*_act / c*_th)^2 factor to the wall-model temperature T_aw, rather than to
    a perfect-gas recovery temperature, is this module's extension of [3] to the enthalpy form.
    """

    def __init__(self, *,
                 d_throat: float,
                 mu_0: float,
                 c_p_0: float,
                 pran_0: float,
                 Pc: float, #pylint: disable=C0103 #noqa: N803
                 c_star: float,
                 r_throat_curve: float,
                 T_0: float, #pylint: disable=C0103 #noqa: N803
                 temp_stag_ratio: float,
                 area_rat: float,
                 enthalpy_stag: float,
                 enthalpy_static: float,
                 wall_temps: FloatArray,
                 wall_enthalpies: FloatArray,
                 eta_c_star: float = 1.0,
                 omega: float = _DEFAULT_OMEGA) -> None:
        """
        Set up the Bartz terms, wall enthalpy table and recovery state for one station.

        Parameters
        ----------
        d_throat: [m]
            Throat diameter
        mu_0: [Pa*s]
            Stagnation viscosity
        c_p_0: [J/(kg*K)]
            Stagnation specific heat (frozen). Only converts hg to hg / c_p_0; cancels in q.
        pran_0: [1]
            Stagnation Prandtl number (frozen)
        Pc: [Pa]
            Chamber pressure
        c_star: [m/s]
            Theoretical characteristic velocity, c*_th
        r_throat_curve: [m]
            Radius of curvature of the nozzle contour at the throat
        T_0: [K]
            Theoretical stagnation temperature
        temp_stag_ratio: [1]
            T_0 / T_static at the station
        area_rat: [1]
            A / Astar at the station
        enthalpy_stag: [J/kg]
            Stagnation enthalpy, H_0
        enthalpy_static: [J/kg]
            Static enthalpy at the station (boundary-layer edge), H_e
        wall_temps: [K]
            Wall-enthalpy table temperatures, strictly increasing
        wall_enthalpies: [J/kg]
            Wall-enthalpy table values, strictly increasing
        eta_c_star: [1], default 1.0
            c* efficiency, c*_act / c*_th. Scales the recovery temperature by eta_c_star**2
            (SP-8087 Table X item 3, p. 60). It does not change hg.
        omega: [1]
            Temperature exponent of viscosity equation

        Raises
        ------
        ValueError
            For unphysical inputs, or if H_aw is outside the wall-enthalpy table.

        References
        ----------
        See the class docstring.
        """
        if area_rat < 1.0 - 1e-9:
            raise ValueError(f"area_rat = A/A* must be >= 1, got {area_rat}.")
        if temp_stag_ratio < 1.0 - 1e-9:
            raise ValueError(f"temp_stag_ratio = T_0/T must be >= 1, got {temp_stag_ratio}.")
        if enthalpy_stag < enthalpy_static:
            raise ValueError("enthalpy_stag must be >= enthalpy_static.")
        if not 0.0 < eta_c_star <= 1.0:
            raise ValueError(f"eta_c_star must be in (0, 1], got {eta_c_star}.")

        (self.sigma_a_mult,
         self.sigma_b_mult,
         self.sigma_c_exp,
         self.hg_term) = bartz_gen_temp_variables(d_throat=d_throat,
                                                  mu_0=mu_0,
                                                  c_p_0=c_p_0,
                                                  pran_0=pran_0,
                                                  P_c=Pc,
                                                  c_star=c_star,
                                                  r_throat_curve=r_throat_curve,
                                                  temp_stag=T_0,
                                                  temp_stag_ratio=temp_stag_ratio,
                                                  inv_area_ratio=1.0 / area_rat,
                                                  omega=omega)
        self.c_p_0 = c_p_0
        self.eta_c_star = eta_c_star
        self.temp_stag = T_0
        self.temp_static = T_0 / temp_stag_ratio
        self.recovery_factor = float(get_recovery_scalar(prandtl=pran_0,
                                                         flow_type='turbulent'))
        self.enthalpy_stag = enthalpy_stag
        self.enthalpy_static = enthalpy_static
        self.enthalpy_adiabatic_wall = (enthalpy_static
                                        + self.recovery_factor * (enthalpy_stag - enthalpy_static))
        self._h_of_t = _MonotoneTable(wall_temps, wall_enthalpies)

        h_aw = self.enthalpy_adiabatic_wall
        if not self._h_of_t.y_min <= h_aw <= self._h_of_t.y_max:
            raise ValueError(
                f"H_aw = {h_aw:.6g} J/kg is outside the wall-enthalpy table "
                f"[{self._h_of_t.y_min:.6g}, {self._h_of_t.y_max:.6g}] J/kg; "
                "extend the table temperature range.")
        root = root_scalar(lambda temp: self._h_of_t(temp) - h_aw,
                           bracket=(self._h_of_t.x_min, self._h_of_t.x_max),
                           method='brentq', xtol=1e-10, rtol=1e-14)
        if not root.converged:
            raise RuntimeError(f"T_aw root solve did not converge: {root.flag}")
        self.temp_adiabatic_wall = float(root.root)
        self.temp_recovery = eta_c_star**2 * self.temp_adiabatic_wall
        self.enthalpy_recovery = float(self._h_of_t(self.temp_recovery))

    @property
    def wall_temp_range(self) -> tuple[float, float]:
        """Wall temperatures [K] covered by the table; outside it H_w is extrapolated linearly."""
        return self._h_of_t.x_min, self._h_of_t.x_max

    @overload
    def hg(self, temp_wall: float) -> float: ...
    @overload
    def hg(self, temp_wall: FloatArray) -> FloatArray: ...
    def hg(self, temp_wall: FloatOrArray) -> FloatOrArray:
        """
        Calculate the Bartz heat transfer coefficient (c_p_0 basis).

        Parameters
        ----------
        temp_wall: [K]
            Wall temperature

        Returns
        -------
        hg: [W/(m^2*K)]
            Heat transfer coefficient

        References
        ----------
        Bartz (1957), pp. 49-51; module reference [1].
        """
        hg_imp = bartz_with_temp_variables_imp(temp_wall_R=temp_wall / csp.degree_Fahrenheit,
                                               sigma_a_mult_imp=self.sigma_a_mult,
                                               sigma_b_mult_imp=self.sigma_b_mult,
                                               sigma_c_exp_imp=self.sigma_c_exp,
                                               hg_term_imp=self.hg_term)
        return hg_imp * _BTU_IN2_S_R

    @overload
    def alpha(self, temp_wall: float) -> float: ...
    @overload
    def alpha(self, temp_wall: FloatArray) -> FloatArray: ...
    def alpha(self, temp_wall: FloatOrArray) -> FloatOrArray:
        """
        Calculate the enthalpy-based heat transfer coefficient, hg / c_p_0.

        Parameters
        ----------
        temp_wall: [K]
            Wall temperature

        Returns
        -------
        alpha: [kg/(m^2*s)]
            Heat transfer coefficient on an enthalpy basis

        References
        ----------
        Bartz (1965), Eqs. 66-67, p. 40 (enthalpy difference replaces cp * delta-T); module
        reference [2].
        """
        return self.hg(temp_wall) / self.c_p_0

    @overload
    def enthalpy_wall(self, temp_wall: float) -> float: ...
    @overload
    def enthalpy_wall(self, temp_wall: FloatArray) -> FloatArray: ...
    def enthalpy_wall(self, temp_wall: FloatOrArray) -> FloatOrArray:
        """
        Get the gas enthalpy at the wall from the wall-enthalpy table.

        Outside wall_temp_range the table is extrapolated linearly with its end slopes, so a
        root solver can probe any wall temperature. Check that converged wall temperatures lie
        inside wall_temp_range.

        Parameters
        ----------
        temp_wall: [K]
            Wall temperature

        Returns
        -------
        enthalpy_wall: [J/kg]
            Gas enthalpy at the wall temperature
        """
        return self._h_of_t(temp_wall)

    @overload
    def heat_flux(self, temp_wall: float) -> float: ...
    @overload
    def heat_flux(self, temp_wall: FloatArray) -> FloatArray: ...
    def heat_flux(self, temp_wall: FloatOrArray) -> FloatOrArray:
        """
        Calculate the convective heat flux into the wall, (hg / c_p_0) * (H_r - H_w(T_w)).

        Parameters
        ----------
        temp_wall: [K]
            Wall temperature

        Returns
        -------
        q_wall: [W/m^2]
            Heat flux into the wall (positive from gas to wall); zero at temp_recovery

        References
        ----------
        Bartz (1965), Eq. 66, p. 40; module reference [2].
        NASA SP-8087, Table X items 1, 3 and 7, p. 60; module reference [3].
        """
        return self.alpha(temp_wall) * (self.enthalpy_recovery - self.enthalpy_wall(temp_wall))


class BartzStations:
    """Bartz heat transfer at several nozzle stations, evaluated station by station.

    Holds one BartzParamClass per station. Methods take a wall temperature that is either a
    scalar (applied to every station) or an array whose first axis has one entry per station;
    entry i is evaluated with station i. Station attributes are returned as arrays.

    References
    ----------
    See BartzParamClass.
    """

    def __init__(self, stations: Sequence[BartzParamClass]) -> None:
        """
        Collect per-station Bartz models.

        Parameters
        ----------
        stations: [-]
            One BartzParamClass per station, in output order
        """
        if len(stations) == 0:
            raise ValueError("BartzStations needs at least one station.")
        self.stations: tuple[BartzParamClass, ...] = tuple(stations)

    def __len__(self) -> int:
        """Return the number of stations."""
        return len(self.stations)

    def __getitem__(self, idx: int) -> BartzParamClass:
        """Return the BartzParamClass for one station."""
        return self.stations[idx]

    def _attribute(self, name: str) -> FloatArray:
        """Collect a scalar attribute from every station.

        Parameters
        ----------
        name: [-]
            Attribute name

        Returns
        -------
        values: [-]
            Attribute value per station
        """
        return array([getattr(station, name) for station in self.stations], dtype=float)

    def _evaluate(self, method: str, temp_wall: FloatOrArray) -> FloatArray:
        """Evaluate a per-station method, station i with temp_wall[i].

        Parameters
        ----------
        method: [-]
            BartzParamClass method name
        temp_wall: [K]
            Scalar, or array with first axis of length len(self)

        Returns
        -------
        values: [-]
            Results stacked along the first axis, one entry per station
        """
        temps = asarray(temp_wall, dtype=float)
        if temps.ndim == 0:
            temps = broadcast_to(temps, (len(self),))
        elif temps.shape[0] != len(self):
            raise ValueError(f"temp_wall first axis has {temps.shape[0]} entries; "
                             f"expected one per station ({len(self)}).")
        return array([getattr(station, method)(temps[idx] if temps[idx].ndim else
                                               float(temps[idx]))
                      for idx, station in enumerate(self.stations)], dtype=float)

    @property
    def temp_adiabatic_wall(self) -> FloatArray:
        """Adiabatic wall temperature [K] per station."""
        return self._attribute('temp_adiabatic_wall')

    @property
    def temp_recovery(self) -> FloatArray:
        """Recovery temperature T_r [K] per station (SP-8087 Table X item 3, p. 60)."""
        return self._attribute('temp_recovery')

    @property
    def temp_static(self) -> FloatArray:
        """Static (edge) temperature [K] per station."""
        return self._attribute('temp_static')

    @property
    def enthalpy_adiabatic_wall(self) -> FloatArray:
        """Adiabatic wall enthalpy H_aw [J/kg] per station."""
        return self._attribute('enthalpy_adiabatic_wall')

    @property
    def enthalpy_recovery(self) -> FloatArray:
        """Wall-model enthalpy at T_r [J/kg] per station."""
        return self._attribute('enthalpy_recovery')

    @property
    def wall_temp_range(self) -> FloatArray:
        """Wall-enthalpy table range [K] per station, shape (n_stations, 2)."""
        return array([station.wall_temp_range for station in self.stations], dtype=float)

    def hg(self, temp_wall: FloatOrArray) -> FloatArray:
        """
        Calculate the Bartz heat transfer coefficient per station (c_p_0 basis).

        Parameters
        ----------
        temp_wall: [K]
            Wall temperature: scalar, or first axis of length n_stations

        Returns
        -------
        hg: [W/(m^2*K)]
            Heat transfer coefficient, first axis per station

        References
        ----------
        Bartz (1957), pp. 49-51; module reference [1].
        """
        return self._evaluate('hg', temp_wall)

    def alpha(self, temp_wall: FloatOrArray) -> FloatArray:
        """
        Calculate the enthalpy-based heat transfer coefficient, hg / c_p_0, per station.

        Parameters
        ----------
        temp_wall: [K]
            Wall temperature: scalar, or first axis of length n_stations

        Returns
        -------
        alpha: [kg/(m^2*s)]
            Heat transfer coefficient on an enthalpy basis, first axis per station

        References
        ----------
        Bartz (1965), Eqs. 66-67, p. 40; module reference [2].
        """
        return self._evaluate('alpha', temp_wall)

    def enthalpy_wall(self, temp_wall: FloatOrArray) -> FloatArray:
        """
        Get the gas enthalpy at the wall per station.

        Parameters
        ----------
        temp_wall: [K]
            Wall temperature: scalar, or first axis of length n_stations

        Returns
        -------
        enthalpy_wall: [J/kg]
            Gas enthalpy at the wall temperature, first axis per station
        """
        return self._evaluate('enthalpy_wall', temp_wall)

    def heat_flux(self, temp_wall: FloatOrArray) -> FloatArray:
        """
        Calculate the convective heat flux into the wall per station.

        Parameters
        ----------
        temp_wall: [K]
            Wall temperature: scalar, or first axis of length n_stations

        Returns
        -------
        q_wall: [W/m^2]
            Heat flux into the wall (positive from gas to wall), first axis per station

        References
        ----------
        Bartz (1965), Eq. 66, p. 40; module reference [2].
        NASA SP-8087, Table X items 1, 3 and 7, p. 60; module reference [3].
        """
        return self._evaluate('heat_flux', temp_wall)


def _check_enthalpy(enthalpy_calc: float, enthalpy_ref: float, scale: float, what: str) -> None:
    """Raise if a recomputed enthalpy does not reproduce the CEA rocket-solution value.

    Parameters
    ----------
    enthalpy_calc: [J/kg]
        Enthalpy recomputed here
    enthalpy_ref: [J/kg]
        Enthalpy from the CEA rocket solution
    scale: [J/kg]
        Enthalpy scale for the tolerance (cp_fr * T)
    what: [-]
        Description used in the error message
    """
    if abs(enthalpy_calc - enthalpy_ref) > _ENTHALPY_CHECK_RTOL * abs(scale):
        raise RuntimeError(
            f"{what}: recomputed enthalpy {enthalpy_calc:.8g} J/kg does not match the CEA "
            f"rocket solution {enthalpy_ref:.8g} J/kg. The CEA call pattern or units are wrong.")


def wall_enthalpy_table_catalytic(propellant: PropellentMixture,
                                  pressure: float,
                                  wall_temps: FloatArray) -> FloatArray:
    """
    Calculate the equilibrium gas-phase enthalpy at each wall temperature (catalytic wall).

    Condensed species are omitted, so no condensation or deposition at the wall is modelled.
    The CEA call pattern is checked by reproducing the chamber enthalpy with a TP solve.

    Parameters
    ----------
    propellant: [-]
        Solved PropellentMixture
    pressure: [Pa]
        Static pressure at the station (wall pressure)
    wall_temps: [K]
        Wall temperatures

    Returns
    -------
    wall_enthalpies: [J/kg]
        Equilibrium enthalpy at (T_w, p)

    References
    ----------
    Bartz (1965), p. 40: recombination in an equilibrium boundary layer enhances heat transfer;
    Eq. 73, p. 42: with Le = 1 the heat flux is independent of the transport mechanism;
    Eqs. 74-75, pp. 42-43: frozen boundary layer with a catalytic wall, Le = 1, reduces to the
    enthalpy driving potential; module reference [2].
    Chung and Anderson (1961), Summary, p. 1: a highly catalytic wall receives about the heat
    transfer of an equilibrium boundary layer; module reference [4].
    Omitting condensed species and using the edge static pressure at the wall are assumptions
    of this module, not taken from the references.
    """
    cea_result = propellant.solution
    reactants = propellant.get_cea_reactants()
    weights = propellant.cea_weights

    # Full product set: check the TP call reproduces the chamber (HP) solution
    products = propellant.get_cea_products()
    solver_full = cea.EqSolver(products, reactants=reactants, ions=propellant.include_ions)
    soln = cea.EqSolution(solver_full)
    solver_full.solve(soln, cea.TP, float(cea_result.temperature[0]),
                      float(cea_result.pressure[0] / csp.bar), weights)
    if not soln.converged:
        raise RuntimeError("CEA TP check solve at chamber conditions did not converge.")
    _check_enthalpy(soln.enthalpy * csp.kilo, float(cea_result.enthalpy[0]),
                    float(cea_result.cp_fr[0] * cea_result.temperature[0]),
                    "Catalytic wall-enthalpy check (chamber TP)")

    # Gas-phase-only product set for the wall
    condensed = list(products.species_names[solver_full.num_gas:])
    if condensed:
        products = cea.Mixture(species=propellant.get_species(), products_from_reactants=True,
                               omit=condensed, ions=propellant.include_ions)
    solver = cea.EqSolver(products, reactants=reactants, ions=propellant.include_ions)
    soln = cea.EqSolution(solver)

    pressure_bar = pressure / csp.bar
    wall_enthalpies = empty(len(wall_temps))
    for idx, temp in enumerate(wall_temps):
        solver.solve(soln, cea.TP, float(temp), float(pressure_bar), weights)
        if not soln.converged:
            raise RuntimeError(f"CEA TP solve at T = {temp} K, p = {pressure} Pa did not converge.")
        wall_enthalpies[idx] = soln.enthalpy * csp.kilo  # kJ/kg -> J/kg
    return wall_enthalpies


def wall_enthalpy_table_non_catalytic(propellant: PropellentMixture,
                                      station_idx: int,
                                      wall_temps: FloatArray) -> FloatArray:
    """
    Calculate the enthalpy of the frozen edge composition at each wall temperature.

    The edge composition is the CEA station mass fractions, matched by species name to the
    products mixture (RocketSolution.solver is not exposed to Python by the CEA binding). The
    CEA call pattern is checked by reproducing the station enthalpy at the station temperature.

    Parameters
    ----------
    propellant: [-]
        Solved PropellentMixture
    station_idx: [-]
        Index of the station in the CEA solution
    wall_temps: [K]
        Wall temperatures

    Returns
    -------
    wall_enthalpies: [J/kg]
        Frozen-composition enthalpy at T_w

    References
    ----------
    Bartz (1965), p. 40: a chemically frozen boundary layer on a non-catalytic wall has no
    chemical effect on heat transfer; module reference [2].
    Chung and Anderson (1961), Summary, p. 1: with non-catalytic walls the chemical energy of
    the flow does not contribute to heat transfer; module reference [4].
    """
    cea_result = propellant.solution
    products = propellant.get_cea_products()
    mass_fractions = cea_result.raw_solution.mass_fractions
    weights = array([mass_fractions[name][station_idx] if name in mass_fractions else 0.0
                     for name in products.species_names], dtype=float)

    def _enthalpy(temp: float) -> float:
        """Frozen-composition enthalpy [J/kg] at temp [K] (Mixture.calc_property is J/kg)."""
        return float(products.calc_property(cea.ENTHALPY, weights, float(temp)))

    temp_station = float(cea_result.temperature[station_idx])
    _check_enthalpy(_enthalpy(temp_station), float(cea_result.enthalpy[station_idx]),
                    float(cea_result.cp_fr[station_idx] * temp_station),
                    f"Non-catalytic wall-enthalpy check (station {station_idx})")
    return array([_enthalpy(temp) for temp in wall_temps])


def _create_bartz_station(propellant: PropellentMixture,
                             d_throat: float,
                             r_throat_curve: float,
                             station_idx: int,
                             *,
                             wall: WallCatalysis = 'non_catalytic',
                             eta_c_star: float = 1.0,
                             temp_wall_min: float = _TEMP_WALL_MIN_DEFAULT,
                             temp_table_max: float | None = None,
                             n_table: int = _N_TABLE_DEFAULT,
                             omega: float = _DEFAULT_OMEGA) -> BartzParamClass:
    """
    Create a BartzParamClass for one station (see create_bartz_param_class).

    Stagnation properties come from CEA station 0 (infinite-area combustor). T_0/T, A/A*,
    H_e and p_e are the CEA values at station_idx, so the result is consistent with the
    expansion actually solved (equilibrium or frozen at n_frz). To evaluate a position
    along the nozzle, add its area ratio to the CEA solve (subar / supar).

    Parameters
    ----------
    propellant: [-]
        Solved PropellentMixture
    d_throat: [m]
        Throat diameter
    r_throat_curve: [m]
        Radius of curvature of the nozzle contour at the throat
    station_idx: [-]
        Index of the station in the CEA solution (1 is the throat)
    wall: {'catalytic', 'non_catalytic'}, default 'non_catalytic'
        Wall enthalpy model; see the module docstring
    eta_c_star: [1], default 1.0
        c* efficiency, c*_act / c*_th. Scales the recovery temperature by eta_c_star**2
        (SP-8087 Table X item 3, p. 60). hg uses the theoretical CEA c*.
    temp_wall_min: [K], default 200.0
        Lowest wall-enthalpy table temperature
    temp_table_max: [K], optional
        Highest wall-enthalpy table temperature. Defaults to T_0 for a catalytic wall
        (H_eq(T_0, p_e) >= H_0 >= H_aw for p_e <= p_c), and to max(T_0, 6000 K) for a
        non-catalytic wall, whose adiabatic wall temperature can exceed T_0.
    n_table: [-], default 200
        Number of wall-enthalpy table points
    omega: [1]
        Temperature exponent of viscosity equation

    Returns
    -------
    bartz_params: BartzParamClass
        Bartz model for the station

    References
    ----------
    Bartz (1957), pp. 49-51: stagnation properties in hg; module reference [1].
    NASA SP-8087, Table X item 3, p. 60: c* efficiency on the recovery temperature;
    Section 3.1.1.5.1, p. 59: use the maximum achievable c* for a conservative T_r;
    module reference [3].
    """
    cea_result = propellant.solution
    area_rat = float(cea_result.ae_at[station_idx])
    if area_rat <= 0.0:
        raise ValueError(f"Station {station_idx} has A/A* = {area_rat}: it is the "
                         "infinite-area chamber. Add a subsonic area ratio (subar) instead.")
    temp_stag = float(cea_result.temperature[0])
    temp_static = float(cea_result.temperature[station_idx])

    match wall:
        case 'catalytic':
            temp_max = temp_stag if temp_table_max is None else temp_table_max
            wall_temps = linspace(temp_wall_min, temp_max, n_table)
            wall_enthalpies = wall_enthalpy_table_catalytic(
                propellant, float(cea_result.pressure[station_idx]), wall_temps)
        case 'non_catalytic':
            temp_max = (max(temp_stag, _TEMP_FIT_MAX) if temp_table_max is None
                        else temp_table_max)
            wall_temps = linspace(temp_wall_min, temp_max, n_table)
            wall_enthalpies = wall_enthalpy_table_non_catalytic(propellant, station_idx,
                                                                wall_temps)
        case _:
            raise ValueError(f"wall must be 'catalytic' or 'non_catalytic', not {wall!r}")

    return BartzParamClass(
        d_throat=d_throat,
        mu_0=float(cea_result.mu[0]),
        c_p_0=float(cea_result.cp_fr[0]),
        pran_0=float(cea_result.prandtl_fr[0]),
        Pc=float(cea_result.chamber_pressure),
        c_star=float(cea_result.c_star[0]),
        r_throat_curve=r_throat_curve,
        T_0=temp_stag,
        temp_stag_ratio=temp_stag / temp_static,
        area_rat=area_rat,
        enthalpy_stag=float(cea_result.enthalpy[0]),
        enthalpy_static=float(cea_result.enthalpy[station_idx]),
        wall_temps=wall_temps,
        wall_enthalpies=wall_enthalpies,
        eta_c_star=eta_c_star,
        omega=omega)

@overload
def create_bartz_param_class(propellant: PropellentMixture,
                             d_throat: float,
                             r_throat_curve: float,
                             station_idx: int,
                             *,
                             wall: WallCatalysis = ...,
                             eta_c_star: float = ...,
                             temp_wall_min: float = ...,
                             temp_table_max: float | None = ...,
                             n_table: int = ...,
                             omega: float = ...) -> BartzParamClass: ...
@overload
def create_bartz_param_class(propellant: PropellentMixture,
                             d_throat: float,
                             r_throat_curve: float,
                             station_idx: Sequence[int] | IntArray,
                             *,
                             wall: WallCatalysis = ...,
                             eta_c_star: float = ...,
                             temp_wall_min: float = ...,
                             temp_table_max: float | None = ...,
                             n_table: int = ...,
                             omega: float = ...) -> BartzStations: ...
def create_bartz_param_class(propellant: PropellentMixture,
                             d_throat: float,
                             r_throat_curve: float,
                             station_idx: int | Sequence[int] | IntArray,
                             *,
                             wall: WallCatalysis = 'non_catalytic',
                             eta_c_star: float = 1.0,
                             temp_wall_min: float = _TEMP_WALL_MIN_DEFAULT,
                             temp_table_max: float | None = None,
                             n_table: int = _N_TABLE_DEFAULT,
                             omega: float = _DEFAULT_OMEGA) -> BartzParamClass | BartzStations:
    """
    Create Bartz models for one or more stations of a solved CEA rocket problem.

    Stagnation properties come from CEA station 0 (infinite-area combustor). T_0/T, A/A*,
    H_e and p_e are the CEA values at each station, so the result is consistent with the
    expansion actually solved (equilibrium or frozen at n_frz). To evaluate a position
    along the nozzle, add its area ratio to the CEA solve (subar / supar). Each station gets
    its own wall-enthalpy table at its own static pressure.

    Parameters
    ----------
    propellant: [-]
        Solved PropellentMixture
    d_throat: [m]
        Throat diameter
    r_throat_curve: [m]
        Radius of curvature of the nozzle contour at the throat
    station_idx: [-]
        Index, or 1-D sequence of indices, of stations in the CEA solution (1 is the throat)
    wall: {'catalytic', 'non_catalytic'}, default 'non_catalytic'
        Wall enthalpy model; see the module docstring
    eta_c_star: [1], default 1.0
        c* efficiency, c*_act / c*_th. Scales the recovery temperature by eta_c_star**2
        (SP-8087 Table X item 3, p. 60). hg uses the theoretical CEA c*.
    temp_wall_min: [K], default 200.0
        Lowest wall-enthalpy table temperature
    temp_table_max: [K], optional
        Highest wall-enthalpy table temperature. Defaults to T_0 for a catalytic wall
        (H_eq(T_0, p_e) >= H_0 >= H_aw for p_e <= p_c), and to max(T_0, 6000 K) for a
        non-catalytic wall, whose adiabatic wall temperature can exceed T_0.
    n_table: [-], default 200
        Number of wall-enthalpy table points
    omega: [1]
        Temperature exponent of viscosity equation

    Returns
    -------
    bartz_params: BartzParamClass | BartzStations
        BartzParamClass for a scalar station_idx; BartzStations, in the order given, for a
        sequence

    References
    ----------
    Bartz (1957), pp. 49-51: stagnation properties in hg; module reference [1].
    NASA SP-8087, Table X item 3, p. 60: c* efficiency on the recovery temperature;
    Section 3.1.1.5.1, p. 59: use the maximum achievable c* for a conservative T_r;
    module reference [3].
    """
    def _build(idx: object) -> BartzParamClass:
        """Build one station."""
        return _create_bartz_station(propellant, d_throat, r_throat_curve,
                                     _as_station_index(idx), wall=wall, eta_c_star=eta_c_star,
                                     temp_wall_min=temp_wall_min, temp_table_max=temp_table_max,
                                     n_table=n_table, omega=omega)

    if ndim(station_idx) == 0:
        return _build(station_idx)
    indices = asarray(station_idx)
    if indices.ndim != 1:
        raise ValueError(f"station_idx must be an integer or 1-D, got shape {indices.shape}.")
    return BartzStations([_build(idx) for idx in indices])


def _as_station_index(idx: object) -> int:
    """Convert a station index to int, rejecting non-integers.

    Parameters
    ----------
    idx: [-]
        Station index

    Returns
    -------
    idx_int: [-]
        Station index as int
    """
    if isinstance(idx, bool) or not isinstance(idx, (int, integer)):
        raise TypeError(f"station_idx entries must be integers, got {idx!r}.")
    return int(idx)
#endregion


#region Viscosity fits
@overload
def get_mu(temp: float, a: float, b: float) -> float: ...
@overload
def get_mu(temp: FloatArray, a: float, b: float) -> FloatArray: ...
def get_mu(temp: FloatOrArray, a: float, b: float) -> FloatOrArray:
    """Calculate the dynamic viscosity of the fluid at the specified temperature.

    Parameters
    ----------
    temp: [K]
        Temperature of gases

    a: [kg/(m*s*K^b)]
        Coefficient a for the viscosity curve fit.
    b: [1]
        Coefficient b for the viscosity curve fit.

    Returns
    -------
    mu: [kg/m/s]
        Dynamic viscosity
    """
    return a * temp**b

def calc_mu_coeff(temp_array: FloatArray, viscosity_array: FloatArray) -> SimpleNamespace:
    """Calculate the coefficients for the viscosity curve fit.

    Follows the equation set by get_mu, which is mu = a * T^b.

    Parameters
    ----------
    temp_array: [K]
        Array of temperatures.
    viscosity_array: [kg/m/s]
        Array of viscosities.

    Returns
    -------
    mu_coeff: SimpleNamespace
        A SimpleNamespace containing the coefficients 'a' and 'b' for the viscosity curve fit.
    """
    b, log_a = np_polyfit(np_log(temp_array), np_log(viscosity_array), 1)
    mu_coeff = SimpleNamespace(a=float(np_exp(log_a)), b=float(b))

    return mu_coeff

def calc_mu_coeff_from_cea(cea_obj: PropellentMixture, n_pts: int = 100) -> SimpleNamespace:
    """Calculate the coefficients for the viscosity curve fit from CEA results.

    Parameters
    ----------
    cea_obj: PropellentMixture
        An instance of PropellentMixture containing the results from CEA analysis.
    n_pts: int
        Number of points to use for the curve fit.

    Returns
    -------
    mu_coeff: SimpleNamespace
        A SimpleNamespace containing the coefficients 'a' and 'b' for the viscosity curve fit.
    """
    raise NotImplementedError("This function may have errors, and thus is marked as invalid.")
    cea_obj = deepcopy(cea_obj)
    p_c = cea_obj.solution.chamber_pressure

    enthalpy_limits = array([cea_obj.solution.enthalpy[-1], cea_obj.solution.enthalpy[0]])

    mu_stag_arr = empty([n_pts])
    temp_arr = empty([n_pts])
    for idx, enthalpy in enumerate(linspace(enthalpy_limits[0], enthalpy_limits[1], n_pts)):
        cea_obj.solve(p_c=p_c, h_chamb_kj_kg=enthalpy)
        mu_stag_arr[idx] = cea_obj.solution.mu[0]
        temp_arr[idx] = cea_obj.solution.temperature[0]

    return calc_mu_coeff(temp_arr, mu_stag_arr)
#endregion
