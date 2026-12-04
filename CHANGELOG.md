# Changelog
Note for the 0.X.X branch, semantic versioning is not followed.

## 0.1.5
Connor McGuire
### Bartz rework (breaking)
1. Heat flux now uses an enthalpy driving potential 
    - (Bartz 1965, NASA NTRS 19650013685, Eq. 66, p. 40), q = (hg / cp_0) * (H_w(T_r) - H_w(T_w)). H_aw = H_e + Pr_0^(1/3) (H_0 - H_e); T_aw solves H_w(T_aw) = H_aw; T_r = eta_c*^2 T_aw (NASA SP-8087 Table X item 3, p. 60). Reduces exactly to SP-8087 Table X item 1, q = hg (T_r - T_w), for a calorically perfect gas.
2. Wall enthalpy model selected with wall='catalytic' (equilibrium gas-phase enthalpy at T_w, p_e; default) or wall='non_catalytic' (frozen edge composition at T_w). The previous form, hg (T_aw - T_w) with cp_eq / Pr_eq, overpredicted hg up to 4.3x (rp_1131_11 case); frozen cp with a delta-T potential omits recombination heat.
3. Transport properties are always frozen (cp_fr, Pr_fr). T_0/T, A/A*, H_e and p_e come from the CEA station, not from gamma_s and Mach.
create_bartz_param_class now takes the PropellentMixture and a station_idx (was CEAOutput, mach, area_rat).
4. Added eta_c_star (scales the recovery temperature by eta^2 per SP-8087 Table X item 3, p. 60; hg uses the theoretical c*), temp_wall_min, temp_table_max, n_table.
5. BartzParamClass is keyword-only, per station, and requires temp_stag_ratio and the wall-enthalpy table. New methods: hg, alpha, enthalpy_wall, heat_flux, temp_adiabatic_wall, wall_temp_range. Removed heat_flux_with_temp_variables, bartz_with_temp_variables(_imp) methods and Tr_scalar.
6. calc_hg_bartz(_imp) and bartz_gen_temp_variables(_imp) take temp_stag_ratio instead of gamma and mach. bartz_gen_temp_variables(_imp) no longer return a recovery scalar. Removed module-level bartz_with_temp_variables.
The wall-enthalpy builders check themselves against the CEA rocket solution and raise if the CEA call pattern or units are wrong.

BartzBoundaryCondition: infinite_temperature is now the recovery temperature T_r; compute_heat_flux no longer takes gas_temperature; added wall, eta_c_star, temp_wall_min.  
T_aw is root-solved on the wall-enthalpy table, so q(T_r) = 0 exactly; BartzParamClass raises at construction if H_aw is outside the table.  

Source citations with page and equation numbers in the bartz.py docstrings (Bartz 1957; Bartz 1965; NASA SP-8087; NASA TN D-350).  
create_bartz_param_class accepts a 1-D sequence/array of station indices and returns a BartzStations container (station-wise hg, alpha, enthalpy_wall, heat_flux; per-station temp_recovery etc. as arrays).  
Added tests/physics/test_bartz.py.  

## 0.1.4
Connor McGuire
### 2026-11-15
Breaking Change: In physics.units, UREG has been updated to ureg. This is to avoid confusion due to the fact that ureg is an instance of a class.
Added to cea_wrapper.py the ability to get cp_fr or cp_eq, along with the ability to select n_frz.
Added a cea_propellants.py file to the physics module. This file contains a set of common propellant combinations for convenience in CEA calculations.

## 0.1.3
Connor McGuire
### 2026-10-27
Changed the get_nozzle_curve function to include the setting of the chamber length

## 0.1.2
Connor McGuire
### 2026-10-26
Corrected cea_wrapper for how many dimensions to use when ndarrays are passed in. This was causing a bug when passing in 1D arrays to the CEA solver, where 2D arrays were generated.
Added steady state functions to fluids.py
Added some testing for fluids.py in test_fluids.py

## 0.1.1
Connor McGuire
### 2026-10-23
Corrected further Bartz function unit errors.

## 0.1.0
Connor McGuire
### 2026-10-18
Corrected some issues with Bartz function calculations (Unit errors).
Updated thermals to be able to return the temperature distribution for each leaf layer instead of just the top-level layers.
Steady State Temperature Distribution was corrected for sign errors.

## 0.0.A
Connor McGuire
### 2026-10-17
Changed compute_steady_state_temperature_distribution to return all surfaces instead of just the inner boundary temperature.
Formatting changes to many files to bring into compliance with ruff.
Removed TODO: XXX from ruff checks for git commit checks, but left them in the .toml. This allows for the TODOs to be seen in the code, but not block commits.

## 0.0.9
Connor McGuire
### 2026-10-15
Updated formatting on a number of files
Changed Ae_At to area_ratio in compressible_flow.py for consistency with other functions

## 0.0.8
Connor McGuire
### 2026-10-14
bartz.py: Added a new function set to calculate the viscosity coefficient for a given CEAOutput object mu(T) = a * T^b.
cea_wrapper.py: made h_chamb_kj_kg an optional argument for the solve function, and gave PropellentMixture.cea_h_chamb so that iteration is easier.
nozzle.py: added a new function to calculate a parabolic nozzle
thermals.py: added a new function to calculate the inner boundary temperature and heat flux for a 1-D resistor network

## 0.0.7
Connor McGuire
### 2026-10-14
Updated bartz.py to utilize cea_wrapper.py (instead of the old CEA2 wrapper). 
Updated cea_wrapper.py to allow calculation of transport properties (enabled by default) and added some mole ratio capabilities.
Added some support to test_cea_wrapper for new functions (not full coverage yet).

## 0.0.6
Connor McGuire
### 2026-10-12
Removed the cea_wrapper.pyi file. All of the overload type hints have been added directly to the cea_wrapper.py file, so the pyi file is no longer necessary (.pyi was missing some .py functions so this way there is no longer a mismatch).

## 0.0.5
Connor McGuire
### 2026-10-05
Added cea_wrapper.py under physics. This allows for the use of the CEA solver in Python.

## 0.0.4
Connor McGuire
### 2026-10-04
Added a matplotlib type alias to the type_hints module, and updated the format_plot function to use this more accurate type hint.

## 0.0.3
Connor McGuire
### 2026-10-02
Added a few type aliases to the type_hints module.

## 0.0.2
Connor McGuire
### Sep 2026
Added a get_altitude_equivalent function to the atmosphere model. This function returns the altitude equivalent of a given pressure value.
Minor edits to the docstrings

## 0.0.1
Connor McGuire
### Sep 2026
Corrected Dynamic vs Kinematic properties in the atmosphere model.

## 0.0.0
Connor McGuire
### Aug 2026
Start of versioning. This is the first version of the changelog.