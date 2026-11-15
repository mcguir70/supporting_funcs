"""A set of common propellant combinations for convenience in CEA calculations."""
from cea import Reactant

from supporting_funcs.coding.type_hints import FloatOrArray
from supporting_funcs.physics.cea_wrapper import Propellent, PropellentMixture
from supporting_funcs.physics.units import Q_

DEFAULT_TEMPERATURE = 298.15 # K

def get_mon_propellant(percent_no: float = 0.03, temperature: float = 298.15) -> list[Propellent]:
    """Get the reactants for a MON propellant mixture.

    Parameters
    ----------
    percent_no: [1]
        The weight percentage of NO in the mixture.
    temperature: [K]
        The temperature of the reactants.

    Returns
    -------
    reactants: list[Propellent]
        A list of cea_wrapper.Propellent objects representing the reactants.
    """
    no = Propellent(percent_mass=percent_no,
                     name="NO",
                     temperature=temperature)
    n2o4 = Propellent(percent_mass=1-percent_no,
                      name="N2O4(L)",
                      temperature=temperature)
    return [no, n2o4]

def get_peroxide(wt_perc_h2o2: float = 0.90,
                 temperature: float = DEFAULT_TEMPERATURE) -> list[Propellent]:
    """Get the reactants for a given weight percentage of H2O2.

    Parameters
    ----------
    wt_perc_h2o2: float
        The weight percentage of H2O2 in the mixture. Must be 0.90 or 0.96.
    temperature: float
        The temperature of the reactants in Kelvin.

    Returns (dict keys)
    -------
    rho: Q_
        The density of the peroxide.
    reactants: list[Propellant]
        A list of cea_wrapper.Propellent objects representing the reactants.
    """
    propellants = [Propellent(name="H2O2(L)",
                                percent_mass=wt_perc_h2o2,
                                temperature=temperature),
                   Propellent(name="H2O(L)",
                                percent_mass=1.0 - wt_perc_h2o2,
                                temperature=temperature)]
    return propellants

def get_triglyme(temperature: float = 298.15) -> Reactant:
    """Get the reactant for triglyme."""
    return Reactant(
        name="Triglyme",
        formula={"C": 8.0, "H": 18.0, "O": 4.0},
        enthalpy=-676.0,
        enthalpy_units="kJ/mol",
        temperature=temperature,
    )

def get_nabh4(temperature: float = 298.15) -> Reactant:
    """Get the reactant for NaBH4."""
    return Reactant(
        name="NaBH4",
        formula={"NA": 1.0, "H": 4.0, "B": 1.0},
        enthalpy=-191.84,
        enthalpy_units="kJ/mol",
        temperature=temperature,
    )

def h2o2_triglyme(*, pressure_chamber: Q_,
             expansion_ratio: FloatOrArray,
             wt_perc_h2o2: float,
             wt_perc_nabh4: float = 0.06,
             of_ratio: float = 4.0,
             temperature: float = DEFAULT_TEMPERATURE) -> PropellentMixture:
    """Get the propellant mixture for a given weight percentage of H2O2 and triglyme.

    Parameters
    ----------
    pressure_chamber: Q_
        The chamber pressure.
    expansion_ratio: [1]
        The expansion ratio of the nozzle.
    wt_perc_h2o2: [1]
        The weight percentage of H2O2.
    wt_perc_nabh4: [1]
        The weight percentage of NaBH4.
    of_ratio: [1]
        The oxidizer-to-fuel ratio.
    temperature: [K]
        The temperature of the propellants.

    Returns (dict keys)
    -------
    obj: cea_wrapper.PropellentMixture
        The propellant mixture object.
    rho_reac: Q_
        The density of the reactants.
    rho_ox: Q_
        The density of the oxidizer.
    rho_fuel: Q_
        The density of the fuel.
    """
    oxidizers = get_peroxide(wt_perc_h2o2=wt_perc_h2o2, temperature=temperature)
    fuels = [Propellent(name="Triglyme",
                        cea_reactant=get_triglyme(temperature=temperature),
                        percent_mass=1.0 - wt_perc_nabh4,
                        temperature=temperature),
             Propellent(name="NaBH4",
                        cea_reactant=get_nabh4(temperature=temperature),
                        percent_mass=wt_perc_nabh4,
                        temperature=temperature)]

    propellant_mixture = PropellentMixture(oxidizers=oxidizers,
                                           fuels=fuels,
                                           o_f_ratio=of_ratio)

    propellant_mixture.solve(p_c=pressure_chamber.m_as("Pa"),
                             ae_at=expansion_ratio,
                             )

    return propellant_mixture
