"""
Convert best-fit values into the units a VPLanet input file declares.

During a fit, vplanet_inference converts every parameter to SI and forces
SI unit lines into the files it runs. The *_maxlev.in files keep the
template's own unit lines, so each best-fit value must be expressed in
those units instead. The factors below are VPLanet's own (vplanet.h and
control.c), so VPLanet reads back exactly the SI value the fit used.
"""

from pathlib import Path
from typing import Dict, List, Optional

import astropy.units as u

# VPLanet constants (src/vplanet.h)
D_MSUN = 1.988416e30
D_MEARTH = 5.972186e24
D_MJUP = 1.898130e27
D_MNEP = 1.0244e26
D_RSUN = 6.957e8
D_REARTH = 6.3781e6
D_RJUP = 7.1492e7
D_AUM = 1.49597870700e11
D_YEARSEC = 3.15576e7
D_DAYSEC = 86400.0
D_DEGRAD = 0.017453292519444445
# VPLanet converts Celsius to Kelvin by adding 273, not 273.15 (fdUnitsTemp)
D_VPLANET_CELSIUS_OFFSET = 273.0

# VPLanet matches only the first letter of each sUnit* value (options.c)
DICT_MASS_FACTORS = {'g': 1e-3, 'k': 1.0, 's': D_MSUN, 'e': D_MEARTH,
                     'j': D_MJUP, 'n': D_MNEP}
DICT_LENGTH_FACTORS = {'c': 0.01, 'm': 1.0, 'k': 1000.0, 's': D_RSUN,
                       'e': D_REARTH, 'j': D_RJUP, 'a': D_AUM}
DICT_TIME_FACTORS = {'s': 1.0, 'd': D_DAYSEC, 'y': D_YEARSEC,
                     'm': 1e6 * D_YEARSEC, 'g': 1e9 * D_YEARSEC}
DICT_ANGLE_FACTORS = {'r': 1.0, 'd': D_DEGRAD}
SET_TEMPERATURE_LETTERS = {'k', 'c', 'f'}

DICT_UNIT_OPTIONS = {
    'sUnitMass': ('mass', DICT_MASS_FACTORS),
    'sUnitLength': ('length', DICT_LENGTH_FACTORS),
    'sUnitTime': ('time', DICT_TIME_FACTORS),
    'sUnitAngle': ('angle', DICT_ANGLE_FACTORS),
    'sUnitTemp': ('temperature', None),
}
# VPLanet's defaults when no file sets a unit (options.c)
DICT_DEFAULT_LETTERS = {'mass': 'g', 'length': 'c', 'time': 's',
                        'angle': 'r', 'temperature': 'k'}
DICT_BASE_TO_DIMENSION = {u.kg: 'mass', u.m: 'length', u.s: 'time',
                          u.rad: 'angle', u.K: 'temperature'}


def fdictReadUnitLetters(pathInputFile: Path) -> Dict[str, str]:
    """Return {dimension: first letter} for each sUnit* line in a file."""
    dictLetters = {}
    if pathInputFile is None or not Path(pathInputFile).exists():
        return dictLetters
    with open(pathInputFile, 'r') as fileHandle:
        for sLine in fileHandle:
            listTokens = sLine.split('#')[0].split()
            if len(listTokens) < 2 or listTokens[0] not in DICT_UNIT_OPTIONS:
                continue
            sDimension = DICT_UNIT_OPTIONS[listTokens[0]][0]
            dictLetters[sDimension] = listTokens[1][0].lower()
    return dictLetters


def fdictUnitSystemForFile(pathPrimaryFile: Optional[Path],
                           pathBodyFile: Optional[Path]) -> Dict[str, str]:
    """Return the unit letters VPLanet applies to one input file.

    VPLanet takes a unit from the primary file when it is set there,
    otherwise from the body file, otherwise its built-in default.
    """
    dictPrimary = fdictReadUnitLetters(pathPrimaryFile)
    dictBody = {}
    if pathBodyFile is not None and pathBodyFile != pathPrimaryFile:
        dictBody = fdictReadUnitLetters(pathBodyFile)
    dictSystem = {}
    for sDimension, sDefault in DICT_DEFAULT_LETTERS.items():
        dictSystem[sDimension] = dictPrimary.get(
            sDimension, dictBody.get(sDimension, sDefault))
    return dictSystem


def fdFactorToSi(sDimension: str, sLetter: str) -> float:
    """Return how many SI units one template unit of a dimension holds."""
    for sOption, (sName, dictFactors) in DICT_UNIT_OPTIONS.items():
        if sName != sDimension or dictFactors is None:
            continue
        if sLetter not in dictFactors:
            raise ValueError(
                f"{sOption} value starting with '{sLetter}' is not a "
                f"unit VPLanet recognizes.")
        return dictFactors[sLetter]
    raise ValueError(f"No VPLanet unit factor for dimension '{sDimension}'.")


def fquantityPhysical(dValue: float, unitUser) -> u.Quantity:
    """Return the best-fit value as a physical (non-logarithmic) quantity."""
    if isinstance(unitUser, u.function.logarithmic.DexUnit):
        return (dValue * unitUser).physical
    if unitUser is None:
        return dValue * u.dimensionless_unscaled
    return dValue * unitUser


def fbIsPureTemperature(unitUser) -> bool:
    """True when a unit measures temperature alone (K, deg_C, deg_F)."""
    try:
        return unitUser.physical_type == 'temperature'
    except AttributeError:
        return False


def fdTemperatureInTemplateUnits(quantityValue, sLetter: str) -> float:
    """Convert a temperature to the template's unit as VPLanet reads it."""
    dKelvin = quantityValue.to(
        u.K, equivalencies=u.temperature()).value
    if sLetter == 'k':
        return dKelvin
    if sLetter == 'c':
        return dKelvin - D_VPLANET_CELSIUS_OFFSET
    print("  Warning: VPLanet reads Fahrenheit input as 273 K whatever "
          "its value (integer division in fdUnitsTemp); set sUnitTemp K "
          "to run this file as fitted.")
    return (dKelvin - D_VPLANET_CELSIUS_OFFSET) * 1.8 + 32.0


def fdConvertToTemplateUnits(dValue: float, unitUser,
                             dictUnitSystem: Dict[str, str],
                             sParamName: str = '') -> float:
    """Express a best-fit value in the units of the file it is written to.

    The value is taken to SI exactly as vplanet_inference does during the
    fit, then divided by the template's unit for each SI base dimension
    (for example Msun * AU^2 / yr^3 for a luminosity).
    """
    quantityValue = fquantityPhysical(dValue, unitUser)
    if fbIsPureTemperature(quantityValue.unit):
        return fdTemperatureInTemplateUnits(
            quantityValue, dictUnitSystem['temperature'])
    unitDecomposed = quantityValue.unit.decompose()
    dSiValue = quantityValue.value * unitDecomposed.scale
    dFactor = 1.0
    for unitBase, dPower in zip(unitDecomposed.bases, unitDecomposed.powers):
        if unitBase not in DICT_BASE_TO_DIMENSION:
            print(f"  Warning: {sParamName} has unit {unitUser}, which "
                  f"has no VPLanet equivalent; writing its SI value.")
            return dSiValue
        sDimension = DICT_BASE_TO_DIMENSION[unitBase]
        if sDimension == 'temperature':
            dFactor *= fdTemperatureScale(dictUnitSystem['temperature']) ** dPower
            continue
        dFactor *= fdFactorToSi(sDimension, dictUnitSystem[sDimension]) ** dPower
    return dSiValue / dFactor


def fdTemperatureScale(sLetter: str) -> float:
    """Kelvin per template degree, for temperature inside a compound unit."""
    if sLetter == 'f':
        return 5.0 / 9.0
    return 1.0


def flistReadBodyFiles(pathPrimaryFile: Path) -> List[str]:
    """Return the saBodyFiles entries of a primary file, following '$' lines."""
    if not Path(pathPrimaryFile).exists():
        return []
    listBodyFiles = []
    bInBodyList = False
    with open(pathPrimaryFile, 'r') as fileHandle:
        for sLine in fileHandle:
            listTokens = sLine.split('#')[0].split()
            if not listTokens:
                continue
            if listTokens[0] == 'saBodyFiles':
                bInBodyList = True
                listTokens = listTokens[1:]
            elif not bInBodyList:
                continue
            bContinues = bool(listTokens) and listTokens[-1] == '$'
            listBodyFiles.extend(s for s in listTokens if s != '$')
            bInBodyList = bContinues
    return listBodyFiles
