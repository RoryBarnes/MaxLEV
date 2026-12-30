"""Tests that *_maxlev.in files hold each best-fit value in the file's units.

The fit runs VPLanet in SI (vplanet_inference converts every parameter and
forces SI unit lines), but the *_maxlev.in files keep the template's unit
lines. These tests write one parameter at a time under each kind of unit
and check the number VPLanet will read back. Expected values use VPLanet's
own constants from src/vplanet.h, written out here as literals.
"""

import math
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import astropy.units as u
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from maxlev.config import ParameterConfig
from maxlev.output import (
    _fsFormatValue,
    fnGenerateMaxLEVInputFiles,
    fnSaveResults,
)
from maxlev.vplanetunits import (
    fdictUnitSystemForFile,
    flistReadBodyFiles,
)

# VPLanet constants (src/vplanet.h), independent of maxlev/vplanetunits.py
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


def fconfigMake(sInpath, listParameters, sVplFile='vpl.in'):
    """Return a minimal config object for fnGenerateMaxLEVInputFiles."""
    return SimpleNamespace(vplanet={'inpath': str(sInpath),
                                    'vplfile': sVplFile},
                           parameters=listParameters)


def fdReadOption(pathFile, sOption):
    """Return the numeric value of one option in an input file."""
    for sLine in Path(pathFile).read_text().splitlines():
        listTokens = sLine.split('#')[0].split()
        if listTokens and listTokens[0] == sOption:
            return float(listTokens[1])
    raise KeyError(f"{sOption} not found in {pathFile}")


def fdGeneratedValue(pathTmp, sUnitLines, sParamName, dValue, sUnits,
                     sTemplateValue='1.0'):
    """Write one parameter under sUnitLines and return what VPLanet reads."""
    (pathTmp / 'vpl.in').write_text(
        f"sSystemName test\nsaBodyFiles body.in\n{sUnitLines}\n"
        "dStopTime 1.0\n")
    (pathTmp / 'body.in').write_text(
        f"sName body\n{sParamName} {sTemplateValue}  # template value\n")
    config = fconfigMake(pathTmp, [ParameterConfig(
        name=f'body.{sParamName}', bounds=(0.0, 1.0), units=sUnits)])
    fnGenerateMaxLEVInputFiles(np.array([dValue]), config)
    return fdReadOption(pathTmp / 'body_maxlev.in', sParamName)


LIST_MASS_CASES = [
    ('sUnitMass solar', 'Msun', 0.19, 0.19 * u.Msun.to(u.kg) / D_MSUN),
    ('sUnitMass kg', 'Msun', 1.0, u.Msun.to(u.kg)),
    ('sUnitMass Earth', 'Mearth', 2.0, 2.0 * u.Mearth.to(u.kg) / D_MEARTH),
    ('sUnitMass Jupiter', 'Mjup', 1.0, u.Mjup.to(u.kg) / D_MJUP),
    ('sUnitMass Neptune', 'kg', D_MNEP, 1.0),
    ('sUnitMass grams', 'kg', 1.0, 1000.0),
    ('', 'kg', 1.0, 1000.0),  # VPLanet's default mass unit is grams
]

LIST_LENGTH_CASES = [
    ('sUnitLength aU', 'au', 0.0153, 0.0153 * u.au.to(u.m) / D_AUM),
    ('sUnitLength m', 'au', 1.0, u.au.to(u.m)),
    ('sUnitLength km', 'm', 5000.0, 5.0),
    ('sUnitLength cm', 'm', 1.0, 100.0),
    ('sUnitLength Earth', 'Rearth', 1.1, 1.1 * u.Rearth.to(u.m) / D_REARTH),
    ('sUnitLength solar', 'Rsun', 0.2, 0.2 * u.Rsun.to(u.m) / D_RSUN),
    ('sUnitLength Jupiter', 'Rjup', 1.0, u.Rjup.to(u.m) / D_RJUP),
    ('', 'm', 1.0, 100.0),  # VPLanet's default length unit is cm
]

LIST_TIME_CASES = [
    ('sUnitTime YEAR', 'Gyr', 0.519689, 0.519689e9),
    ('sUnitTime Myr', 'Gyr', 1.5, 1500.0),
    ('sUnitTime Gyr', 'yr', 2.0e9, 2.0),
    ('sUnitTime day', 'yr', 1.0, 365.25),
    ('sUnitTime sec', 'day', 1.0, D_DAYSEC),
    ('', 'yr', 1.0, D_YEARSEC),  # VPLanet's default time unit is seconds
]

LIST_ANGLE_CASES = [
    ('sUnitAngle d', 'deg', 23.5, 23.5 * (math.pi / 180.0) / D_DEGRAD),
    ('sUnitAngle rad', 'deg', 180.0, math.pi),
    ('sUnitAngle degrees', 'rad', math.pi, math.pi / D_DEGRAD),
    ('', 'deg', 90.0, math.pi / 2.0),  # VPLanet's default is radians
]

LIST_TEMPERATURE_CASES = [
    ('sUnitTemp K', 'kelvin', 3000.0, 3000.0),
    ('sUnitTemp K', 'celsius', 25.0, 298.15),
    # VPLanet adds 273 (not 273.15) to Celsius input, so 300 K is 27 C
    ('sUnitTemp Celsius', 'kelvin', 300.0, 27.0),
    ('sUnitTemp C', 'celsius', 25.0, 25.15),
    ('', 'kelvin', 288.0, 288.0),  # VPLanet's default is Kelvin
]

LIST_DIMENSIONLESS_CASES = [
    ('sUnitMass solar', 'dimensionless', 1.179447, 1.179447),
    ('sUnitMass solar', '', 0.5, 0.5),
    ('sUnitMass solar', 'dex(dimensionless)', -2.910744, 10.0 ** -2.910744),
    ('sUnitMass solar', 'percent', 30.0, 0.3),
]

S_SOLAR_SYSTEM_UNITS = "sUnitMass solar\nsUnitLength aU\nsUnitTime YEAR"
D_POWER_UNIT = D_MSUN * D_AUM ** 2 / D_YEARSEC ** 3

LIST_DERIVED_CASES = [
    (S_SOLAR_SYSTEM_UNITS, 'Lsun', 0.003, 0.003 * u.Lsun.to(u.W) / D_POWER_UNIT),
    (S_SOLAR_SYSTEM_UNITS, 'dex(Lsun)', -3.0, 1e-3 * u.Lsun.to(u.W) / D_POWER_UNIT),
    ("sUnitLength aU\nsUnitTime day", 'km/s', 30.0,
     30.0e3 / (D_AUM / D_DAYSEC)),
    ("sUnitMass kg\nsUnitLength m", 'g/cm3', 5.5, 5500.0),
]


@pytest.mark.parametrize("sUnitLines, sUnits, dValue, dExpected",
                         LIST_MASS_CASES)
def test_mass_written_in_template_units(tmp_path, sUnitLines, sUnits,
                                        dValue, dExpected):
    """Masses are written in sUnitMass, using VPLanet's mass constants."""
    dWritten = fdGeneratedValue(tmp_path, sUnitLines, 'dMass', dValue, sUnits)
    assert dWritten == pytest.approx(dExpected, rel=1e-10)


@pytest.mark.parametrize("sUnitLines, sUnits, dValue, dExpected",
                         LIST_LENGTH_CASES)
def test_length_written_in_template_units(tmp_path, sUnitLines, sUnits,
                                          dValue, dExpected):
    """Lengths are written in sUnitLength, using VPLanet's constants."""
    dWritten = fdGeneratedValue(tmp_path, sUnitLines, 'dSemi', dValue, sUnits)
    assert dWritten == pytest.approx(dExpected, rel=1e-10)


@pytest.mark.parametrize("sUnitLines, sUnits, dValue, dExpected",
                         LIST_TIME_CASES)
def test_time_written_in_template_units(tmp_path, sUnitLines, sUnits,
                                        dValue, dExpected):
    """Times are written in sUnitTime (Julian years, as VPLanet uses)."""
    dWritten = fdGeneratedValue(tmp_path, sUnitLines, 'dSatXUVTime',
                                dValue, sUnits)
    assert dWritten == pytest.approx(dExpected, rel=1e-10)


@pytest.mark.parametrize("sUnitLines, sUnits, dValue, dExpected",
                         LIST_ANGLE_CASES)
def test_angle_written_in_template_units(tmp_path, sUnitLines, sUnits,
                                         dValue, dExpected):
    """Angles are written in sUnitAngle, using VPLanet's DEGRAD."""
    dWritten = fdGeneratedValue(tmp_path, sUnitLines, 'dObliquity',
                                dValue, sUnits)
    assert dWritten == pytest.approx(dExpected, rel=1e-10)


@pytest.mark.parametrize("sUnitLines, sUnits, dValue, dExpected",
                         LIST_TEMPERATURE_CASES)
def test_temperature_written_in_template_units(tmp_path, sUnitLines, sUnits,
                                               dValue, dExpected):
    """Temperatures are written in sUnitTemp, offset as VPLanet reads it."""
    dWritten = fdGeneratedValue(tmp_path, sUnitLines, 'dTMan', dValue, sUnits)
    assert dWritten == pytest.approx(dExpected, rel=1e-10)


def test_fahrenheit_template_warns(tmp_path, capsys):
    """A Fahrenheit template warns, since VPLanet misreads Fahrenheit input."""
    dWritten = fdGeneratedValue(tmp_path, 'sUnitTemp F', 'dTMan', 300.0,
                                'kelvin')
    assert dWritten == pytest.approx((300.0 - 273.0) * 1.8 + 32.0)
    assert 'Fahrenheit' in capsys.readouterr().out


@pytest.mark.parametrize("sUnitLines, sUnits, dValue, dExpected",
                         LIST_DIMENSIONLESS_CASES)
def test_dimensionless_and_dex_written_as_physical_values(
        tmp_path, sUnitLines, sUnits, dValue, dExpected):
    """Dimensionless values pass through; dex values are un-logged."""
    dWritten = fdGeneratedValue(tmp_path, sUnitLines, 'dSatXUVFrac',
                                dValue, sUnits)
    assert dWritten == pytest.approx(dExpected, rel=1e-10)


@pytest.mark.parametrize("sUnitLines, sUnits, dValue, dExpected",
                         LIST_DERIVED_CASES)
def test_derived_units_combine_template_base_units(
        tmp_path, sUnitLines, sUnits, dValue, dExpected):
    """Compound units are built from the template's mass, length and time."""
    dWritten = fdGeneratedValue(tmp_path, sUnitLines, 'dLuminosity',
                                dValue, sUnits)
    assert dWritten == pytest.approx(dExpected, rel=1e-10)


def test_unit_without_vplanet_equivalent_writes_si_and_warns(tmp_path,
                                                             capsys):
    """A unit outside mass/length/time/angle/temperature keeps its SI value."""
    dWritten = fdGeneratedValue(tmp_path, '', 'dCurrent', 2.0, 'mA')
    assert dWritten == pytest.approx(2.0e-3)
    assert 'no VPLanet equivalent' in capsys.readouterr().out


def test_negative_template_value_replaced_by_template_unit_value(tmp_path):
    """A template's negative custom-unit value gives way to template units."""
    dWritten = fdGeneratedValue(tmp_path, 'sUnitTime YEAR', 'dSatXUVTime',
                                0.5, 'Gyr', sTemplateValue='-1.0')
    assert dWritten == pytest.approx(5.0e8, rel=1e-12)


class TestUnitSystem:
    """VPLanet's rules for which unit applies to which file."""

    def test_primary_units_apply_to_body_files(self, tmp_path):
        """Units set in the primary file govern every body file."""
        (tmp_path / 'vpl.in').write_text(
            "sUnitMass solar\nsUnitLength aU\nsUnitTime YEARS\n"
            "sUnitAngle d\nsUnitTemp K\n")
        (tmp_path / 'star.in').write_text("sName star\n")
        dictSystem = fdictUnitSystemForFile(tmp_path / 'vpl.in',
                                            tmp_path / 'star.in')
        assert dictSystem == {'mass': 's', 'length': 'a', 'time': 'y',
                              'angle': 'd', 'temperature': 'k'}

    def test_body_units_used_when_primary_is_silent(self, tmp_path):
        """A body file may set a unit the primary file leaves unset."""
        (tmp_path / 'vpl.in').write_text("sUnitTime YEAR\n")
        (tmp_path / 'earth.in').write_text("sUnitMass Earth\nsUnitLength km\n")
        dictSystem = fdictUnitSystemForFile(tmp_path / 'vpl.in',
                                            tmp_path / 'earth.in')
        assert dictSystem['mass'] == 'e'
        assert dictSystem['length'] == 'k'
        assert dictSystem['time'] == 'y'

    def test_vplanet_defaults_when_no_file_sets_units(self, tmp_path):
        """With no sUnit lines, VPLanet uses grams, cm, s, radians, Kelvin."""
        (tmp_path / 'vpl.in').write_text("sSystemName test\n")
        (tmp_path / 'body.in').write_text("sName body\n")
        dictSystem = fdictUnitSystemForFile(tmp_path / 'vpl.in',
                                            tmp_path / 'body.in')
        assert dictSystem == {'mass': 'g', 'length': 'c', 'time': 's',
                              'angle': 'r', 'temperature': 'k'}

    def test_unrecognized_unit_raises(self, tmp_path):
        """An sUnit value VPLanet would reject is reported, not guessed."""
        (tmp_path / 'vpl.in').write_text(
            "saBodyFiles body.in\nsUnitMass zorg\n")
        (tmp_path / 'body.in').write_text("sName body\ndMass 1.0\n")
        config = fconfigMake(tmp_path, [ParameterConfig(
            name='body.dMass', bounds=(0.0, 1.0), units='Msun')])
        with pytest.raises(ValueError, match='sUnitMass'):
            fnGenerateMaxLEVInputFiles(np.array([0.5]), config)


def test_read_body_files_follows_continuation_lines(tmp_path):
    """saBodyFiles may continue across lines that end in '$'."""
    (tmp_path / 'vpl.in').write_text(
        "sSystemName ss\nsaBodyFiles sun.in mercury.in $  # first line\n"
        "            venus.in earth.in\nsUnitMass solar\n")
    assert flistReadBodyFiles(tmp_path / 'vpl.in') == [
        'sun.in', 'mercury.in', 'venus.in', 'earth.in']


def fnWriteStellarTemplates(pathTmp, dAgeYears=1.0e6, iDigits=6):
    """Write a GJ 1132-like stellar template in solar/AU/year units."""
    (pathTmp / 'vpl.in').write_text(
        "sSystemName gj1132\niVerbose 0\nbOverwrite 1\n"
        "saBodyFiles star.in  # the host star\n"
        "sUnitMass solar\nsUnitLength aU\nsUnitTime YEAR\nsUnitAngle d\n"
        f"sUnitTemp K\nbDoLog 1\niDigits {iDigits}\ndMinValue 1e-10\n"
        "bDoForward 1\nbVarDt 1\ndEta 1.0e-2\n"
        "dStopTime 8.0e9\ndOutputTime 1.0e7\n")
    (pathTmp / 'star.in').write_text(
        "sName star\nsaModules stellar\ndMass 0.181  # Msun\n"
        f"dRotPeriod -1.0\ndAge {dAgeYears:.1e}  # yr\n"
        "sStellarModel baraffe\nbHaltEndBaraffeGrid 0\n"
        "sMagBrakingModel matt\ndSatXUVFrac 1.0e-3\n"
        "dSatXUVTime -1.0  # negative -> Gyr\ndXUVBeta 1.23\n"
        "saOutputOrder Time -Luminosity -LXUVStellar\n")


def flistGj1132Parameters():
    """The five GJ 1132 parameters fitted in the A13 pipeline step."""
    return [
        ParameterConfig(name='star.dMass', bounds=(0.17, 0.22), units='Msun'),
        ParameterConfig(name='star.dSatXUVFrac', bounds=(-5.0, -1.0),
                        units='dex(dimensionless)'),
        ParameterConfig(name='star.dSatXUVTime', bounds=(0.1, 6.0),
                        units='Gyr'),
        ParameterConfig(name='vpl.dStopTime', bounds=(1.0, 12.0),
                        units='Gyr'),
        ParameterConfig(name='star.dXUVBeta', bounds=(0.4, 2.1),
                        units='dimensionless'),
    ]


DA_GJ1132_BEST = np.array([0.193923, -2.910744, 0.519689, 7.177103, 1.179447])


class TestGj1132Regression:
    """The case that exposed the bug: Msun, dex and Gyr in a solar/AU/yr file."""

    def test_star_values_in_template_units(self, tmp_path):
        """star_maxlev.in holds the physical values VPLanet expects."""
        fnWriteStellarTemplates(tmp_path)
        config = fconfigMake(tmp_path, flistGj1132Parameters())
        fnGenerateMaxLEVInputFiles(DA_GJ1132_BEST, config)
        pathStar = tmp_path / 'star_maxlev.in'
        assert fdReadOption(pathStar, 'dMass') == pytest.approx(
            0.193923 * u.Msun.to(u.kg) / D_MSUN, rel=1e-10)
        assert fdReadOption(pathStar, 'dSatXUVFrac') == pytest.approx(
            10.0 ** -2.910744, rel=1e-10)
        assert fdReadOption(pathStar, 'dSatXUVTime') == pytest.approx(
            0.519689e9, rel=1e-10)
        assert fdReadOption(pathStar, 'dXUVBeta') == pytest.approx(1.179447)

    def test_stop_time_in_template_years(self, tmp_path):
        """vpl_maxlev.in holds dStopTime in years, not in Gyr."""
        fnWriteStellarTemplates(tmp_path)
        config = fconfigMake(tmp_path, flistGj1132Parameters())
        fnGenerateMaxLEVInputFiles(DA_GJ1132_BEST, config)
        assert fdReadOption(tmp_path / 'vpl_maxlev.in', 'dStopTime') == \
            pytest.approx(7.177103e9, rel=1e-10)


class TestRunnableFileSet:
    """The generated files form a set VPLanet can run as the best fit."""

    def test_output_time_matches_fitted_stop_time(self, tmp_path):
        """dOutputTime follows a fitted dStopTime, as during the fit."""
        fnWriteStellarTemplates(tmp_path)
        config = fconfigMake(tmp_path, flistGj1132Parameters()[3:4])
        fnGenerateMaxLEVInputFiles(np.array([7.177103]), config)
        pathVpl = tmp_path / 'vpl_maxlev.in'
        assert fdReadOption(pathVpl, 'dOutputTime') == \
            fdReadOption(pathVpl, 'dStopTime')

    def test_output_time_kept_when_stop_time_not_fitted(self, tmp_path):
        """Without a fitted dStopTime, the template's dOutputTime stays."""
        fnWriteStellarTemplates(tmp_path)
        config = fconfigMake(tmp_path, flistGj1132Parameters()[:1])
        fnGenerateMaxLEVInputFiles(np.array([0.2]), config)
        assert fdReadOption(tmp_path / 'vpl_maxlev.in', 'dOutputTime') == 1.0e7

    def test_primary_written_and_points_at_generated_bodies(self, tmp_path):
        """vpl_maxlev.in exists and its saBodyFiles names star_maxlev.in."""
        fnWriteStellarTemplates(tmp_path)
        config = fconfigMake(tmp_path, flistGj1132Parameters()[:1])
        listGenerated = fnGenerateMaxLEVInputFiles(np.array([0.2]), config)
        assert str(tmp_path / 'vpl_maxlev.in') in listGenerated
        assert flistReadBodyFiles(tmp_path / 'vpl_maxlev.in') == [
            'star_maxlev.in']

    def test_untouched_bodies_keep_their_names(self, tmp_path):
        """Bodies with nothing to change stay as their original files."""
        (tmp_path / 'vpl.in').write_text(
            "saBodyFiles star.in $\n  b.in  # planet\nsUnitMass solar\n")
        (tmp_path / 'star.in').write_text("sName star\ndMass 0.2\n")
        (tmp_path / 'b.in').write_text("sName b\ndMass -1.0\n")
        config = fconfigMake(tmp_path, [ParameterConfig(
            name='star.dMass', bounds=(0.1, 0.3), units='Msun')])
        fnGenerateMaxLEVInputFiles(np.array([0.19]), config)
        assert not (tmp_path / 'b_maxlev.in').exists()
        assert flistReadBodyFiles(tmp_path / 'vpl_maxlev.in') == [
            'star_maxlev.in', 'b.in']

    def test_initial_age_set_from_time_init(self, tmp_path):
        """dAge is the age vplanet_inference started the fitted model at."""
        fnWriteStellarTemplates(tmp_path, dAgeYears=1.0e6)
        config = fconfigMake(tmp_path, flistGj1132Parameters()[3:4])
        dTimeInitSeconds = (5.0e6 * u.yr).to(u.s).value
        fnGenerateMaxLEVInputFiles(np.array([7.0]), config, dTimeInitSeconds)
        assert fdReadOption(tmp_path / 'star_maxlev.in', 'dAge') == \
            pytest.approx(5.0e6, rel=1e-12)
        assert flistReadBodyFiles(tmp_path / 'vpl_maxlev.in') == [
            'star_maxlev.in']

    def test_initial_age_left_alone_without_time_init(self, tmp_path):
        """Without a time_init, the template's dAge is kept."""
        fnWriteStellarTemplates(tmp_path, dAgeYears=1.0e6)
        config = fconfigMake(tmp_path, flistGj1132Parameters()[:1])
        fnGenerateMaxLEVInputFiles(np.array([0.2]), config)
        assert fdReadOption(tmp_path / 'star_maxlev.in', 'dAge') == 1.0e6

    def test_fitted_initial_age_kept_with_warning(self, tmp_path, capsys):
        """A fitted dAge is written as fitted, with a warning about the fit."""
        fnWriteStellarTemplates(tmp_path)
        config = fconfigMake(tmp_path, [ParameterConfig(
            name='star.dAge', bounds=(1.0, 10.0), units='Myr')])
        fnGenerateMaxLEVInputFiles(np.array([3.0]), config,
                                   (5.0e6 * u.yr).to(u.s).value)
        assert fdReadOption(tmp_path / 'star_maxlev.in', 'dAge') == \
            pytest.approx(3.0e6, rel=1e-12)
        assert 'time_init' in capsys.readouterr().out

    def test_save_results_passes_model_time_init(self, tmp_path):
        """fnSaveResults takes the initial age from the model it was given."""
        fnWriteStellarTemplates(tmp_path, dAgeYears=1.0e6)
        config = fconfigMake(tmp_path, flistGj1132Parameters()[:1])
        config.name = 'test'
        config.observables = []
        config.outputs = []
        model = MagicMock()
        model.vpm.time_init = (5.0e6 * u.yr).to(u.s).value
        model.fdaRunSimulation.return_value = np.array([])
        fnSaveResults(np.array([0.2]), 1.0, config, model,
                      {'results_file': str(tmp_path / 'results.txt')})
        assert fdReadOption(tmp_path / 'star_maxlev.in', 'dAge') == \
            pytest.approx(5.0e6, rel=1e-12)


def test_format_keeps_eleven_significant_digits():
    """Written values keep enough digits to reproduce the fit."""
    assert float(_fsFormatValue(0.19392312345678)) == pytest.approx(
        0.19392312345678, rel=1e-10)
    assert float(_fsFormatValue(519689123.456)) == pytest.approx(
        519689123.456, rel=1e-10)
    assert _fsFormatValue(5.0e8) == '5e+08'


def fbCanRunVplanet():
    """True when the vplanet executable and vplanet_inference are available."""
    try:
        import vplanet_inference  # noqa: F401
    except ImportError:
        return False
    return shutil.which('vplanet') is not None


@pytest.mark.skipif(not fbCanRunVplanet(),
                    reason="needs the vplanet executable and vplanet_inference")
def test_generated_files_reproduce_the_fitted_model(tmp_path):
    """Running VPLanet on *_maxlev.in gives the fit's own model outputs.

    The fit evaluates the model through vplanet_inference (SI, forced unit
    lines, dAge from time_init, dOutputTime equal to dStopTime). Running
    `vplanet vpl_maxlev.in` on the generated files must give the same final
    luminosities.
    """
    import vplanet
    import vplanet_inference as vpi

    fnWriteStellarTemplates(tmp_path, dAgeYears=1.0e6, iDigits=12)
    listParameters = flistGj1132Parameters()
    config = fconfigMake(tmp_path, listParameters)
    from maxlev.units import fdictBuildInparams
    vpm = vpi.VplanetModel(
        fdictBuildInparams(listParameters), inpath=str(tmp_path),
        outparams={'final.star.Luminosity': u.Lsun,
                   'final.star.LXUVStellar': u.Lsun},
        outpath=str(tmp_path / 'fit_output'), verbose=False)
    daFitted = vpm.run_model(DA_GJ1132_BEST, remove=True)

    fnGenerateMaxLEVInputFiles(DA_GJ1132_BEST, config, vpm.time_init)
    subprocess.run(['vplanet', 'vpl_maxlev.in'], cwd=tmp_path, check=True,
                   capture_output=True)
    output = vplanet.get_output(str(tmp_path), units=True)
    daRerun = np.array([
        output.log.final.star.Luminosity.to(u.Lsun).value,
        output.log.final.star.LXUVStellar.to(u.Lsun).value,
    ])
    np.testing.assert_allclose(daRerun, daFitted, rtol=1e-8)
