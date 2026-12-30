"""Output generation for MaxLEV."""

import os
import re
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Any, List, Optional

from .units import fParseUnitString
from .vplanetunits import (
    fdConvertToTemplateUnits,
    fdFactorToSi,
    fdictUnitSystemForFile,
    flistReadBodyFiles,
)


def _flistFileNamesForParameter(param) -> List[str]:
    """Return all body file names a parameter writes to."""
    if param.bIsShared:
        return list(param.bodies)
    return [param.sFileName]


def _dictGroupParamsByFile(daBestParams, config) -> Dict[str, List[tuple]]:
    """Group (name, value, unit) by the input file each parameter belongs to."""
    dictParamsByFile = {}
    for i, param in enumerate(config.parameters):
        unitUser = fParseUnitString(param.units)
        for sFileName in _flistFileNamesForParameter(param):
            if sFileName not in dictParamsByFile:
                dictParamsByFile[sFileName] = []
            dictParamsByFile[sFileName].append(
                (param.sParamName, daBestParams[i], unitUser)
            )
    return dictParamsByFile


def _fbFileSetsOption(pathInputFile: Path, sOption: str) -> bool:
    """True when an input file has an uncommented line setting sOption."""
    with open(pathInputFile, 'r') as f:
        for sLine in f:
            listTokens = sLine.split('#')[0].split()
            if listTokens and listTokens[0] == sOption:
                return True
    return False


def _flistInitialAgeOverride(sFileName, listParams, dTimeInitSeconds,
                             dictUnitSystem, pathInputFile) -> List[tuple]:
    """Return the dAge vplanet_inference wrote into this body file, if any.

    vplanet_inference replaces dAge in every body file with its time_init,
    so the fitted model started from that age, not the template's.
    """
    if dTimeInitSeconds is None or not _fbFileSetsOption(pathInputFile, 'dAge'):
        return []
    if any(tParam[0] == 'dAge' for tParam in listParams):
        print(f"  Warning: vplanet_inference replaced the fitted "
              f"{sFileName}.dAge with its time_init during the fit; "
              f"writing the fitted value.")
        return []
    dFactor = fdFactorToSi('time', dictUnitSystem['time'])
    return [('dAge', dTimeInitSeconds / dFactor)]


def _flistConvertedParams(sFileName, listParams, pathPrimaryFile,
                          pathInputFile, dTimeInitSeconds) -> List[tuple]:
    """Express each best-fit value in the units its input file declares."""
    dictUnitSystem = fdictUnitSystemForFile(pathPrimaryFile, pathInputFile)
    listConverted = [
        (sName, fdConvertToTemplateUnits(dValue, unitUser, dictUnitSystem,
                                         f"{sFileName}.{sName}"))
        for sName, dValue, unitUser in listParams
    ]
    if pathInputFile != pathPrimaryFile:
        listConverted += _flistInitialAgeOverride(
            sFileName, listParams, dTimeInitSeconds, dictUnitSystem,
            pathInputFile)
    listConverted += _flistOutputTimeMatch(listConverted, pathInputFile)
    return listConverted


def _flistOutputTimeMatch(listConverted, pathInputFile) -> List[tuple]:
    """Set dOutputTime to a fitted dStopTime, as vplanet_inference does.

    VPLanet shortens timesteps to land on output times, so the output
    cadence changes the final values slightly; matching it reproduces
    the fitted model exactly.
    """
    dictConverted = dict(listConverted)
    if ('dStopTime' not in dictConverted or 'dOutputTime' in dictConverted
            or not _fbFileSetsOption(pathInputFile, 'dOutputTime')):
        return []
    return [('dOutputTime', dictConverted['dStopTime'])]


def _fnWriteMaxLEVFile(pathInpath, sFileName, listParams, pathPrimaryFile,
                       dTimeInitSeconds=None, dictRenamedBodies=None):
    """Write a single *_maxlev.in file, returning its path or None."""
    sInputFilePath = Path(pathInpath) / f"{sFileName}.in"
    sOutputFilePath = Path(pathInpath) / f"{sFileName}_maxlev.in"

    if not sInputFilePath.exists():
        print(f"  Warning: Template file not found: {sInputFilePath}")
        return None

    listConverted = _flistConvertedParams(
        sFileName, listParams, pathPrimaryFile, sInputFilePath,
        dTimeInitSeconds)
    listOutputLines = _flistUpdateInputFile(sInputFilePath, listConverted)
    if dictRenamedBodies:
        listOutputLines = _flistRenameBodyFiles(listOutputLines,
                                                dictRenamedBodies)
    with open(sOutputFilePath, 'w') as f:
        f.writelines(listOutputLines)

    print(f"  [OK] Generated: {sOutputFilePath}")
    return str(sOutputFilePath)


def _flistRenameBodyFiles(listLines, dictRenamedBodies) -> List[str]:
    """Point saBodyFiles (and its '$' continuation lines) at new names."""
    listRenamed = []
    bInBodyList = False
    for sLine in listLines:
        sCode, sHash, sComment = sLine.partition('#')
        listTokens = sCode.split()
        if listTokens and listTokens[0] == 'saBodyFiles':
            bInBodyList = True
        if bInBodyList and listTokens:
            for sOld, sNew in dictRenamedBodies.items():
                sCode = re.sub(r'(?<!\S)' + re.escape(sOld) + r'(?!\S)',
                               sNew, sCode)
            bInBodyList = listTokens[-1] == '$'
            sLine = sCode + sHash + sComment
        listRenamed.append(sLine)
    return listRenamed


def _flistBodyFilesToWrite(dictParamsByFile, listBodyStems, sPrimaryStem,
                           pathInpath, dTimeInitSeconds) -> List[str]:
    """Body files that differ from their templates in the fitted model."""
    listToWrite = [s for s in dictParamsByFile if s != sPrimaryStem]
    if dTimeInitSeconds is None:
        return listToWrite
    for sStem in listBodyStems:
        pathBody = Path(pathInpath) / f"{sStem}.in"
        if (sStem not in listToWrite and pathBody.exists()
                and _fbFileSetsOption(pathBody, 'dAge')):
            listToWrite.append(sStem)
    return listToWrite


def fnGenerateMaxLEVInputFiles(daBestParams: np.ndarray, config,
                               dTimeInitSeconds: Optional[float] = None
                               ) -> List[str]:
    """
    Generate *_maxlev.in files that run the best fit directly in VPLanet.

    Each best-fit value is converted to the units its file declares (the
    sUnit* lines, or VPLanet's defaults), because the fit itself ran in SI.
    When the primary file exists, <primary>_maxlev.in is always written,
    with saBodyFiles naming the generated body files, so that
    ``vplanet vpl_maxlev.in`` runs the best-fit model.

    Args:
        daBestParams: Array of best-fit parameter values, in config units
        config: MaxLEVConfig object
        dTimeInitSeconds: Initial age (s) vplanet_inference wrote into
            every body file's dAge during the fit; None leaves dAge alone

    Returns:
        List of paths to generated files
    """
    pathInpath = Path(config.vplanet.get('inpath', '.'))
    pathPrimary = pathInpath / config.vplanet.get('vplfile', 'vpl.in')
    sPrimaryStem = pathPrimary.stem
    dictParamsByFile = _dictGroupParamsByFile(daBestParams, config)
    listBodyStems = [Path(s).stem for s in flistReadBodyFiles(pathPrimary)]

    listGeneratedFiles = []
    dictRenamedBodies = {}
    for sFileName in _flistBodyFilesToWrite(dictParamsByFile, listBodyStems,
                                            sPrimaryStem, pathInpath,
                                            dTimeInitSeconds):
        sPath = _fnWriteMaxLEVFile(pathInpath, sFileName,
                                   dictParamsByFile.get(sFileName, []),
                                   pathPrimary, dTimeInitSeconds)
        if sPath is not None:
            listGeneratedFiles.append(sPath)
            dictRenamedBodies[f"{sFileName}.in"] = Path(sPath).name
    if pathPrimary.exists() or sPrimaryStem in dictParamsByFile:
        sPath = _fnWriteMaxLEVFile(pathInpath, sPrimaryStem,
                                   dictParamsByFile.get(sPrimaryStem, []),
                                   pathPrimary, dTimeInitSeconds,
                                   dictRenamedBodies)
        if sPath is not None:
            listGeneratedFiles.append(sPath)
    return listGeneratedFiles


def _flistUpdateInputFile(pathInputFile: Path,
                          listParams: List[tuple]) -> List[str]:
    """Read input file and replace parameter values."""
    with open(pathInputFile, 'r') as f:
        listLines = f.readlines()
    dictParamValues = {sName: dValue for sName, dValue in listParams}
    return [_fsUpdateLine(sLine, dictParamValues) for sLine in listLines]


def _fsFormatValue(dValue: float) -> str:
    """Format a value for VPLanet input files to 11 significant digits."""
    if abs(dValue) >= 1e4 or (abs(dValue) < 1e-3 and dValue != 0):
        sMantissa, sExponent = f"{dValue:.10e}".split('e')
        return f"{sMantissa.rstrip('0').rstrip('.')}e{sExponent}"
    return f"{dValue:.11g}"


def _fsUpdateLine(sLine: str, dictParamValues: Dict[str, float]) -> str:
    """Update a single line if it contains a parameter to replace."""
    sStripped = sLine.strip()
    if not sStripped or sStripped.startswith('#'):
        return sLine

    listParts = sStripped.split()
    if len(listParts) < 2:
        return sLine

    sParamName = listParts[0]
    if sParamName not in dictParamValues:
        return sLine

    return _fsReplacedLine(sLine, sParamName, dictParamValues[sParamName])


def _fsReplacedLine(sLine, sParamName, dNewValue):
    """Rebuild a VPLanet input line with a new parameter value."""
    matchParam = re.match(r'^(\s*)(\S+)(\s+)(\S+)(.*)', sLine)
    if not matchParam:
        return sLine
    sLeading = matchParam.group(1)
    sOrigName = matchParam.group(2)
    sSeparator = matchParam.group(3)
    sRemainder = matchParam.group(5)
    sNewValue = _fsFormatValue(dNewValue)
    return f"{sLeading}{sOrigName}{sSeparator}{sNewValue}{sRemainder}\n"


def fnSaveResults(daBestParams: np.ndarray, dBestValue: float,
                  config, model, dictOutputSettings: Dict[str, Any],
                  prior_collection=None, sSourceNote=None):
    """Save optimization results to file, with an optional source note."""
    sFilepath = dictOutputSettings.get('results_file',
                                       'maxlike_results.txt')
    bHasPriors = (prior_collection is not None
                  and prior_collection.fbHasPriors())

    with open(sFilepath, 'w') as f:
        _fnWriteHeader(f, config.name, bHasPriors, sSourceNote)
        _fnWriteParameters(f, config.parameters, daBestParams, bHasPriors)
        _fnWriteStatistics(f, dBestValue, bHasPriors, model,
                           daBestParams, prior_collection)
        _fnWritePredictions(f, model, config, daBestParams)
        _fnWriteBounds(f, config.parameters)

    print(f"\n[OK] Results saved: {sFilepath}")
    print("\nGenerating MaxLEV input files...")
    fnGenerateMaxLEVInputFiles(daBestParams, config,
                               _fdTimeInitSeconds(model))


def _fdTimeInitSeconds(model) -> Optional[float]:
    """Initial age (s) vplanet_inference wrote into each body file."""
    dTimeInit = getattr(getattr(model, 'vpm', None), 'time_init', None)
    if isinstance(dTimeInit, (int, float, np.floating)):
        return float(dTimeInit)
    return None


def _fnWriteHeader(f, sName, bHasPriors, sSourceNote=None):
    """Write the results file header and, if given, where it came from."""
    if bHasPriors:
        f.write(f"{sName} Maximum A Posteriori (MAP) Estimation\n")
    else:
        f.write(f"{sName} Maximum Likelihood Estimation\n")
    f.write("=" * 70 + "\n")
    if sSourceNote:
        f.write(f"{sSourceNote}\n")
    f.write("\n")


def _fnWriteParameters(f, listParams, daBestParams, bHasPriors):
    """Write the parameter values section."""
    if bHasPriors:
        f.write("MAP Parameters:\n")
    else:
        f.write("Maximum Likelihood Parameters:\n")
    f.write("-" * 70 + "\n")
    for i, param in enumerate(listParams):
        sTag = param.fsSharedTag()
        f.write(f"{param.name:30s} = {daBestParams[i]:.6e}{sTag}\n")


def _fnWriteStatistics(f, dBestValue, bHasPriors, model,
                       daBestParams, priorCollection):
    """Write likelihood/posterior statistics."""
    if bHasPriors:
        dNegLogLike = model.fdNegLogLikelihood(daBestParams)
        dNegLogPrior = priorCollection.fdNegLogPrior(daBestParams)
        f.write(f"\n-ln(Posterior)  = {dBestValue:.6e}\n")
        f.write(f"-ln(Likelihood) = {dNegLogLike:.6e}\n")
        f.write(f"-ln(Prior)      = {dNegLogPrior:.6e}\n")
        f.write(f"chi^2           = {2*dNegLogLike:.6e}\n")
    else:
        f.write(f"\n-ln(Likelihood) = {dBestValue:.6e}\n")
        f.write(f"chi^2           = {2*dBestValue:.6e}\n")


def _fnWritePredictions(f, model, config, daBestParams):
    """Write model predictions vs observations."""
    try:
        daOutputs = model.fdaRunSimulation(daBestParams)
        if daOutputs is None:
            return
        dictComputed = model.observable_computer.compute(daOutputs)
        f.write("\nModel Predictions:\n")
        f.write("-" * 70 + "\n")
        for obs in config.observables:
            dModelVal = dictComputed[obs.name]
            dObsVal = obs.observed_value
            dSigma = obs.fdGetUncertainty(dModelVal)
            dResidual = (dModelVal - dObsVal) / dSigma
            f.write(f"{obs.name:30s} = {dModelVal:.6e} "
                    f"(obs: {dObsVal:.6e})\n")
            f.write(f"  Residual: {dResidual:+.3f} sigma\n")
    except Exception as e:
        f.write(f"\nCould not compute model predictions: {e}\n")


def _fnWriteBounds(f, listParams):
    """Write the parameter bounds section."""
    f.write("\nParameter Bounds:\n")
    f.write("-" * 70 + "\n")
    for param in listParams:
        f.write(f"{param.name:30s}: "
                f"[{param.bounds[0]:.6e}, {param.bounds[1]:.6e}]\n")


def fnPlotEvolution(daBestParams: np.ndarray, config, model,
                    dictOutputSettings: Dict[str, Any]):
    """Generate evolution plot if configured."""
    if not dictOutputSettings.get('plot_evolution', False):
        return
    print("\nGenerating evolution plot...")

    dictEvol = dictOutputSettings.get('evolution', {})
    iStopTimeIdx = _fiFindStopTimeIndex(config.parameters)
    if iStopTimeIdx is None:
        print("  Warning: Could not identify stop time parameter "
              "for evolution plot")
        return

    daTimes = _fdaGenerateTimeGrid(dictEvol)
    dictComputedEvol = _fdictComputeEvolution(
        daTimes, daBestParams, iStopTimeIdx, model, config,
    )
    _fnRenderPlot(
        daTimes, dictComputedEvol, daBestParams, iStopTimeIdx,
        config, dictEvol, dictOutputSettings,
    )


def _fiFindStopTimeIndex(listParams) -> int:
    """Return index of the stop-time parameter, or None."""
    for i, param in enumerate(listParams):
        sLower = param.name.lower()
        if 'stoptime' in sLower or sLower.endswith('.dstoptime'):
            return i
    return None


def _fdaGenerateTimeGrid(dictEvol) -> np.ndarray:
    """Build a time array from evolution config."""
    listTimeRange = dictEvol.get('time_range', [0.1, 13.0])
    iNumPoints = dictEvol.get('num_points', 100)
    bLogScale = dictEvol.get('log_scale', True)
    if bLogScale:
        return np.logspace(np.log10(listTimeRange[0]),
                           np.log10(listTimeRange[1]),
                           iNumPoints)
    return np.linspace(listTimeRange[0], listTimeRange[1], iNumPoints)


def _fdictComputeEvolution(daTimes, daBestParams, iStopTimeIdx,
                           model, config):
    """Run simulations at each time point and collect observables."""
    dictEvol = {obs.name: np.zeros(len(daTimes))
                for obs in config.observables}
    for i, dTime in enumerate(daTimes):
        daTheta = daBestParams.copy()
        daTheta[iStopTimeIdx] = dTime
        _fnFillEvolutionPoint(i, daTheta, model, dictEvol)
    return dictEvol


def _fnFillEvolutionPoint(i, daTheta, model, dictEvol):
    """Compute observables for a single time point."""
    daOutputs = model.fdaRunSimulation(daTheta)
    if daOutputs is None:
        for sKey in dictEvol:
            dictEvol[sKey][i] = np.nan
        return
    try:
        dictComputed = model.observable_computer.compute(daOutputs)
        for sKey in dictEvol:
            dictEvol[sKey][i] = dictComputed[sKey]
    except Exception:
        for sKey in dictEvol:
            dictEvol[sKey][i] = np.nan


def _fnRenderPlot(daTimes, dictComputedEvol, daBestParams,
                  iStopTimeIdx, config, dictEvol, dictOutputSettings):
    """Create and save the evolution figure."""
    fig, ax = plt.subplots(figsize=(10, 7))
    for obs in config.observables:
        ax.plot(daTimes, dictComputedEvol[obs.name], '-',
                linewidth=2, label=f'{obs.name} (model)')
        dAge = daBestParams[iStopTimeIdx]
        ax.scatter([dAge], [obs.observed_value], s=100, zorder=10,
                   label=f'{obs.name} (observed)')

    ax.set_xlabel('Time [Gyr]', fontsize=14)
    ax.set_ylabel('Value', fontsize=14)
    ax.set_title(f'{config.name}: Evolution', fontsize=16)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=12)

    if dictEvol.get('log_scale', True):
        ax.set_xscale('log')
        ax.set_yscale('log')

    plt.tight_layout()
    sPlotFile = dictOutputSettings.get('plot_file', 'evolution.pdf')
    fig.savefig(sPlotFile, dpi=300, bbox_inches='tight')
    print(f"[OK] Plot saved: {sPlotFile}")
