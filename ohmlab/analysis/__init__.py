from .ac import run_ac
from .dcsweep import run_dc
from .fourier import run_fourier
from .noise import run_noise
from .op import run_op
from .pz import run_pz
from .smallsignal import run_sens, run_tf
from .transient import run_tran

RUNNERS = {
    "op": run_op,
    "dc": run_dc,
    "ac": run_ac,
    "tf": run_tf,
    "sens": run_sens,
    "noise": run_noise,
    "pz": run_pz,
}


def run_analysis(circuit, analysis, options, initial, results):
    # every runner gives a list, .dc with two sources and .four can give more than one
    if analysis.kind == "tran":
        return [run_tran(circuit, analysis, options, initial)]
    if analysis.kind == "four":
        return run_fourier(analysis, results)
    return RUNNERS[analysis.kind](circuit, analysis, options)
