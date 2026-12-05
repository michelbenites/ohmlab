# ohmlab

ohmlab is a small circuit simulator for the command line. It reads a SPICE style netlist and solves the circuit with modified nodal analysis (MNA). It is written in Python and uses numpy.

It can do:

- DC operating point (`.op`)
- DC sweep (`.dc`), also nested, with source, resistor or temperature
- AC sweep (`.ac`)
- Transient (`.tran`) with backward Euler, trapezoidal and Gear 2, fixed or adaptive step
- Transfer function, sensitivity, noise, poles and zeros, Fourier (`.tf .sens .noise .pz .four`)
- Parameter steps (`.step`, `.temp` list), Monte Carlo (`.mc`) and worst case (`.wc`)

## Install

You need Python 3. It was tested with Python 3.11 and 3.14.

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

On Windows use `.venv\Scripts\pip` and `.venv\Scripts\python`.

## Run a netlist

```
python -m ohmlab run examples/rc_charge.cir
```

Useful options:

| Option | What it does |
| --- | --- |
| `--csv out.csv` | write each result to a CSV file (more files get a tag, like `out_tran.csv`) |
| `--json out.json` | write all results to one JSON file |
| `--raw out.raw` | write a SPICE ASCII raw file for waveform viewers |
| `--save-op op.cir` | write the `.op` voltages as `.nodeset` lines |
| `--signals v(out) i(v1)` | choose the signals to show, `v(*)`, `i(*)` and `p(*)` mean all |
| `--plot v(out)` | draw a text plot |
| `--method trap\|euler\|gear` | integration method for `.tran` |
| `--timestep adaptive\|fixed` | time step mode for `.tran` |
| `--grid` | give `.tran` results only at each `tstep` |
| `--power` | power of each element after `.op` |
| `--devices` | diode and transistor values after `.op` |
| `--stats` | count of Newton iterations and time steps |
| `--precision N` | digits in the tables (default 6) |
| `--max-rows N` | rows in a table, 0 means all (default 50) |
| `--quiet` | do not print tables |

Other commands:

```
python -m ohmlab check examples/rc_charge.cir     # parse and check only
python -m ohmlab matrix examples/voltage_divider.cir   # show the MNA matrix
python -m ohmlab flatten examples/subcircuit.cir  # print the netlist without subcircuits
python -m ohmlab verify examples/rc_charge.cir    # compare with rc_charge.expected
python -m ohmlab models                           # model types and default values
```

`check` also lists parameters, models and subcircuits. Both `run` and `check` print warnings to stderr, for example for a node with one connection or for a `.model` or `.subckt` that nobody uses.

Exit codes: 0 is good, 1 is a netlist or file error, 3 is a solver error (for example no convergence), 4 is a `verify` mismatch.

## Errors

Errors tell you the line number and what is wrong. Often there is a hint.

```
error: examples/bad/duplicate_name.cir: line 4: duplicate name 'r1', first used on line 3
```

Lines from an `.include` file show as `file.inc:3`.

## Netlist syntax

The first line is the title. A line that starts with `*` is a comment. `;` starts a comment at the end of a line. A line that starts with `+` continues the line before. `.end` stops reading. Names are not case sensitive.

Numbers can have a suffix: `t g meg k m u n p f` and `mil`. Also `4u7` means 4.7u. Expressions go in braces, like `{r1*2}`.

| Line | Meaning |
| --- | --- |
| `R1 a b 1k [tc1= tc2= tol=]` | resistor |
| `C1 a b 1u [ic= tol=]` | capacitor |
| `L1 a b 1m [ic= tol=]` | inductor |
| `K1 L1 L2 0.9` | coupling of two inductors |
| `V1 a b [dc] 5 [ac mag [phase]] [wave]` | voltage source |
| `I1 a b ...` | current source, same forms as V |
| `E1 a b c d gain` | voltage controlled voltage source |
| `G1 a b c d gm` | voltage controlled current source |
| `F1 a b V1 gain` | current controlled current source |
| `H1 a b V1 rm` | current controlled voltage source |
| `B1 a b v={expr}` or `i={expr}` | behavioral source, can use `v(x)`, `i(V1)`, `time` |
| `D1 a k model [area=]` | diode |
| `Q1 c b e model [area=]` | bipolar transistor (npn, pnp) |
| `M1 d g s b model [w= l=]` | MOSFET level 1 (nmos, pmos) |
| `J1 d g s model [area=]` | JFET (njf, pjf), square law channel with gate junctions |
| `S1 a b c d model [on\|off]` | voltage controlled switch |
| `W1 a b V1 model [on\|off]` | current controlled switch |
| `U1 plus minus out [model]` | simple op-amp |
| `T1 a1 b1 a2 b2 z0= td=` | lossless transmission line |
| `X1 n1 n2 name [p=v]` | subcircuit instance |

Waveforms for V and I sources: `sin(vo va freq [td theta phase])`, `pulse(v1 v2 [td tr tf pw per])`, `pwl(t1 v1 t2 v2 ...)`, `pwl file=wave.csv`, `exp(v1 v2 td1 tau1 [td2 tau2])`, `sffm(vo va fc mdi fs)`.

Node `0` (or `gnd`) is ground.

### Directives

```
.op
.dc v1 0 5 0.1                 .dc v1 0 5 1  r1 1k 3k 1k    (nested)
.dc dec v1 1m 10 5             .dc v1 list 1 2 5            .dc temp 0 100 25
.ac dec 20 1 1meg              .ac lin 10 1k 2k             .ac list 50 60
.tran tstep tstop [tstart [tmax]] [uic]
.tf v(out) v1                  .sens v(out)
.noise v(out) v1 dec 10 10 100k
.pz v(out) v1                  .four 1k v(out)
.param r=1k c={r*2}            .func par(a b) {a*b/(a+b)}
.model name type (param=value ...)
.subckt name nodes [params: k=v]  ...  .ends
.include file.inc              .global vdd   (same node name in all subcircuits)
.options reltol=1e-3 method=gear step=fixed tnom=27
.temp 27                       .temp 0 27 85  (run for each)
.ic v(a)=1                     .nodeset v(a)=1
.step param r 1k 5k 1k         .step dec param r 1 1k 3    .step temp list 0 50
.mc 100 [seed=1] [dist=gauss]  .wc
.print tran v(out) i(v1)
.measure tran name max|min|avg|rms|pp|integ v(x) [from= to=]
.measure tran name find|deriv v(x) at=1m
.measure tran name when v(x)=0.5 [rise=n|fall=n|cross=n]
.measure tran name trig v(x) val=0.1 rise=1 targ v(x) val=0.9 rise=1
.measure op name find v(x)     .measure tran name param={a/b}
```

Signals: `v(a)`, `v(a,b)`, `i(element)`, `p(element)`, and for `.ac` also `vm vp vdb vr vi vg` (magnitude, phase, dB, real, imaginary, group delay). Expressions like `{v(a)*i(v1)}` work too.

`.mc` and `.wc` change parts that have `tol=`. Use only one of `.step`, `.mc` and `.wc` in a netlist.

## Examples

The `examples/` folder has netlists with a `.expected` file each. The `.expected` file is a small CSV with the answer from a formula, and the formula is written in a comment line of the `.cir` file.

```
analysis,point,signal,value,tol
tran,1e-3,v(out),3.16060,0.005
measure,,tau,1e-3,5e-6
```

The folder `examples/bad/` has broken netlists. Each `.expected` file there holds the exact error message.

## Tests

```
bash run.sh
```

This makes `.venv`, installs numpy and pytest, and runs all tests. Extra arguments go to pytest, for example `bash run.sh -k rc`.

Tests that check the answer against a formula are in `tests/test_analytic.py`: voltage divider, RC time constant, RLC resonance and half wave rectifier peak. `tests/test_examples.py` runs every netlist in `examples/`.

## Layout

```
ohmlab/            the simulator
  analysis/        op, dc, ac, tran, tf, sens, noise, pz, fourier
  elements/        one file for each group of parts
tests/             unit tests
examples/          example netlists and expected answers
```

## License

MIT, see `LICENSE`.
