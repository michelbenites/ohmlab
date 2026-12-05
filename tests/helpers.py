from ohmlab.runner import prepare, run_all


def netlist(*lines, title="test circuit"):
    return title + "\n" + "\n".join(lines) + "\n.end\n"


def simulate(*lines, **options):
    return run_all(netlist(*lines), **options)


def result_of(output, kind):
    return next(r for r in output.results if r.kind == kind)


def op_values(*lines):
    # all asked probes at the operating point, lines need an .op
    result = result_of(simulate(*lines), "op")
    return lambda probe: result.value_at(probe)


def measures(*lines):
    return {m.name: m.value for m in simulate(*lines).measures}


def prepared(*lines):
    return prepare(netlist(*lines))
