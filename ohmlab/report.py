from .results import TableResult
from .units import format_eng

DEVICE_NAMES = {"d": "Diodes", "q": "Bipolar transistors", "m": "MOSFETs", "j": "JFETs"}


def power_table(result):
    # result must be an .op result, x is its one solution
    x = result.solutions[0]
    rows = [[element.name, element.power(x)] for element in result.circuit.elements]
    total = sum(r[1] for r in rows)
    notes = [
        "positive power is used by the element, negative power is given to the circuit",
        f"sum of all power: {format_eng(total, 'W')} (should be about zero)",
    ]
    return TableResult("power", ["element", "power (W)"], rows, notes)


def device_tables(result):
    x = result.solutions[0]
    groups = {}
    for element in result.circuit.elements:
        info = element.operating_info(x)
        if info is not None:
            groups.setdefault(element.kind, []).append((element.name, info))
    tables = []
    for kind, devices in groups.items():
        keys = list(devices[0][1])
        rows = [[name] + [info[k] for k in keys] for name, info in devices]
        tables.append(TableResult("devices", ["name"] + keys, rows, label=DEVICE_NAMES[kind]))
    return tables
