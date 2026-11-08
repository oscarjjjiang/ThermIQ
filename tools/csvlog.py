"""csvlog.py - shared helpers for the laptop tools: the CSV columns and a loader.

The column list MUST match the header that firmware/main.py prints.
"""

import numpy as np

COLUMNS = [
    "t_ms",                                  # milliseconds since main.py started
    "ax_g", "ay_g", "az_g",                  # acceleration, in g
    "gx_dps", "gy_dps", "gz_dps",            # rotation speed, in degrees/second
    "ir_c",                                  # MLX90614 surface temperature, deg C
    "tc_c",                                  # thermocouple (outlet air), deg C
    "bus_v", "current_a", "power_w",         # INA226 heater line
    "trigger",                               # 1 = held, 0 = released
]
HEADER = ",".join(COLUMNS)


def parse_line(line):
    """Return a list of floats if `line` is a valid data line, else None.

    Skips blank lines, "#" comments, the header, and half-received lines.
    """
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    parts = line.split(",")
    if len(parts) != len(COLUMNS):
        return None
    try:
        return [float(p) for p in parts]     # float("nan") works too
    except ValueError:
        return None                          # e.g. the header line


def load_log(path):
    """Load a saved log. Returns a dict: column name -> numpy array.

    Also adds "t_s": time in seconds, starting at 0.
    """
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            values = parse_line(line)
            if values is not None:
                rows.append(values)
    if not rows:
        raise ValueError("No data lines found in %s" % path)

    table = np.array(rows)                   # shape: (number of rows, 13)
    data = {name: table[:, i] for i, name in enumerate(COLUMNS)}
    data["t_s"] = (data["t_ms"] - data["t_ms"][0]) / 1000.0
    return data
