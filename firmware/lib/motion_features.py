# motion_features.py - turns a short window of IMU samples into a few numbers
# ("features") that a classifier can use to tell still / shake / move apart.
#
# Used in two places (like pause_detector.py):
#   - on the laptop, to build training data from recordings
#   - on the Pico, to classify live
# Plain Python + math only, so it runs on both.
#
# The idea behind the features:
#   still : everything is small.
#   shake : big rotation that keeps REVERSING direction (back and forth),
#           so it averages out to ~0 and has many direction reversals.
#   move  : smoother rotation that mostly goes ONE way, few reversals.

import math

FEATURE_NAMES = [
    "gx_std", "gy_std", "gz_std",   # how much each rotation axis varies (deg/s)
    "gyro_mean",                    # average total rotation speed (deg/s)
    "gyro_max",                     # fastest total rotation speed (deg/s)
    "ax_std", "ay_std", "az_std",   # how much each acceleration axis varies (g)
    "accel_mag_std",                # how much total acceleration varies (g)
    "reversals",                    # direction reversals on the busiest gyro axis
    "net_rotation",                 # 0 = back-and-forth, 1 = all one direction
]
# Deliberately NOT included: the average tilt (which way gravity points).
# The model could learn "I held it at this angle while recording shake"
# instead of learning the motion itself.

# Rotation smaller than this (deg/s) is ignored when counting reversals,
# so sensor noise around 0 doesn't count as "changing direction".
REVERSAL_DEADBAND_DPS = 15.0


def _mean(values):
    return sum(values) / len(values)


def _std(values):
    """Standard deviation: how far values typically are from their average."""
    m = _mean(values)
    return math.sqrt(sum((v - m) * (v - m) for v in values) / len(values))


def _reversals(values, deadband):
    """Count how many times the signal changes sign (+ to - or - to +)."""
    count = 0
    last_sign = 0
    for v in values:
        if v > deadband:
            sign = 1
        elif v < -deadband:
            sign = -1
        else:
            continue                 # inside the deadband: ignore
        if last_sign != 0 and sign != last_sign:
            count += 1
        last_sign = sign
    return count


def window_features(ax, ay, az, gx, gy, gz):
    """Each argument is a list of samples from the same window.

    Returns a list of numbers in the same order as FEATURE_NAMES.
    """
    g_std = [_std(gx), _std(gy), _std(gz)]
    g_mag = [math.sqrt(x * x + y * y + z * z) for x, y, z in zip(gx, gy, gz)]
    a_mag = [math.sqrt(x * x + y * y + z * z) for x, y, z in zip(ax, ay, az)]

    # The "busiest" gyro axis = the one that varies most.
    busiest = (gx, gy, gz)[g_std.index(max(g_std))]
    mean_abs = _mean([abs(v) for v in busiest])
    net = abs(_mean(busiest)) / (mean_abs + 1e-6)   # +tiny so we never divide by 0

    return [
        g_std[0], g_std[1], g_std[2],
        _mean(g_mag),
        max(g_mag),
        _std(ax), _std(ay), _std(az),
        _std(a_mag),
        _reversals(busiest, REVERSAL_DEADBAND_DPS),
        net,
    ]
