# rules.py - fallback classifier, used when model_pico.py is NOT on the Pico.
#
# Two hand-set thresholds (in config.py). training\train.py prints values
# learned from your recordings; training/features.py has the same rules for
# the laptop (rules_predict) so their accuracy is in the training report.
#
#   barely rotating (mean |gyro| low)            -> HOVER  (still, set down, small jiggle)
#   rotating AND accel changing fast (jerky)     -> SHAKE
#   rotating, smooth                             -> SWEEP

from config import SWEEP, HOVER, SHAKE, RULE_MOVE_GYRO_DPS, RULE_SHAKE_JERK_G
from features_pico import F_ACC_JERK, F_GMAG_MEAN


def classify_rules(f):
    """f: the 18 features (array 'f'). Returns SWEEP, HOVER or SHAKE."""
    if f[F_GMAG_MEAN] < RULE_MOVE_GYRO_DPS:
        return HOVER
    if f[F_ACC_JERK] > RULE_SHAKE_JERK_G:
        return SHAKE
    return SWEEP
