"""Generic, versioned validation criteria for GuitarBench.

Every threshold that turns evidence into a Pass / Check / Fail verdict lives
here.  The values describe generic physical or acoustic expectations for a
passive electric guitar; they are *not* tuned to any one instrument.  A profile
must never override these values.

Changing a value requires:
  1. a CRITERIA_VERSION bump,
  2. a note in ``docs/objective-evidence-design.md`` explaining the rationale,
  3. the negative-control tests in ``tests/test_validators.py`` still failing
     the known-bad cases.

Units are stated next to each constant: dB means decibels, dBFS means decibels
relative to digital full scale, Hz means hertz, and ratios are dimensionless.
"""

from __future__ import annotations

CRITERIA_VERSION = "1.0"

# ---------------------------------------------------------------------------
# Signal presence / audibility
# ---------------------------------------------------------------------------
SILENCE_DBFS = -90.0
MIN_USABLE_PEAK = 0.001
AUDIBILITY_DEFAULT_DBFS = -56.0
AUDIBILITY_SIGNAL_OUTPUT_DBFS = -54.0
AUDIBILITY_SELECTOR_POSITION_DBFS = -58.0
AUDIBILITY_TONE_DARK_DBFS = -80.0
AUDIBILITY_PAIRED_SECOND_DBFS = -70.0
SIGNAL_HOT_WARN_DBFS = -7.0
TAKE_SPREAD_WARN_DB = 3.5

# ---------------------------------------------------------------------------
# Noise floor and mains hum
# ---------------------------------------------------------------------------
NOISE_FLOOR_FAIL_DBFS = -32.0
NOISE_FLOOR_WARN_DBFS = -45.0
HUM_WARN_DBFS = -42.0

# ---------------------------------------------------------------------------
# Pickup checks (catalog ranges come from catalog.py, not from a profile)
# ---------------------------------------------------------------------------
NECK_BRIDGE_RATIO_MIN = 0.55
NECK_BRIDGE_RATIO_MAX = 1.8
SPLIT_RATIO_FAIL = 0.90
SPLIT_RATIO_PASS_LOW = 0.30
SPLIT_RATIO_PASS_HIGH = 0.70
PICKUP_LEVEL_GAP_WARN_DB = 8.0
CENTROID_SWAP_FAIL_HZ = 40.0
CENTROID_SWAP_WARN_HZ = 120.0

# ---------------------------------------------------------------------------
# Volume control sweep
# ---------------------------------------------------------------------------
VOLUME_RANGE_PASS_DB = 15.0
VOLUME_RANGE_WARN_DB = 8.0
VOLUME_ZERO_FAIL_DBFS = -40.0
VOLUME_ZERO_WARN_DBFS = -60.0
VOLUME_NON_MONOTONIC_STEP_DB = -1.5
VOLUME_DEADSPOT_MIN_RANGE_DB = 12.0
VOLUME_DEADSPOT_STEP_DB = 0.5

# ---------------------------------------------------------------------------
# Tone control sweep
# ---------------------------------------------------------------------------
TONE_DARK_FLOOR_DBFS = -70.0
TONE_BACKWARDS_CENTROID_HZ = -60.0
TONE_BACKWARDS_HIGH_DROP = -0.02
TONE_VOLUME_LEVEL_DB = 6.0
TONE_VOLUME_CENTROID_HZ = 60.0
TONE_VOLUME_HIGH_DROP = 0.03
TONE_PASS_CENTROID_HZ = 80.0
TONE_PASS_HIGH_DROP = 0.04
TONE_WARN_CENTROID_HZ = 40.0
TONE_WARN_HIGH_DROP = 0.02
TONE_WARN_LEVEL_DB = 1.0
TONE_RISE_CENTROID_HZ = 60.0
TONE_RISE_HIGH_RATIO = 0.02

# ---------------------------------------------------------------------------
# Paired response change (coil split, phase, series/parallel, VariCoil switch)
# ---------------------------------------------------------------------------
PAIRED_MEANINGFUL_LEVEL_DB = 1.0
PAIRED_MEANINGFUL_CENTROID_RATIO = 0.08
PAIRED_MEANINGFUL_SHAPE_DB = 1.8
PAIRED_STRONG_LEVEL_DB = 2.0
PAIRED_STRONG_CENTROID_RATIO = 0.14
PAIRED_STRONG_SHAPE_DB = 3.0
PAIRED_FUNDAMENTAL_REL_TOLERANCE = 0.06

# ---------------------------------------------------------------------------
# VariCoil knob sweep
# ---------------------------------------------------------------------------
VARICOIL_PASS_CENTROID_HZ = 80.0
VARICOIL_PASS_HIGH_RATIO = 0.03
VARICOIL_PASS_LEVEL_DB = 1.5
VARICOIL_WARN_CENTROID_HZ = 40.0
VARICOIL_WARN_HIGH_RATIO = 0.015
VARICOIL_WARN_LEVEL_DB = 0.8
VARICOIL_DIRECTION_LEVEL_TOLERANCE_DB = 1.2
VARICOIL_DIRECTION_CENTROID_TOLERANCE_HZ = 40.0
VARICOIL_DEADSPOT_CENTROID_HZ = 25.0
VARICOIL_DEADSPOT_HIGH_RATIO = 0.008
VARICOIL_DEADSPOT_LEVEL_DB = 0.4
VARICOIL_REVERSAL_CENTROID_HZ = -80.0

# ---------------------------------------------------------------------------
# Selector routing
# ---------------------------------------------------------------------------
SELECTOR_SILENT_POSITION_DBFS = -52.0
SELECTOR_PASS_SHAPE_DB = 5.2
SELECTOR_PASS_LEVEL_DB = 10.0
SELECTOR_WARN_SHAPE_DB = 8.5
SELECTOR_WARN_LEVEL_DB = 14.0
SELECTOR_PHASE_FAIL_LEVEL_DB = -6.0
SELECTOR_PHASE_WARN_LEVEL_DB = -3.0
SELECTOR_PHASE_LOW_GAP_DB = -2.0
SELECTOR_DUPLICATE_LEVEL_DB = 0.7
SELECTOR_DUPLICATE_SHAPE_DB = 1.0

# ---------------------------------------------------------------------------
# VariCoil hum rejection (strings muted, identical input gain)
# ---------------------------------------------------------------------------
HUM_REJECTION_PASS_DB = 6.0
HUM_REJECTION_WARN_DB = 3.0
HUM_CAPTURE_MAX_SILENT_DBFS = -30.0
