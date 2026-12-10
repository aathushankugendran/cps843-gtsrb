"""GTSRB class metadata and the sub-family grouping used for error analysis.

The family grouping is what makes RQ2 answerable: a 43x43 confusion matrix is
unreadable in a report, but "what fraction of errors stay inside a visually
confusable family" is a single number.
"""
from __future__ import annotations

NUM_CLASSES = 43

CLASS_NAMES: list[str] = [
    "Speed limit 20",            # 0
    "Speed limit 30",            # 1
    "Speed limit 50",            # 2
    "Speed limit 60",            # 3
    "Speed limit 70",            # 4
    "Speed limit 80",            # 5
    "End of speed limit 80",     # 6
    "Speed limit 100",           # 7
    "Speed limit 120",           # 8
    "No passing",                # 9
    "No passing >3.5t",          # 10
    "Right-of-way at next int.", # 11
    "Priority road",             # 12
    "Yield",                     # 13
    "Stop",                      # 14
    "No vehicles",               # 15
    "Vehicles >3.5t prohibited", # 16
    "No entry",                  # 17
    "General caution",           # 18
    "Dangerous curve left",      # 19
    "Dangerous curve right",     # 20
    "Double curve",              # 21
    "Bumpy road",                # 22
    "Slippery road",             # 23
    "Road narrows on right",     # 24
    "Road work",                 # 25
    "Traffic signals",           # 26
    "Pedestrians",               # 27
    "Children crossing",         # 28
    "Bicycles crossing",         # 29
    "Beware of ice/snow",        # 30
    "Wild animals crossing",     # 31
    "End all speed/passing lim.",# 32
    "Turn right ahead",          # 33
    "Turn left ahead",           # 34
    "Ahead only",                # 35
    "Go straight or right",      # 36
    "Go straight or left",       # 37
    "Keep right",                # 38
    "Keep left",                 # 39
    "Roundabout mandatory",      # 40
    "End of no passing",         # 41
    "End of no passing >3.5t",   # 42
]
assert len(CLASS_NAMES) == NUM_CLASSES

# Visually/semantically confusable sub-families. Every class appears exactly once.
FAMILIES: dict[str, list[int]] = {
    "speed_limit":   [0, 1, 2, 3, 4, 5, 7, 8],
    "derestriction": [6, 32, 41, 42],
    "prohibitory":   [9, 10, 15, 16, 17],
    "priority":      [11, 12, 13, 14],
    "danger":        [18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31],
    "mandatory":     [33, 34, 35, 36, 37, 38, 39, 40],
}

FAMILY_NAMES: list[str] = list(FAMILIES)

_assigned = sorted(c for ids in FAMILIES.values() for c in ids)
assert _assigned == list(range(NUM_CLASSES)), "family grouping must partition all 43 classes"

CLASS_TO_FAMILY: dict[int, int] = {
    cls: fi for fi, (_, ids) in enumerate(FAMILIES.items()) for cls in ids
}

# Published reference points from the GTSRB literature (Stallkamp et al.),
# quoted in the report for context rather than recomputed here.
PUBLISHED_BASELINES: dict[str, float] = {
    "Random forest (published)": 96.14,
    "Human performance": 98.84,
    "Committee of CNNs": 99.46,
}
