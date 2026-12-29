"""
Centralized catalog of all badminton shot variations, tactical groupings,
biomechanical phase targets, coaching tolerances, and reference cues.
"""

from typing import Dict, List, Set, Tuple

ShotChoice = Tuple[str, str]
ShotGroup = Tuple[str, List[ShotChoice]]

# 29 single-shot variations across 7 tactical families + Game / Match Analysis = 30 modes
SHOT_GROUPS: List[ShotGroup] = [
    ("Match Mode", [
        ("game_analysis", "Game / Match Analysis"),
    ]),
    ("Serves", [
        ("low_serve", "Low / Short Serve"),
        ("high_serve", "High / Deep Serve"),
        ("flick_serve", "Flick Serve"),
        ("drive_serve", "Drive / Flat Serve"),
    ]),
    ("Smashes", [
        ("smash", "Forehand Smash"),
        ("jump_smash", "Jump Smash"),
        ("half_smash", "Half Smash"),
        ("stick_smash", "Stick / Tap Smash"),
        ("backhand_smash", "Backhand Smash"),
    ]),
    ("Clears", [
        ("clear", "Overhead Clear (Defensive)"),
        ("attacking_clear", "Attacking Clear"),
        ("backhand_clear", "Backhand Clear"),
        ("around_the_head_clear", "Around-the-Head Clear"),
    ]),
    ("Drop Shots", [
        ("drop_shot", "Fast Drop Shot"),
        ("slow_drop", "Slow / Tight Drop Shot"),
        ("sliced_drop", "Sliced / Reverse-Slice Drop"),
        ("backhand_drop", "Backhand Drop Shot"),
    ]),
    ("Net Play", [
        ("net_shot", "Hairpin / Tight Net Shot"),
        ("tumbling_net", "Spinning / Tumbling Net Shot"),
        ("cross_net", "Cross-Court Net Shot"),
        ("net_kill", "Net Kill / Tap"),
        ("brush_shot", "Net Brush / Swipe"),
    ]),
    ("Drives & Pushes", [
        ("drive", "Flat Drive"),
        ("backhand_drive", "Backhand Drive"),
        ("push", "Mid-Court Push"),
    ]),
    ("Lifts & Defense", [
        ("lift", "Underarm Lift"),
        ("defensive_lift", "Defensive Lift"),
        ("block", "Defensive Block"),
        ("lob", "Recovery Lob"),
    ]),
]

SHOT_TYPES: List[ShotChoice] = [
    choice for _group, choices in SHOT_GROUPS for choice in choices
]

# Labels for all 29 single-shot slugs plus legacy aliases used by older saved summaries
STROKE_TYPE_LABELS: Dict[str, str] = {
    slug: label
    for group_name, choices in SHOT_GROUPS
    if group_name != "Match Mode"
    for slug, label in choices
}
STROKE_TYPE_LABELS.update({
    "serve": "Serve",
    "drop": "Drop Shot",
    "net": "Net Shot",
})

SERVE_STROKES: Set[str] = {"serve", "low_serve", "high_serve", "flick_serve", "drive_serve"}
SMASH_STROKES: Set[str] = {"smash", "jump_smash", "half_smash", "stick_smash", "backhand_smash"}
CLEAR_STROKES: Set[str] = {"clear", "attacking_clear", "backhand_clear", "around_the_head_clear"}
DROP_STROKES: Set[str] = {"drop_shot", "drop", "slow_drop", "sliced_drop", "backhand_drop"}
NET_STROKES: Set[str] = {"net_shot", "net", "tumbling_net", "cross_net"}
KILL_STROKES: Set[str] = {"net_kill", "brush_shot"}

ATTACKING_STROKES: Set[str] = {
    "smash", "jump_smash", "half_smash", "stick_smash", "backhand_smash",
    "net_kill", "brush_shot", "drive", "backhand_drive",
    "drive_serve", "flick_serve", "push", "attacking_clear",
}

DEFENSIVE_STROKES: Set[str] = {
    "defensive_lift", "block", "lob", "clear",
}

_ATTACK_FAMILY = frozenset(SMASH_STROKES | KILL_STROKES)
_DEEP_FAMILY = frozenset(CLEAR_STROKES | {"lift", "defensive_lift", "lob"})
_SOFT_FAMILY = frozenset(DROP_STROKES | NET_STROKES | {"block"})


def get_stroke_family_css_class(stroke_type: str) -> str:
    """Return the rally timeline CSS family class for a shot slug."""
    if stroke_type in _ATTACK_FAMILY:
        return "fam-attack"
    if stroke_type in _DEEP_FAMILY:
        return "fam-deep"
    if stroke_type in _SOFT_FAMILY:
        return "fam-soft"
    return "fam-flat"

# Biomechanical phase targets (elbow/grip angle, shoulder elevation, tolerance in deg).
# Exact legacy values preserved for 'smash', 'clear', and 'drop_shot'.
SHOT_THRESHOLDS: Dict[str, Dict[str, Dict[str, int]]] = {
    # Serves
    "low_serve": {
        "pre_hit": {"grip": 115, "shoulder": 25, "tolerance": 25},
        "hit": {"grip": 130, "shoulder": 30, "tolerance": 20},
        "follow_through": {"grip": 140, "shoulder": 35, "tolerance": 25},
    },
    "high_serve": {
        "pre_hit": {"grip": 125, "shoulder": 30, "tolerance": 25},
        "hit": {"grip": 155, "shoulder": 60, "tolerance": 22},
        "follow_through": {"grip": 145, "shoulder": 85, "tolerance": 25},
    },
    "flick_serve": {
        "pre_hit": {"grip": 115, "shoulder": 25, "tolerance": 25},
        "hit": {"grip": 135, "shoulder": 35, "tolerance": 20},
        "follow_through": {"grip": 150, "shoulder": 45, "tolerance": 25},
    },
    "drive_serve": {
        "pre_hit": {"grip": 110, "shoulder": 25, "tolerance": 25},
        "hit": {"grip": 140, "shoulder": 38, "tolerance": 20},
        "follow_through": {"grip": 155, "shoulder": 45, "tolerance": 25},
    },
    # Smashes
    "smash": {
        "pre_hit": {"grip": 90, "shoulder": 45, "tolerance": 25},
        "hit": {"grip": 165, "shoulder": 105, "tolerance": 25},
        "follow_through": {"grip": 150, "shoulder": 70, "tolerance": 25},
    },
    "jump_smash": {
        "pre_hit": {"grip": 85, "shoulder": 50, "tolerance": 25},
        "hit": {"grip": 170, "shoulder": 112, "tolerance": 25},
        "follow_through": {"grip": 150, "shoulder": 75, "tolerance": 25},
    },
    "half_smash": {
        "pre_hit": {"grip": 95, "shoulder": 45, "tolerance": 25},
        "hit": {"grip": 160, "shoulder": 100, "tolerance": 22},
        "follow_through": {"grip": 145, "shoulder": 65, "tolerance": 25},
    },
    "stick_smash": {
        "pre_hit": {"grip": 100, "shoulder": 50, "tolerance": 25},
        "hit": {"grip": 158, "shoulder": 102, "tolerance": 22},
        "follow_through": {"grip": 130, "shoulder": 75, "tolerance": 25},
    },
    "backhand_smash": {
        "pre_hit": {"grip": 85, "shoulder": 55, "tolerance": 25},
        "hit": {"grip": 160, "shoulder": 98, "tolerance": 25},
        "follow_through": {"grip": 145, "shoulder": 72, "tolerance": 25},
    },
    # Clears
    "clear": {
        "pre_hit": {"grip": 150, "shoulder": 60, "tolerance": 25},
        "hit": {"grip": 170, "shoulder": 70, "tolerance": 20},
        "follow_through": {"grip": 140, "shoulder": 50, "tolerance": 25},
    },
    "attacking_clear": {
        "pre_hit": {"grip": 110, "shoulder": 55, "tolerance": 25},
        "hit": {"grip": 168, "shoulder": 92, "tolerance": 20},
        "follow_through": {"grip": 145, "shoulder": 60, "tolerance": 25},
    },
    "backhand_clear": {
        "pre_hit": {"grip": 80, "shoulder": 55, "tolerance": 25},
        "hit": {"grip": 165, "shoulder": 95, "tolerance": 22},
        "follow_through": {"grip": 150, "shoulder": 65, "tolerance": 25},
    },
    "around_the_head_clear": {
        "pre_hit": {"grip": 95, "shoulder": 52, "tolerance": 25},
        "hit": {"grip": 168, "shoulder": 100, "tolerance": 22},
        "follow_through": {"grip": 145, "shoulder": 62, "tolerance": 25},
    },
    # Drop shots
    "drop_shot": {
        "pre_hit": {"grip": 95, "shoulder": 35, "tolerance": 25},
        "hit": {"grip": 105, "shoulder": 45, "tolerance": 20},
        "follow_through": {"grip": 85, "shoulder": 25, "tolerance": 25},
    },
    "slow_drop": {
        "pre_hit": {"grip": 95, "shoulder": 42, "tolerance": 25},
        "hit": {"grip": 150, "shoulder": 88, "tolerance": 22},
        "follow_through": {"grip": 125, "shoulder": 58, "tolerance": 25},
    },
    "sliced_drop": {
        "pre_hit": {"grip": 92, "shoulder": 45, "tolerance": 25},
        "hit": {"grip": 155, "shoulder": 94, "tolerance": 22},
        "follow_through": {"grip": 132, "shoulder": 62, "tolerance": 25},
    },
    "backhand_drop": {
        "pre_hit": {"grip": 85, "shoulder": 50, "tolerance": 25},
        "hit": {"grip": 145, "shoulder": 85, "tolerance": 22},
        "follow_through": {"grip": 120, "shoulder": 55, "tolerance": 25},
    },
    # Net play
    "net_shot": {
        "pre_hit": {"grip": 130, "shoulder": 45, "tolerance": 25},
        "hit": {"grip": 148, "shoulder": 55, "tolerance": 22},
        "follow_through": {"grip": 145, "shoulder": 52, "tolerance": 25},
    },
    "tumbling_net": {
        "pre_hit": {"grip": 128, "shoulder": 45, "tolerance": 25},
        "hit": {"grip": 145, "shoulder": 55, "tolerance": 22},
        "follow_through": {"grip": 138, "shoulder": 50, "tolerance": 25},
    },
    "cross_net": {
        "pre_hit": {"grip": 125, "shoulder": 48, "tolerance": 25},
        "hit": {"grip": 145, "shoulder": 58, "tolerance": 22},
        "follow_through": {"grip": 140, "shoulder": 52, "tolerance": 25},
    },
    "net_kill": {
        "pre_hit": {"grip": 100, "shoulder": 65, "tolerance": 25},
        "hit": {"grip": 142, "shoulder": 82, "tolerance": 22},
        "follow_through": {"grip": 120, "shoulder": 62, "tolerance": 25},
    },
    "brush_shot": {
        "pre_hit": {"grip": 105, "shoulder": 62, "tolerance": 25},
        "hit": {"grip": 138, "shoulder": 78, "tolerance": 22},
        "follow_through": {"grip": 125, "shoulder": 60, "tolerance": 25},
    },
    # Drives & pushes
    "drive": {
        "pre_hit": {"grip": 100, "shoulder": 48, "tolerance": 25},
        "hit": {"grip": 128, "shoulder": 62, "tolerance": 22},
        "follow_through": {"grip": 135, "shoulder": 58, "tolerance": 25},
    },
    "backhand_drive": {
        "pre_hit": {"grip": 92, "shoulder": 48, "tolerance": 25},
        "hit": {"grip": 125, "shoulder": 60, "tolerance": 22},
        "follow_through": {"grip": 140, "shoulder": 58, "tolerance": 25},
    },
    "push": {
        "pre_hit": {"grip": 115, "shoulder": 45, "tolerance": 25},
        "hit": {"grip": 140, "shoulder": 58, "tolerance": 22},
        "follow_through": {"grip": 145, "shoulder": 55, "tolerance": 25},
    },
    # Lifts & defense
    "lift": {
        "pre_hit": {"grip": 120, "shoulder": 35, "tolerance": 25},
        "hit": {"grip": 152, "shoulder": 52, "tolerance": 22},
        "follow_through": {"grip": 148, "shoulder": 75, "tolerance": 25},
    },
    "defensive_lift": {
        "pre_hit": {"grip": 105, "shoulder": 32, "tolerance": 25},
        "hit": {"grip": 142, "shoulder": 48, "tolerance": 22},
        "follow_through": {"grip": 145, "shoulder": 72, "tolerance": 25},
    },
    "block": {
        "pre_hit": {"grip": 108, "shoulder": 36, "tolerance": 25},
        "hit": {"grip": 122, "shoulder": 42, "tolerance": 22},
        "follow_through": {"grip": 124, "shoulder": 44, "tolerance": 25},
    },
    "lob": {
        "pre_hit": {"grip": 118, "shoulder": 36, "tolerance": 25},
        "hit": {"grip": 154, "shoulder": 56, "tolerance": 22},
        "follow_through": {"grip": 148, "shoulder": 82, "tolerance": 25},
    },
}

# AI coaching tolerances per shot phase (legacy values preserved for smash/clear/drop_shot)
SHOT_TOLERANCES: Dict[str, Dict[str, float]] = {
    slug: {
        "pre_hit": 12.0,
        "hit": 8.0 if slug in (CLEAR_STROKES | DROP_STROKES | NET_STROKES | {"low_serve", "flick_serve", "block"}) else 12.0,
        "follow_through": 12.0,
    }
    for slug in SHOT_THRESHOLDS
}

# Concise 1-line biomechanical reference cues for single-shot AI coaching
SHOT_BENCHMARKS: Dict[str, str] = {
    "low_serve": "Short controlled push close to waist height with relaxed wrist, minimal backswing, and shuttle skimming net tape.",
    "high_serve": "Long underarm pendulum arc transferring weight forward, full forearm supination, targeting deep rear tramline.",
    "flick_serve": "Disguised low-serve setup with late explosive thumb/wrist flick lifting just above opponent reach.",
    "drive_serve": "Compact flat forward snap from low-serve setup aimed at opponent chest or hitting shoulder.",
    "smash": "High contact above head and forward of hitting shoulder, ~165 deg elbow extension, strong hip-shoulder rotation.",
    "jump_smash": "Explosive split-to-jump takeoff with mid-air hip coil, high forward contact ~170 deg, and steep downward angle.",
    "half_smash": "Overhead smash prep with controlled ~70% swing speed for sharper angle and quicker recovery.",
    "stick_smash": "Minimal backswing with rapid forearm pronation and wrist snap, contacting high for steep short follow-through.",
    "backhand_smash": "Back-facing setup leading with hitting elbow high, explosive thumb/forearm supination at contact.",
    "clear": "Early side-on prep, high overhead extension (~170 deg), non-racket arm pulling down to drive deep high arc.",
    "attacking_clear": "Identical overhead smash prep with faster flatter strike pushing just over opponent reach to rear corners.",
    "backhand_clear": "Deep step across to backhand corner, elbow raised early toward shuttle, decisive supination snap.",
    "around_the_head_clear": "Deep pivot into non-racket rear corner, arched core balance, full overhead reach back across court.",
    "drop_shot": "Identical overhead prep for deception, soft cushioned contact out in front slowing shuttle over net tape.",
    "slow_drop": "High relaxed contact decelerating racket face to drop tightly inside the short service line.",
    "sliced_drop": "Overhead smash prep with diagonal brushed string-bed cut to accelerate downward drop tightly over net.",
    "backhand_drop": "Early high backhand elbow with quiet absorbed contact guiding shuttle gently over net tape.",
    "net_shot": "Balanced deep lunge (lead knee >= 90 deg), racket extended early near net tape with soft pushing fingers.",
    "tumbling_net": "Deep balanced lunge slicing across base of cork to induce tight spinning tumble over net tape.",
    "cross_net": "High net-tape interception rotating wrist slightly outward to guide shuttle cleanly diagonally.",
    "net_kill": "Early high racket head above tape, compact downward tap with short follow-through to avoid touching net.",
    "brush_shot": "Lateral wiping swipe parallel to net tape preventing net faults while killing tight tumbling replies.",
    "drive": "Compact mid-height swing (elbow 110-140 deg), racket well in front of torso for flat rapid exchange.",
    "backhand_drive": "Low ready stance, thumb-backed grip out in front of chest, crisp short forearm flick.",
    "push": "Early contact in front of body pushing firmly into mid-court gaps or sidelines with compact finish.",
    "lift": "Deep balanced lunge, upright torso, smooth underarm swing driving shuttle high to back boundary.",
    "defensive_lift": "Low wide base, compact racket block-to-flick lifting steep smashes high and deep for recovery time.",
    "block": "Low square defense stance, loose absorbent grip neutralizing smash pace tightly toward front net.",
    "lob": "Deep recovery contact generating height and length to reset rally tempo back to neutral.",
}
