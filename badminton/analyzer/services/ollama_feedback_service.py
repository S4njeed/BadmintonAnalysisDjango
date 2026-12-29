"""
Local multimodal coaching inference module using Qwen3.5-4B Vision.
Targets llama-server (llama.cpp OpenAI-compatible endpoint with --mmproj)
first, with automatic text-only retry and Ollama /api/chat fallback.
"""

import base64
import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence
import cv2
import numpy as np
import requests

# Runtime & server configuration
LLAMA_URL = os.environ.get("LLAMA_SERVER_URL", "http://localhost:8080/v1/chat/completions")
LLAMA_MODEL_ID = os.environ.get("LLAMA_MODEL_ID", "qwen3.5-4b")
OLLAMA_CHAT_URL = os.environ.get("OLLAMA_CHAT_URL", "http://localhost:11434/api/chat")
OLLAMA_MODEL_ID = os.environ.get("OLLAMA_MODEL_ID", "qwen3.5:4b")
REQUEST_TIMEOUT = float(os.environ.get("COACHING_LLM_TIMEOUT", "45"))

NUM_CTX = 4096
MAX_TOKENS = 768

SYSTEM_PROMPT = """You are an elite badminton biomechanics and footwork coach analyzing BOTH (a) minified shot/footwork JSON with deterministic Python `diagnoses` AND (b) the attached keyframe images (ordered: pre_hit, hit, follow_through when present).

CRITICAL GROUNDING RULES:
1. Follow the direction stated inside `diagnoses` strictly. NEVER invert a delta (e.g., if `diagnoses` says `over_extended_locked` / bend elbow by ~14.5 deg to reach 165 deg, NEVER tell the player to "extend further").
2. Integrate visual evidence from the keyframe images (stance width, knee bend, lunge/split-step balance, grip/wrist alignment, contact height relative to head, torso rotation, shuttle proximity) without inventing metrics absent from JSON or images.
3. Plain text only (NO markdown ** or #, no greetings, no questions, always refer to badminton/shuttlecock/racket—never ball, ~160-240 words total, finish every sentence cleanly).
4. Respect `dominant_hand` (`left` or `right`) from the JSON and refer to that arm as the hitting/racket arm and the opposite arm as the non-racket arm.

Output using these exact section headers:
Overall Assessment: 1-2 sentences summarizing primary mechanical root cause, power/deception impact, and injury load.
Phase & Visual Breakdown:
- Pre-Hit: combine measured angles vs targets with visible preparation posture.
- Hit: combine `hit` diagnosis with visible contact height, arm extension, and shuttle relation.
- Follow-Through & Timing: explain follow-through delta, timing (`follow_through_time`), and visible deceleration balance.
Footwork & Court Positioning: cite InstantHMR 3D lower-body metrics (`footwork_3d`) and calibrated `court_world_3d` zone/travel if present, plus visible leg/base stability from the frames.
Key Adjustments: 3 short numbered items (1. ... / 2. ... / 3. ...) strictly matching `diagnoses` targets.
Practice Drill: 1 focused shadow-swing or shuttlecock drill with tempo or rep cue."""

# Shot phase tolerances matching BadmintonVideoTracker.SHOT_THRESHOLDS
SHOT_TOLERANCES: Dict[str, Dict[str, float]] = {
    'smash': {'pre_hit': 12.0, 'hit': 12.0, 'follow_through': 12.0},
    'clear': {'pre_hit': 12.0, 'hit': 8.0, 'follow_through': 12.0},
    'drop_shot': {'pre_hit': 12.0, 'hit': 8.0, 'follow_through': 12.0},
}
DEFAULT_TOLERANCE = 12.0

_RAW_ARRAY_KEYS = {
    "keypoints",
    "shuttle_box",
    "trajectory",
    "frames",
    "frame",
    "skeleton",
    "raw_coords",
    "points",
    "homography",
    "ai_feedback",
    "ai_feedback_status",
    "player_trail",
    "overlay_telemetry",
    "video_width",
    "video_height",
    "output_mode",
    "dominant_hand_requested",
    "pose_backend",
    "raw_detections",
    "smoothed_detections",
    "outliers_rejected",
    "player_positions_by_role",
    "landing_points",
    "strokes",
    "extrapolated_lines",
}


def build_llama_server_command(
    model_path: str,
    offload_gpu: bool = True,
    port: int = 8080,
    mmproj_path: Optional[str] = None,
    ctx_size: int = NUM_CTX,
    image_max_tokens: int = 128,
    api_key: Optional[str] = None,
    host: str = "127.0.0.1",
) -> List[str]:
    """
    Build the recommended llama-server CLI command for Qwen3.5-4B Vision.
    Binds to localhost by default and supports optional API key auth + KV cache reuse.
    """
    cmd = [
        "llama-server",
        "-m",
        model_path,
        "-ngl",
        "99" if offload_gpu else "0",
        "-c",
        str(ctx_size),
        "--parallel",
        "1",
        "--cache-reuse",
        "256",
        "--host",
        str(host),
        "--port",
        str(port),
    ]
    if api_key:
        cmd.extend(["--api-key", str(api_key)])
    if mmproj_path:
        cmd.extend(["--mmproj", mmproj_path, "--image-max-tokens", str(image_max_tokens)])
    return cmd


def _resolve_angle_differences(
    analysis_summary: Dict[str, Any],
    angles_key: str = "angles",
    ideal_key: str = "ideal_angles",
    diff_key: str = "angle_differences",
) -> Dict[str, float]:
    """
    Return phase angle differences, backfilling any missing/None phases
    from actual minus ideal angles when both numeric values are present.
    """
    existing = analysis_summary.get(diff_key)
    resolved: Dict[str, float] = {}
    if isinstance(existing, dict):
        for phase, diff in existing.items():
            if isinstance(diff, (int, float)):
                resolved[phase] = round(float(diff), 2)

    angles = analysis_summary.get(angles_key)
    ideal_angles = analysis_summary.get(ideal_key)
    if isinstance(angles, dict) and isinstance(ideal_angles, dict):
        for phase, actual in angles.items():
            if phase in resolved:
                continue
            ideal = ideal_angles.get(phase)
            if isinstance(actual, (int, float)) and isinstance(ideal, (int, float)):
                resolved[phase] = round(float(actual) - float(ideal), 2)

    return resolved


def needs_coaching_cue(analysis_summary: Dict[str, Any]) -> bool:
    """
    Threshold gate: call the LLM when any elbow, shoulder, timing, or 3D footwork
    metric falls outside target ranges, skipping only genuinely clean shots.
    """
    if analysis_summary.get("within_threshold") is False:
        return True

    angle_differences = _resolve_angle_differences(analysis_summary)
    if angle_differences:
        shot_type = str(analysis_summary.get("shot_type", "")).lower()
        phase_tolerances = SHOT_TOLERANCES.get(shot_type, {})
        for phase, diff in angle_differences.items():
            tol = phase_tolerances.get(phase, DEFAULT_TOLERANCE)
            if abs(diff) > tol:
                return True

    # Also trigger full coaching breakdown on shoulder, timing, or 3D footwork flaws
    diagnoses = build_biomechanical_diagnoses(analysis_summary)
    if diagnoses.get("timing_flags") or diagnoses.get("footwork_flags"):
        return True
    for k, v in diagnoses.items():
        if k.endswith("_shoulder"):
            return True
        if k.endswith("_elbow") and isinstance(v, dict) and v.get("status") not in (None, "on_target"):
            return True

    if angle_differences:
        return False

    if analysis_summary.get("within_threshold") is True:
        return False

    return True


def strip_raw_arrays(obj: Any) -> Any:
    """
    Recursively strip raw coordinate/trajectory arrays and None values,
    rounding floats to 2 decimal places to keep prompt tokens minimal.
    """
    if isinstance(obj, dict):
        cleaned = {}
        for k, v in obj.items():
            if k in _RAW_ARRAY_KEYS or v is None:
                continue
            stripped = strip_raw_arrays(v)
            if stripped is None or stripped == {} or stripped == []:
                continue
            cleaned[k] = stripped
        return cleaned

    if isinstance(obj, (list, tuple)):
        if not obj:
            return None
        # Drop nested coordinate sequences like [[x, y], ...] or (x, y, z) lists
        if any(isinstance(item, (list, tuple)) for item in obj):
            return None
        # Drop long numeric arrays (>4 elements) representing time-series/raw vectors
        if len(obj) > 4 and all(isinstance(item, (int, float)) for item in obj):
            return None
        items = [strip_raw_arrays(item) for item in obj]
        items = [item for item in items if item is not None]
        return items if items else None

    if isinstance(obj, float):
        return round(obj, 2)

    return obj


def build_biomechanical_diagnoses(analysis_summary: Dict[str, Any]) -> Dict[str, Any]:
    """
    Deterministically classify joint deltas, timing, 3D footwork, and court position
    in Python so local VLMs never invert directional cues.
    """
    diagnoses: Dict[str, Any] = {}
    hand = str(analysis_summary.get("dominant_hand") or "").strip().lower()
    arm_prefix = f"{hand} hitting " if hand in ("left", "right") else ""
    if hand in ("left", "right"):
        diagnoses["dominant_hand"] = hand

    angles = analysis_summary.get("angles") or {}
    ideal_angles = analysis_summary.get("ideal_angles") or {}
    angle_diffs = _resolve_angle_differences(analysis_summary)

    for phase, diff in angle_diffs.items():
        actual = angles.get(phase)
        ideal = ideal_angles.get(phase)
        if diff < -12.0:
            label = "cramped_too_bent"
            cue = f"open/unfold {arm_prefix}elbow by ~{abs(diff):.1f} deg toward {ideal} deg (currently too bent at {actual} deg)"
        elif diff > 12.0:
            label = "over_extended_locked" if (isinstance(actual, (int, float)) and actual >= 174.0) else "too_straight_stiff"
            cue = f"relax/bend {arm_prefix}elbow by ~{abs(diff):.1f} deg down toward {ideal} deg (avoid locking straight at {actual} deg)"
        else:
            label = "on_target"
            cue = f"maintain current {arm_prefix}elbow {actual} deg alignment near {ideal} deg target"
        diagnoses[f"{phase}_elbow"] = {
            "status": label,
            "diff_deg": diff,
            "cue": cue,
        }

    # Shoulder elevation deltas
    shoulder_diffs = _resolve_angle_differences(
        analysis_summary,
        angles_key="shoulder_angles",
        ideal_key="ideal_shoulder_angles",
        diff_key="shoulder_differences",
    )
    for phase, sdiff in shoulder_diffs.items():
        if abs(sdiff) > 15.0:
            s_status = "excessive_shoulder_raise" if sdiff > 0 else "low_elbow_drop"
            s_cue = f"lower {arm_prefix}shoulder slightly" if sdiff > 0 else f"raise {arm_prefix}elbow higher at shoulder height"
            diagnoses[f"{phase}_shoulder"] = {"status": s_status, "diff_deg": sdiff, "cue": s_cue}

    # Timing checks
    timing = analysis_summary.get("timing") or {}
    prep_t = timing.get("preparation_time")
    follow_t = timing.get("follow_through_time")
    timing_flags = []
    if isinstance(prep_t, (int, float)) and prep_t < 0.15:
        timing_flags.append(f"rushed_preparation ({prep_t:.2f}s < 0.15s)")
    if isinstance(follow_t, (int, float)) and follow_t < 0.12:
        timing_flags.append(f"abrupt_follow_through_stop ({follow_t:.2f}s < 0.12s — let arm decelerate across body)")
    if timing_flags:
        diagnoses["timing_flags"] = timing_flags

    # InstantHMR 3D lower-body / footwork checks
    footwork = (analysis_summary.get("footwork_3d") or {}).get("phases") or {}
    hit_fw = footwork.get("hit") or footwork.get("pre_hit") or {}
    if isinstance(hit_fw, dict) and hit_fw:
        fw_flags = []
        fw_strengths = []
        r_knee = hit_fw.get("right_knee_angle_3d")
        l_knee = hit_fw.get("left_knee_angle_3d")
        knees = [k for k in (l_knee, r_knee) if isinstance(k, (int, float))]
        if knees:
            min_knee = min(knees)
            if min_knee > 162.0:
                fw_flags.append(f"stiff_legs (min knee {min_knee:.1f} deg > 162 deg — bend knees more to load lower body)")
            elif min_knee < 82.0:
                fw_flags.append(f"deep_knee_collapse ({min_knee:.1f} deg < 82 deg — keep knee over midfoot)")
        stance_w = hit_fw.get("stance_width_m")
        if isinstance(stance_w, (int, float)):
            if stance_w < 0.35:
                fw_flags.append(f"narrow_stance ({stance_w:.2f}m < 0.35m — widen base for lateral stability)")
            else:
                fw_strengths.append(f"stance_width_ok ({stance_w:.2f}m >= 0.35m — solid base, NOT narrow)")
        twist = hit_fw.get("hip_shoulder_separation_deg")
        if isinstance(twist, (int, float)):
            if twist < 12.0:
                fw_flags.append(f"limited_hip_shoulder_rotation ({twist:.1f} deg — coil hips/shoulders before swing)")
            else:
                fw_strengths.append(f"hip_shoulder_coil_ok ({twist:.1f} deg — good torso rotation)")
        above_head = hit_fw.get("contact_above_head_m")
        if isinstance(above_head, (int, float)) and above_head < 0.10:
            fw_flags.append(f"low_contact_height ({above_head:.2f}m above nose — reach higher at impact)")
        heel_lift = hit_fw.get("heel_lift_m")
        if isinstance(heel_lift, (int, float)) and heel_lift < -0.02:
            fw_flags.append(f"flat_footed_heels ({heel_lift:.3f}m — stay lighter on balls of feet)")
        if fw_flags:
            diagnoses["footwork_flags"] = fw_flags
        if fw_strengths:
            diagnoses["footwork_strengths"] = fw_strengths

    # 3D court world checks
    cw = analysis_summary.get("court_world_3d")
    if isinstance(cw, dict) and cw.get("enabled"):
        phase_pos = (cw.get("phase_positions") or {}).get("hit") or {}
        diagnoses["court_summary"] = {
            "hit_zone": phase_pos.get("zone") or cw.get("dominant_zone"),
            "travel_m": cw.get("footwork_travel_m"),
        }

    # Shuttlecock launch speed & attack angle checks
    sp = analysis_summary.get("shuttle_physics")
    if isinstance(sp, dict):
        spd_kmh = sp.get("shuttle_speed_kmh")
        atk_deg = sp.get("attack_angle_deg")
        if spd_kmh is not None or atk_deg is not None:
            launch_diag: Dict[str, Any] = {
                "shuttle_speed_kmh": spd_kmh,
                "attack_angle_deg": atk_deg,
                "speed_source": sp.get("speed_source"),
            }
            if (
                str(analysis_summary.get("shot_type") or "").lower() == "smash"
                and isinstance(atk_deg, (int, float))
                and atk_deg < 5.0
            ):
                launch_diag["cue"] = f"flat_smash_angle ({atk_deg:.1f} deg < 5.0 deg — contact higher/further in front for steeper downward trajectory)"
            diagnoses["shuttle_launch"] = launch_diag

    return diagnoses


def prepare_metrics_payload(analysis_summary: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract compact pre-calculated summary metrics from analysis_summary,
    stripping raw frame-by-frame coordinate arrays and attaching deterministic diagnoses.
    """
    cleaned = strip_raw_arrays(analysis_summary)
    if not isinstance(cleaned, dict):
        return {}
    backfilled_diffs = _resolve_angle_differences(analysis_summary)
    if backfilled_diffs:
        cleaned["angle_differences"] = backfilled_diffs
    backfilled_shoulder_diffs = _resolve_angle_differences(
        analysis_summary,
        angles_key="shoulder_angles",
        ideal_key="ideal_shoulder_angles",
        diff_key="shoulder_differences",
    )
    if backfilled_shoulder_diffs:
        cleaned["shoulder_differences"] = backfilled_shoulder_diffs

    diagnoses = build_biomechanical_diagnoses(analysis_summary)
    if diagnoses:
        cleaned["diagnoses"] = diagnoses

    # Keep court_region if court_calibration is present while omitting homography/points
    court_cal = analysis_summary.get("court_calibration")
    if isinstance(court_cal, dict) and court_cal.get("court_region"):
        cleaned["court_region"] = court_cal["court_region"]
        cleaned.pop("court_calibration", None)
    return cleaned


def _load_bgr_image(img_or_path: Any) -> Optional[np.ndarray]:
    if img_or_path is None:
        return None
    if isinstance(img_or_path, np.ndarray) and img_or_path.size > 0:
        return img_or_path
    if isinstance(img_or_path, str) and os.path.exists(img_or_path):
        img = cv2.imread(img_or_path)
        if img is not None and img.size > 0:
            return img
    return None


def _encode_image_b64(img_or_path: Any, max_dim: int = 384, quality: int = 78) -> Optional[str]:
    """Encode an OpenCV BGR ndarray or image file path as resized base64 JPEG."""
    img = _load_bgr_image(img_or_path)
    if img is None:
        return None

    h, w = img.shape[:2]
    scale = min(1.0, float(max_dim) / float(max(h, w, 1)))
    if scale < 1.0:
        img = cv2.resize(img, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))))
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return None
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _build_keyframe_triptych(
    labeled_items: List[tuple],
    panel_w: int = 256,
    panel_h: int = 192,
    quality: int = 78,
) -> Optional[str]:
    """Stitch 2-3 keyframes side-by-side into one labeled triptych (~3x fewer vision tokens)."""
    header_h = 20
    panels: List[np.ndarray] = []
    for label, raw in labeled_items:
        img = _load_bgr_image(raw)
        if img is None:
            continue
        resized = cv2.resize(img, (panel_w, panel_h))
        panel = np.full((panel_h + header_h, panel_w, 3), (18, 24, 38), dtype=np.uint8)
        panel[header_h:, :] = resized
        cv2.putText(panel, label, (8, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (240, 248, 255), 1, cv2.LINE_AA)
        panels.append(panel)
    if not panels:
        return None
    if len(panels) == 1:
        return _encode_image_b64(panels[0][header_h:, :], max_dim=384, quality=quality)
    strip = np.concatenate(panels, axis=1)
    ok, buf = cv2.imencode(".jpg", strip, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return None
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _encode_keyframes(keyframe_images: Optional[Any]) -> List[str]:
    """Encode pre_hit, hit, follow_through frames separately at full clarity (max_dim=384 each)."""
    if not keyframe_images:
        return []
    ordered_items: List[Any] = []
    if isinstance(keyframe_images, dict):
        for k in ("pre_hit", "hit", "follow_through"):
            if keyframe_images.get(k) is not None:
                ordered_items.append(keyframe_images[k])
    elif isinstance(keyframe_images, Sequence) and not isinstance(keyframe_images, (str, bytes)):
        ordered_items = list(keyframe_images)[:3]

    encoded: List[str] = []
    for item in ordered_items:
        b64 = _encode_image_b64(item, max_dim=384, quality=78)
        if b64:
            encoded.append(b64)
    return encoded


def _call_llama_server(minified_json: str, encoded_images: Optional[List[str]] = None) -> str:
    """Call llama-server OpenAI-compatible chat completions endpoint (multimodal if images provided)."""
    if encoded_images:
        user_content: Any = [{"type": "text", "text": minified_json}]
        for b64 in encoded_images:
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                }
            )
    else:
        user_content = minified_json

    payload = {
        "model": LLAMA_MODEL_ID,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.25,
        "top_p": 0.85,
        "top_k": 20,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.05,
        "max_tokens": MAX_TOKENS,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    api_key = os.environ.get("LLAMA_API_KEY", "").strip()
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
    post_kwargs: Dict[str, Any] = {"json": payload, "timeout": REQUEST_TIMEOUT}
    if headers:
        post_kwargs["headers"] = headers

    resp = requests.post(LLAMA_URL, **post_kwargs)
    if encoded_images and resp.status_code in (400, 501):
        # Text-only retry if active llama-server lacks --mmproj support
        payload["messages"][1]["content"] = minified_json
        resp = requests.post(LLAMA_URL, **post_kwargs)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def _call_ollama_chat(minified_json: str, encoded_images: Optional[List[str]] = None) -> str:
    """Fallback call to Ollama /api/chat with thinking disabled and num_ctx=4096."""
    user_msg: Dict[str, Any] = {"role": "user", "content": minified_json}
    if encoded_images:
        user_msg["images"] = encoded_images

    payload = {
        "model": OLLAMA_MODEL_ID,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            user_msg,
        ],
        "stream": False,
        "think": False,
        "options": {
            "num_ctx": NUM_CTX,
            "temperature": 0.25,
            "top_p": 0.85,
            "top_k": 20,
            "presence_penalty": 0.0,
            "repeat_penalty": 1.05,
            "num_predict": MAX_TOKENS,
        },
    }
    resp = requests.post(OLLAMA_CHAT_URL, json=payload, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    return resp.json()["message"]["content"].strip()


def get_coaching_cue(
    metrics_dict: Dict[str, Any],
    keyframe_images: Optional[Any] = None,
) -> str:
    """
    Strip raw arrays, attach deterministic diagnoses, minify JSON, and query local
    Qwen3.5-4B Vision via llama-server (with automatic fallback to Ollama /api/chat).
    """
    cleaned = prepare_metrics_payload(metrics_dict)
    minified_json = json.dumps(cleaned, separators=(",", ":"))
    encoded_images = _encode_keyframes(keyframe_images)
    try:
        return _call_llama_server(minified_json, encoded_images=encoded_images)
    except requests.RequestException:
        return _call_ollama_chat(minified_json, encoded_images=encoded_images)


def generate_feedback(
    analysis_summary: Dict[str, Any],
    keyframe_images: Optional[Any] = None,
) -> str:
    """
    Generate detailed biomechanical coaching feedback from analysis_summary
    and optional keyframe images. Skips LLM inference on clean shots.
    """
    if not analysis_summary or analysis_summary.get("status") != "complete":
        return "Feedback cannot be generated: Analysis is incomplete or missing."

    if not needs_coaching_cue(analysis_summary):
        return "Clean shot: all measured joint angles are within target ranges."

    try:
        return get_coaching_cue(analysis_summary, keyframe_images=keyframe_images)
    except requests.RequestException as e:
        print(f"[CoachingLLM] Local server request failed: {e}")
        return "Feedback generation failed: local coaching server unavailable."
    except Exception as e:
        print(f"[CoachingLLM] Unexpected feedback error: {e}")
        return "Feedback generation failed due to an unexpected error."


_SECTION_PATTERN = re.compile(
    r"(?:^|\n)\s*(?:\*\*|#+\s*)?"
    r"(Overall Assessment|Phase(?:\s*&\s*Visual)?\s*Breakdown|Footwork(?:\s*&\s*Court Positioning)?|Key Adjustments|Practice Drill)"
    r"\s*(?:\*\*)?\s*:\s*",
    re.IGNORECASE,
)


def parse_coaching_feedback(raw_text: str) -> Dict[str, Any]:
    """
    Parse structured plain-text coaching sections into clean UI buckets
    (overall assessment, phase cards, footwork summary, numbered adjustments, and drill).
    """
    text = (raw_text or "").strip()
    if not text:
        return {"is_structured": False, "raw": ""}

    matches = list(_SECTION_PATTERN.finditer(text))
    if len(matches) < 2:
        return {"is_structured": False, "raw": text}

    buckets: Dict[str, str] = {}
    for idx, match in enumerate(matches):
        header = match.group(1).lower()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if "overall" in header:
            buckets["overall"] = body
        elif "phase" in header:
            buckets["phase_block"] = body
        elif "footwork" in header:
            buckets["footwork"] = body
        elif "adjustment" in header:
            buckets["adjustments_block"] = body
        elif "drill" in header:
            buckets["drill"] = body

    phases: List[Dict[str, str]] = []
    phase_block = buckets.get("phase_block", "")
    if phase_block:
        phase_re = re.compile(
            r"(?:^|\n)\s*(?:[-*•]\s*)?(?:\*\*)?(Pre-Hit|Hit|Follow-Through(?:\s*&\s*Timing)?)(?:\*\*)?\s*:\s*",
            re.IGNORECASE,
        )
        p_matches = list(phase_re.finditer(phase_block))
        for idx, pm in enumerate(p_matches):
            raw_label = pm.group(1).strip()
            p_start = pm.end()
            p_end = p_matches[idx + 1].start() if idx + 1 < len(p_matches) else len(phase_block)
            p_text = phase_block[p_start:p_end].strip()
            low = raw_label.lower()
            key = "pre_hit" if "pre" in low else ("follow_through" if "follow" in low else "hit")
            phases.append({"key": key, "label": raw_label, "text": p_text})

    adjustments: List[str] = []
    adj_block = buckets.get("adjustments_block", "")
    if adj_block:
        # Split by numbered items ("1. "), bullets ("- "), or sentences when LLM emits one paragraph
        numbered = re.split(r"(?:^|\n)\s*\d+[\.\)]\s+", adj_block)
        items = [part.strip() for part in numbered if part.strip()]
        if len(items) <= 1:
            line_items = [re.sub(r"^[-*•]\s*", "", ln).strip() for ln in adj_block.splitlines() if ln.strip()]
            if len(line_items) > 1:
                items = line_items
            else:
                sentence_items = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", adj_block) if s.strip()]
                items = sentence_items if len(sentence_items) > 1 else line_items
        adjustments = items

    return {
        "is_structured": True,
        "overall": buckets.get("overall", ""),
        "phases": phases,
        "footwork": buckets.get("footwork", ""),
        "adjustments": adjustments,
        "drill": buckets.get("drill", ""),
        "raw": text,
    }
