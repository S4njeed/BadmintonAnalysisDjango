"""Unit tests for the local Qwen3.5-2B coaching inference module and template cleanup."""

import json
import tempfile
from unittest import mock

import requests
from django.core.files.uploadedfile import SimpleUploadedFile
from django.template.loader import get_template
from django.test import SimpleTestCase, TestCase, override_settings
from django.urls import reverse

from analyzer.models import VideoAnalysis
from analyzer.services.ollama_feedback_service import (
    LLAMA_URL,
    OLLAMA_CHAT_URL,
    SYSTEM_PROMPT,
    build_llama_server_command,
    generate_feedback,
    get_coaching_cue,
    needs_coaching_cue,
    parse_coaching_feedback,
    prepare_metrics_payload,
)


class Qwen35CoachingTests(SimpleTestCase):
    def _sample_summary(self, angle_diff=-18.5, within_threshold=False):
        return {
            "status": "complete",
            "shot_type": "smash",
            "within_threshold": within_threshold,
            "key_frames": {
                "pre_hit": {
                    "timestamp": 1.12345,
                    "distance": 42.678,
                    "keypoints": [[100, 200], [110, 210]],
                    "shuttle_box": [10, 20, 30, 40],
                },
                "hit": {
                    "timestamp": 1.25,
                    "distance": 8.4,
                    "keypoints": [[102, 198], [112, 208]],
                },
            },
            "timing": {"preparation_time": 0.12655, "follow_through_time": 0.24},
            "angles": {"pre_hit": 71.5, "hit": 148.0},
            "ideal_angles": {"pre_hit": 90.0, "hit": 165.0},
            "angle_differences": {"pre_hit": angle_diff, "hit": -17.0},
            "trajectory": [[1, 100, 200], [2, 110, 210]],
        }

    @mock.patch("analyzer.services.ollama_feedback_service.requests.post")
    def test_threshold_gate_skips_clean_shots(self, mock_post):
        clean_summary = {
            "status": "complete",
            "shot_type": "smash",
            "within_threshold": True,
            "angles": {"pre_hit": 92.0, "hit": 166.0},
            "ideal_angles": {"pre_hit": 90.0, "hit": 165.0},
            "angle_differences": {"pre_hit": 2.0, "hit": 1.0},
        }
        self.assertFalse(needs_coaching_cue(clean_summary))
        result = generate_feedback(clean_summary)
        self.assertIn("within target ranges", result)
        mock_post.assert_not_called()

    @mock.patch("analyzer.services.ollama_feedback_service.requests.post")
    def test_llama_server_payload_and_preprocessing(self, mock_post):
        mock_resp = mock.Mock()
        mock_resp.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": "Hit elbow angle 148.0 deg vs 165.0 deg target causes power loss. Reach higher at contact."
                    }
                }
            ]
        }
        mock_resp.raise_for_status.return_value = None
        mock_post.return_value = mock_resp

        summary = self._sample_summary()
        cue = generate_feedback(summary)

        self.assertIn("148.0", cue)
        mock_post.assert_called_once()
        called_url = mock_post.call_args[0][0]
        self.assertEqual(called_url, LLAMA_URL)

        payload = mock_post.call_args[1]["json"]
        self.assertEqual(payload["model"], "qwen3.5-4b")
        self.assertEqual(payload["messages"][0]["role"], "system")
        self.assertEqual(payload["messages"][0]["content"], SYSTEM_PROMPT)
        self.assertEqual(payload["temperature"], 0.25)
        self.assertEqual(payload["top_p"], 0.85)
        self.assertEqual(payload["top_k"], 20)
        self.assertEqual(payload["presence_penalty"], 0.0)
        self.assertEqual(payload["repetition_penalty"], 1.05)
        self.assertEqual(payload["max_tokens"], 768)
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})

        user_content = payload["messages"][1]["content"]
        self.assertNotIn(": ", user_content)
        self.assertNotIn(", ", user_content)
        parsed = json.loads(user_content)
        self.assertIn("diagnoses", parsed)
        self.assertNotIn("trajectory", parsed)
        self.assertNotIn("keypoints", parsed["key_frames"]["pre_hit"])
        self.assertNotIn("shuttle_box", parsed["key_frames"]["pre_hit"])

    @mock.patch("analyzer.services.ollama_feedback_service.requests.post")
    def test_ollama_fallback_when_llama_server_unavailable(self, mock_post):
        ollama_resp = mock.Mock()
        ollama_resp.json.return_value = {
            "message": {
                "content": "Pre-hit grip 71.5 deg vs 90.0 deg reduces smash power. Cock wrist earlier."
            }
        }
        ollama_resp.raise_for_status.return_value = None
        mock_post.side_effect = [requests.ConnectionError("llama-server offline"), ollama_resp]

        cue = get_coaching_cue(self._sample_summary())
        self.assertIn("71.5", cue)
        self.assertEqual(mock_post.call_count, 2)
        self.assertEqual(mock_post.call_args_list[1][0][0], OLLAMA_CHAT_URL)

        ollama_payload = mock_post.call_args_list[1][1]["json"]
        self.assertEqual(ollama_payload["model"], "qwen3.5:4b")
        self.assertIs(ollama_payload["think"], False)
        self.assertEqual(ollama_payload["options"]["num_ctx"], 4096)
        self.assertEqual(ollama_payload["options"]["num_predict"], 768)
        self.assertEqual(ollama_payload["options"]["temperature"], 0.25)
        self.assertEqual(ollama_payload["options"]["top_p"], 0.85)

    def test_backfill_none_angle_differences(self):
        legacy_summary = {
            "status": "complete",
            "shot_type": "smash",
            "angles": {"pre_hit": 67.525, "hit": 179.491, "follow_through": 170.3},
            "ideal_angles": {"pre_hit": 90, "hit": 165, "follow_through": 150},
            "angle_differences": {"pre_hit": None, "hit": None, "follow_through": None},
        }
        self.assertTrue(needs_coaching_cue(legacy_summary))
        cleaned = prepare_metrics_payload(legacy_summary)
        self.assertEqual(
            cleaned["angle_differences"],
            {"pre_hit": -22.47, "hit": 14.49, "follow_through": 20.3},
        )

        clean_legacy = {
            "status": "complete",
            "shot_type": "smash",
            "angles": {"pre_hit": 91.0, "hit": 166.0, "follow_through": 151.0},
            "ideal_angles": {"pre_hit": 90, "hit": 165, "follow_through": 150},
            "angle_differences": {"pre_hit": None, "hit": None, "follow_through": None},
        }
        self.assertFalse(needs_coaching_cue(clean_legacy))

    def test_prepare_metrics_payload_keeps_court_region_only(self):
        summary = self._sample_summary()
        summary["court_calibration"] = {
            "court_region": "full",
            "points": [[0, 0], [100, 0], [100, 200], [0, 200]],
            "homography": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        }
        cleaned = prepare_metrics_payload(summary)
        self.assertEqual(cleaned.get("court_region"), "full")
        self.assertNotIn("court_calibration", cleaned)

    def test_build_llama_server_command(self):
        cpu_cmd = build_llama_server_command("Qwen3.5-4B-UD-Q4_K_XL.gguf", offload_gpu=False)
        gpu_cmd = build_llama_server_command(
            "Qwen3.5-4B-UD-Q4_K_XL.gguf", offload_gpu=True, mmproj_path="mmproj-BF16.gguf"
        )
        self.assertEqual(cpu_cmd[cpu_cmd.index("-ngl") + 1], "0")
        self.assertEqual(gpu_cmd[gpu_cmd.index("-ngl") + 1], "99")
        self.assertEqual(cpu_cmd[cpu_cmd.index("-c") + 1], "4096")
        self.assertEqual(gpu_cmd[gpu_cmd.index("--mmproj") + 1], "mmproj-BF16.gguf")
        self.assertEqual(gpu_cmd[gpu_cmd.index("--image-max-tokens") + 1], "128")
        self.assertEqual(gpu_cmd[gpu_cmd.index("--cache-reuse") + 1], "256")
        self.assertEqual(cpu_cmd[cpu_cmd.index("--parallel") + 1], "1")

    def test_separate_keyframes_telemetry_stripping_and_footwork_gate(self):
        import numpy as np
        from analyzer.services.ollama_feedback_service import _encode_keyframes

        summary = self._sample_summary()
        summary["overlay_telemetry"] = {"version": 1, "frames": [{"t": 0.1, "kp": [[1, 2, 0.9]]}]}
        cleaned = prepare_metrics_payload(summary)
        self.assertNotIn("overlay_telemetry", cleaned)

        fake_frames = {
            "pre_hit": np.full((240, 320, 3), 50, dtype=np.uint8),
            "hit": np.full((240, 320, 3), 120, dtype=np.uint8),
            "follow_through": np.full((240, 320, 3), 200, dtype=np.uint8),
        }
        encoded = _encode_keyframes(fake_frames)
        self.assertEqual(len(encoded), 3)
        self.assertTrue(all(len(b) > 200 for b in encoded))

        # Elbow angles within +/-12 deg, BUT 3D footwork & timing flags present (like Analysis #10)
        footwork_flawed = {
            "status": "complete",
            "shot_type": "smash",
            "angles": {"pre_hit": 83.7, "hit": 153.8, "follow_through": 142.3},
            "ideal_angles": {"pre_hit": 90.0, "hit": 165.0, "follow_through": 150.0},
            "angle_differences": {"pre_hit": -6.3, "hit": -11.2, "follow_through": -7.7},
            "timing": {"preparation_time": 0.95, "follow_through_time": 0.11},
            "footwork_3d": {
                "phases": {
                    "hit": {
                        "stance_width_m": 0.30,
                        "hip_shoulder_separation_deg": 1.81,
                        "left_knee_angle_3d": 162.6,
                        "right_knee_angle_3d": 147.4,
                    }
                }
            },
        }
        self.assertTrue(needs_coaching_cue(footwork_flawed))

    def test_analysis_detail_template_clean_and_single_panel(self):
        template = get_template("analyzer/analysis_detail.html")
        source = template.template.source
        self.assertIn("AI Coaching Breakdown", source)
        for forbidden in ("Gemini", "analysis_data", "Qwen", "InstantHMR", "TrackNet", "RF-DETR", "llama-server", "RallyLens", "Django"):
            self.assertNotIn(forbidden, source)
        self.assertEqual(source.count("toggleCalibrationBtn"), 2)  # 1 button id + 1 JS getElementById

    def test_parse_coaching_feedback_structured_and_fallback(self):
        raw = """Overall Assessment: Persistent elbow flexion deficit across all phases.

Phase & Visual Breakdown:
- Pre-Hit: Elbow angle 70.7 deg is cramped vs 90 deg target.
- Hit: Elbow at 150.8 deg needs more opening toward 165 deg.
- Follow-Through & Timing: Short 0.13s deceleration at 138.0 deg.

Footwork & Court Positioning: Stance width 0.34m is slightly narrow.

Key Adjustments:
1. Open the elbow 14.2 deg at contact.
2. Widen foot stance past 0.40m.

Practice Drill: 20 shadow overhead swings pausing at full extension."""
        parsed = parse_coaching_feedback(raw)
        self.assertTrue(parsed["is_structured"])
        self.assertIn("elbow flexion deficit", parsed["overall"])
        self.assertEqual([p["key"] for p in parsed["phases"]], ["pre_hit", "hit", "follow_through"])
        self.assertIn("0.34m", parsed["footwork"])
        self.assertEqual(len(parsed["adjustments"]), 2)
        self.assertIn("20 shadow", parsed["drill"])

        clean = parse_coaching_feedback("Clean shot: all measured joint angles are within target ranges.")
        self.assertFalse(clean["is_structured"])
        self.assertIn("Clean shot", clean["raw"])

        prose_adj = parse_coaching_feedback(
            "Overall Assessment: Needs extension.\nKey Adjustments: Open elbow 14 deg. Lower shoulder slightly. Raise elbow in follow-through.\nPractice Drill: 10 shadow swings."
        )
        self.assertEqual(len(prose_adj["adjustments"]), 3)


class AnalysisDetailContextTests(TestCase):
    def setUp(self):
        self._media_tmp = tempfile.TemporaryDirectory()
        self._media_override = override_settings(MEDIA_ROOT=self._media_tmp.name)
        self._media_override.enable()

    def tearDown(self):
        self._media_override.disable()
        self._media_tmp.cleanup()

    def test_analysis_detail_computes_float_duration_and_parsed_feedback(self):
        from django.contrib.auth.models import User

        user = User.objects.create_user(username="owner_qwen", password="StrongTestPassword!99")
        self.client.force_login(user)
        vid = SimpleUploadedFile("clip.mp4", b"fake-mp4-bytes", content_type="video/mp4")
        obj = VideoAnalysis.objects.create(
            user=user,
            input_video=vid,
            shot_type="smash",
            is_analyzed=True,
            analysis_summary={
                "status": "complete",
                "shot_type": "smash",
                "timing": {"preparation_time": 0.25, "follow_through_time": 0.129},
                "angles": {"pre_hit": 70.7, "hit": 150.8, "follow_through": 138.0},
                "ideal_angles": {"pre_hit": 90, "hit": 165, "follow_through": 150},
                "angle_differences": {"pre_hit": -19.3, "hit": -14.2, "follow_through": -12.0},
                "footwork_3d": {"phases": {"hit": {"stance_width_m": 0.34}}},
                "ai_feedback": "Overall Assessment: Solid.\nKey Adjustments:\n1. Open elbow.\nPractice Drill: Shadow swings.",
            },
        )
        res = self.client.get(reverse("analyzer:analysis_detail", args=[obj.id]))
        self.assertEqual(res.status_code, 200)
        self.assertAlmostEqual(res.context["total_shot_duration"], 0.379, places=3)
        self.assertTrue(res.context["parsed_feedback"]["is_structured"])
        self.assertIn(b"0.379s", res.content)
        self.assertNotIn(b"0.000s", res.content)

    def test_diagnoses_propagate_left_dominant_hand(self):
        from analyzer.services.ollama_feedback_service import build_biomechanical_diagnoses

        summary = {
            "shot_type": "smash",
            "dominant_hand": "left",
            "angles": {"hit": 140.0},
            "ideal_angles": {"hit": 165.0},
            "angle_differences": {"hit": -25.0},
            "shoulder_angles": {"hit": 80.0},
            "ideal_shoulder_angles": {"hit": 105.0},
            "shoulder_differences": {"hit": -25.0},
        }
        diag = build_biomechanical_diagnoses(summary)
        self.assertEqual(diag["dominant_hand"], "left")
        self.assertIn("left hitting elbow", diag["hit_elbow"]["cue"])
        self.assertIn("left hitting elbow", diag["hit_shoulder"]["cue"])

    def test_diagnoses_include_shuttle_launch_and_flat_smash_cue(self):
        from analyzer.services.ollama_feedback_service import build_biomechanical_diagnoses

        diag = build_biomechanical_diagnoses({
            "shot_type": "smash",
            "shuttle_physics": {
                "shuttle_speed_kmh": 182.4,
                "attack_angle_deg": 2.5,
                "speed_source": "court_3d",
            },
        })
        self.assertIn("shuttle_launch", diag)
        self.assertEqual(diag["shuttle_launch"]["shuttle_speed_kmh"], 182.4)
        self.assertIn("flat_smash_angle", diag["shuttle_launch"]["cue"])

    def test_diagnoses_emit_positive_footwork_strengths_and_ctx_4096(self):
        from analyzer.services.ollama_feedback_service import (
            MAX_TOKENS,
            NUM_CTX,
            build_biomechanical_diagnoses,
        )

        self.assertEqual(NUM_CTX, 4096)
        self.assertGreaterEqual(MAX_TOKENS, 768)
        diag = build_biomechanical_diagnoses({
            "shot_type": "smash",
            "footwork_3d": {"phases": {"hit": {"stance_width_m": 0.70, "hip_shoulder_separation_deg": 28.1}}},
        })
        strengths = diag.get("footwork_strengths") or []
        flags = diag.get("footwork_flags") or []
        self.assertTrue(any("stance_width_ok" in s for s in strengths))
        self.assertTrue(any("hip_shoulder_coil_ok" in s for s in strengths))
        self.assertFalse(any("narrow_stance" in f for f in flags))

    @mock.patch("analyzer.services.ollama_feedback_service.requests.post")
    def test_rallylens_game_analysis_uses_rally_prompt_payload_and_parser(self, mock_post):
        from analyzer.services.ollama_feedback_service import (
            RALLY_SYSTEM_PROMPT,
            is_rally_analysis,
        )

        mock_resp = mock.Mock()
        mock_resp.json.return_value = {
            "choices": [{
                "message": {
                    "content": (
                        "Overall Assessment: High-tempo 16-stroke exchange dominated by midcourt replies.\n"
                        "Rally Breakdown:\n"
                        "- Shot Selection & Tempo: 5 smashes and 3 defensive lifts across 41.12s (2.57s/shot).\n"
                        "- Depth & Placement: 60% midcourt depth with 75% straight shots.\n"
                        "- Pressure & Transitions: Near player forced lifts after early smash sequence.\n"
                        "Court Positioning & Coverage: Near player anchored midcourt right with wide spacing.\n"
                        "Tactical Adjustments:\n"
                        "1. Push clears deeper past 4.5m to avoid midcourt exposure.\n"
                        "2. Mix in cross-court drops to disrupt straight-line anticipation.\n"
                        "3. Tighten front-court net shots to stretch the opponent vertically.\n"
                        "Practice Drill: 2-vs-1 lift-drop-smash pattern, 12 shuttles per set."
                    )
                }
            }]
        }
        mock_resp.raise_for_status.return_value = None
        mock_post.return_value = mock_resp

        rally_summary = {
            "status": "complete",
            "shot_type": "game_analysis",
            "video_fps": 25.0,
            "angles": {"pre_hit": 142.4, "hit": 152.2, "follow_through": 130.7},
            "ideal_angles": {"pre_hit": 90.0, "hit": 165.0, "follow_through": 150.0},
            "angle_differences": {"pre_hit": 52.4, "hit": -12.8, "follow_through": -19.3},
            "timing": {"preparation_time": 0.4, "follow_through_time": 16.68},
            "footwork_3d": {"phases": {"hit": {"stance_width_m": 1.0}}},
            "court_calibration": {"court_region": "full", "homography": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]},
            "court_world_3d": {
                "enabled": True,
                "dominant_zone": "Midcourt Right",
                "zone_distribution": {"Midcourt Right": 65.0, "Rear Left": 35.0},
                "footwork_travel_m": 12.4,
                "extrapolated_lines": [{"x1": 0, "y1": 0, "x2": 10, "y2": 10}],
                "player_trail": [{"x_m": 3.0, "y_m": 9.0}],
            },
            "rally_analysis": {
                "stroke_count": 4,
                "rally_duration_s": 8.0,
                "players_detected": 2,
                "stroke_type_counts": {"serve": 1, "smash": 1, "defensive_lift": 1, "drive": 1},
                "strokes": [
                    {"stroke_index": 1, "player_role": "near", "stroke_type": "serve", "target_depth_m": 2.9, "target_depth_band": "mid", "direction": "straight"},
                    {"stroke_index": 2, "player_role": "far", "stroke_type": "smash", "target_depth_m": 3.1, "target_depth_band": "mid", "direction": "straight"},
                    {"stroke_index": 3, "player_role": "near", "stroke_type": "defensive_lift", "target_depth_m": 5.1, "target_depth_band": "deep", "direction": "straight"},
                    {"stroke_index": 4, "player_role": "far", "stroke_type": "drive", "target_depth_m": 2.5, "target_depth_band": "mid", "direction": "cross"},
                ],
                "landing_points": [{"x_m": 2.0, "y_m": 4.0}],
                "player_positions_by_role": {"near": [{"x_m": 3.0, "y_m": 9.0}]},
            },
        }
        self.assertTrue(is_rally_analysis(rally_summary))
        self.assertTrue(needs_coaching_cue(rally_summary))

        output = generate_feedback(rally_summary)
        mock_post.assert_called_once()
        req_payload = mock_post.call_args[1]["json"]
        self.assertEqual(req_payload["messages"][0]["content"], RALLY_SYSTEM_PROMPT)
        self.assertNotEqual(req_payload["messages"][0]["content"], SYSTEM_PROMPT)

        user_json = json.loads(req_payload["messages"][1]["content"])
        for forbidden in ("angles", "ideal_angles", "angle_differences", "timing", "footwork_3d", "key_frames", "diagnoses"):
            self.assertNotIn(forbidden, user_json)
        self.assertIn("rally_diagnoses", user_json)
        ra = user_json["rally_analysis"]
        self.assertEqual(ra["stroke_count"], 4)
        self.assertEqual(ra["avg_stroke_interval_s"], 2.0)
        self.assertIn("by_player", ra)
        self.assertIn("depth_distribution", ra)
        self.assertIn("direction_distribution", ra)
        self.assertEqual(len(ra["stroke_sequence"]), 4)
        for raw_key in ("strokes", "landing_points", "player_positions_by_role"):
            self.assertNotIn(raw_key, ra)

        parsed = parse_coaching_feedback(output)
        self.assertTrue(parsed["is_structured"])
        self.assertEqual(parsed["mode"], "rally")
        self.assertEqual([p["key"] for p in parsed["phases"]], ["shot_selection", "depth_placement", "pressure_transitions"])
        self.assertIn("midcourt right", parsed["footwork"].lower())
        self.assertEqual(len(parsed["adjustments"]), 3)
        self.assertIn("2-vs-1", parsed["drill"])
