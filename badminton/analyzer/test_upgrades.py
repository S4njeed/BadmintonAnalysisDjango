"""Unit tests for InstantHMR 3D biomechanics, 3D court world, shuttle physics, and deterministic coaching tags."""

import json
import os
import tempfile
from unittest import mock

import cv2
import numpy as np
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import SimpleTestCase, TestCase, override_settings
from django.urls import reverse

from analyzer.forms import VideoUploadForm
from analyzer.models import VideoAnalysis
from analyzer.services.badminton_pose_estimator import BadmintonVideoTracker
from analyzer.services.court_calibration_service import (
    compute_homography_from_landmarks,
    detect_white_line_court,
    extract_static_floor_frame,
    order_corners,
)
from analyzer.services.court_world_3d_service import CourtWorld3D
from analyzer.services.instanthmr_service import (
    MHR70,
    compute_3d_biomechanics,
    mhr70_to_coco17,
)
from analyzer.services.ollama_feedback_service import (
    build_biomechanical_diagnoses,
    generate_feedback,
)
from analyzer.services.shuttle_trajectory_service import (
    ShuttleKalmanFilter,
    detect_hit_frame,
    filter_and_smooth_trajectory,
)


class InstantHMRBiomechanicsTests(SimpleTestCase):
    def test_mhr70_to_coco17_and_3d_angles(self):
        j3 = np.zeros((70, 3), dtype=np.float32)
        # Right shoulder at origin, hip directly below (+Y is down)
        j3[MHR70["R_SHOULDER"]] = [0.2, 0.0, 0.0]
        j3[MHR70["R_HIP"]] = [0.2, 0.5, 0.0]
        j3[MHR70["L_SHOULDER"]] = [-0.2, 0.0, 0.0]
        j3[MHR70["L_HIP"]] = [-0.2, 0.5, 0.0]
        # 90 deg elbow bend: shoulder=(0.2,0,0), elbow=(0.5,0,0), wrist=(0.5,-0.3,0)
        j3[MHR70["R_ELBOW"]] = [0.5, 0.0, 0.0]
        j3[MHR70["R_WRIST"]] = [0.5, -0.3, 0.0]
        j3[MHR70["NOSE"]] = [0.0, -0.15, 0.0]
        # Wide knee-bent athletic stance
        j3[MHR70["L_KNEE"]] = [-0.3, 0.85, 0.2]
        j3[MHR70["L_ANKLE"]] = [-0.35, 1.25, 0.0]
        j3[MHR70["R_KNEE"]] = [0.3, 0.85, 0.2]
        j3[MHR70["R_ANKLE"]] = [0.35, 1.25, 0.0]
        j3[MHR70["L_BIG_TOE"]] = [-0.35, 1.28, 0.15]
        j3[MHR70["L_HEEL"]] = [-0.35, 1.25, -0.05]
        j3[MHR70["R_BIG_TOE"]] = [0.35, 1.28, 0.15]
        j3[MHR70["R_HEEL"]] = [0.35, 1.25, -0.05]

        j2 = np.ones((70, 2), dtype=np.float32) * 100.0
        j2[MHR70["R_WRIST"]] = [320.0, 140.0]

        coco = mhr70_to_coco17(j2)
        self.assertEqual(coco.shape, (17, 3))
        self.assertEqual(tuple(coco[10, :2]), (320.0, 140.0))

        bio = compute_3d_biomechanics(j3, j2)
        self.assertAlmostEqual(bio["elbow_angle_3d"], 90.0, delta=0.5)
        self.assertAlmostEqual(bio["shoulder_angle_3d"], 90.0, delta=0.5)
        self.assertAlmostEqual(bio["stance_width_m"], 0.70, delta=0.02)
        self.assertGreater(bio["contact_above_head_m"], 0.10)
        self.assertGreater(bio["heel_lift_m"], 0.0)


class CourtWorldAndWhiteLineTests(SimpleTestCase):
    def test_detect_white_line_court_on_wood_floor_ignores_upper_wall(self):
        frame = np.full((720, 1280, 3), (95, 145, 190), dtype=np.uint8)  # warm wood floor
        frame[:350, :] = (160, 160, 160)  # realistic gray gym wall above floor
        # Upper-wall fake white rectangles (basketball backboard / door) MUST be ignored
        cv2.rectangle(frame, (820, 40), (1120, 220), (255, 255, 255), 5)
        cv2.rectangle(frame, (40, 80), (200, 300), (255, 255, 255), 5)
        # Actual court lines in floor band y >= 380
        pts = np.array([[280, 380], [1000, 380], [1160, 680], [120, 680]], dtype=np.int32)
        cv2.polylines(frame, [pts], isClosed=True, color=(250, 250, 250), thickness=6)
        cv2.line(frame, (640, 380), (640, 680), (250, 250, 250), 5)
        cv2.line(frame, (200, 530), (1080, 530), (250, 250, 250), 5)

        res = detect_white_line_court(frame)
        self.assertTrue(res["detected"])
        self.assertEqual(res["method"], "white_lines")
        self.assertEqual(len(res["corners"]), 4)
        for _, cy in res["corners"]:
            self.assertGreaterEqual(cy, 340.0)

    def test_detect_white_line_court_handles_2d_hough_output(self):
        frame = np.full((720, 1280, 3), (95, 145, 190), dtype=np.uint8)
        frame[:350, :] = (160, 160, 160)
        # OpenCV 4.11+ may return 2D (N, 4) int32 arrays from cv2.HoughLinesP
        lines_2d = np.array([
            [280, 380, 1000, 380],
            [120, 680, 1160, 680],
            [280, 380, 120, 680],
            [1000, 380, 1160, 680],
            [640, 380, 640, 680],
        ], dtype=np.int32)
        with mock.patch("analyzer.services.court_calibration_service.cv2.HoughLinesP", return_value=lines_2d):
            res = detect_white_line_court(frame)
        self.assertTrue(res["detected"])
        self.assertEqual(len(res["corners"]), 4)

    def test_order_corners_no_duplicates_and_partial_court_extrapolation(self):
        # Skewed trapezoid where naive sum/diff could repeat a vertex
        skewed = np.array([[95.8, 966.7], [1638.0, 480.0], [2542.2, 1023.9], [420.0, 610.0]], dtype=np.float32)
        ordered = order_corners(skewed)
        unique_pts = {tuple(np.round(p, 1)) for p in ordered}
        self.assertEqual(len(unique_pts), 4)

        # Synthetic 3D perspective camera viewing left-rear corner -> net
        w_img, h_img = 1920, 1080
        f = 1800.0
        K = np.array([[f, 0.0, w_img / 2.0], [0.0, f, h_img / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        cam_world = np.array([[-1.5, -2.5, 2.5]], dtype=np.float64)  # side-rear camera at 2.5m height
        target_look = np.array([2.5, 4.0, 0.0], dtype=np.float64)
        z_cam = (target_look - cam_world[0]); z_cam /= np.linalg.norm(z_cam)
        x_cam = np.cross(z_cam, np.array([0.0, 0.0, 1.0])); x_cam /= np.linalg.norm(x_cam)
        y_cam = np.cross(z_cam, x_cam)
        R = np.stack([x_cam, y_cam, z_cam], axis=0)
        tvec = -R @ cam_world[0]
        rvec, _ = cv2.Rodrigues(R)

        def proj(xw, yw):
            pt, _ = cv2.projectPoints(np.array([[xw, yw, 0.0]]), rvec, tvec, K, None)
            return [float(pt[0, 0, 0]), float(pt[0, 0, 1])]

        # Only click left-rear quadrant landmarks: far_left_back, net_post_left, far_center_T, far_center_back
        clicks = [proj(0.0, 0.0), proj(0.0, 6.70), proj(3.05, 4.72), proj(3.05, 0.0)]
        H = compute_homography_from_landmarks(clicks, court_region="left_rear_to_net")
        self.assertIsNotNone(H)

        # Reject duplicate vertices
        self.assertIsNone(compute_homography_from_landmarks([clicks[0], clicks[1], clicks[2], clicks[0]], court_region="left_rear_to_net"))

        # Verify extrapolated far-half point PAST the net (e.g. X=5.5m, Y=11.0m) projects accurately
        world = CourtWorld3D(clicks, (h_img, w_img), court_region="left_rear_to_net")
        self.assertEqual((world.width_m, world.length_m), (6.10, 13.40))
        far_px = proj(5.50, 11.00)
        xm, ym = world.project_foot_to_court(*far_px)
        self.assertAlmostEqual(xm, 5.50, delta=0.15)
        self.assertAlmostEqual(ym, 11.00, delta=0.15)
        lines = world.get_extrapolated_court_lines_px()
        self.assertTrue(any(ln["kind"] == "net" for ln in lines))

    def test_court_world_projection_and_zones(self):
        corners = [[280, 150], [1000, 150], [1140, 620], [140, 620]]
        world = CourtWorld3D(corners, (720, 1280), court_region="full")
        center_px = world.court_to_image(3.05, 10.0)
        xm, ym = world.project_foot_to_court(*center_px)
        self.assertAlmostEqual(xm, 3.05, delta=0.1)
        self.assertAlmostEqual(ym, 10.0, delta=0.1)
        self.assertIn("Center", world.classify_court_zone(xm, ym))

        summary = world.summarize_court_movement(
            [
                {"timestamp": 0.1, "x_m": 3.0, "y_m": 9.5, "zone": "Midcourt Center (Near Side)"},
                {"timestamp": 0.3, "x_m": 3.0, "y_m": 10.5, "zone": "Midcourt Center (Near Side)"},
            ]
        )
        self.assertAlmostEqual(summary["footwork_travel_m"], 1.0, delta=0.05)

    def test_prepare_shuttle_background_with_ndarray_frames_no_truthiness_error(self):
        frame = np.full((720, 1280, 3), (95, 145, 190), dtype=np.uint8)
        pts = np.array([[280, 380], [1000, 380], [1160, 680], [120, 680]], dtype=np.int32)
        cv2.polylines(frame, [pts], isClosed=True, color=(250, 250, 250), thickness=6)
        frames = [frame.copy() for _ in range(4)]

        floor = extract_static_floor_frame(frames)
        self.assertIsNotNone(floor)

        with mock.patch("analyzer.services.badminton_pose_estimator.RFDETRPersonDetector"), \
             mock.patch("analyzer.services.badminton_pose_estimator.TrackNetV6Tracker"), \
             mock.patch("analyzer.services.badminton_pose_estimator.RFDETRShuttleDetector"):
            tracker = BadmintonVideoTracker(
                use_instanthmr=False,
                enable_3d_court_world=True,
                court_calibration={"court_region": "half"},
            )
            tracker.prepare_shuttle_background(frames, fps=30.0, process_interval=1)
            self.assertIsNotNone(tracker.court_world)


class ShuttlePhysicsTests(SimpleTestCase):
    def test_kalman_outlier_rejection_and_velocity_reversal_hit(self):
        kf = ShuttleKalmanFilter()
        kf.configure_fps(30.0)
        accepted1, _, _ = kf.gate_and_update(100.0, 200.0, 1, fps=30.0)
        accepted2, _, _ = kf.gate_and_update(112.0, 198.0, 2, fps=30.0)
        outlier, _, _ = kf.gate_and_update(900.0, 50.0, 3, fps=30.0)
        self.assertTrue(accepted1)
        self.assertTrue(accepted2)
        self.assertFalse(outlier)

        # Build incoming shuttle (+X toward wrist at frame 10 -> x=300, y=200), then sharp smash rebound (-X, +Y)
        raw = []
        wrist = []
        for f in range(1, 20):
            if f <= 10:
                x = 120.0 + f * 18.0
                y = 200.0 - (f - 5) * 1.5
            else:
                x = 300.0 - (f - 10) * 32.0
                y = 192.5 + (f - 10) * 12.0
            raw.append((f, x, y))
            wrist.append((f, 305.0, 200.0))
        # Inject isolated outlier at frame 6
        raw[5] = (6, 980.0, 20.0)

        smoothed, rejected = filter_and_smooth_trajectory(raw, fps=30.0)
        self.assertEqual(rejected, 1)
        hit = detect_hit_frame(smoothed, wrist, fps=30.0)
        self.assertIsNotNone(hit)
        self.assertLessEqual(abs(hit["frame_idx"] - 10), 1)
        self.assertGreater(hit["direction_change_deg"], 90.0)

    def test_isolated_single_frame_shuttle_blip_rejected(self):
        import torch

        with mock.patch("analyzer.services.badminton_pose_estimator.RFDETRPersonDetector"), \
             mock.patch("analyzer.services.badminton_pose_estimator.TrackNetV6Tracker"), \
             mock.patch("analyzer.services.badminton_pose_estimator.RFDETRShuttleDetector"):
            tracker = BadmintonVideoTracker(use_instanthmr=False)
        tracker.video_fps = 240.0
        tracker.tracked_id = 0

        fake_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        kps = np.zeros((1, 17, 3), dtype=np.float32)
        kps[0, :, 2] = 0.9
        kps[0, tracker.KEYPOINTS["RIGHT_SHOULDER"], :2] = [800, 380]
        kps[0, tracker.KEYPOINTS["RIGHT_ELBOW"], :2] = [840, 350]
        kps[0, tracker.KEYPOINTS["RIGHT_WRIST"], :2] = [868, 326]
        kps[0, tracker.KEYPOINTS["LEFT_SHOULDER"], :2] = [740, 380]
        kp_tensor = torch.from_numpy(kps)

        # Case 1: isolated single-frame blip right on the player's wrist
        blip_box = np.array([856.0, 314.0, 880.0, 338.0], dtype=np.float32)
        with mock.patch.object(tracker, "detect_shuttlecock", return_value=blip_box):
            tracker.analyze_frame(fake_frame, kp_tensor, 2.517, frame_idx=604, skip_overlay=True)
            tracker.shuttle_trajectory.append((604, 868.0, 326.0))
        self.assertIsNone(tracker.min_distance_frame)
        tracker.finalize_shot_detection([fake_frame], fps=240.0)
        self.assertIsNone(tracker.overlay_telemetry_frames[0]["sh"])

        # Case 2: coherent 2-frame track is confirmed for min_distance_frame and kept in overlay telemetry
        box1 = np.array([820.0, 300.0, 844.0, 324.0], dtype=np.float32)
        box2 = np.array([856.0, 314.0, 880.0, 338.0], dtype=np.float32)
        tracker.shuttle_trajectory.clear()
        tracker.overlay_telemetry_frames.clear()
        tracker.min_distance_frame = None
        tracker.min_shuttle_distance = float("inf")

        def _seq_detect(*args, **kwargs):
            fi = kwargs.get("frame_idx")
            if fi == 600:
                tracker.shuttle_trajectory.append((600, 832.0, 312.0))
                return box1
            tracker.shuttle_trajectory.append((604, 868.0, 326.0))
            return box2

        with mock.patch.object(tracker, "detect_shuttlecock", side_effect=_seq_detect):
            tracker.analyze_frame(fake_frame, kp_tensor, 2.500, frame_idx=600, skip_overlay=True)
            tracker.analyze_frame(fake_frame, kp_tensor, 2.517, frame_idx=604, skip_overlay=True)
        self.assertIsNotNone(tracker.min_distance_frame)
        self.assertAlmostEqual(tracker.min_distance_frame["timestamp"], 2.517, places=3)
        tracker.finalize_shot_detection([fake_frame], fps=240.0)
        self.assertIsNotNone(tracker.overlay_telemetry_frames[0]["sh"])
        self.assertIsNotNone(tracker.overlay_telemetry_frames[1]["sh"])

        # Case 3: slow-drifting static background object (2 px per 8 frames @ 240 fps = 60 px/s) is rejected
        tracker.shuttle_trajectory.clear()
        tracker.overlay_telemetry_frames.clear()
        tracker.min_distance_frame = None
        tracker.min_shuttle_distance = float("inf")
        vent_seq = [(352, 1064.0, 216.0), (360, 1066.0, 216.0), (368, 1068.0, 216.0)]
        vent_map = {f: np.array([x - 16.0, y - 16.0, x + 16.0, y + 16.0], dtype=np.float32) for f, x, y in vent_seq}

        def _vent_detect(*args, **kwargs):
            fi = kwargs.get("frame_idx")
            bx = vent_map[fi]
            tracker.shuttle_trajectory.append((fi, 0.5 * float(bx[0] + bx[2]), 0.5 * float(bx[1] + bx[3])))
            return bx

        with mock.patch.object(tracker, "detect_shuttlecock", side_effect=_vent_detect):
            for fi, _, _ in vent_seq:
                tracker.analyze_frame(fake_frame, kp_tensor, fi / 240.0, frame_idx=fi, skip_overlay=True)
        self.assertIsNone(tracker.min_distance_frame)
        tracker.finalize_shot_detection([fake_frame], fps=240.0)
        self.assertTrue(all(fr["sh"] is None for fr in tracker.overlay_telemetry_frames))


class MultimodalAndPreAnalysisTests(TestCase):
    def setUp(self):
        self._media_tmp = tempfile.TemporaryDirectory()
        self._media_override = override_settings(MEDIA_ROOT=self._media_tmp.name)
        self._media_override.enable()

    def tearDown(self):
        self._media_override.disable()
        self._media_tmp.cleanup()

    def test_deterministic_diagnoses_and_multimodal_payload(self):
        summary = {
            "status": "complete",
            "shot_type": "smash",
            "angles": {"pre_hit": 67.53, "hit": 179.49, "follow_through": 170.3},
            "ideal_angles": {"pre_hit": 90, "hit": 165, "follow_through": 150},
            "angle_differences": {"pre_hit": None, "hit": None, "follow_through": None},
            "timing": {"preparation_time": 0.75, "follow_through_time": 0.05},
            "footwork_3d": {
                "phases": {
                    "hit": {
                        "left_knee_angle_3d": 170.0,
                        "right_knee_angle_3d": 168.0,
                        "stance_width_m": 0.28,
                        "contact_above_head_m": 0.04,
                    }
                }
            },
        }
        diag = build_biomechanical_diagnoses(summary)
        self.assertEqual(diag["pre_hit_elbow"]["status"], "cramped_too_bent")
        self.assertEqual(diag["hit_elbow"]["status"], "over_extended_locked")
        self.assertIn("avoid locking straight", diag["hit_elbow"]["cue"])
        self.assertTrue(diag.get("footwork_flags"))

        fake_img = np.zeros((100, 100, 3), dtype=np.uint8)
        with mock.patch("analyzer.services.ollama_feedback_service.requests.post") as mock_post:
            resp = mock.Mock()
            resp.status_code = 200
            resp.json.return_value = {"choices": [{"message": {"content": "Overall Assessment: Solid drill target."}}]}
            resp.raise_for_status.return_value = None
            mock_post.return_value = resp

            generate_feedback(summary, keyframe_images={"hit": fake_img})
            sent_content = mock_post.call_args[1]["json"]["messages"][1]["content"]
            self.assertIsInstance(sent_content, list)
            self.assertEqual(sent_content[0]["type"], "text")
            self.assertEqual(sent_content[1]["type"], "image_url")
            self.assertTrue(sent_content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))

    def test_upload_form_and_start_analysis_opt_in_3d_court(self):
        from django.contrib.auth.models import User

        user = User.objects.create_user(username="owner_start", password="StrongTestPassword!99")
        self.client.force_login(user)
        form = VideoUploadForm()
        self.assertIn("enable_3d_court_world", form.fields)
        self.assertIn("court_region", form.fields)

        vid = SimpleUploadedFile("clip.mp4", b"fake-mp4-bytes", content_type="video/mp4")
        obj = VideoAnalysis.objects.create(user=user, input_video=vid, shot_type="smash")
        self.assertFalse(obj.enable_3d_court_world)

        with mock.patch("analyzer.views.ANALYSIS_EXECUTOR.submit") as mock_submit:
            url = reverse("analyzer:start_analysis", args=[obj.id])
            res = self.client.post(
                url,
                data=json.dumps({"enable_3d_court_world": True, "court_region": "half"}),
                content_type="application/json",
            )
            self.assertEqual(res.status_code, 200)
            obj.refresh_from_db()
            self.assertTrue(obj.enable_3d_court_world)
            self.assertEqual(obj.court_region, "half")
            mock_submit.assert_called_once()

    def test_conditional_rallylens_panel_and_partial_court_save(self):
        from django.contrib.auth.models import User

        user = User.objects.create_user(username="owner_rally", password="StrongTestPassword!99")
        self.client.force_login(user)
        vid = SimpleUploadedFile("clip.mp4", b"fake-mp4-bytes", content_type="video/mp4")
        # Plain single-shot analysis without 3D court world -> hides RallyLens panel
        shot_only = VideoAnalysis.objects.create(
            user=user,
            input_video=vid,
            shot_type="smash",
            enable_3d_court_world=False,
            is_analyzed=True,
            analysis_summary={"status": "complete", "shot_type": "smash"},
        )
        res_hidden = self.client.get(reverse("analyzer:analysis_detail", args=[shot_only.id]))
        self.assertEqual(res_hidden.status_code, 200)
        self.assertNotIn(b"Court &amp; Spatial Match Analytics", res_hidden.content)

        # Game analysis mode -> shows court analytics panel + interactive calibration canvas
        game_obj = VideoAnalysis.objects.create(
            user=user,
            input_video=SimpleUploadedFile("game.mp4", b"fake-mp4-bytes", content_type="video/mp4"),
            shot_type="game_analysis",
            is_analyzed=True,
            analysis_summary={
                "status": "complete",
                "shot_type": "game_analysis",
                "key_frames": {
                    "hit": {"timestamp": 1.0, "keypoints": [[500, 400, 0.9]] * 17}
                },
            },
        )
        res_shown = self.client.get(reverse("analyzer:analysis_detail", args=[game_obj.id]))
        self.assertEqual(res_shown.status_code, 200)
        self.assertIn(b"Court &amp; Spatial Match Analytics", res_shown.content)
        self.assertIn(b"calibrationCanvas", res_shown.content)

        # Save partial-court calibration -> validates, computes full 6.10x13.40 world, returns extrapolated_lines
        save_url = reverse("analyzer:save_court_calibration", args=[game_obj.id])
        res_save = self.client.post(
            save_url,
            data=json.dumps({
                "court_region": "left_rear_to_net",
                "points": [[220, 460], [920, 480], [720, 620], [160, 640]],
            }),
            content_type="application/json",
        )
        self.assertEqual(res_save.status_code, 200)
        body = res_save.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(len(body.get("extrapolated_lines", [])) > 0)
        self.assertEqual(body["court_world_3d"]["court_dimensions_m"], [6.1, 13.4])

    def test_rawvideo_ffmpeg_command_and_instanthmr_joints_only(self):
        from analyzer.services.instanthmr_service import InstantHMREstimator
        from analyzer.services.video_analysis_app import build_ffmpeg_command

        nv_cmd = build_ffmpeg_command(1920, 1080, 60.0, "out.mp4", use_nvenc=True)
        self.assertIn("rawvideo", nv_cmd)
        self.assertIn("bgr24", nv_cmd)
        self.assertIn("h264_nvenc", nv_cmd)
        self.assertNotIn("png", nv_cmd)

        cpu_cmd = build_ffmpeg_command(1280, 720, 30.0, "out.mp4", use_nvenc=False)
        self.assertIn("libx264", cpu_cmd)
        self.assertIn("veryfast", cpu_cmd)

        est = InstantHMREstimator.__new__(InstantHMREstimator)
        est.is_ready = True
        est.provider = "CPUExecutionProvider"
        est.focal = None
        est.input_size = 288
        est.cliff_focal = True
        est.n_crops = 0
        est.scales = (1.0,)
        est.pose_filter = None
        est.network = mock.MagicMock()
        est.network.run.return_value = [
            np.zeros((1, 204), dtype=np.float32),
            np.zeros((1, 45), dtype=np.float32),
            np.array([[0.0, 0.0, 4.0]], dtype=np.float32),
            np.zeros((1, 70, 2), dtype=np.float32),
        ]
        est.body = mock.MagicMock()
        est.body.run.return_value = [np.zeros((1, 70, 3), dtype=np.float32)]

        fake_img = np.zeros((480, 640, 3), dtype=np.uint8)
        res = est.predict(fake_img, [[100.0, 50.0, 300.0, 400.0]])
        self.assertEqual(len(res), 1)
        est.body.run.assert_called_once()
        self.assertEqual(est.body.run.call_args[0][0], ["joints_3d"])

    def test_instanthmr_crop_first_bgr_to_rgb(self):
        from analyzer.services.instanthmr_service import InstantHMREstimator

        est = InstantHMREstimator.__new__(InstantHMREstimator)
        est.input_size = 288
        est.cliff_focal = True
        # Pure blue in BGR = (255, 0, 0) -> pure blue in RGB = (0, 0, 255)
        img_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        img_bgr[:, :, 0] = 255
        crop_rgb, _, _ = est._crop(img_bgr, np.array([100.0, 100.0, 300.0, 300.0]), 1.0, 800.0)
        self.assertEqual(crop_rgb.shape, (288, 288, 3))
        self.assertGreater(int(crop_rgb[144, 144, 2]), 250)
        self.assertEqual(int(crop_rgb[144, 144, 0]), 0)

    def test_tracknet_detect_batch_stride3_all_heatmaps(self):
        import torch
        from analyzer.services.tracknet_service import TrackNetV6Tracker

        tn = TrackNetV6Tracker.__new__(TrackNetV6Tracker)
        tn.device = torch.device("cpu")
        tn.threshold = 0.35
        tn.box_radius = 12
        tn.temporal_lag = 2
        tn.is_ready = True

        # Fake model returning 3 distinct heatmap peaks per batch item
        class DummyNet(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def forward(self, x):
                self.calls += 1
                bs = x.shape[0]
                out = torch.zeros((bs, 3, 288, 512), dtype=torch.float32)
                for b in range(bs):
                    out[b, 0, 50, 100] = 0.9
                    out[b, 1, 100, 200] = 0.9
                    out[b, 2, 150, 300] = 0.9
                return out

        dummy = DummyNet()
        tn.model = dummy
        small_frames = [np.zeros((288, 512, 3), dtype=np.uint8) for _ in range(12)]
        frame_indices = [i * 4 for i in range(12)]
        out_map = tn.detect_batch(small_frames, (1024, 576), frame_indices, batch_size=4)
        self.assertEqual(len(out_map), 12)
        self.assertTrue(all(v is not None for v in out_map.values()))
        # With lag=2, stride-2 (ch1 + ch2), and N=12 -> 6 triplets across 2 batches of 4
        self.assertEqual(dummy.calls, 2)

    def test_prepare_playable_output_video_copy_vs_transcode(self):
        from analyzer.services.video_analysis_app import prepare_playable_output_video

        with mock.patch("analyzer.services.video_analysis_app._probe_video_codec", return_value=("h264", "yuv420p")), \
             mock.patch("analyzer.services.video_analysis_app.subprocess.run") as mock_run, \
             mock.patch("analyzer.services.video_analysis_app.os.path.exists", return_value=True):
            mock_run.return_value = mock.Mock(returncode=0, stderr=b"")
            mode = prepare_playable_output_video("in.mp4", "out.mp4", 240.0)
            self.assertEqual(mode, "stream_copy")
            cmd = mock_run.call_args[0][0]
            self.assertIn("copy", cmd)
            self.assertIn("+faststart", cmd)

        with mock.patch("analyzer.services.video_analysis_app._probe_video_codec", return_value=("hevc", "yuv420p")), \
             mock.patch("analyzer.services.video_analysis_app.subprocess.run") as mock_run:
            mock_run.return_value = mock.Mock(returncode=0, stderr=b"")
            mode = prepare_playable_output_video("in.mov", "out.mp4", 120.0, use_nvenc=True)
            self.assertEqual(mode, "transcode")
            cmd = mock_run.call_args[0][0]
            self.assertIn("h264_nvenc", cmd)
            self.assertIn("60.000", cmd)

    def test_analysis_detail_renders_client_canvas_telemetry(self):
        from django.contrib.auth.models import User

        user = User.objects.create_user(username="owner_canvas", password="StrongTestPassword!99")
        self.client.force_login(user)
        vid = SimpleUploadedFile("clip.mp4", b"fake-mp4-bytes", content_type="video/mp4")
        out_vid = SimpleUploadedFile("out.mp4", b"fake-out-bytes", content_type="video/mp4")
        obj = VideoAnalysis.objects.create(
            user=user,
            input_video=vid,
            output_video=out_vid,
            shot_type="smash",
            is_analyzed=True,
            analysis_summary={
                "status": "complete",
                "shot_type": "smash",
                "video_fps": 240.0,
                "overlay_telemetry": {
                    "version": 1,
                    "width": 1920,
                    "height": 1080,
                    "pose_backend": "3D",
                    "targets": {"hit": 165},
                    "court_lines": [],
                    "frames": [{"t": 0.1, "f": 24, "p": "hit", "ok": 1, "g": 162.5, "s": 104.0, "b": [0.5, 140, 145, 18], "kp": [[100, 100, 0.9]] * 17, "sh": [120, 90, 14], "cp": None}],
                },
            },
        )
        res = self.client.get(reverse("analyzer:analysis_detail", args=[obj.id]))
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"overlay-telemetry-json", res.content)
        self.assertIn(b"toggleOverlaySkeleton", res.content)
        self.assertNotIn(b"analysis_data", res.content)

    def test_rfdetr_person_and_shuttle_detectors_replace_yolo(self):
        import supervision as sv
        from analyzer.services import badminton_pose_estimator as bpe
        from analyzer.services.rfdetr_service import RFDETRPersonDetector, RFDETRShuttleDetector

        # Verify badminton_pose_estimator does not reference ultralytics YOLO
        self.assertFalse(hasattr(bpe, "YOLO"))
        with open(bpe.__file__, "r", encoding="utf-8") as f:
            self.assertNotIn("ultralytics", f.read())

        # RFDETRPersonDetector filters to COCO class_id == 1 ('person') and picks nearest to prev_center
        fake_det = sv.Detections(
            xyxy=np.array([[10, 10, 100, 200], [500, 100, 650, 450], [900, 120, 1020, 460]], dtype=np.float32),
            confidence=np.array([0.95, 0.88, 0.91], dtype=np.float32),
            class_id=np.array([43, 1, 1], dtype=np.int64),  # 43=racket, 1=person
        )
        pdet = RFDETRPersonDetector.__new__(RFDETRPersonDetector)
        pdet.is_ready = True
        pdet.model = mock.MagicMock()
        pdet.model.predict.return_value = fake_det

        dummy_bgr = np.zeros((720, 1280, 3), dtype=np.uint8)
        boxes, confs = pdet.detect_persons(dummy_bgr, conf=0.45)
        self.assertEqual(len(boxes), 2)
        self.assertGreater(confs[0], confs[1])  # sorted descending (0.91 before 0.88)

        chosen = pdet.detect_primary_person(dummy_bgr, prev_center=(570.0, 270.0), conf=0.45)
        self.assertIsNotNone(chosen)
        self.assertAlmostEqual(float(chosen[0]), 500.0, delta=0.1)

        # RFDETRShuttleDetector returns confidence-sorted boxes
        sdet = RFDETRShuttleDetector.__new__(RFDETRShuttleDetector)
        sdet.is_ready = True
        sdet.model = mock.MagicMock()
        sdet.model.predict.return_value = sv.Detections(
            xyxy=np.array([[100, 100, 120, 120], [300, 200, 325, 225]], dtype=np.float32),
            confidence=np.array([0.40, 0.82], dtype=np.float32),
            class_id=np.array([0, 0], dtype=np.int64),
        )
        sboxes, sconfs = sdet.detect(dummy_bgr, conf=0.25)
        self.assertEqual(len(sboxes), 2)
        self.assertAlmostEqual(float(sconfs[0]), 0.82, delta=1e-4)
        self.assertAlmostEqual(float(sboxes[0][0]), 300.0, delta=0.1)

    def test_duplicate_upload_deduplication_and_refcounted_delete(self):
        from django.contrib.auth.models import User
        from analyzer.models import compute_file_sha256

        user = User.objects.create_user(username="owner_dedup", password="StrongTestPassword!99")
        self.client.force_login(user)
        payload_bytes = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"badminton-clip-data" * 16
        upload_url = reverse("analyzer:upload_video")

        res1 = self.client.post(
            upload_url,
            {
                "title": "First",
                "shot_type": "smash",
                "process_interval": 2,
                "input_video": SimpleUploadedFile("clip1.mp4", payload_bytes, content_type="video/mp4"),
            },
        )
        res2 = self.client.post(
            upload_url,
            {
                "title": "Second",
                "shot_type": "clear",
                "process_interval": 2,
                "input_video": SimpleUploadedFile("clip2.mp4", payload_bytes, content_type="video/mp4"),
            },
        )
        self.assertEqual(res1.status_code, 302)
        self.assertEqual(res2.status_code, 302)

        rows = list(VideoAnalysis.objects.filter(user=user).order_by("id"))
        self.assertEqual(len(rows), 2)
        expected_sha = compute_file_sha256(SimpleUploadedFile("chk.mp4", payload_bytes))
        self.assertEqual(rows[0].video_sha256, expected_sha)
        self.assertEqual(rows[1].video_sha256, expected_sha)
        self.assertEqual(rows[0].input_video.name, f"videos/{expected_sha[:16]}.mp4")
        self.assertEqual(rows[1].input_video.name, rows[0].input_video.name)

        videos_dir = os.path.join(self._media_tmp.name, "videos")
        self.assertEqual(len(os.listdir(videos_dir)), 1)
        shared_path = rows[0].input_video.path
        self.assertTrue(os.path.isfile(shared_path))

        # Deleting first row must preserve shared file; deleting second removes it
        rows[0].delete()
        self.assertTrue(os.path.isfile(shared_path))
        rows[1].delete()
        self.assertFalse(os.path.isfile(shared_path))

    def test_save_frame_as_image_resizes_1080p_to_960x540_jpeg(self):
        from django.contrib.auth.models import User
        from analyzer.services.video_analysis_app import DjangoVideoAnalysisApp

        user = User.objects.create_user(username="owner_kf", password="StrongTestPassword!99")
        obj = VideoAnalysis.objects.create(
            user=user,
            input_video=SimpleUploadedFile("kf.mp4", b"fake-mp4", content_type="video/mp4"),
            shot_type="smash",
        )
        app = DjangoVideoAnalysisApp(obj)
        frame_1080p = np.full((1080, 1920, 3), (80, 140, 200), dtype=np.uint8)
        self.assertTrue(app.save_frame_as_image(frame_1080p, "hit_frame"))
        self.assertTrue(obj.hit_frame.name.endswith(".jpg"))

        saved = cv2.imread(obj.hit_frame.path)
        self.assertIsNotNone(saved)
        self.assertEqual(saved.shape, (540, 960, 3))


class LeftHandedSupportTests(TestCase):
    def setUp(self):
        self._media_tmp = tempfile.TemporaryDirectory()
        self._media_override = override_settings(MEDIA_ROOT=self._media_tmp.name)
        self._media_override.enable()

    def tearDown(self):
        self._media_override.disable()
        self._media_tmp.cleanup()

    def _make_asymmetric_mhr70(self):
        from analyzer.services.instanthmr_service import MHR70

        j3 = np.zeros((70, 3), dtype=np.float32)
        j2 = np.zeros((70, 2), dtype=np.float32)
        j3[MHR70["NOSE"]] = [0.0, 0.0, 0.0]
        # Right arm bent at 90 degrees, wrist below nose
        j3[MHR70["R_HIP"]] = [0.15, 0.60, 0.0]
        j3[MHR70["R_SHOULDER"]] = [0.20, 0.15, 0.0]
        j3[MHR70["R_ELBOW"]] = [0.40, 0.15, 0.0]
        j3[MHR70["R_WRIST"]] = [0.40, 0.35, 0.0]
        # Left arm extended straight overhead (~180 deg), wrist well above nose
        j3[MHR70["L_HIP"]] = [-0.15, 0.60, 0.0]
        j3[MHR70["L_SHOULDER"]] = [-0.20, 0.15, 0.0]
        j3[MHR70["L_ELBOW"]] = [-0.20, -0.10, 0.0]
        j3[MHR70["L_WRIST"]] = [-0.20, -0.35, 0.0]
        # Feet
        j3[MHR70["L_ANKLE"]] = [-0.20, 1.0, 0.0]
        j3[MHR70["R_ANKLE"]] = [0.20, 1.0, 0.0]
        j3[MHR70["L_HEEL"]] = [-0.20, 1.05, 0.0]
        j3[MHR70["R_HEEL"]] = [0.20, 1.05, 0.0]
        j3[MHR70["L_BIG_TOE"]] = [-0.20, 1.05, 0.15]
        j3[MHR70["R_BIG_TOE"]] = [0.20, 1.05, 0.15]
        return j3, j2

    def test_compute_3d_biomechanics_left_vs_right(self):
        from analyzer.services.instanthmr_service import compute_3d_biomechanics

        j3, j2 = self._make_asymmetric_mhr70()
        bio_r = compute_3d_biomechanics(j3, j2, dominant_hand="right")
        bio_l = compute_3d_biomechanics(j3, j2, dominant_hand="left")

        self.assertEqual(bio_r["dominant_hand"], "right")
        self.assertAlmostEqual(bio_r["elbow_angle_3d"], 90.0, delta=0.5)
        self.assertAlmostEqual(bio_r["contact_above_head_m"], -0.35, delta=0.01)

        self.assertEqual(bio_l["dominant_hand"], "left")
        self.assertAlmostEqual(bio_l["elbow_angle_3d"], 180.0, delta=0.5)
        self.assertAlmostEqual(bio_l["contact_above_head_m"], 0.35, delta=0.01)

    def _make_left_handed_coco17(self):
        kp = np.zeros((17, 3), dtype=np.float32)
        kp[:, 2] = 0.95
        # Left arm (5, 7, 9): nearly straight overhead (180 deg)
        kp[5, :2] = [200, 220]
        kp[7, :2] = [200, 150]
        kp[9, :2] = [200, 80]
        # Right arm (6, 8, 10): bent 90 deg low
        kp[6, :2] = [280, 220]
        kp[8, :2] = [340, 220]
        kp[10, :2] = [340, 290]
        # Hips & legs
        kp[11, :2] = [210, 340]
        kp[12, :2] = [270, 340]
        kp[13, :2] = [210, 420]
        kp[14, :2] = [270, 420]
        kp[15, :2] = [210, 500]
        kp[16, :2] = [270, 500]
        return kp

    def test_tracker_left_handed_angles_distance_and_telemetry(self):
        import torch
        from analyzer.services.badminton_pose_estimator import BadmintonVideoTracker

        with mock.patch("analyzer.services.badminton_pose_estimator.RFDETRPersonDetector"), \
             mock.patch("analyzer.services.badminton_pose_estimator.TrackNetV6Tracker"), \
             mock.patch("analyzer.services.badminton_pose_estimator.RFDETRShuttleDetector"):
            tracker = BadmintonVideoTracker(target_shot_type="smash", use_instanthmr=False, dominant_hand="left")
        self.assertEqual(tracker.dominant_hand, "left")
        self.assertEqual(tracker._arm_indices(), (5, 7, 9))
        self.assertEqual(tracker._hitting_connections(), [(6, 5), (5, 7), (7, 9)])

        kp = self._make_left_handed_coco17()
        self.assertAlmostEqual(tracker.calculate_grip_angle(kp), 180.0, delta=0.5)
        self.assertAlmostEqual(tracker.calculate_grip_angle(kp, hand="right"), 90.0, delta=0.5)

        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        tracker._video_size = (960, 540)
        tracker.tracked_id = 0
        # Shuttle positioned right next to left wrist (200, 80)
        with mock.patch.object(tracker, "detect_shuttlecock", return_value=np.array([196, 76, 204, 84], dtype=np.float32)):
            tracker.analyze_frame(frame, torch.from_numpy(kp[None, ...]), timestamp=0.1, frame_idx=1, skip_overlay=True)

        rec = tracker.frame_records[1]
        self.assertAlmostEqual(rec["grip_angle"], 180.0, delta=0.5)
        self.assertLess(rec["distance"], 5.0)
        self.assertAlmostEqual(tracker.overlay_telemetry_frames[0]["g"], 180.0, delta=0.5)

        # Populate all key frames so summary includes dominant_hand & overlay_telemetry
        for ph in ("pre_hit", "hit", "follow_through"):
            tracker.key_frames[ph] = {
                "frame": frame,
                "keypoints": kp.copy(),
                "timestamp": 0.1,
                "shuttle_box": np.array([196, 76, 204, 84], dtype=np.float32),
                "distance": 0.0,
                "grip_angle": 180.0,
                "shoulder_angle": 180.0,
            }
        summary = tracker.get_technique_summary()
        self.assertEqual(summary["dominant_hand"], "left")
        self.assertEqual(summary["dominant_hand_requested"], "left")
        self.assertEqual(summary["overlay_telemetry"]["dominant_hand"], "left")

    def test_tracker_auto_detects_left_handed_player(self):
        import torch
        from analyzer.services.badminton_pose_estimator import BadmintonVideoTracker

        with mock.patch("analyzer.services.badminton_pose_estimator.RFDETRPersonDetector"), \
             mock.patch("analyzer.services.badminton_pose_estimator.TrackNetV6Tracker"), \
             mock.patch("analyzer.services.badminton_pose_estimator.RFDETRShuttleDetector"):
            tracker = BadmintonVideoTracker(target_shot_type="smash", use_instanthmr=False, dominant_hand="auto")
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        tracker._video_size = (960, 540)
        tracker.tracked_id = 0
        kp = self._make_left_handed_coco17()

        # Three consecutive moving shuttle frames near the left wrist (200, 80)
        boxes = [
            np.array([196, 10, 204, 18], dtype=np.float32),
            np.array([196, 46, 204, 54], dtype=np.float32),
            np.array([196, 76, 204, 84], dtype=np.float32),
        ]
        for idx, (box, ts) in enumerate(zip(boxes, (0.04, 0.08, 0.12)), start=1):
            with mock.patch.object(tracker, "detect_shuttlecock", return_value=box):
                tracker.shuttle_trajectory.append((idx, float(0.5 * (box[0] + box[2])), float(0.5 * (box[1] + box[3]))))
                tracker.analyze_frame(frame, torch.from_numpy(kp[None, ...]), timestamp=ts, frame_idx=idx, skip_overlay=True)

        tracker.finalize_shot_detection([frame, frame, frame], fps=30.0)
        self.assertEqual(tracker.dominant_hand, "left")
        self.assertAlmostEqual(tracker.frame_records[3]["grip_angle"], 180.0, delta=0.5)
        self.assertAlmostEqual(tracker.overlay_telemetry_frames[-1]["g"], 180.0, delta=0.5)

    def test_form_start_analysis_and_template_persist_dominant_hand(self):
        import json
        from django.contrib.auth.models import User
        from analyzer.forms import VideoUploadForm

        # Form defaults to 'right' when omitted and accepts 'left' / 'auto'
        mp4_hdr = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
        f_default = VideoUploadForm(
            data={"shot_type": "smash", "process_interval": 2},
            files={"input_video": SimpleUploadedFile("lh.mp4", mp4_hdr, content_type="video/mp4")},
        )
        self.assertTrue(f_default.is_valid(), f_default.errors)
        self.assertEqual(f_default.cleaned_data["dominant_hand"], "right")

        f_left = VideoUploadForm(
            data={"shot_type": "smash", "dominant_hand": "left", "process_interval": 2},
            files={"input_video": SimpleUploadedFile("lh2.mp4", mp4_hdr, content_type="video/mp4")},
        )
        self.assertTrue(f_left.is_valid(), f_left.errors)
        self.assertEqual(f_left.cleaned_data["dominant_hand"], "left")

        user = User.objects.create_user(username="lh_user", password="StrongTestPassword!99")
        self.client.force_login(user)
        obj = VideoAnalysis.objects.create(
            user=user,
            input_video=SimpleUploadedFile("lh_view.mp4", mp4_hdr, content_type="video/mp4"),
            shot_type="smash",
            dominant_hand="right",
        )
        from analyzer.views import running_analyses
        try:
            with mock.patch("analyzer.views.ANALYSIS_EXECUTOR.submit"):
                res = self.client.post(
                    reverse("analyzer:start_analysis", args=[obj.id]),
                    data=json.dumps({"dominant_hand": "auto"}),
                    content_type="application/json",
                )
            self.assertEqual(res.status_code, 200)
            obj.refresh_from_db()
            self.assertEqual(obj.dominant_hand, "auto")
        finally:
            running_analyses.pop(str(obj.id), None)
            running_analyses.pop(obj.id, None)

        # Detail view embeds dominant_hand in overlay-telemetry-json & renders badge
        obj.output_video = SimpleUploadedFile("lh_out.mp4", mp4_hdr, content_type="video/mp4")
        obj.is_analyzed = True
        obj.analysis_summary = {
            "status": "complete",
            "shot_type": "smash",
            "dominant_hand": "left",
            "overlay_telemetry": {"version": 1, "width": 960, "height": 540, "dominant_hand": "left", "frames": []},
        }
        obj.save()
        detail = self.client.get(reverse("analyzer:analysis_detail", args=[obj.id]))
        self.assertEqual(detail.status_code, 200)
        self.assertIn(b"Left-Handed (auto)", detail.content)
        self.assertIn(b'"dominant_hand": "left"', detail.content)


class DownloadModelsCommandTests(TestCase):
    def test_dry_run_and_atomic_sha256_download(self):
        import hashlib
        from io import StringIO
        from django.core.management import call_command
        from analyzer.management.commands.download_models import compute_sha256, download_file_atomic

        out = StringIO()
        call_command("download_models", "--dry-run", "--skip-verify", stdout=out)
        text = out.getvalue()
        self.assertIn("Summary: checked=", text)

        payload = b"atomic-model-weight-bytes"
        expected = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            dest = os.path.join(tmp, "weights.bin")

            class _FakeResp:
                headers = {"Content-Length": str(len(payload))}
                def raise_for_status(self): pass
                def iter_content(self, chunk_size=1024): yield payload
                def __enter__(self): return self
                def __exit__(self, *args): return False

            with mock.patch("analyzer.management.commands.download_models.requests.get", return_value=_FakeResp()):
                digest = download_file_atomic("https://example.com/weights.bin", dest, expected_sha256=expected)
            self.assertEqual(digest, expected)
            self.assertEqual(compute_sha256(dest), expected)
            self.assertFalse(os.path.exists(dest + ".part"))

            # Checksum mismatch must fail and leave no .part file
            bad_dest = os.path.join(tmp, "bad.bin")
            with mock.patch("analyzer.management.commands.download_models.requests.get", return_value=_FakeResp()):
                with self.assertRaises(ValueError):
                    download_file_atomic("https://example.com/bad.bin", bad_dest, expected_sha256="0" * 64)
            self.assertFalse(os.path.exists(bad_dest))
            self.assertFalse(os.path.exists(bad_dest + ".part"))


class ShuttleAccuracyWinsTests(TestCase):
    def test_tracknet_hysteresis_recovers_near_corridor_and_rejects_far_bg(self):
        from analyzer.services.tracknet_service import TrackNetV6Tracker

        tracker = TrackNetV6Tracker(model_path="nonexistent_missing_path.pt", threshold=0.50, continue_threshold=0.32)
        tracker.configure_fps(30.0, process_interval=1)

        # Frame 1: strong 0.75 peak initializes active track at heatmap (100, 100)
        hm1 = np.zeros((tracker.INPUT_HEIGHT, tracker.INPUT_WIDTH), dtype=np.float32)
        hm1[98:103, 98:103] = 0.75
        c1 = tracker._extract_with_hysteresis(hm1, frame_idx=1, orig_wh=(512, 288))
        self.assertIsNotNone(c1)
        self.assertAlmostEqual(c1[0], 100.5, delta=1.5)
        self.assertEqual(tracker.hysteresis_recoveries, 0)

        # Frame 2: only weak 0.38 peak far away in background -> MUST be rejected
        hm_far = np.zeros((tracker.INPUT_HEIGHT, tracker.INPUT_WIDTH), dtype=np.float32)
        hm_far[240:245, 440:445] = 0.38
        self.assertIsNone(tracker._extract_with_hysteresis(hm_far, frame_idx=2, orig_wh=(512, 288)))
        self.assertEqual(tracker.hysteresis_recoveries, 0)

        # Frame 2: weak 0.38 peak inside predicted flight corridor -> MUST recover
        hm_near = np.zeros((tracker.INPUT_HEIGHT, tracker.INPUT_WIDTH), dtype=np.float32)
        hm_near[104:109, 110:115] = 0.38
        c2 = tracker._extract_with_hysteresis(hm_near, frame_idx=2, orig_wh=(512, 288))
        self.assertIsNotNone(c2)
        self.assertAlmostEqual(c2[0], 112.5, delta=1.5)
        self.assertEqual(tracker.hysteresis_recoveries, 1)

    def test_select_best_rfdetr_checkpoint_prefers_peak_f1(self):
        import sys
        train_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "training"))
        if train_dir not in sys.path:
            sys.path.insert(0, train_dir)
        from train_rfdetr_shuttle import select_best_rfdetr_checkpoint

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "metrics.csv")
            with open(csv_path, "w", encoding="utf-8") as f:
                f.write("epoch,val/F1,val/mAP_50\n")
                f.write("5,0.5800,0.5100\n")
                f.write("6,0.6233,0.5519\n")
                f.write("10,0.6059,0.5403\n")
                f.write("11,0.5914,0.5205\n")
            ep6 = os.path.join(tmp, "checkpoint_06_ema.pth")
            ema = os.path.join(tmp, "checkpoint_best_ema.pth")
            with open(ep6, "wb") as f:
                f.write(b"ep6")
            with open(ema, "wb") as f:
                f.write(b"ema")
            self.assertEqual(select_best_rfdetr_checkpoint(tmp), ep6)

            # Without per-epoch file, falls back to checkpoint_best_ema.pth
            os.remove(ep6)
            self.assertEqual(select_best_rfdetr_checkpoint(tmp), ema)

    def test_rfdetr_shuttle_detector_auto_infers_resolution(self):
        import torch
        from analyzer.services.rfdetr_service import RFDETRShuttleDetector

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = os.path.join(tmp, "shuttle_640.pth")
            torch.save({"model_config": {"resolution": 640}}, ckpt_path)
            with mock.patch("analyzer.services.rfdetr_service._get_cached_rfdetr_nano") as mock_load:
                det = RFDETRShuttleDetector(weights_path=ckpt_path, device="cpu")
                self.assertTrue(det.is_ready)
                self.assertEqual(det.resolution, 640)
                self.assertEqual(mock_load.call_args.kwargs.get("resolution"), 640)

            ckpt_512 = os.path.join(tmp, "shuttle_512.pth")
            torch.save({"model_config": {"resolution": 512}}, ckpt_512)
            with mock.patch("analyzer.services.rfdetr_service._get_cached_rfdetr_nano") as mock_load:
                det2 = RFDETRShuttleDetector(weights_path=ckpt_512, device="cpu")
                self.assertTrue(det2.is_ready)
                self.assertEqual(det2.resolution, 512)
                self.assertEqual(mock_load.call_args.kwargs.get("resolution"), 512)


class PersistentJobAndAsyncFeedbackTests(TestCase):
    def setUp(self):
        self._media_tmp = tempfile.TemporaryDirectory()
        self._media_override = override_settings(MEDIA_ROOT=self._media_tmp.name)
        self._media_override.enable()

    def tearDown(self):
        self._media_override.disable()
        self._media_tmp.cleanup()

    def test_analysis_job_persists_progress_and_stop_across_dict_clear(self):
        from django.contrib.auth.models import User
        from analyzer.models import AnalysisJob
        from analyzer.views import running_analyses

        user = User.objects.create_user(username="job_owner", password="StrongTestPassword!99")
        other = User.objects.create_user(username="job_other", password="StrongTestPassword!99")
        mp4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
        obj = VideoAnalysis.objects.create(
            user=user,
            input_video=SimpleUploadedFile("job.mp4", mp4, content_type="video/mp4"),
            shot_type="smash",
        )
        job = AnalysisJob.objects.create(
            analysis=obj,
            status="running",
            progress=42,
            message="Analyzing frame 42/100",
        )
        # Simulate server restart: running_analyses dict is completely empty
        running_analyses.pop(str(obj.id), None)
        running_analyses.pop(obj.id, None)

        self.client.force_login(user)
        prog_res = self.client.get(reverse("analyzer:analysis_progress", args=[obj.id]))
        self.assertEqual(prog_res.status_code, 200)
        prog_data = prog_res.json()
        self.assertEqual(prog_data["status"], "running")
        self.assertEqual(prog_data["progress"], 42)
        self.assertEqual(prog_data["job_id"], job.id)

        # Stop sets DB stop_requested=True even when in-memory dict has no live handle
        stop_res = self.client.post(reverse("analyzer:stop_analysis", args=[obj.id]))
        self.assertEqual(stop_res.status_code, 200)
        self.assertEqual(stop_res.json()["status"], "stopping")
        job.refresh_from_db()
        self.assertTrue(job.stop_requested)

        # Other user cannot inspect or fetch async feedback (IDOR)
        self.client.force_login(other)
        self.assertEqual(self.client.get(reverse("analyzer:analysis_feedback", args=[obj.id])).status_code, 404)

    def test_deferred_feedback_endpoint_returns_pending_then_ready(self):
        from django.contrib.auth.models import User

        user = User.objects.create_user(username="fb_owner", password="StrongTestPassword!99")
        mp4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
        obj = VideoAnalysis.objects.create(
            user=user,
            input_video=SimpleUploadedFile("fb.mp4", mp4, content_type="video/mp4"),
            output_video=SimpleUploadedFile("fb_out.mp4", mp4, content_type="video/mp4"),
            shot_type="smash",
            is_analyzed=True,
            analysis_summary={
                "status": "complete",
                "shot_type": "smash",
                "ai_feedback": "",
                "ai_feedback_status": "pending",
            },
        )
        self.client.force_login(user)

        # Detail page renders async loading spinner
        detail_res = self.client.get(reverse("analyzer:analysis_detail", args=[obj.id]))
        self.assertEqual(detail_res.status_code, 200)
        self.assertIn(b"aiFeedbackCard", detail_res.content)

        # Pending JSON response
        fb_pending = self.client.get(reverse("analyzer:analysis_feedback", args=[obj.id])).json()
        self.assertEqual(fb_pending["status"], "pending")

        # Mark ready with structured coaching text
        obj.analysis_summary["ai_feedback"] = (
            "Overall Assessment: Good snap.\nKey Adjustments:\n1. Extend elbow.\nPractice Drill: Shadow smash."
        )
        obj.analysis_summary["ai_feedback_status"] = "ready"
        obj.save()

        fb_ready = self.client.get(reverse("analyzer:analysis_feedback", args=[obj.id])).json()
        self.assertEqual(fb_ready["status"], "ready")
        self.assertTrue(fb_ready["parsed_feedback"]["is_structured"])
        self.assertIn("Good snap", fb_ready["parsed_feedback"]["overall"])

    def test_stale_orphaned_pending_feedback_marks_error_and_strips_rally_arrays(self):
        from datetime import timedelta
        from django.contrib.auth.models import User
        from django.utils import timezone
        from analyzer.services.ollama_feedback_service import prepare_metrics_payload
        from analyzer.views import _active_feedback_ids, _running_lock

        user = User.objects.create_user(username="stale_fb_owner", password="StrongTestPassword!99")
        mp4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
        obj = VideoAnalysis.objects.create(
            user=user,
            input_video=SimpleUploadedFile("stale_fb.mp4", mp4, content_type="video/mp4"),
            output_video=SimpleUploadedFile("stale_fb_out.mp4", mp4, content_type="video/mp4"),
            shot_type="game_analysis",
            is_analyzed=True,
            analysis_summary={
                "status": "complete",
                "shot_type": "game_analysis",
                "ai_feedback": "",
                "ai_feedback_status": "pending",
            },
        )
        # Backdate updated_at past orphan timeout and ensure not tracked in memory
        stale_ts = timezone.now() - timedelta(seconds=120)
        VideoAnalysis.objects.filter(pk=obj.pk).update(updated_at=stale_ts)
        with _running_lock:
            _active_feedback_ids.discard(int(obj.id))

        self.client.force_login(user)
        res = self.client.get(reverse("analyzer:analysis_feedback", args=[obj.id]))
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "error")
        self.assertIn("Regenerate AI", data["ai_feedback"])

        obj.refresh_from_db()
        self.assertEqual(obj.analysis_summary.get("ai_feedback_status"), "error")
        self.assertIn("Regenerate AI", obj.analysis_summary.get("ai_feedback", ""))

        # Raw rally_analysis and court extrapolated_lines arrays must be stripped from LLM payload
        payload = prepare_metrics_payload({
            "status": "complete",
            "shot_type": "game_analysis",
            "court_world_3d": {
                "enabled": True,
                "dominant_zone": "mid",
                "extrapolated_lines": [{"x1": 0, "y1": 0, "x2": 100, "y2": 100}] * 20,
            },
            "rally_analysis": {
                "stroke_count": 12,
                "rally_duration_s": 18.4,
                "players_detected": 2,
                "avg_stroke_interval_s": 1.53,
                "stroke_type_counts": {"smash": 2, "clear": 4, "drive": 6},
                "strokes": [{"stroke_index": i, "timestamp": float(i)} for i in range(12)],
                "landing_points": [{"x_m": 2.0, "y_m": 4.0} for _ in range(12)],
                "player_positions_by_role": {"near": [{"x_m": 3.0, "y_m": 9.0}] * 50},
            },
        })
        ra = payload.get("rally_analysis", {})
        self.assertEqual(ra.get("stroke_count"), 12)
        self.assertEqual(ra.get("stroke_type_counts"), {"smash": 2, "clear": 4, "drive": 6})
        self.assertNotIn("strokes", ra)
        self.assertNotIn("landing_points", ra)
        self.assertNotIn("player_positions_by_role", ra)
        self.assertNotIn("extrapolated_lines", payload.get("court_world_3d", {}))


class ShuttleLaunchMetricsTests(TestCase):
    def test_compute_launch_metrics_smash_and_clear(self):
        from analyzer.services.shuttle_trajectory_service import compute_launch_metrics

        # Steep downward smash moving 1000 px/s right, 1000 px/s down at 100 px/m => ~50.9 km/h, +45 deg
        smash_traj = [
            {"frame_idx": 0, "timestamp": 0.00, "x": 100.0, "y": 100.0, "vx": 0.0, "vy": 0.0, "speed_px_s": 0.0},
            {"frame_idx": 1, "timestamp": 0.04, "x": 140.0, "y": 140.0, "vx": 1000.0, "vy": 1000.0, "speed_px_s": 1414.2},
            {"frame_idx": 2, "timestamp": 0.08, "x": 180.0, "y": 180.0, "vx": 1000.0, "vy": 1000.0, "speed_px_s": 1414.2},
        ]
        m_smash = compute_launch_metrics(smash_traj, hit_event={"timestamp": 0.00}, pixels_per_meter=100.0, speed_source="court_3d")
        self.assertEqual(m_smash["speed_source"], "court_3d")
        self.assertAlmostEqual(m_smash["attack_angle_deg"], 45.0, delta=0.2)
        self.assertAlmostEqual(m_smash["shuttle_speed_kmh"], 50.9, delta=0.3)

        # Upward clear moving 500 px/s right, -866 px/s up => -60 deg
        clear_traj = [
            {"frame_idx": 0, "timestamp": 0.00, "x": 100.0, "y": 300.0, "vx": 0.0, "vy": 0.0, "speed_px_s": 0.0},
            {"frame_idx": 1, "timestamp": 0.05, "x": 125.0, "y": 256.7, "vx": 500.0, "vy": -866.0, "speed_px_s": 1000.0},
        ]
        m_clear = compute_launch_metrics(clear_traj, hit_event={"timestamp": 0.00}, pixels_per_meter=None)
        self.assertIsNone(m_clear["shuttle_speed_kmh"])
        self.assertAlmostEqual(m_clear["attack_angle_deg"], -60.0, delta=0.5)

        # Low speed_ratio stall/drift (e.g. Analysis #15 noise) is suppressed completely
        noisy_traj = [
            {"frame_idx": 0, "timestamp": 0.00, "x": 100.0, "y": 100.0, "vx": 10.0, "vy": 60.0, "speed_px_s": 60.8},
            {"frame_idx": 1, "timestamp": 0.05, "x": 102.0, "y": 110.0, "vx": 40.0, "vy": 200.0, "speed_px_s": 204.0},
        ]
        m_noise = compute_launch_metrics(
            noisy_traj,
            hit_event={"timestamp": 0.00, "speed_ratio": 0.16},
            pixels_per_meter=350.0,
            speed_source="body_scale_est",
        )
        self.assertIsNone(m_noise["shuttle_speed_kmh"])
        self.assertIsNone(m_noise["attack_angle_deg"])
        self.assertEqual(m_noise["speed_source"], "uncalibrated")

        # Implausibly slow calibrated speed (< 25 km/h) hides speed_kmh
        m_slow = compute_launch_metrics(
            noisy_traj,
            hit_event={"timestamp": 0.00, "speed_ratio": 1.2},
            pixels_per_meter=350.0,
            speed_source="body_scale_est",
        )
        self.assertIsNone(m_slow["shuttle_speed_kmh"])
        self.assertEqual(m_slow["speed_source"], "uncalibrated")

    def test_court_world_estimate_pixels_per_meter(self):
        from analyzer.services.court_world_3d_service import CourtWorld3D

        # Known trapezoid representing a full 6.10m x 13.40m court
        pts = [[200, 120], [760, 120], [900, 660], [60, 660]]
        cw = CourtWorld3D(pts, (720, 960), court_region="full")
        ppm = cw.estimate_pixels_per_meter(480, 400)
        self.assertIsNotNone(ppm)
        self.assertGreater(ppm, 30.0)
        self.assertLess(ppm, 300.0)


class ProgressAndCompareTests(TestCase):
    def setUp(self):
        self._media_tmp = tempfile.TemporaryDirectory()
        self._media_override = override_settings(MEDIA_ROOT=self._media_tmp.name)
        self._media_override.enable()

    def tearDown(self):
        self._media_override.disable()
        self._media_tmp.cleanup()

    def _make_analyzed(self, user, shot_type, elbow, speed):
        mp4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
        return VideoAnalysis.objects.create(
            user=user,
            input_video=SimpleUploadedFile("p.mp4", mp4, content_type="video/mp4"),
            output_video=SimpleUploadedFile("po.mp4", mp4, content_type="video/mp4"),
            shot_type=shot_type,
            is_analyzed=True,
            analysis_summary={
                "status": "complete",
                "shot_type": shot_type,
                "dominant_hand": "right",
                "angles": {"pre_hit": 85.0, "hit": elbow, "follow_through": 145.0},
                "ideal_angles": {"pre_hit": 90.0, "hit": 165.0, "follow_through": 150.0},
                "angle_differences": {"hit": elbow - 165.0},
                "timing": {"preparation_time": 0.25, "follow_through_time": 0.15},
                "footwork_3d": {"phases": {"hit": {"stance_width_m": 0.48, "contact_above_head_m": 0.22}}},
                "shuttle_physics": {"shuttle_speed_kmh": speed, "attack_angle_deg": 18.5, "speed_source": "court_3d"},
                "key_frames": {"hit": {"timestamp": 1.25}},
            },
        )

    def test_progress_dashboard_filters_and_scopes_user(self):
        from django.contrib.auth.models import User

        u1 = User.objects.create_user(username="prog_u1", password="StrongTestPassword!99")
        u2 = User.objects.create_user(username="prog_u2", password="StrongTestPassword!99")
        self._make_analyzed(u1, "smash", 150.0, 180.0)
        self._make_analyzed(u1, "clear", 168.0, 140.0)
        self._make_analyzed(u2, "smash", 172.0, 299.9)

        # Unauthenticated redirects to login
        self.assertEqual(self.client.get(reverse("analyzer:progress_dashboard")).status_code, 302)

        self.client.force_login(u1)
        res_all = self.client.get(reverse("analyzer:progress_dashboard"))
        self.assertEqual(res_all.status_code, 200)
        self.assertEqual(res_all.context["stats"]["session_count"], 2)
        self.assertNotIn(b"299.9", res_all.content)

        res_smash = self.client.get(reverse("analyzer:progress_dashboard") + "?shot_type=smash")
        self.assertEqual(res_smash.status_code, 200)
        self.assertEqual(res_smash.context["stats"]["session_count"], 1)
        self.assertEqual(res_smash.context["stats"]["best_speed_kmh"], 180.0)

    def test_compare_analyses_deltas_and_idor_blocked(self):
        from django.contrib.auth.models import User

        u1 = User.objects.create_user(username="cmp_u1", password="StrongTestPassword!99")
        u2 = User.objects.create_user(username="cmp_u2", password="StrongTestPassword!99")
        a1 = self._make_analyzed(u1, "smash", 148.0, 170.0)
        a2 = self._make_analyzed(u1, "smash", 162.0, 205.0)
        other = self._make_analyzed(u2, "smash", 170.0, 250.0)

        self.client.force_login(u1)
        ok = self.client.get(reverse("analyzer:compare_analyses") + f"?a={a1.id}&b={a2.id}")
        self.assertEqual(ok.status_code, 200)
        rows = {r["metric"]: r for r in ok.context["comparison_rows"]}
        self.assertAlmostEqual(rows["Hit Elbow Extension"]["delta"], 14.0, places=1)
        self.assertEqual(rows["Hit Elbow Extension"]["trend"], "improved")
        self.assertAlmostEqual(rows["Shuttle Launch Speed"]["delta"], 35.0, places=1)

        # IDOR: referencing another user's analysis returns 404
        blocked = self.client.get(reverse("analyzer:compare_analyses") + f"?a={a1.id}&b={other.id}")
        self.assertEqual(blocked.status_code, 404)

    def test_game_analysis_progress_detail_and_compare_show_rally_metrics(self):
        from django.contrib.auth.models import User

        u1 = User.objects.create_user(username="rally_prog_u1", password="StrongTestPassword!99")
        mp4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"

        def _make_rally(strokes_cnt, dur_s, travel_m):
            return VideoAnalysis.objects.create(
                user=u1,
                input_video=SimpleUploadedFile("g.mp4", mp4, content_type="video/mp4"),
                output_video=SimpleUploadedFile("go.mp4", mp4, content_type="video/mp4"),
                shot_type="game_analysis",
                dominant_hand="right",
                is_analyzed=True,
                analysis_summary={
                    "status": "complete",
                    "shot_type": "game_analysis",
                    "video_fps": 25.0,
                    "angles": {"pre_hit": 143.0, "hit": 152.3, "follow_through": 132.5},
                    "ideal_angles": {"pre_hit": 90.0, "hit": 165.0, "follow_through": 150.0},
                    "angle_differences": {"pre_hit": 53.0, "hit": -12.7, "follow_through": -17.5},
                    "footwork_3d": {"phases": {"hit": {"stance_width_m": 1.00, "contact_above_head_m": -0.34}}},
                    "court_world_3d": {"enabled": True, "dominant_zone": "Midcourt Center (Near Side)", "footwork_travel_m": travel_m, "camera_height_m": 4.27},
                    "rally_analysis": {
                        "stroke_count": strokes_cnt,
                        "rally_duration_s": dur_s,
                        "players_detected": 2,
                        "stroke_type_counts": {"serve": 1, "smash": 2, "drive": 1},
                        "strokes": [
                            {"stroke_index": 1, "timestamp": 1.6, "player_role": "far", "stroke_type": "serve", "target_depth_m": 3.2, "target_depth_band": "mid", "direction": "straight", "shuttle_speed_kmh": 65.0},
                            {"stroke_index": 2, "timestamp": 2.4, "player_role": "near", "stroke_type": "smash", "target_depth_m": 4.8, "target_depth_band": "deep", "direction": "cross", "shuttle_speed_kmh": 145.0},
                        ],
                    },
                },
            )

        g1 = _make_rally(16, 24.0, 62.5)
        g2 = _make_rally(24, 30.0, 84.0)

        self.client.force_login(u1)

        # Progress page for game_analysis shows rally charts/KPIs instead of single-shot elbow charts
        prog_res = self.client.get(reverse("analyzer:progress_dashboard") + "?shot_type=game_analysis")
        self.assertEqual(prog_res.status_code, 200)
        self.assertTrue(prog_res.context["is_rally_view"])
        self.assertIn(b"Strokes / Rally", prog_res.content)
        self.assertIn(b"Rally Tempo", prog_res.content)
        self.assertIn(b"Avg Shot Depth", prog_res.content)
        self.assertIn(b"chartRallyVolume", prog_res.content)
        self.assertNotIn(b"Latest Hit Elbow", prog_res.content)
        self.assertNotIn(b"Hit Elbow Extension", prog_res.content)
        self.assertNotIn(b"Target 165", prog_res.content)

        # Analysis detail page for game_analysis hides single-shot sidebar cards & shows rally analytics
        det_res = self.client.get(reverse("analyzer:analysis_detail", args=[g2.id]))
        self.assertEqual(det_res.status_code, 200)
        self.assertIn(b"Player Initiative &amp; Shot Mix", det_res.content)
        self.assertIn(b"Depth, Direction &amp; Tempo", det_res.content)
        self.assertNotIn(b"Joint Angle Analysis (Elbow)", det_res.content)
        self.assertNotIn(b"3D Footwork &amp; Biomechanics", det_res.content)

        # Compare page for two game_analysis clips uses rally comparison metrics
        cmp_res = self.client.get(reverse("analyzer:compare_analyses") + f"?a={g1.id}&b={g2.id}")
        self.assertEqual(cmp_res.status_code, 200)
        row_names = {r["metric"] for r in cmp_res.context["comparison_rows"]}
        self.assertIn("Strokes in Rally", row_names)
        self.assertIn("Rally Tempo", row_names)
        self.assertNotIn("Hit Elbow Extension", row_names)


class AdminUiAndReportToolsTests(TestCase):
    def setUp(self):
        self._media_tmp = tempfile.TemporaryDirectory()
        self._media_override = override_settings(MEDIA_ROOT=self._media_tmp.name)
        self._media_override.enable()

    def tearDown(self):
        self._media_override.disable()
        self._media_tmp.cleanup()

    def _make_completed(self, user, shot_type="smash"):
        mp4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
        return VideoAnalysis.objects.create(
            user=user,
            title="Test Smash",
            input_video=SimpleUploadedFile("s.mp4", mp4, content_type="video/mp4"),
            output_video=SimpleUploadedFile("so.mp4", mp4, content_type="video/mp4"),
            shot_type=shot_type,
            dominant_hand="right",
            is_analyzed=True,
            analysis_summary={
                "status": "complete",
                "shot_type": shot_type,
                "dominant_hand": "right",
                "angles": {"pre_hit": 88.0, "hit": 161.0, "follow_through": 146.0},
                "ideal_angles": {"pre_hit": 90.0, "hit": 165.0, "follow_through": 150.0},
                "angle_differences": {"pre_hit": -2.0, "hit": -4.0, "follow_through": -4.0},
                "ai_feedback": "Overall Assessment: Clean overhead contact.\nKey Adjustments:\n1. Snap wrist earlier.\nPractice Drill: Multi-shuttle smash.",
                "ai_feedback_status": "ready",
                "overlay_telemetry": {"version": 1, "frames": [{"t": 0.1, "kp": []}]},
            },
        )

    def test_admin_registers_video_analysis_and_analysis_job(self):
        from django.contrib import admin
        from analyzer.models import AnalysisJob

        self.assertIn(VideoAnalysis, admin.site._registry)
        self.assertIn(AnalysisJob, admin.site._registry)
        va_admin = admin.site._registry[VideoAnalysis]
        self.assertIn("user", va_admin.list_display)
        self.assertIn("dominant_hand", va_admin.list_display)
        self.assertIn("enable_3d_court_world", va_admin.list_display)

    def test_regenerate_feedback_and_export_report_and_idor(self):
        from django.contrib.auth.models import User

        u1 = User.objects.create_user(username="ux_u1", password="StrongTestPassword!99")
        u2 = User.objects.create_user(username="ux_u2", password="StrongTestPassword!99")
        obj = self._make_completed(u1, shot_type="smash")

        # Home page updated copy
        home_res = self.client.get(reverse("analyzer:home"))
        self.assertEqual(home_res.status_code, 200)
        self.assertNotIn(b"most recent analyses of the website", home_res.content)
        self.assertIn(b"Game / Match Analysis", home_res.content)
        self.assertIn(b"Progress Trends", home_res.content)
        self.assertIn(b"Compare Sessions", home_res.content)

        # Other user blocked (IDOR)
        self.client.force_login(u2)
        self.assertEqual(self.client.post(reverse("analyzer:regenerate_feedback", args=[obj.id])).status_code, 404)
        self.assertEqual(self.client.get(reverse("analyzer:export_report", args=[obj.id])).status_code, 404)

        self.client.force_login(u1)
        # GET refused for regenerate_feedback
        self.assertEqual(self.client.get(reverse("analyzer:regenerate_feedback", args=[obj.id])).status_code, 405)

        # Export JSON excludes bulky overlay_telemetry
        json_res = self.client.get(reverse("analyzer:export_report", args=[obj.id]) + "?format=json")
        self.assertEqual(json_res.status_code, 200)
        self.assertIn(f"analysis_{obj.id}_report.json", json_res["Content-Disposition"])
        payload = json.loads(json_res.content.decode("utf-8"))
        self.assertNotIn("overlay_telemetry", payload)
        self.assertEqual(payload["shot_type"], "smash")
        self.assertTrue(payload["parsed_feedback"]["is_structured"])

        # Export printable report
        print_res = self.client.get(reverse("analyzer:export_report", args=[obj.id]) + "?format=print")
        self.assertEqual(print_res.status_code, 200)
        self.assertIn(b"Clean overhead contact.", print_res.content)
        self.assertIn(b"window.print()", print_res.content)

        # Regenerate feedback sets pending and submits worker
        with mock.patch("analyzer.views.FEEDBACK_EXECUTOR.submit") as mock_submit:
            regen_res = self.client.post(reverse("analyzer:regenerate_feedback", args=[obj.id]))
            self.assertEqual(regen_res.status_code, 200)
            self.assertEqual(regen_res.json()["status"], "pending")
            mock_submit.assert_called_once()
        obj.refresh_from_db()
        self.assertEqual(obj.analysis_summary["ai_feedback_status"], "pending")
        self.assertEqual(obj.analysis_summary["ai_feedback"], "")

        # History filtering & pagination
        self._make_completed(u1, shot_type="clear")
        hist_smash = self.client.get(reverse("analyzer:analysis_history") + "?shot_type=smash&page=1")
        self.assertEqual(hist_smash.status_code, 200)
        self.assertEqual(len(hist_smash.context["rows"]), 1)
        self.assertEqual(hist_smash.context["rows"][0]["analysis"].shot_type, "smash")

        # Re-analyze can switch shot_type in-place
        from analyzer.views import running_analyses
        try:
            with mock.patch("analyzer.views.ANALYSIS_EXECUTOR.submit"):
                res_re = self.client.post(
                    reverse("analyzer:start_analysis", args=[obj.id]),
                    data=json.dumps({"shot_type": "drop_shot", "dominant_hand": "left"}),
                    content_type="application/json",
                )
            self.assertEqual(res_re.status_code, 200)
            obj.refresh_from_db()
            self.assertEqual(obj.shot_type, "drop_shot")
            self.assertEqual(obj.dominant_hand, "left")
            self.assertFalse(obj.is_analyzed)
        finally:
            running_analyses.pop(str(obj.id), None)
            running_analyses.pop(obj.id, None)


class RallyLensMultiStrokeTests(TestCase):
    def setUp(self):
        self._media_tmp = tempfile.TemporaryDirectory()
        self._media_override = override_settings(MEDIA_ROOT=self._media_tmp.name)
        self._media_override.enable()

    def tearDown(self):
        self._media_override.disable()
        self._media_tmp.cleanup()

    def test_multi_player_tracker_assigns_near_and_far_roles(self):
        from analyzer.services.badminton_pose_estimator import MultiPlayerTracker

        mpt = MultiPlayerTracker(max_players=2)
        # Near player is lower Y (larger y2) & bigger box; far player is upper Y & smaller box
        boxes_f1 = np.array([
            [500, 120, 560, 260],  # far
            [300, 360, 440, 680],  # near
        ], dtype=np.float32)
        p1 = mpt.update(boxes_f1, frame_idx=1, timestamp=0.033)
        self.assertEqual(len(p1), 2)
        roles1 = {p["role"]: p["track_id"] for p in p1}
        self.assertIn("near", roles1)
        self.assertIn("far", roles1)

        # Slightly shifted boxes retain same track IDs & roles
        boxes_f2 = np.array([
            [508, 122, 568, 262],
            [312, 365, 452, 685],
        ], dtype=np.float32)
        p2 = mpt.update(boxes_f2, frame_idx=2, timestamp=0.066)
        roles2 = {p["role"]: p["track_id"] for p in p2}
        self.assertEqual(roles1, roles2)

    def test_detect_rally_strokes_segments_three_stroke_rally(self):
        from analyzer.services.shuttle_trajectory_service import classify_rally_stroke, detect_rally_strokes

        self.assertEqual(classify_rally_stroke(25.0, 900.0, 180.0), "smash")
        self.assertEqual(classify_rally_stroke(-35.0, 700.0, 140.0), "clear")
        self.assertEqual(classify_rally_stroke(10.0, 250.0, None), "drop")
        self.assertEqual(classify_rally_stroke(0.0, 500.0, None), "drive")
        self.assertEqual(classify_rally_stroke(-25.0, 250.0, None), "lift")
        self.assertEqual(classify_rally_stroke(0.0, 180.0, None), "net")

        # Build synthetic 3-impact rally at t=0.20s (clear up-right), t=0.70s (smash down-left), t=1.20s (drop down-right)
        traj = []
        pts = [
            (0.00, 100, 400), (0.10, 120, 430), (0.20, 140, 460),   # incoming to near player
            (0.30, 220, 320), (0.40, 320, 210), (0.50, 420, 140),   # clear upward-right
            (0.60, 500, 110), (0.70, 560, 100),                     # arrives at far player
            (0.80, 460, 220), (0.90, 350, 340), (1.00, 250, 430),   # smash downward-left
            (1.10, 210, 460), (1.20, 190, 470),                     # arrives near player
            (1.30, 240, 490), (1.40, 290, 510), (1.50, 330, 530),   # drop soft downward-right
        ]
        for idx, (ts, x, y) in enumerate(pts):
            traj.append({"frame_idx": idx * 3, "timestamp": ts, "x": float(x), "y": float(y), "vx": 0.0, "vy": 0.0, "speed_px_s": 500.0})

        player_tracks = [
            {"frame_idx": 6, "players": [{"role": "near", "bbox": [100, 380, 200, 560]}]},
            {"frame_idx": 21, "players": [{"role": "far", "bbox": [520, 80, 600, 240]}]},
            {"frame_idx": 36, "players": [{"role": "near", "bbox": [150, 400, 250, 580]}]},
        ]
        cw = CourtWorld3D([[200, 100], [600, 100], [720, 600], [80, 600]], (720, 960), court_region="full")
        rally = detect_rally_strokes(traj, player_tracks=player_tracks, court_world=cw, fps=30.0, min_gap_sec=0.28)
        self.assertGreaterEqual(rally["stroke_count"], 2)
        self.assertEqual(len(rally["strokes"]), rally["stroke_count"])
        self.assertTrue(len(rally["landing_points"]) >= 2)
        roles = {s["player_role"] for s in rally["strokes"]}
        self.assertTrue("near" in roles or "far" in roles)

    def test_analysis_detail_renders_rally_timeline_and_json_script(self):
        from django.contrib.auth.models import User

        user = User.objects.create_user(username="rally_u", password="StrongTestPassword!99")
        self.client.force_login(user)
        mp4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
        obj = VideoAnalysis.objects.create(
            user=user,
            input_video=SimpleUploadedFile("r.mp4", mp4, content_type="video/mp4"),
            output_video=SimpleUploadedFile("ro.mp4", mp4, content_type="video/mp4"),
            shot_type="game_analysis",
            is_analyzed=True,
            analysis_summary={
                "status": "complete",
                "shot_type": "game_analysis",
                "rally_analysis": {
                    "stroke_count": 2,
                    "rally_duration_s": 1.85,
                    "players_detected": 2,
                    "stroke_type_counts": {"clear": 1, "smash": 1},
                    "strokes": [
                        {"stroke_index": 1, "timestamp": 0.42, "stroke_type": "clear", "player_role": "near"},
                        {"stroke_index": 2, "timestamp": 1.25, "stroke_type": "smash", "player_role": "far"},
                    ],
                    "landing_points": [{"stroke_index": 1, "stroke_type": "clear", "x_m": 3.1, "y_m": 1.5}],
                    "player_positions_by_role": {"near": [{"x_m": 3.0, "y_m": 10.2}], "far": [{"x_m": 2.9, "y_m": 2.1}]},
                },
            },
        )
        res = self.client.get(reverse("analyzer:analysis_detail", args=[obj.id]))
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Rally Stroke Timeline", res.content)
        self.assertIn(b"rally-analysis-json", res.content)
        self.assertIn(b"Strokes: 2", res.content)
        self.assertIn(b"Near Player", res.content)
        self.assertIn(b"Far Player", res.content)
        self.assertIn(b"rallyShotInspector", res.content)
        self.assertIn(b"data-view=\"near\"", res.content)
        self.assertIn(b"data-view=\"far\"", res.content)


class ExternalWorkerAndProductionTests(TestCase):
    def setUp(self):
        self._media_tmp = tempfile.TemporaryDirectory()
        self._media_override = override_settings(MEDIA_ROOT=self._media_tmp.name)
        self._media_override.enable()

    def tearDown(self):
        self._media_override.disable()
        self._media_tmp.cleanup()

    def test_external_worker_mode_queues_job_without_inline_thread(self):
        from django.contrib.auth.models import User
        from analyzer.models import AnalysisJob

        user = User.objects.create_user(username="worker_u", password="StrongTestPassword!99")
        mp4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
        obj = VideoAnalysis.objects.create(
            user=user,
            input_video=SimpleUploadedFile("w.mp4", mp4, content_type="video/mp4"),
            shot_type="smash",
        )
        self.client.force_login(user)

        with mock.patch.dict(os.environ, {"ANALYSIS_WORKER_MODE": "external"}), \
             mock.patch("analyzer.views.ANALYSIS_EXECUTOR.submit") as mock_submit:
            res = self.client.post(
                reverse("analyzer:start_analysis", args=[obj.id]),
                data=json.dumps({}),
                content_type="application/json",
            )
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertEqual(body["status"], "started")
            self.assertEqual(body["worker_mode"], "external")
            mock_submit.assert_not_called()

        job = AnalysisJob.objects.get(pk=body["job_id"])
        self.assertEqual(job.status, "queued")

    def test_run_analysis_worker_once_completes_queued_job(self):
        from io import StringIO
        from django.contrib.auth.models import User
        from django.core.management import call_command
        from analyzer.models import AnalysisJob

        user = User.objects.create_user(username="worker_run_u", password="StrongTestPassword!99")
        mp4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
        obj = VideoAnalysis.objects.create(
            user=user,
            input_video=SimpleUploadedFile("wr.mp4", mp4, content_type="video/mp4"),
            shot_type="smash",
        )
        job = AnalysisJob.objects.create(
            analysis=obj,
            status="queued",
            progress=0,
            message="Queued",
        )

        out = StringIO()
        with mock.patch("analyzer.management.commands.run_analysis_worker.DjangoVideoAnalysisApp") as MockApp:
            MockApp.return_value.analyze_video.return_value = {"status": "complete"}
            call_command("run_analysis_worker", "--once", stdout=out)
            MockApp.return_value.analyze_video.assert_called_once_with(defer_ai_feedback=False)

        job.refresh_from_db()
        self.assertEqual(job.status, "completed")
        self.assertEqual(job.progress, 100)


class RallyLensBroadcastDepthAndShotTypesTests(TestCase):
    def test_broadcast_red_mat_court_detection_ignores_banner_and_net_tape(self):
        # Synthetic 1080p red BWF broadcast mat with a floating white net tape above the far baseline
        # and a solid white broadcast overlay banner covering part of the left side.
        frame = np.full((1080, 1920, 3), (30, 30, 30), dtype=np.uint8)
        # Red arena wall behind net
        frame[340:520, 480:1440] = (55, 45, 210)
        # Red court trapezoid + apron
        apron = np.array([[490, 500], [1430, 500], [1740, 1060], [180, 1060]], dtype=np.int32)
        cv2.fillPoly(frame, [apron], (60, 50, 235))
        # Doubles court boundary lines (far baseline y=520, near baseline y=1020)
        court = np.array([[640, 520], [1280, 520], [1560, 1020], [360, 1020]], dtype=np.int32)
        cv2.polylines(frame, [court], isClosed=True, color=(250, 250, 250), thickness=5)
        # Service & center lines
        cv2.line(frame, (550, 690), (1370, 690), (250, 250, 250), 4)
        cv2.line(frame, (460, 845), (1460, 845), (250, 250, 250), 4)
        cv2.line(frame, (960, 520), (960, 1020), (250, 250, 250), 4)
        # Floating white net tape ABOVE far baseline (y=440) — MUST be ignored!
        cv2.line(frame, (580, 440), (1340, 440), (255, 255, 255), 5)
        # Solid white broadcast graphic banner — MUST be ignored!
        cv2.rectangle(frame, (120, 760), (540, 900), (255, 255, 255), -1)

        res = detect_white_line_court(frame)
        self.assertTrue(res["detected"])
        self.assertEqual(res["method"], "broadcast_mat_lines")
        self.assertEqual(res["preset"], "full")
        top_ys = sorted(p[1] for p in res["corners"])[:2]
        bot_ys = sorted(p[1] for p in res["corners"])[2:]
        self.assertGreater(top_ys[0], 490.0)
        self.assertLess(top_ys[1], 550.0)
        self.assertGreater(bot_ys[0], 980.0)

    def test_project_pixel_at_height_reduces_aerial_parallax(self):
        # Perspective trapezoid simulating an elevated rear broadcast camera
        pts = [[638.5, 515.5], [1279.1, 517.8], [1558.0, 1022.1], [361.9, 1018.7]]
        cw = CourtWorld3D(pts, (1080, 1920), court_region="full")
        self.assertGreater(cw.camera_height_m, 2.5)
        # An airborne shuttle at net center pixel (960, 520) projects near far baseline on z=0,
        # whereas projecting to z=1.6m brings it much closer to the camera (larger y_m).
        _, y_floor = cw.project_foot_to_court(960.0, 520.0, clamp=False)
        _, y_air = cw.project_pixel_at_height(960.0, 520.0, z_m=1.6, clamp=False)
        self.assertGreater(y_air, y_floor + 0.5)

    def test_multi_player_tracker_filters_off_court_umpires(self):
        from analyzer.services.badminton_pose_estimator import MultiPlayerTracker

        pts = [[638.5, 515.5], [1279.1, 517.8], [1558.0, 1022.1], [361.9, 1018.7]]
        cw = CourtWorld3D(pts, (1080, 1920), court_region="full")
        mpt = MultiPlayerTracker(max_players=2)

        boxes = np.array([
            [1520, 320, 1680, 680],  # Umpire chair on far right (off-court!)
            [200, 440, 320, 650],    # Service judge on left (off-court!)
            [860, 460, 960, 610],    # Real far player standing on court
            [930, 680, 1100, 930],   # Real near player standing on court
        ], dtype=np.float32)
        tracked = mpt.update(boxes, frame_idx=10, timestamp=0.4, court_world=cw)
        self.assertEqual(len(tracked), 2)
        by_role = {p["role"]: p for p in tracked}
        self.assertIn("near", by_role)
        self.assertIn("far", by_role)
        self.assertGreater(by_role["far"]["y_m"], 0.0)
        self.assertLess(by_role["far"]["y_m"], 6.7)
        self.assertGreater(by_role["near"]["y_m"], 6.7)
        self.assertLess(by_role["near"]["y_m"], 13.4)

    def test_full_12_shot_rally_classification_and_receiver_foot_depth(self):
        from analyzer.forms import VideoUploadForm
        from analyzer.services.shot_catalog import SHOT_THRESHOLDS, SHOT_TYPES
        from analyzer.services.shuttle_trajectory_service import (
            STROKE_TYPE_LABELS,
            classify_rally_stroke,
            detect_rally_strokes,
        )

        # 29 single-shot variations + Game / Match Analysis = 30 modes
        self.assertEqual(len(SHOT_TYPES), 30)
        self.assertGreaterEqual(len(STROKE_TYPE_LABELS), 29)
        for slug, _label in SHOT_TYPES:
            if slug != "game_analysis":
                self.assertIn(slug, SHOT_THRESHOLDS)

        # Serve variations
        self.assertEqual(
            classify_rally_stroke(0.0, 260.0, origin_depth_m=2.1, target_depth_m=2.2, flight_time_s=0.75, stroke_index=1),
            "low_serve",
        )
        self.assertEqual(
            classify_rally_stroke(0.0, 300.0, origin_depth_m=3.2, target_depth_m=3.6, flight_time_s=0.9, stroke_index=1),
            "flick_serve",
        )
        self.assertEqual(
            classify_rally_stroke(0.0, 320.0, origin_depth_m=3.0, target_depth_m=5.0, flight_time_s=1.35, arc_height_px=95.0, stroke_index=1),
            "high_serve",
        )
        self.assertEqual(
            classify_rally_stroke(0.0, 620.0, origin_depth_m=2.2, target_depth_m=3.8, flight_time_s=0.52, arc_height_px=20.0, stroke_index=1),
            "drive_serve",
        )

        # Net variations
        self.assertEqual(
            classify_rally_stroke(0.0, 720.0, 150.0, origin_depth_m=1.5, target_depth_m=3.0, flight_time_s=0.38, direction="straight"),
            "net_kill",
        )
        self.assertEqual(
            classify_rally_stroke(0.0, 720.0, 150.0, origin_depth_m=1.5, target_depth_m=3.0, flight_time_s=0.38, direction="cross"),
            "brush_shot",
        )
        self.assertEqual(
            classify_rally_stroke(0.0, 260.0, origin_depth_m=1.2, target_depth_m=1.4, flight_time_s=0.60, direction="straight"),
            "tumbling_net",
        )
        self.assertEqual(
            classify_rally_stroke(0.0, 260.0, origin_depth_m=1.2, target_depth_m=2.1, flight_time_s=0.55, direction="straight"),
            "net_shot",
        )
        self.assertEqual(
            classify_rally_stroke(0.0, 260.0, origin_depth_m=1.2, target_depth_m=1.9, flight_time_s=0.55, direction="cross"),
            "cross_net",
        )
        self.assertEqual(
            classify_rally_stroke(0.0, 280.0, origin_depth_m=1.4, target_depth_m=5.0, flight_time_s=0.95, arc_height_px=65.0),
            "lift",
        )
        self.assertEqual(
            classify_rally_stroke(0.0, 480.0, origin_depth_m=1.8, target_depth_m=3.5, flight_time_s=0.55),
            "push",
        )

        # Smash, drop & clear variations
        self.assertEqual(
            classify_rally_stroke(0.0, 960.0, 240.0, origin_depth_m=5.0, target_depth_m=3.2, flight_time_s=0.40),
            "jump_smash",
        )
        self.assertEqual(
            classify_rally_stroke(0.0, 700.0, 180.0, origin_depth_m=5.0, target_depth_m=3.2, flight_time_s=0.50),
            "smash",
        )
        self.assertEqual(
            classify_rally_stroke(0.0, 620.0, 145.0, origin_depth_m=3.2, target_depth_m=3.0, flight_time_s=0.38),
            "stick_smash",
        )
        self.assertEqual(
            classify_rally_stroke(0.0, 620.0, 145.0, origin_depth_m=3.2, target_depth_m=3.0, flight_time_s=0.50),
            "half_smash",
        )
        self.assertEqual(
            classify_rally_stroke(0.0, 260.0, origin_depth_m=5.0, target_depth_m=1.5, flight_time_s=0.70, direction="straight"),
            "slow_drop",
        )
        self.assertEqual(
            classify_rally_stroke(0.0, 260.0, origin_depth_m=5.0, target_depth_m=2.4, flight_time_s=0.55, direction="straight"),
            "drop_shot",
        )
        self.assertEqual(
            classify_rally_stroke(0.0, 260.0, origin_depth_m=5.0, target_depth_m=2.1, flight_time_s=0.55, direction="cross"),
            "sliced_drop",
        )
        self.assertEqual(
            classify_rally_stroke(0.0, 400.0, origin_depth_m=5.0, target_depth_m=5.4, flight_time_s=1.05, arc_height_px=90.0),
            "clear",
        )
        self.assertEqual(
            classify_rally_stroke(0.0, 560.0, origin_depth_m=5.0, target_depth_m=5.0, flight_time_s=0.75, arc_height_px=30.0),
            "attacking_clear",
        )

        # Upload form accepts new shot variations cleanly (grouped <optgroup> select)
        mp4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
        for test_slug in ("jump_smash", "flick_serve", "tumbling_net", "backhand_clear"):
            form = VideoUploadForm(
                data={"shot_type": test_slug, "process_interval": 2},
                files={"input_video": SimpleUploadedFile(f"{test_slug}.mp4", mp4, content_type="video/mp4")},
            )
            self.assertTrue(form.is_valid(), f"{test_slug}: {form.errors}")
            self.assertEqual(form.cleaned_data["shot_type"], test_slug)
        self.assertEqual(
            classify_rally_stroke(0.0, 300.0, origin_depth_m=3.0, target_depth_m=1.6, flight_time_s=0.50, prev_stroke_type="smash"),
            "block",
        )
        self.assertEqual(
            classify_rally_stroke(0.0, 360.0, origin_depth_m=3.8, target_depth_m=5.2, flight_time_s=0.95, arc_height_px=75.0, prev_stroke_type="smash"),
            "defensive_lift",
        )
        self.assertEqual(
            classify_rally_stroke(0.0, 350.0, origin_depth_m=3.2, target_depth_m=5.1, flight_time_s=1.0, arc_height_px=80.0),
            "lob",
        )
        self.assertEqual(
            classify_rally_stroke(0.0, 560.0, origin_depth_m=3.2, target_depth_m=3.2, flight_time_s=0.45),
            "drive",
        )

        # Verify detect_rally_strokes uses receiver's floor foot position (not airborne contact pixel!)
        pts = [[638.5, 515.5], [1279.1, 517.8], [1558.0, 1022.1], [361.9, 1018.7]]
        cw = CourtWorld3D(pts, (1080, 1920), court_region="full")
        traj = [
            {"frame_idx": 0, "timestamp": 0.00, "x": 960.0, "y": 820.0, "vx": 0.0, "vy": 0.0, "speed_px_s": 500.0},
            {"frame_idx": 3, "timestamp": 0.12, "x": 960.0, "y": 780.0, "vx": 0.0, "vy": -330.0, "speed_px_s": 500.0},
            {"frame_idx": 6, "timestamp": 0.24, "x": 960.0, "y": 600.0, "vx": 0.0, "vy": -1500.0, "speed_px_s": 1500.0},
            {"frame_idx": 9, "timestamp": 0.36, "x": 960.0, "y": 440.0, "vx": 0.0, "vy": -1330.0, "speed_px_s": 1330.0},
            {"frame_idx": 12, "timestamp": 0.48, "x": 960.0, "y": 320.0, "vx": 0.0, "vy": -1000.0, "speed_px_s": 1000.0},
            {"frame_idx": 15, "timestamp": 0.60, "x": 960.0, "y": 470.0, "vx": 0.0, "vy": 1250.0, "speed_px_s": 1250.0},
            {"frame_idx": 18, "timestamp": 0.72, "x": 960.0, "y": 640.0, "vx": 0.0, "vy": 1400.0, "speed_px_s": 1400.0},
            {"frame_idx": 21, "timestamp": 0.84, "x": 960.0, "y": 810.0, "vx": 0.0, "vy": 1400.0, "speed_px_s": 1400.0},
            {"frame_idx": 24, "timestamp": 0.96, "x": 960.0, "y": 720.0, "vx": 0.0, "vy": -750.0, "speed_px_s": 750.0},
        ]
        tracks = [
            {"frame_idx": 3, "players": [{"role": "near", "bbox": [900, 680, 1020, 920], "x_m": 3.05, "y_m": 10.6}]},
            {"frame_idx": 12, "players": [{"role": "far", "bbox": [900, 440, 1020, 580], "x_m": 3.10, "y_m": 2.15}]},
            {"frame_idx": 21, "players": [{"role": "near", "bbox": [900, 680, 1020, 920], "x_m": 3.05, "y_m": 10.6}]},
        ]
        rally = detect_rally_strokes(traj, player_tracks=tracks, court_world=cw, fps=25.0, min_gap_sec=0.25)
        self.assertGreaterEqual(rally["stroke_count"], 2)
        first = rally["strokes"][0]
        self.assertIn("stroke_label", first)
        self.assertIn("target_depth_band", first)
        self.assertIsNotNone(first["landing_point"])
        self.assertAlmostEqual(first["landing_point"]["y_m"], 2.15, delta=0.1)

    def test_detect_rally_strokes_anchors_opening_serve_bridges_gaps_and_skips_apex(self):
        from analyzer.services.shuttle_trajectory_service import detect_rally_strokes

        pts = [[638.5, 515.5], [1279.1, 517.8], [1558.0, 1022.1], [361.9, 1018.7]]
        cw = CourtWorld3D(pts, (1080, 1920), court_region="full")
        traj = [
            # Initial flight moving down toward near player (after far player served)
            {"frame_idx": 45, "timestamp": 1.80, "x": 1037.0, "y": 471.0, "vx": 0.0, "vy": 260.0, "speed_px_s": 260.0},
            {"frame_idx": 47, "timestamp": 1.88, "x": 1039.0, "y": 495.0, "vx": 0.0, "vy": 300.0, "speed_px_s": 300.0},
            {"frame_idx": 49, "timestamp": 1.96, "x": 1042.0, "y": 527.0, "vx": 0.0, "vy": 400.0, "speed_px_s": 400.0},
            # Occlusion gap 1.96s -> 2.32s (dt = 0.36s) where near player returns upward
            {"frame_idx": 58, "timestamp": 2.32, "x": 954.0, "y": 259.0, "vx": -180.0, "vy": -900.0, "speed_px_s": 918.0},
            {"frame_idx": 59, "timestamp": 2.36, "x": 943.0, "y": 218.0, "vx": -250.0, "vy": -950.0, "speed_px_s": 982.0},
            {"frame_idx": 61, "timestamp": 2.44, "x": 926.0, "y": 150.0, "vx": -200.0, "vy": -850.0, "speed_px_s": 873.0},
            # High mid-air gravity apex (far above both players, upward->downward, low speed ratio)
            {"frame_idx": 70, "timestamp": 2.80, "x": 910.0, "y": 140.0, "vx": 0.0, "vy": -150.0, "speed_px_s": 150.0},
            {"frame_idx": 75, "timestamp": 3.00, "x": 900.0, "y": 110.0, "vx": 0.0, "vy": 0.0, "speed_px_s": 0.0},
            {"frame_idx": 80, "timestamp": 3.20, "x": 890.0, "y": 145.0, "vx": 0.0, "vy": 155.0, "speed_px_s": 155.0},
        ]
        tracks = [
            {"frame_idx": 45, "players": [
                {"role": "far", "bbox": [900, 440, 990, 590], "x_m": 2.9, "y_m": 2.6},
                {"role": "near", "bbox": [960, 620, 1110, 880], "x_m": 3.6, "y_m": 10.2},
            ]},
            {"frame_idx": 58, "players": [
                {"role": "far", "bbox": [900, 440, 990, 590], "x_m": 2.9, "y_m": 2.6},
                {"role": "near", "bbox": [960, 620, 1110, 880], "x_m": 3.6, "y_m": 10.2},
            ]},
            {"frame_idx": 75, "players": [
                {"role": "far", "bbox": [900, 440, 990, 590], "x_m": 2.9, "y_m": 2.6},
                {"role": "near", "bbox": [960, 620, 1110, 880], "x_m": 3.6, "y_m": 10.2},
            ]},
        ]
        rally = detect_rally_strokes(traj, player_tracks=tracks, court_world=cw, fps=25.0, min_gap_sec=0.28)
        self.assertGreaterEqual(rally["stroke_count"], 2)
        s1, s2 = rally["strokes"][0], rally["strokes"][1]
        self.assertIn(s1["stroke_type"], ("serve", "low_serve", "high_serve", "flick_serve", "drive_serve"))
        self.assertEqual(s1["player_role"], "far")
        self.assertLess(s1["timestamp"], 1.80)
        self.assertEqual(s2["player_role"], "near")
        self.assertGreaterEqual(s2["timestamp"], 1.96)
        self.assertLessEqual(s2["timestamp"], 2.32)
        # No false mid-air apex stroke around t=2.90..3.10s (with OR without player_tracks!)
        self.assertFalse(any(2.90 <= st["timestamp"] <= 3.10 for st in rally["strokes"]))
        rally_no_tracks = detect_rally_strokes(traj, player_tracks=None, court_world=None, fps=25.0, min_gap_sec=0.28)
        self.assertFalse(any(2.90 <= st["timestamp"] <= 3.10 for st in rally_no_tracks["strokes"]))

        # Trailing post-rally walk-off fragment after a >= 0.70s dead gap must be trimmed
        traj_with_tail = list(traj) + [
            {"frame_idx": 110, "timestamp": 4.40, "x": 1200.0, "y": 300.0, "vx": 0.0, "vy": -300.0, "speed_px_s": 300.0},
            {"frame_idx": 111, "timestamp": 4.44, "x": 1210.0, "y": 290.0, "vx": 250.0, "vy": -250.0, "speed_px_s": 353.0},
        ]
        rally_trimmed = detect_rally_strokes(traj_with_tail, player_tracks=tracks, court_world=cw, fps=25.0, min_gap_sec=0.28)
        self.assertFalse(any(st["timestamp"] >= 4.0 for st in rally_trimmed["strokes"]))

    def test_tracknet_static_bg_gate_preserves_slow_shuttle_and_rejects_static_fp(self):
        from analyzer.services.tracknet_service import TrackNetV6Tracker

        tn = TrackNetV6Tracker.__new__(TrackNetV6Tracker)
        tn.INPUT_WIDTH = 512
        tn.INPUT_HEIGHT = 288
        tn.median_bg_bgr = None

        # Textured background with a stationary wall mark identical in bg, ref, and curr
        rng = np.random.default_rng(42)
        bg = rng.integers(80, 120, size=(288, 512), dtype=np.uint8)
        ref = bg.copy()
        curr = bg.copy()
        # Static FP box at (200, 100) — identical to bg and ref
        static_box = np.array([190, 90, 210, 110], dtype=np.float32)
        self.assertFalse(tn.is_not_static_bg_small(curr, ref, bg, static_box, 512, 288))

        # Bright slow shuttle moving 3 px from (300, 140) to (303, 140) against identical background
        curr_s = bg.copy()
        curr_s[138:143, 301:306] = 240
        prev_shuttle_box = np.array([292, 132, 308, 148], dtype=np.float32)
        curr_shuttle_box = np.array([295, 132, 311, 148], dtype=np.float32)
        self.assertTrue(
            tn.is_not_static_bg_small(curr_s, ref, bg, curr_shuttle_box, 512, 288, prev_box=prev_shuttle_box)
        )
        # Even without prev_box, bright shuttle differs from bg_gray
        self.assertTrue(tn.is_not_static_bg_small(curr_s, ref, bg, curr_shuttle_box, 512, 288))

    def test_singles_full_maps_to_inner_bwf_sidelines_in_610_world(self):
        from analyzer.services.court_calibration_service import resolve_landmark_world_points
        from analyzer.services.court_world_3d_service import CourtWorld3D

        pts_world = resolve_landmark_world_points("singles_full")
        self.assertEqual(
            pts_world,
            [(0.46, 0.0), (5.64, 0.0), (5.64, 13.4), (0.46, 13.4)],
        )
        # Inner singles corners in image pixels
        img_corners = [[690.0, 515.0], [1230.0, 515.0], [1480.0, 995.0], [440.0, 995.0]]
        cw = CourtWorld3D(img_corners, (1080, 1920), court_region="singles_full")
        self.assertEqual(cw.width_m, 6.10)
        self.assertEqual(cw.length_m, 13.40)
        # Right singles sideline corner maps to x_m = 5.64 (NOT 5.18)
        x_m, y_m = cw.project_foot_to_court(1230.0, 515.0)
        self.assertAlmostEqual(x_m, 5.64, delta=0.05)
        self.assertAlmostEqual(y_m, 0.0, delta=0.05)

    def test_detect_rally_strokes_final_shot_uses_floor_bounce_not_rebound_or_tail(self):
        from analyzer.services.court_world_3d_service import CourtWorld3D
        from analyzer.services.shuttle_trajectory_service import _find_final_floor_impact, detect_rally_strokes

        img_corners = [[630.0, 512.0], [1290.0, 512.0], [1547.0, 995.0], [375.0, 995.0]]
        cw = CourtWorld3D(img_corners, (1080, 1920), court_region="full")

        # Simulate a clear descending from y=418 to bounce y=532, rebounding to y=519, plus walk-off tail
        traj = [
            {"frame_idx": 10, "timestamp": 0.40, "x": 960.0, "y": 800.0, "vx": 0.0, "vy": -400.0, "speed_px_s": 400.0},
            {"frame_idx": 15, "timestamp": 0.60, "x": 960.0, "y": 600.0, "vx": 0.0, "vy": -1000.0, "speed_px_s": 1000.0},
            {"frame_idx": 20, "timestamp": 0.80, "x": 960.0, "y": 460.0, "vx": 200.0, "vy": 600.0, "speed_px_s": 632.0},
            {"frame_idx": 24, "timestamp": 0.96, "x": 1245.0, "y": 420.0, "vx": 300.0, "vy": 500.0, "speed_px_s": 583.0},
            {"frame_idx": 28, "timestamp": 1.12, "x": 1247.0, "y": 490.0, "vx": 10.0, "vy": 440.0, "speed_px_s": 440.0},
            {"frame_idx": 30, "timestamp": 1.20, "x": 1247.0, "y": 532.0, "vx": 0.0, "vy": 525.0, "speed_px_s": 525.0},
            {"frame_idx": 32, "timestamp": 1.28, "x": 1241.0, "y": 519.0, "vx": -75.0, "vy": -162.0, "speed_px_s": 179.0},
        ]
        impact = _find_final_floor_impact(traj, 3)
        self.assertEqual(impact["frame_idx"], 30)
        self.assertAlmostEqual(impact["y"], 532.0)

        # With a dead-gap walk-off tail, detect_rally_strokes trims it and projects bounce frame 30
        traj_with_tail = list(traj) + [
            {"frame_idx": 60, "timestamp": 2.40, "x": 700.0, "y": 900.0, "vx": -100.0, "vy": 100.0, "speed_px_s": 141.0},
            {"frame_idx": 62, "timestamp": 2.48, "x": 690.0, "y": 910.0, "vx": -100.0, "vy": 100.0, "speed_px_s": 141.0},
        ]
        rally = detect_rally_strokes(traj_with_tail, player_tracks=None, court_world=cw, fps=25.0, min_gap_sec=0.25)
        self.assertGreaterEqual(rally["stroke_count"], 1)
        expected_land = cw.project_pixel_at_height(1247.0, 532.0, z_m=0.0)
        actual_land = rally["strokes"][-1]["landing_point"]
        self.assertAlmostEqual(actual_land["x_m"], expected_land[0], delta=0.05)
        self.assertAlmostEqual(actual_land["y_m"], expected_land[1], delta=0.05)
        self.assertLess(rally["rally_duration_s"], 1.5)

    def test_broadcast_mat_detector_ignores_apron_sponsor_text(self):
        from analyzer.services.court_calibration_service import detect_white_line_court

        h, w = 720, 1280
        frame = np.full((h, w, 3), (35, 35, 35), dtype=np.uint8)
        # Draw red broadcast mat trapezoid
        mat_poly = np.array([[360, 320], [920, 320], [1160, 710], [120, 710]], dtype=np.int32)
        cv2.fillConvexPoly(frame, mat_poly, (60, 50, 225))
        # Paint real full-width white court lines inside the mat (far baseline y=340, near baseline y=660)
        court_poly = np.array([[420, 340], [860, 340], [1035, 660], [245, 660]], dtype=np.int32)
        cv2.polylines(frame, [court_poly], True, (255, 255, 255), 3)
        cv2.line(frame, (345, 480), (935, 480), (255, 255, 255), 2)
        # Paint discontinuous white sponsor logo bars on the near apron (y=685)
        cv2.rectangle(frame, (260, 682), (420, 688), (255, 255, 255), -1)
        cv2.rectangle(frame, (860, 682), (1020, 688), (255, 255, 255), -1)

        det = detect_white_line_court(frame)
        self.assertTrue(det["detected"])
        self.assertEqual(det["method"], "broadcast_mat_lines")
        corners = det["corners"]
        top_y = 0.5 * (corners[0][1] + corners[1][1])
        bot_y = 0.5 * (corners[2][1] + corners[3][1])
        self.assertLess(abs(top_y - 340.0), 12.0)
        self.assertLess(abs(bot_y - 660.0), 12.0)

    def test_database_config_postgres_url_and_env_vars_and_sqlite_fallback(self):
        from badminton.settings import _build_database_config

        cfg_url = _build_database_config({
            "DATABASE_URL": "postgresql://kp_user:s3cr3t%21@db.example.com:5433/kineticpose?sslmode=require",
            "DJANGO_DB_CONN_MAX_AGE": "120",
        })
        self.assertEqual(cfg_url["ENGINE"], "django.db.backends.postgresql")
        self.assertEqual(cfg_url["NAME"], "kineticpose")
        self.assertEqual(cfg_url["USER"], "kp_user")
        self.assertEqual(cfg_url["PASSWORD"], "s3cr3t!")
        self.assertEqual(cfg_url["HOST"], "db.example.com")
        self.assertEqual(cfg_url["PORT"], "5433")
        self.assertEqual(cfg_url["CONN_MAX_AGE"], 120)
        self.assertTrue(cfg_url["CONN_HEALTH_CHECKS"])
        self.assertEqual(cfg_url["OPTIONS"]["sslmode"], "require")

        cfg_env = _build_database_config({
            "POSTGRES_DB": "prod_db",
            "POSTGRES_USER": "prod_user",
            "POSTGRES_PASSWORD": "pw",
            "POSTGRES_HOST": "db",
            "POSTGRES_PORT": "5432",
        })
        self.assertEqual(cfg_env["ENGINE"], "django.db.backends.postgresql")
        self.assertEqual(cfg_env["NAME"], "prod_db")
        self.assertEqual(cfg_env["USER"], "prod_user")
        self.assertEqual(cfg_env["HOST"], "db")
        self.assertEqual(cfg_env["PORT"], "5432")
        self.assertTrue(cfg_env["CONN_HEALTH_CHECKS"])

        with self.assertRaises(RuntimeError):
            _build_database_config({"DJANGO_REQUIRE_POSTGRES": "True"})

        cfg_sqlite = _build_database_config({"DJANGO_SQLITE_PATH": "/tmp/dev.sqlite3"})
        self.assertEqual(cfg_sqlite["ENGINE"], "django.db.backends.sqlite3")
        self.assertEqual(cfg_sqlite["NAME"], "/tmp/dev.sqlite3")

    def test_healthz_endpoint_and_production_media_auth_gate(self):
        from django.contrib.auth.models import User

        hz = self.client.get("/healthz/")
        self.assertEqual(hz.status_code, 200)
        self.assertEqual(hz.json(), {"status": "ok"})
        self.assertNotIn(b"sqlite", hz.content.lower())
        self.assertNotIn(b"postgres", hz.content.lower())
        self.assertNotIn(b"django", hz.content.lower())

        valid_mp4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 32
        owner = User.objects.create_user(username="media_owner", password="StrongTestPassword!99")
        other = User.objects.create_user(username="media_other", password="StrongTestPassword!99")
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "videos"), exist_ok=True)
            rel_path = "videos/clip.mp4"
            with open(os.path.join(tmp, rel_path), "wb") as f:
                f.write(valid_mp4)
            with override_settings(
                DEBUG=False,
                SERVE_MEDIA=True,
                SECURE_SSL_REDIRECT=False,
                MEDIA_ROOT=tmp,
                MEDIA_URL="/media/",
            ):
                VideoAnalysis.objects.create(
                    user=owner,
                    input_video=rel_path,
                    shot_type="smash",
                )
                anon_resp = self.client.get(f"/media/{rel_path}")
                self.assertEqual(anon_resp.status_code, 404)

                # Different logged-in user is blocked (media ownership / IDOR)
                self.client.force_login(other)
                other_resp = self.client.get(f"/media/{rel_path}")
                self.assertEqual(other_resp.status_code, 404)

                # File owner is allowed with strict security headers
                self.client.force_login(owner)
                auth_resp = self.client.get(f"/media/{rel_path}")
                self.assertEqual(auth_resp.status_code, 200)
                self.assertEqual(auth_resp["X-Content-Type-Options"], "nosniff")
                self.assertIn("sandbox", auth_resp["Content-Security-Policy"])
                auth_resp.close()

    def test_proxy_client_ip_respects_behind_proxy_flag(self):
        from django.test import RequestFactory
        from badminton.urls import _client_ip

        rf = RequestFactory()
        req = rf.get(
            "/accounts/login/",
            REMOTE_ADDR="127.0.0.1",
            HTTP_CF_CONNECTING_IP="203.0.113.42",
            HTTP_X_FORWARDED_FOR="198.51.100.7, 10.0.0.1",
        )
        with override_settings(BEHIND_PROXY=False):
            self.assertEqual(_client_ip(req), "127.0.0.1")
        with override_settings(BEHIND_PROXY=True):
            self.assertEqual(_client_ip(req), "203.0.113.42")

        req_xff = rf.get(
            "/accounts/login/",
            REMOTE_ADDR="127.0.0.1",
            HTTP_X_FORWARDED_FOR="198.51.100.7, 10.0.0.1",
        )
        with override_settings(BEHIND_PROXY=True):
            self.assertEqual(_client_ip(req_xff), "198.51.100.7")
