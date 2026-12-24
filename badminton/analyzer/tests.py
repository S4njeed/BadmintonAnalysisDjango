import math
import os
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np
import torch

# Django testing imports
from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, TestCase, override_settings
from django.urls import reverse

# Imports from application
try:
    from analyzer.models import VideoAnalysis
    from analyzer.services.badminton_pose_estimator import BadmintonVideoTracker
    from analyzer.services.instanthmr_service import InstantHMRResult
    from analyzer.services.video_analysis_app import DjangoVideoAnalysisApp

    SERVICES_IMPORTED = True
except ImportError as e:
    print(f"WARNING: Failed to import service classes/functions for tests: {e}")
    SERVICES_IMPORTED = False

    class BadmintonVideoTracker:
        pass

    class DjangoVideoAnalysisApp:
        pass


MP4_MAGIC = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"


# --- Helper Functions ---

def create_mock_keypoints(num_keypoints=17, confidence=0.9):
    kp = np.random.rand(num_keypoints, 3).astype(np.float32) * 500.0
    kp[:, 2] = confidence
    return kp


def create_mock_frame(height=480, width=640):
    return np.zeros((height, width, 3), dtype=np.uint8)


def create_mock_hmr_result(coco17=None):
    if coco17 is None:
        coco17 = create_mock_keypoints(17, confidence=0.9)
    j2d = np.zeros((70, 2), dtype=np.float32)
    j2d[:, 0] = 200.0
    j2d[:, 1] = 200.0
    j3 = np.zeros((70, 3), dtype=np.float32)
    return InstantHMRResult(
        bbox=np.array([100.0, 100.0, 300.0, 400.0], dtype=np.float32),
        confidence=0.95,
        joints_2d=j2d,
        joints_3d_local=j3,
        joints_3d_cam=j3,
        cam_trans=np.zeros(3, dtype=np.float32),
        coco17_2d=coco17,
        focal_length=600.0,
        biomechanics_3d={"dominant_hand": "right", "elbow_angle_3d": 160.0, "shoulder_angle_3d": 95.0},
    )


def assertDictContainsNumpyArrays(tester, d1, d2, msg=None):
    tester.assertIsInstance(d1, dict, 'First argument is not a dictionary')
    tester.assertIsInstance(d2, dict, 'Second argument is not a dictionary')
    tester.assertEqual(d1.keys(), d2.keys())
    for k, v1 in d1.items():
        v2 = d2[k]
        if isinstance(v1, np.ndarray) and isinstance(v2, np.ndarray):
            try:
                np.testing.assert_array_equal(v1, v2, err_msg=f"Numpy array mismatch for key '{k}'")
            except AssertionError as e:
                raise tester.failureException(f"{msg}\n{e}") from e
        elif isinstance(v1, dict) and isinstance(v2, dict):
            assertDictContainsNumpyArrays(tester, v1, v2, msg=f"Mismatch in nested dict for key '{k}'")
        elif isinstance(v1, (float, np.floating)) and isinstance(v2, (float, np.floating)):
            if math.isnan(v1) and math.isnan(v2):
                continue
            tester.assertAlmostEqual(v1, v2, places=5, msg=f"Float mismatch for key '{k}'")
        elif isinstance(v1, list) and isinstance(v2, list):
            tester.assertEqual(v1, v2, msg=f"List mismatch for key '{k}'")
        else:
            tester.assertEqual(v1, v2, msg=f"Value mismatch for key '{k}'")


# --- Test Classes ---

@unittest.skipUnless(SERVICES_IMPORTED, "Skipping BadmintonVideoTracker tests due to import errors.")
class BadmintonVideoTrackerLogicTests(TestCase):
    """Tests focusing on BadmintonVideoTracker logic with modern RF-DETR + TrackNetV6 + InstantHMR mocks."""

    def _make_tracker(self, target_shot_type='smash', use_instanthmr=True):
        with mock.patch('analyzer.services.badminton_pose_estimator.RFDETRPersonDetector') as MockPerson, \
             mock.patch('analyzer.services.badminton_pose_estimator.TrackNetV6Tracker') as MockTrackNet, \
             mock.patch('analyzer.services.badminton_pose_estimator.RFDETRShuttleDetector') as MockShuttle, \
             mock.patch('analyzer.services.badminton_pose_estimator.InstantHMREstimator') as MockHMR:
            MockPerson.return_value.detect_primary_person.return_value = None
            MockTrackNet.return_value.is_ready = False
            MockTrackNet.return_value.gray_history = []
            MockTrackNet.return_value.temporal_lag = 1
            MockTrackNet.return_value.background_gray = None
            MockTrackNet.return_value.prev_gray = None
            MockTrackNet.return_value.is_moving_patch.return_value = True
            MockTrackNet.return_value.is_moving_patch_small.return_value = True
            MockShuttle.return_value.is_ready = True
            MockShuttle.return_value.detect.return_value = (np.empty((0, 4), dtype=np.float32), np.array([], dtype=np.float32))
            MockHMR.return_value.is_ready = bool(use_instanthmr)
            MockHMR.return_value.predict.return_value = []
            return BadmintonVideoTracker(target_shot_type=target_shot_type, use_instanthmr=use_instanthmr)

    def test_w1_process_video_frame_calls(self):
        tracker = self._make_tracker(use_instanthmr=True)
        self.assertIsInstance(tracker, BadmintonVideoTracker)

        bbox = np.array([100.0, 100.0, 300.0, 400.0], dtype=np.float32)
        tracker.person_detector.detect_primary_person.return_value = bbox
        tracker.hmr_estimator.is_ready = True
        tracker.hmr_estimator.predict.return_value = [create_mock_hmr_result()]
        tracker.analyze_frame = mock.MagicMock(return_value=(create_mock_frame(), {'some': 'data'}))

        frame = create_mock_frame()
        timestamp = 1.23
        annotated_frame, analysis_dict = tracker.process_video_frame(frame, timestamp)

        tracker.person_detector.detect_primary_person.assert_called_once()
        tracker.hmr_estimator.predict.assert_called_once()
        tracker.analyze_frame.assert_called_once()
        self.assertIsNotNone(annotated_frame)
        self.assertEqual(analysis_dict, {'some': 'data'})

    def test_w2_validate_keypoints(self):
        tracker_instance = self._make_tracker(use_instanthmr=False)
        self.assertTrue(hasattr(tracker_instance, 'KEYPOINTS'))
        max_keypoint_index = max(tracker_instance.KEYPOINTS.values())

        valid_kp_data = torch.from_numpy(np.asarray([create_mock_keypoints(max_keypoint_index + 1)], dtype=np.float32))
        self.assertTrue(tracker_instance.validate_keypoints(valid_kp_data))

        invalid_kp_data_size = torch.from_numpy(np.asarray([create_mock_keypoints(max_keypoint_index)], dtype=np.float32))
        self.assertFalse(tracker_instance.validate_keypoints(invalid_kp_data_size))

        empty_kp_data = torch.empty((0, max_keypoint_index + 1, 3), dtype=torch.float32)
        self.assertFalse(tracker_instance.validate_keypoints(empty_kp_data))

    def test_w3_update_tracked_player(self):
        tracker_instance = self._make_tracker(use_instanthmr=False)
        mock_kp_data_p1_high_conf = torch.from_numpy(np.asarray([create_mock_keypoints(17, confidence=0.9)], dtype=np.float32))
        mock_kp_data_p1_low_conf = torch.from_numpy(np.asarray([create_mock_keypoints(17, confidence=0.3)], dtype=np.float32))
        mock_kp_data_multi_player = torch.from_numpy(np.asarray([
            create_mock_keypoints(17, confidence=0.6),
            create_mock_keypoints(17, confidence=0.9),
        ], dtype=np.float32))
        mock_kp_data_no_player = torch.empty((0, 17, 3), dtype=torch.float32)

        tracker_instance.tracked_id = None
        tracker_instance.update_tracked_player(mock_kp_data_p1_high_conf)
        self.assertEqual(tracker_instance.tracked_id, 0)

        tracker_instance.tracked_id = None
        tracker_instance.update_tracked_player(mock_kp_data_multi_player)
        self.assertEqual(tracker_instance.tracked_id, 1)

        # Out-of-bounds tracked_id resets to None, then next call reacquires player 0
        tracker_instance.tracked_id = 1
        tracker_instance.update_tracked_player(mock_kp_data_p1_low_conf)
        self.assertIsNone(tracker_instance.tracked_id)
        tracker_instance.update_tracked_player(mock_kp_data_p1_low_conf)
        self.assertEqual(tracker_instance.tracked_id, 0)

        tracker_instance.tracked_id = 0
        tracker_instance.update_tracked_player(mock_kp_data_no_player)
        self.assertIsNone(tracker_instance.tracked_id)

    def test_w4_detect_shuttlecock(self):
        tracker_instance = self._make_tracker(use_instanthmr=False)
        tracker_instance.tracknet_tracker.is_ready = False
        tracker_instance.tracknet_tracker.is_moving_patch.return_value = True
        tracker_instance.shuttle_detector.detect.return_value = (
            np.empty((0, 4), dtype=np.float32),
            np.array([], dtype=np.float32),
        )

        result = tracker_instance.detect_shuttlecock(create_mock_frame())
        self.assertIsNone(result)

        expected_box = np.array([10., 10., 20., 20.], dtype=np.float32)
        tracker_instance.shuttle_detector.detect.return_value = (
            np.array([expected_box, [50., 50., 60., 60.]], dtype=np.float32),
            np.array([0.85, 0.70], dtype=np.float32),
        )
        tracker_instance.prev_shuttle_box = None
        result = tracker_instance.detect_shuttlecock(create_mock_frame())
        self.assertIsNotNone(result)
        np.testing.assert_array_almost_equal(result, expected_box)

    def test_w5_calculate_grip_angle(self):
        tracker = self._make_tracker(use_instanthmr=False)
        kp_90 = np.zeros((17, 3)); kp_90[6] = [10, 50, 1]; kp_90[8] = [50, 50, 1]; kp_90[10] = [50, 10, 1]
        kp_180 = np.zeros((17, 3)); kp_180[6] = [10, 50, 1]; kp_180[8] = [50, 50, 1]; kp_180[10] = [90, 50, 1]
        kp_zero = np.zeros((17, 3)); kp_zero[6] = [10, 50, 1]; kp_zero[8] = [50, 50, 1]; kp_zero[10] = [50, 50, 1]

        self.assertAlmostEqual(tracker.calculate_grip_angle(kp_90), 90.0, places=5)
        self.assertAlmostEqual(tracker.calculate_grip_angle(kp_180), 180.0, places=5)
        self.assertEqual(tracker.calculate_grip_angle(kp_zero), 0.0)

    def test_w6_calculate_shoulder_angle(self):
        tracker = self._make_tracker(use_instanthmr=False)
        kp_0 = np.zeros((17, 3)); kp_0[6] = [50, 10, 1]; kp_0[8] = [50, 50, 1]
        kp_90 = np.zeros((17, 3)); kp_90[6] = [50, 10, 1]; kp_90[8] = [90, 10, 1]

        self.assertAlmostEqual(tracker.calculate_shoulder_angle(kp_0), 0.0, places=5)
        self.assertAlmostEqual(tracker.calculate_shoulder_angle(kp_90), 90.0, places=5)

    def test_w7_determine_shot_phase_sequence(self):
        tracker = self._make_tracker(target_shot_type='smash', use_instanthmr=False)
        thresholds = tracker.SHOT_THRESHOLDS['smash']

        tracker.reset_detection_state()
        phase = tracker.determine_shot_phase_improved(100, thresholds['pre_hit']['grip'], thresholds['pre_hit']['shoulder'])
        self.assertEqual(phase, 'pre_hit')
        self.assertEqual(tracker.sequence_state, 'pre_hit')

        tracker.min_shuttle_distance = 100
        phase = tracker.determine_shot_phase_improved(10, thresholds['hit']['grip'], thresholds['hit']['shoulder'])
        self.assertEqual(phase, 'hit')
        self.assertEqual(tracker.sequence_state, 'looking_for_hit')

        phase = tracker.determine_shot_phase_improved(50, thresholds['follow_through']['grip'], thresholds['follow_through']['shoulder'])
        self.assertEqual(phase, 'follow_through')
        self.assertEqual(tracker.sequence_state, 'looking_for_follow')

    def test_w8_determine_shot_phase_edge_cases(self):
        tracker = self._make_tracker(target_shot_type='smash', use_instanthmr=False)
        thresholds = tracker.SHOT_THRESHOLDS['smash']

        tracker.reset_detection_state()
        tracker.sequence_state = 'pre_hit'
        phase = tracker.determine_shot_phase_improved(50, thresholds['follow_through']['grip'], thresholds['follow_through']['shoulder'])
        self.assertEqual(phase, 'pre_hit')
        self.assertTrue(tracker.awaiting_follow_through)
        self.assertEqual(tracker.sequence_state, 'looking_for_hit')

        tracker.min_shuttle_distance = 100
        phase = tracker.determine_shot_phase_improved(10, thresholds['hit']['grip'], thresholds['hit']['shoulder'])
        self.assertEqual(phase, 'hit')
        self.assertTrue(tracker.found_hit)

        phase = tracker.determine_shot_phase_improved(60, thresholds['follow_through']['grip'], thresholds['follow_through']['shoulder'])
        self.assertEqual(phase, 'follow_through')
        self.assertFalse(tracker.awaiting_follow_through)
        self.assertEqual(tracker.sequence_state, 'looking_for_follow')

        phase = tracker.determine_shot_phase_improved(100, thresholds['pre_hit']['grip'], thresholds['pre_hit']['shoulder'])
        self.assertEqual(phase, 'pre_hit')
        self.assertEqual(tracker.sequence_state, 'pre_hit')
        self.assertFalse(tracker.found_hit)

    def test_w9_update_key_frames_logic(self):
        """W9: Test key frame selection logic."""
        tracker = self._make_tracker(target_shot_type='smash', use_instanthmr=False)
        mock_frame1, mock_frame2, mock_frame3 = create_mock_frame(1), create_mock_frame(2), create_mock_frame(3)
        mock_kp1, mock_kp2, mock_kp3 = create_mock_keypoints(1), create_mock_keypoints(2), create_mock_keypoints(3)

        tracker.phase_detections['pre_hit'] = [
            {'frame': mock_frame1, 'distance': 100, 'timestamp': 1.0, 'keypoints': mock_kp1},
            {'frame': mock_frame2, 'distance': 90, 'timestamp': 1.1, 'keypoints': mock_kp2},
            {'frame': mock_frame3, 'distance': 80, 'timestamp': 1.2, 'keypoints': mock_kp3},
        ]
        tracker.phase_detections['hit'] = [
            {'frame': mock_frame1, 'distance': 10, 'timestamp': 1.5, 'keypoints': mock_kp1},
            {'frame': mock_frame2, 'distance': 15, 'timestamp': 1.6, 'keypoints': mock_kp2},
        ]
        tracker.phase_detections['follow_through'] = [
            {'frame': mock_frame1, 'distance': 50, 'timestamp': 2.0, 'keypoints': mock_kp1},
            {'frame': mock_frame2, 'distance': 60, 'timestamp': 2.1, 'keypoints': mock_kp2},
        ]
        tracker.min_distance_frame = tracker.phase_detections['hit'][0]

        tracker.update_key_frames_from_detections()

        self.assertIs(tracker.key_frames['pre_hit']['frame'], mock_frame2)
        self.assertIs(tracker.key_frames['hit']['frame'], mock_frame1)
        self.assertIs(tracker.key_frames['follow_through']['frame'], mock_frame2)

        tracker.phase_detections = {'pre_hit': [], 'hit': [], 'follow_through': []}
        tracker.min_distance_frame = None
        tracker.key_frames = {'pre_hit': None, 'hit': None, 'follow_through': None}
        tracker.update_key_frames_from_detections()
        self.assertIsNone(tracker.key_frames['pre_hit'])
        self.assertIsNone(tracker.key_frames['hit'])
        self.assertIsNone(tracker.key_frames['follow_through'])

    def test_w10_get_technique_summary(self):
        """W10: Test summary generation logic."""
        tracker = self._make_tracker(target_shot_type='smash', use_instanthmr=False)

        tracker.key_frames = {'pre_hit': None, 'hit': None, 'follow_through': None}
        summary = tracker.get_technique_summary()
        self.assertEqual(summary['status'], 'incomplete')

        mock_frame = create_mock_frame()
        mock_kp = create_mock_keypoints()
        tracker.key_frames = {
            'pre_hit': {'timestamp': 1.0, 'frame': mock_frame, 'keypoints': mock_kp, 'distance': 50.},
            'hit': {'timestamp': 1.5, 'frame': mock_frame, 'keypoints': mock_kp, 'distance': 10., 'shuttle_box': np.array([1., 1., 1., 1.])},
            'follow_through': {'timestamp': 2.1, 'frame': mock_frame, 'keypoints': mock_kp, 'distance': 60.},
        }
        summary = tracker.get_technique_summary()
        self.assertEqual(summary['status'], 'complete')
        self.assertAlmostEqual(summary['timing']['preparation_time'], 0.5)
        self.assertAlmostEqual(summary['timing']['follow_through_time'], 0.6)

        tracker.key_frames['hit'] = {'frame': mock_frame, 'keypoints': mock_kp}
        summary = tracker.get_technique_summary()
        self.assertEqual(summary['status'], 'complete')
        self.assertNotIn('preparation_time', summary.get('timing', {}))


@unittest.skipUnless(SERVICES_IMPORTED, "Skipping DjangoVideoAnalysisApp tests due to import errors.")
class DjangoVideoAnalysisAppTests(TestCase):
    """Tests focusing on the modern single-pass DjangoVideoAnalysisApp service class."""

    def setUp(self):
        self._media_tmp = tempfile.TemporaryDirectory()
        self._media_override = override_settings(MEDIA_ROOT=self._media_tmp.name)
        self._media_override.enable()
        self.user = User.objects.create_user('testuser', 'test@example.com', 'StrongTestPassword!99')
        self.fake_video_path = os.path.join(self._media_tmp.name, 'videos', '0123456789abcdef.mp4')
        os.makedirs(os.path.dirname(self.fake_video_path), exist_ok=True)
        with open(self.fake_video_path, 'wb') as f:
            f.write(MP4_MAGIC)

        self.mock_analysis_model = mock.MagicMock(spec=VideoAnalysis)
        self.mock_analysis_model.id = 1
        self.mock_analysis_model.input_video.path = self.fake_video_path
        self.mock_analysis_model.input_video.name = 'videos/0123456789abcdef.mp4'
        self.mock_analysis_model.video_sha256 = '0123456789abcdef' * 4
        self.mock_analysis_model.shot_type = 'smash'
        self.mock_analysis_model.dominant_hand = 'right'
        self.mock_analysis_model.process_interval = 1
        self.mock_analysis_model.source_fps = None
        self.mock_analysis_model.enable_3d_court_world = False
        self.mock_analysis_model.court_region = 'full'
        self.mock_analysis_model.output_video = mock.MagicMock()
        self.mock_analysis_model.pre_hit_frame.save = mock.MagicMock()
        self.mock_analysis_model.hit_frame.save = mock.MagicMock()
        self.mock_analysis_model.follow_through_frame.save = mock.MagicMock()
        self.mock_analysis_model.analysis_summary = None
        self.mock_analysis_model.is_analyzed = False

    def tearDown(self):
        self._media_override.disable()
        self._media_tmp.cleanup()

    @mock.patch('analyzer.services.video_analysis_app.generate_feedback')
    @mock.patch('analyzer.services.video_analysis_app.prepare_playable_output_video')
    @mock.patch('analyzer.services.video_analysis_app._probe_video_codec')
    @mock.patch('analyzer.services.video_analysis_app.BadmintonVideoTracker')
    @mock.patch('analyzer.services.video_analysis_app.cv2.VideoCapture')
    def test_w11_analyze_video_orchestration(
        self,
        mock_videocapture,
        MockTracker,
        mock_probe_codec,
        mock_prepare_playable,
        mock_generate_feedback,
    ):
        mock_frame = create_mock_frame()
        mock_cap = mock_videocapture.return_value
        mock_cap.isOpened.return_value = True
        mock_cap.get.side_effect = [30.0, 5.0, 640.0, 480.0]
        mock_cap.grab.side_effect = [True, True, True, True, True, False]
        mock_cap.retrieve.return_value = (True, mock_frame)

        mock_tracker = MockTracker.return_value
        mock_tracker.tracknet_tracker.is_ready = False
        mock_tracker.key_frames = {'pre_hit': None, 'hit': None, 'follow_through': None}
        mock_tracker.process_video_frame.return_value = (mock_frame, {'timestamp': 0.1})
        mock_tracker.get_technique_summary.return_value = {
            'status': 'complete',
            'shot_type': 'smash',
            'dominant_hand': 'right',
            'timing': {'preparation_time': 0.5, 'follow_through_time': 0.6},
            'key_frames': {
                'pre_hit': {'timestamp': 1.0, 'keypoints': create_mock_keypoints().tolist()},
                'hit': {'timestamp': 1.5, 'keypoints': create_mock_keypoints().tolist(), 'shuttle_box': [1., 1., 1., 1.]},
                'follow_through': {'timestamp': 2.1, 'keypoints': create_mock_keypoints().tolist()},
            },
            'angles': {'pre_hit': 90.0, 'hit': 160.0, 'follow_through': 150.0},
            'ideal_angles': {'pre_hit': 90.0, 'hit': 165.0, 'follow_through': 150.0},
            'angle_differences': {'pre_hit': 0.0, 'hit': -5.0, 'follow_through': 0.0},
        }
        mock_probe_codec.return_value = ('h264', 'yuv420p')
        mock_prepare_playable.return_value = 'stream_copy'
        mock_generate_feedback.return_value = "Good job, keep practicing!"

        service = DjangoVideoAnalysisApp(analysis_model=self.mock_analysis_model)
        result = service.analyze_video()

        self.assertEqual(result['status'], 'complete')
        MockTracker.assert_called_once()
        self.assertEqual(mock_tracker.process_video_frame.call_count, 5)
        mock_tracker.finalize_shot_detection.assert_called_once()
        mock_tracker.get_technique_summary.assert_called_once()
        mock_generate_feedback.assert_called_once()
        call_args, _ = mock_generate_feedback.call_args
        self.assertEqual(call_args[0]['status'], 'complete')
        self.assertTrue(self.mock_analysis_model.is_analyzed)
        self.assertEqual(self.mock_analysis_model.analysis_summary.get('ai_feedback'), "Good job, keep practicing!")
        self.assertEqual(self.mock_analysis_model.analysis_summary.get('output_mode'), 'stream_copy_reused')
        mock_prepare_playable.assert_not_called()

    @mock.patch('analyzer.services.video_analysis_app.ContentFile')
    @mock.patch('analyzer.services.video_analysis_app.cv2.imencode')
    def test_w12_save_frame_as_image(self, mock_imencode, mock_content_file):
        encoded_arr = np.frombuffer(b'fakedata', dtype=np.uint8)
        mock_imencode.return_value = (True, encoded_arr)
        mock_content_file_instance = mock_content_file.return_value

        service = DjangoVideoAnalysisApp(analysis_model=self.mock_analysis_model)
        frame_to_save = create_mock_frame()
        field_name = 'hit_frame'
        success = service.save_frame_as_image(frame_to_save, field_name)

        self.assertTrue(success)
        mock_imencode.assert_called_once_with('.jpg', frame_to_save, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        mock_content_file.assert_called_once_with(b'fakedata')
        model_field_save_mock = getattr(self.mock_analysis_model, field_name).save
        model_field_save_mock.assert_called_once_with(f"{field_name}_{self.mock_analysis_model.id}.jpg", mock_content_file_instance)

        mock_imencode.reset_mock()
        mock_content_file.reset_mock()
        model_field_save_mock.reset_mock()
        mock_imencode.return_value = (False, None)
        self.assertFalse(service.save_frame_as_image(frame_to_save, field_name))


class ViewTests(TestCase):
    def setUp(self):
        self._media_tmp = tempfile.TemporaryDirectory()
        self._media_override = override_settings(MEDIA_ROOT=self._media_tmp.name)
        self._media_override.enable()
        self.client = Client()
        self.user_a = User.objects.create_user('userA', 'a@a.com', 'StrongTestPassword!99')
        self.user_b = User.objects.create_user('userB', 'b@b.com', 'StrongTestPassword!99')
        self.analysis_a = VideoAnalysis.objects.create(
            user=self.user_a,
            input_video=SimpleUploadedFile("vid_a.mp4", MP4_MAGIC, "video/mp4"),
            shot_type='smash',
        )

    def tearDown(self):
        self._media_override.disable()
        self._media_tmp.cleanup()

    def test_w15_delete_analysis_view_permissions(self):
        delete_url = reverse('analyzer:delete_analysis', args=[self.analysis_a.id])

        self.client.login(username='userB', password='StrongTestPassword!99')
        response = self.client.post(delete_url)
        self.assertEqual(response.status_code, 404)
        self.assertTrue(VideoAnalysis.objects.filter(id=self.analysis_a.id).exists())

        self.client.login(username='userA', password='StrongTestPassword!99')
        response = self.client.post(delete_url)
        self.assertEqual(response.status_code, 302)
        self.assertRedirects(response, reverse('analyzer:analysis_history'))
        self.assertFalse(VideoAnalysis.objects.filter(id=self.analysis_a.id).exists())

    def test_w16_upload_video_view_post(self):
        self.client.login(username='userA', password='StrongTestPassword!99')
        upload_url = reverse('analyzer:upload_video')
        dummy_video = SimpleUploadedFile("test_upload.mp4", MP4_MAGIC + b"payload", "video/mp4")
        post_data = {'shot_type': 'clear', 'process_interval': 3, 'input_video': dummy_video}

        response = self.client.post(upload_url, post_data, follow=False)

        self.assertEqual(response.status_code, 302)
        self.assertTrue(VideoAnalysis.objects.filter(user=self.user_a, shot_type='clear').exists())
        new_analysis = VideoAnalysis.objects.get(user=self.user_a, shot_type='clear')
        self.assertRedirects(response, reverse('analyzer:analysis_detail', args=[new_analysis.id]))
        self.assertEqual(new_analysis.process_interval, 3)
        self.assertEqual(new_analysis.user, self.user_a)
        if os.path.exists(new_analysis.input_video.path):
            new_analysis.delete()


class ModelTests(TestCase):
    def setUp(self):
        self._media_tmp = tempfile.TemporaryDirectory()
        self._media_override = override_settings(MEDIA_ROOT=self._media_tmp.name)
        self._media_override.enable()
        self.user = User.objects.create_user('modeltestuser', 'test@model.com', 'StrongTestPassword!99')
        self.dummy_video_file = SimpleUploadedFile("model_video.mp4", MP4_MAGIC, content_type="video/mp4")
        self.dummy_image_file = SimpleUploadedFile("model_frame.jpg", b"image_content", content_type="image/jpeg")
        self.dummy_video_file.seek(0)
        self.dummy_image_file.seek(0)

    def tearDown(self):
        self._media_override.disable()
        self._media_tmp.cleanup()

    def test_w14_model_delete_cleans_files(self):
        analysis = VideoAnalysis.objects.create(
            user=self.user,
            input_video=self.dummy_video_file,
            output_video=SimpleUploadedFile("model_output.mp4", MP4_MAGIC + b"out", content_type="video/mp4"),
            hit_frame=self.dummy_image_file,
        )
        input_path = analysis.input_video.path
        output_path = analysis.output_video.path
        frame_path = analysis.hit_frame.path

        self.assertTrue(os.path.exists(input_path), f"Input file missing: {input_path}")
        self.assertTrue(os.path.exists(output_path), f"Output file missing: {output_path}")
        self.assertTrue(os.path.exists(frame_path), f"Frame file missing: {frame_path}")

        analysis_id = analysis.id
        analysis.delete()

        with self.assertRaises(VideoAnalysis.DoesNotExist):
            VideoAnalysis.objects.get(id=analysis_id)

        self.assertFalse(os.path.exists(input_path), f"Input file not deleted: {input_path}")
        self.assertFalse(os.path.exists(output_path), f"Output file not deleted: {output_path}")
        self.assertFalse(os.path.exists(frame_path), f"Frame file not deleted: {frame_path}")
