"""Comprehensive security regression tests covering auth, IDOR, CSRF, uploads, headers, media, and LLM auth."""

import json
import os
import tempfile
from unittest import mock

from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.http import FileResponse
from django.template.loader import get_template
from django.test import Client, TestCase, override_settings
from django.urls import reverse

from analyzer.forms import VideoUploadForm
from analyzer.models import VideoAnalysis
from analyzer.services.ollama_feedback_service import (
    _call_llama_server,
    build_llama_server_command,
)


class SecurityHardeningTests(TestCase):
    def setUp(self):
        self._media_tmp = tempfile.TemporaryDirectory()
        self._media_override = override_settings(MEDIA_ROOT=self._media_tmp.name)
        self._media_override.enable()
        self.alice = User.objects.create_user(username="alice", password="StrongTestPassword!1")
        self.bob = User.objects.create_user(username="bob", password="StrongTestPassword!2")
        self.valid_mp4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 64
        self.analysis = VideoAnalysis.objects.create(
            user=self.alice,
            input_video=SimpleUploadedFile("alice.mp4", self.valid_mp4, content_type="video/mp4"),
            output_video=SimpleUploadedFile("alice_out.mp4", self.valid_mp4, content_type="video/mp4"),
            shot_type="smash",
            is_analyzed=True,
            analysis_summary={"status": "complete", "shot_type": "smash"},
        )

    def tearDown(self):
        self._media_override.disable()
        self._media_tmp.cleanup()

    def test_protected_endpoints_require_login(self):
        aid = self.analysis.id
        protected = [
            ("GET", reverse("analyzer:analysis_detail", args=[aid])),
            ("POST", reverse("analyzer:start_analysis", args=[aid])),
            ("GET", reverse("analyzer:analysis_progress", args=[aid])),
            ("POST", reverse("analyzer:stop_analysis", args=[aid])),
            ("GET", reverse("analyzer:download_analysis", args=[aid])),
            ("GET", reverse("analyzer:detect_court", args=[aid])),
            ("GET", reverse("analyzer:analysis_first_frame", args=[aid])),
            ("POST", reverse("analyzer:save_court_calibration", args=[aid])),
        ]
        for method, url in protected:
            resp = self.client.get(url) if method == "GET" else self.client.post(url)
            self.assertEqual(resp.status_code, 302, f"{method} {url} should redirect unauthenticated users")
            self.assertIn("/accounts/login/", resp["Location"])

    def test_idor_blocked_for_other_user(self):
        self.client.force_login(self.bob)
        aid = self.analysis.id
        urls = [
            ("GET", reverse("analyzer:analysis_detail", args=[aid])),
            ("POST", reverse("analyzer:start_analysis", args=[aid])),
            ("GET", reverse("analyzer:analysis_progress", args=[aid])),
            ("POST", reverse("analyzer:stop_analysis", args=[aid])),
            ("GET", reverse("analyzer:download_analysis", args=[aid])),
            ("GET", reverse("analyzer:detect_court", args=[aid])),
            ("GET", reverse("analyzer:analysis_first_frame", args=[aid])),
            ("POST", reverse("analyzer:save_court_calibration", args=[aid])),
        ]
        for method, url in urls:
            resp = self.client.get(url) if method == "GET" else self.client.post(url, data="{}", content_type="application/json")
            self.assertEqual(resp.status_code, 404, f"Bob should get 404 on {method} {url}")

    def test_home_does_not_leak_other_users_analyses(self):
        res_anon = self.client.get(reverse("analyzer:home"))
        self.assertEqual(res_anon.status_code, 200)
        self.assertEqual(len(res_anon.context["recent_analyses"]), 0)

        self.client.force_login(self.bob)
        res_bob = self.client.get(reverse("analyzer:home"))
        self.assertEqual(len(res_bob.context["recent_analyses"]), 0)

        self.client.force_login(self.alice)
        res_alice = self.client.get(reverse("analyzer:home"))
        self.assertEqual(len(res_alice.context["recent_analyses"]), 1)

    def test_csrf_enforced_on_state_changing_endpoints(self):
        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(self.alice)
        aid = self.analysis.id
        for url in [
            reverse("analyzer:start_analysis", args=[aid]),
            reverse("analyzer:stop_analysis", args=[aid]),
            reverse("analyzer:save_court_calibration", args=[aid]),
        ]:
            resp = csrf_client.post(url, data=json.dumps({}), content_type="application/json")
            self.assertEqual(resp.status_code, 403, f"Expected CSRF 403 on {url}")

    def test_upload_validation_blocks_xss_and_fake_videos(self):
        html_file = SimpleUploadedFile("evil.html", b"<script>alert(1)</script>", content_type="text/html")
        form_html = VideoUploadForm(data={"shot_type": "smash", "process_interval": 2}, files={"input_video": html_file})
        self.assertFalse(form_html.is_valid())

        svg_file = SimpleUploadedFile("evil.svg", b"<svg onload=alert(1)></svg>", content_type="image/svg+xml")
        form_svg = VideoUploadForm(data={"shot_type": "smash", "process_interval": 2}, files={"input_video": svg_file})
        self.assertFalse(form_svg.is_valid())

        fake_mp4 = SimpleUploadedFile("playlist.mp4", b"#EXTM3U\nhttp://169.254.169.254/latest", content_type="video/mp4")
        form_fake = VideoUploadForm(data={"shot_type": "smash", "process_interval": 2}, files={"input_video": fake_mp4})
        self.assertFalse(form_fake.is_valid())

        with override_settings(MAX_UPLOAD_SIZE=32):
            big_mp4 = SimpleUploadedFile("big.mp4", self.valid_mp4, content_type="video/mp4")
            form_big = VideoUploadForm(data={"shot_type": "smash", "process_interval": 2}, files={"input_video": big_mp4})
            self.assertFalse(form_big.is_valid())

        good_mp4 = SimpleUploadedFile("good.mp4", self.valid_mp4, content_type="video/mp4")
        form_good = VideoUploadForm(data={"shot_type": "smash", "process_interval": 2}, files={"input_video": good_mp4})
        self.assertTrue(form_good.is_valid(), form_good.errors)

    def test_media_serving_blocks_html_svg_models_and_sets_headers(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "models"))
            with open(os.path.join(tmp, "xss.html"), "wb") as f:
                f.write(b"<script>alert(1)</script>")
            with open(os.path.join(tmp, "vec.svg"), "wb") as f:
                f.write(b"<svg/>")
            with open(os.path.join(tmp, "models", "secret.pt"), "wb") as f:
                f.write(b"weights")
            with open(os.path.join(tmp, "models", "clip.mp4"), "wb") as f:
                f.write(self.valid_mp4)
            with open(os.path.join(tmp, "safe.mp4"), "wb") as f:
                f.write(self.valid_mp4)

            with override_settings(DEBUG=True, MEDIA_ROOT=tmp, MEDIA_URL="/media/"):
                for blocked in ("/media/xss.html", "/media/vec.svg", "/media/models/secret.pt", "/media/models/clip.mp4"):
                    self.assertEqual(self.client.get(blocked).status_code, 404, f"{blocked} should return 404")

                ok_resp = self.client.get("/media/safe.mp4")
                self.assertEqual(ok_resp.status_code, 200)
                self.assertEqual(ok_resp["X-Content-Type-Options"], "nosniff")
                self.assertIn("sandbox", ok_resp["Content-Security-Policy"])
                ok_resp.close()

    def test_download_streams_file_response(self):
        self.client.force_login(self.alice)
        resp = self.client.get(reverse("analyzer:download_analysis", args=[self.analysis.id]))
        self.assertIsInstance(resp, FileResponse)
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp["X-Content-Type-Options"], "nosniff")
        resp.close()

    def test_security_headers_and_template_hardening(self):
        resp = self.client.get(reverse("analyzer:home"))
        self.assertIn("Content-Security-Policy", resp)
        self.assertIn("Permissions-Policy", resp)
        self.assertEqual(resp["X-Frame-Options"], "DENY")

        detail_src = get_template("analyzer/analysis_detail.html").template.source
        signup_src = get_template("registration/signup.html").template.source
        self.assertNotIn("|safe", detail_src)
        self.assertNotIn("|safe", signup_src)
        self.assertNotIn(".html(", detail_src)
        self.assertIn("X-CSRFToken", detail_src)
        self.assertIn("court-world-json", detail_src)

    @mock.patch("analyzer.services.ollama_feedback_service.requests.post")
    def test_llama_server_sends_bearer_api_key(self, mock_post):
        mock_resp = mock.Mock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
        mock_resp.raise_for_status.return_value = None
        mock_post.return_value = mock_resp

        with mock.patch.dict(os.environ, {"LLAMA_API_KEY": "test-secret-key"}):
            _call_llama_server("{}")
        self.assertEqual(mock_post.call_args[1]["headers"]["Authorization"], "Bearer test-secret-key")

        cmd = build_llama_server_command("model.gguf", api_key="test-secret-key")
        self.assertEqual(cmd[cmd.index("--host") + 1], "127.0.0.1")
        self.assertEqual(cmd[cmd.index("--api-key") + 1], "test-secret-key")

    def test_no_technology_fingerprinting_in_user_responses(self):
        # Seed a legacy summary containing an internal pose_backend string to ensure templates/exports hide it
        self.analysis.shot_type = "game_analysis"
        self.analysis.analysis_summary = {
            "status": "complete",
            "shot_type": "game_analysis",
            "pose_backend": "InstantHMR v1.1 + RF-DETR Nano",
            "ai_feedback": "Overall Assessment: Good tempo.\nTactical Adjustments:\n1. Push deeper.\nPractice Drill: Cross-court rally.",
            "ai_feedback_status": "ready",
            "court_world_3d": {"enabled": True, "dominant_zone": "Midcourt Center"},
            "rally_analysis": {
                "stroke_count": 2,
                "rally_duration_s": 2.4,
                "players_detected": 2,
                "stroke_type_counts": {"serve": 1, "clear": 1},
                "strokes": [],
            },
        }
        self.analysis.save()

        self.client.force_login(self.alice)
        urls = [
            reverse("analyzer:home"),
            reverse("analyzer:upload_video"),
            reverse("analyzer:analysis_detail", args=[self.analysis.id]),
            reverse("analyzer:export_report", args=[self.analysis.id]) + "?format=print",
            reverse("analyzer:export_report", args=[self.analysis.id]) + "?format=json",
        ]
        forbidden = (
            "django",
            "qwen",
            "llama-server",
            "mmproj",
            "instanthmr",
            "tracknet",
            "rf-detr",
            "yolo",
            "rallylens",
            "opencv",
            "pytorch",
            "onnx",
            "gemini",
            "ollama",
            "cv technology",
        )
        for url in urls:
            resp = self.client.get(url)
            self.assertEqual(resp.status_code, 200, url)
            body_low = resp.content.decode("utf-8", errors="ignore").lower()
            for token in forbidden:
                self.assertNotIn(token, body_low, f"Leaked '{token}' in {url}")

    def test_signup_preserves_safe_next_and_blocks_open_redirect(self):
        # GET carries next into hidden input and Log In link
        get_resp = self.client.get(reverse("signup") + "?next=/upload/?shot_type=smash")
        self.assertEqual(get_resp.status_code, 200)
        self.assertContains(get_resp, 'name="next" value="/upload/?shot_type=smash"')
        self.assertContains(get_resp, '?next=/upload/%3Fshot_type%3Dsmash')
        self.assertContains(get_resp, '<h1 class="h4 mb-0">Sign Up</h1>')

        # Valid relative next redirects after signup
        safe_resp = self.client.post(
            reverse("signup"),
            {
                "username": "next_safe_user",
                "email": "safe@example.com",
                "password1": "StrongTestPassword!99",
                "password2": "StrongTestPassword!99",
                "next": "/upload/?shot_type=smash",
            },
        )
        self.assertRedirects(safe_resp, "/upload/?shot_type=smash", fetch_redirect_response=False)

        # Logout and test unsafe external next falls back safely to home
        self.client.logout()
        unsafe_resp = self.client.post(
            reverse("signup"),
            {
                "username": "next_unsafe_user",
                "email": "unsafe@example.com",
                "password1": "StrongTestPassword!99",
                "password2": "StrongTestPassword!99",
                "next": "https://evil.example/phish",
            },
        )
        self.assertRedirects(unsafe_resp, reverse("analyzer:home"), fetch_redirect_response=False)

    def test_hourly_upload_limit_enforced_per_user_and_returns_429(self):
        from django.core.cache import cache

        cache.clear()
        self.client.force_login(self.alice)
        with override_settings(MAX_UPLOADS_PER_HOUR=2):
            # setUp already created 1 VideoAnalysis for alice within the last hour
            up_ok = self.client.post(
                reverse("analyzer:upload_video"),
                {
                    "shot_type": "smash",
                    "dominant_hand": "right",
                    "process_interval": 2,
                    "input_video": SimpleUploadedFile("ok2.mp4", self.valid_mp4, content_type="video/mp4"),
                },
            )
            self.assertEqual(up_ok.status_code, 302)
            self.assertEqual(VideoAnalysis.objects.filter(user=self.alice).count(), 2)

            # 3rd upload within the hour is rejected with HTTP 429 and Retry-After
            up_blocked = self.client.post(
                reverse("analyzer:upload_video"),
                {
                    "shot_type": "smash",
                    "dominant_hand": "right",
                    "process_interval": 2,
                    "input_video": SimpleUploadedFile("blocked3.mp4", self.valid_mp4, content_type="video/mp4"),
                },
            )
            self.assertEqual(up_blocked.status_code, 429)
            self.assertIn("Retry-After", up_blocked)
            self.assertContains(up_blocked, "Upload limit reached", status_code=429)
            self.assertEqual(VideoAnalysis.objects.filter(user=self.alice).count(), 2)

            # Another user (bob) has an independent hourly upload quota
            self.client.force_login(self.bob)
            bob_ok = self.client.post(
                reverse("analyzer:upload_video"),
                {
                    "shot_type": "clear",
                    "dominant_hand": "right",
                    "process_interval": 2,
                    "input_video": SimpleUploadedFile("bob1.mp4", self.valid_mp4, content_type="video/mp4"),
                },
            )
            self.assertEqual(bob_ok.status_code, 302)
            self.assertEqual(VideoAnalysis.objects.filter(user=self.bob).count(), 1)

    def test_hourly_analysis_run_limit_enforced_and_returns_429(self):
        from django.core.cache import cache
        from analyzer.models import AnalysisJob

        cache.clear()
        self.client.force_login(self.alice)
        AnalysisJob.objects.create(analysis=self.analysis, status="completed", progress=100)
        AnalysisJob.objects.create(analysis=self.analysis, status="completed", progress=100)

        with override_settings(MAX_ANALYSES_PER_HOUR=2):
            resp = self.client.post(
                reverse("analyzer:start_analysis", args=[self.analysis.id]),
                data=json.dumps({}),
                content_type="application/json",
            )
            self.assertEqual(resp.status_code, 429)
            self.assertIn("Retry-After", resp)
            self.assertIn("Hourly analysis limit reached", resp.json()["message"])

    def test_hourly_signup_limit_enforced_and_admin_configurable_up_to_100(self):
        from django.contrib import admin
        from django.core.cache import cache
        from django.core.exceptions import ValidationError
        from analyzer.models import SiteSecuritySettings

        cache.clear()
        self.assertIn(SiteSecuritySettings, admin.site._registry)

        cfg = SiteSecuritySettings.get_solo()
        self.assertEqual(cfg.max_signups_per_hour, 10)

        # Validation rejects values outside 1..100
        cfg.max_signups_per_hour = 0
        with self.assertRaises(ValidationError):
            cfg.full_clean()
        cfg.max_signups_per_hour = 101
        with self.assertRaises(ValidationError):
            cfg.full_clean()

        # Direct save hard-clamps values above 100 down to 100
        cfg.max_signups_per_hour = 150
        cfg.save()
        cfg.refresh_from_db()
        self.assertEqual(cfg.max_signups_per_hour, 100)

        # Enforce hourly cap (alice + bob from setUp already count as 2 non-staff users)
        cfg.max_signups_per_hour = 3
        cfg.save()

        ok_resp = self.client.post(
            reverse("signup"),
            {
                "username": "cap_user_1",
                "email": "cap1@example.com",
                "password1": "StrongTestPassword!99",
                "password2": "StrongTestPassword!99",
            },
        )
        self.assertEqual(ok_resp.status_code, 302)
        self.assertTrue(User.objects.filter(username="cap_user_1").exists())

        self.client.logout()
        blocked_resp = self.client.post(
            reverse("signup"),
            {
                "username": "cap_user_2",
                "email": "cap2@example.com",
                "password1": "StrongTestPassword!99",
                "password2": "StrongTestPassword!99",
            },
        )
        self.assertEqual(blocked_resp.status_code, 429)
        self.assertIn("Retry-After", blocked_resp)
        self.assertContains(blocked_resp, "Sign-up limit reached", status_code=429)
        self.assertFalse(User.objects.filter(username="cap_user_2").exists())

        # Admin raises limit from 3 -> 4; next signup succeeds
        cfg.max_signups_per_hour = 4
        cfg.save()
        ok_resp_2 = self.client.post(
            reverse("signup"),
            {
                "username": "cap_user_2",
                "email": "cap2@example.com",
                "password1": "StrongTestPassword!99",
                "password2": "StrongTestPassword!99",
            },
        )
        self.assertEqual(ok_resp_2.status_code, 302)
        self.assertTrue(User.objects.filter(username="cap_user_2").exists())

    def test_admin_login_is_rate_limited(self):
        from django.core.cache import cache

        cache.clear()
        for _ in range(10):
            resp = self.client.post(
                "/admin/login/",
                {"username": "admin", "password": "wrong-password"},
            )
            self.assertNotEqual(resp.status_code, 429)
        blocked = self.client.post(
            "/admin/login/",
            {"username": "admin", "password": "wrong-password"},
        )
        self.assertEqual(blocked.status_code, 429)

    @mock.patch("analyzer.forms._probe_video_metadata")
    def test_upload_rejects_excessive_duration_and_resolution(self, mock_probe):
        # Too long (600s > 180s default)
        mock_probe.return_value = {"duration": 600.0, "width": 1920, "height": 1080}
        long_form = VideoUploadForm(
            data={"shot_type": "smash", "process_interval": 2},
            files={"input_video": SimpleUploadedFile("long.mp4", self.valid_mp4, content_type="video/mp4")},
        )
        self.assertFalse(long_form.is_valid())
        self.assertIn("too long", str(long_form.errors["input_video"]).lower())

        # Too high resolution (8K > 3840 default)
        mock_probe.return_value = {"duration": 20.0, "width": 7680, "height": 4320}
        huge_form = VideoUploadForm(
            data={"shot_type": "smash", "process_interval": 2},
            files={"input_video": SimpleUploadedFile("huge.mp4", self.valid_mp4, content_type="video/mp4")},
        )
        self.assertFalse(huge_form.is_valid())
        self.assertIn("resolution", str(huge_form.errors["input_video"]).lower())

        # Valid duration & resolution passes
        mock_probe.return_value = {"duration": 30.0, "width": 1920, "height": 1080}
        ok_form = VideoUploadForm(
            data={"shot_type": "smash", "process_interval": 2},
            files={"input_video": SimpleUploadedFile("ok.mp4", self.valid_mp4, content_type="video/mp4")},
        )
        self.assertTrue(ok_form.is_valid(), ok_form.errors)

    def test_database_cache_config_enabled_via_env(self):
        from badminton.settings import _build_cache_config

        db_cache = _build_cache_config({"DJANGO_USE_DB_CACHE": "True"})
        self.assertEqual(db_cache["default"]["BACKEND"], "django.core.cache.backends.db.DatabaseCache")
        self.assertEqual(db_cache["default"]["LOCATION"], "django_rate_limit_cache")

        mem_cache = _build_cache_config({})
        self.assertEqual(mem_cache["default"]["BACKEND"], "django.core.cache.backends.locmem.LocMemCache")
