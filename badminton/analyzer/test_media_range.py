"""Unit tests for HTTP Range (206 Partial Content) media serving."""

import os
import tempfile
from django.test import Client, SimpleTestCase, override_settings


class MediaRangeServingTests(SimpleTestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.sample_bytes = bytes(range(256))
        self.file_path = os.path.join(self.tmp_dir.name, "test_clip.mp4")
        with open(self.file_path, "wb") as f:
            f.write(self.sample_bytes)
        self.client = Client()

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_full_get_advertises_accept_ranges(self):
        with override_settings(DEBUG=True, MEDIA_ROOT=self.tmp_dir.name, MEDIA_URL="/media/"):
            resp = self.client.get("/media/test_clip.mp4")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp["Accept-Ranges"], "bytes")
        self.assertEqual(resp["Content-Length"], "256")
        body = b"".join(resp.streaming_content) if getattr(resp, "streaming", False) else resp.content
        self.assertEqual(body, self.sample_bytes)

    def test_partial_range_request_returns_206(self):
        with override_settings(DEBUG=True, MEDIA_ROOT=self.tmp_dir.name, MEDIA_URL="/media/"):
            resp = self.client.get("/media/test_clip.mp4", HTTP_RANGE="bytes=0-99")
        self.assertEqual(resp.status_code, 206)
        self.assertEqual(resp["Accept-Ranges"], "bytes")
        self.assertEqual(resp["Content-Range"], "bytes 0-99/256")
        self.assertEqual(resp["Content-Length"], "100")
        body = b"".join(resp.streaming_content)
        self.assertEqual(body, self.sample_bytes[:100])

    def test_open_ended_range_request(self):
        with override_settings(DEBUG=True, MEDIA_ROOT=self.tmp_dir.name, MEDIA_URL="/media/"):
            resp = self.client.get("/media/test_clip.mp4", HTTP_RANGE="bytes=200-")
        self.assertEqual(resp.status_code, 206)
        self.assertEqual(resp["Content-Range"], "bytes 200-255/256")
        self.assertEqual(resp["Content-Length"], "56")
        body = b"".join(resp.streaming_content)
        self.assertEqual(body, self.sample_bytes[200:])

    def test_out_of_bounds_range_returns_416(self):
        with override_settings(DEBUG=True, MEDIA_ROOT=self.tmp_dir.name, MEDIA_URL="/media/"):
            resp = self.client.get("/media/test_clip.mp4", HTTP_RANGE="bytes=999-1024")
        self.assertEqual(resp.status_code, 416)
        self.assertEqual(resp["Content-Range"], "bytes */256")

    def test_directory_traversal_returns_404(self):
        with override_settings(DEBUG=True, MEDIA_ROOT=self.tmp_dir.name, MEDIA_URL="/media/"):
            resp = self.client.get("/media/../settings.py")
        self.assertEqual(resp.status_code, 404)
