"""Unit tests for the `apps-backend` HTTP server (`server.py`).

Spins up an ephemeral localhost `ThreadingHTTPServer` bound to port 0 and
verifies public health/favicon routes, query-parameter validation, Cloud Run
fail-closed authentication, and Bearer token enforcement without external
network calls.
"""

import http.server
import json
import os
import threading
import unittest
import urllib.error
import urllib.request

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import server


class AppsBackendServerTests(unittest.TestCase):
    """Integration-style HTTP tests against `StudioHandler` on an ephemeral port."""

    @classmethod
    def setUpClass(cls):
        """Start a shared `ThreadingHTTPServer` and `JobManager` for the test class."""
        server.JOB_MANAGER = server.JobManager(max_workers=2)
        cls.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), server.StudioHandler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        """Shut down the test HTTP server and release worker pool resources."""
        cls.httpd.shutdown()
        cls.httpd.server_close()
        if server.JOB_MANAGER:
            server.JOB_MANAGER.shutdown()
            server.JOB_MANAGER = None

    def _req(self, path: str, headers=None):
        """Issue a GET request against the local test server and return `(status, body)`."""
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, resp.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8", errors="ignore")

    def test_health_endpoint_returns_ok(self):
        """Verify `/api/health` returns HTTP 200 with expected service metadata."""
        status, body = self._req("/api/health")
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["service"], "apps-backend")
        self.assertEqual(data["version"], "71.3.9")

    def test_favicon_returns_204(self):
        """Verify `/favicon.ico` returns HTTP 204 without requiring auth."""
        status, _ = self._req("/favicon.ico")
        self.assertEqual(status, 204)

    def test_calibration_mat_rejects_non_numeric_params(self):
        """Verify `/api/vision/calibration-mat` rejects malformed numeric query values with 400."""
        status, body = self._req("/api/vision/calibration-mat?width_mm=bad")
        self.assertEqual(status, 400)
        self.assertIn("Invalid numeric", body)

    def test_auth_fails_closed_on_cloud_run_when_unconfigured(self):
        """Verify protected routes return 503 on Cloud Run when auth secrets are unset."""
        old_env = {k: os.environ.get(k) for k in ("K_SERVICE", "GSS_AUTH_PASS", "GSS_API_TOKEN", "GSS_ALLOW_UNAUTHENTICATED")}
        try:
            os.environ["K_SERVICE"] = "apps-backend"
            os.environ.pop("GSS_AUTH_PASS", None)
            os.environ.pop("GSS_API_TOKEN", None)
            os.environ.pop("GSS_ALLOW_UNAUTHENTICATED", None)
            status, _ = self._req("/api/jobs/nonexistent")
            self.assertEqual(status, 503)
        finally:
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_bearer_token_auth_enforcement(self):
        """Verify Bearer auth rejects missing/wrong tokens with 401 and admits valid tokens."""
        old_token = os.environ.get("GSS_API_TOKEN")
        old_pass = os.environ.get("GSS_AUTH_PASS")
        try:
            os.environ["GSS_API_TOKEN"] = "test-secret-token"
            os.environ.pop("GSS_AUTH_PASS", None)

            status_unauth, _ = self._req("/api/jobs/missing-id")
            self.assertEqual(status_unauth, 401)

            status_wrong, _ = self._req("/api/jobs/missing-id", headers={"Authorization": "Bearer wrong"})
            self.assertEqual(status_wrong, 401)

            status_ok, _ = self._req("/api/jobs/missing-id", headers={"Authorization": "Bearer test-secret-token"})
            self.assertEqual(status_ok, 404)
        finally:
            if old_token is None:
                os.environ.pop("GSS_API_TOKEN", None)
            else:
                os.environ["GSS_API_TOKEN"] = old_token
            if old_pass is None:
                os.environ.pop("GSS_AUTH_PASS", None)
            else:
                os.environ["GSS_AUTH_PASS"] = old_pass


if __name__ == "__main__":
    unittest.main()
