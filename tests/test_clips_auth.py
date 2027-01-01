"""Focused tests for the clips endpoint's Bearer token verification."""

import os
import secrets
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials

from src.web_server import WebServer


class ClipsAuthTests(unittest.TestCase):
    def setUp(self):
        # Token verification does not need a running camera or inference engine.
        self.server = WebServer.__new__(WebServer)
        self.server._clips_auth_warned = False

    @staticmethod
    def credentials(token):
        return HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)

    def test_matching_token_uses_timing_safe_comparison(self):
        token = "synthetic-token-for-test"
        with patch.dict(os.environ, {"TELESCOPE_CLIPS_TOKEN": token}):
            with patch("secrets.compare_digest", wraps=secrets.compare_digest) as compare:
                self.assertTrue(self.server._verify_clips_token(self.credentials(token)))
                compare.assert_called_once_with(token.encode("utf-8"), token.encode("utf-8"))

    def test_rejects_missing_empty_and_mismatched_tokens(self):
        token = "synthetic-token-for-test"
        with patch.dict(os.environ, {"TELESCOPE_CLIPS_TOKEN": token}):
            for credential in (None, self.credentials(""), self.credentials(token + "x"),
                               self.credentials("not-a-match"), self.credentials("caf\u00e9")):
                with self.subTest(credential=credential):
                    with self.assertRaises(HTTPException) as error:
                        self.server._verify_clips_token(credential)
                    self.assertEqual(error.exception.status_code, 401)
                    self.assertEqual(error.exception.headers, {"WWW-Authenticate": "Bearer"})
                    self.assertNotIn(token, error.exception.detail)

    def test_non_ascii_configured_token(self):
        token = "synthetic-caf\u00e9"
        with patch.dict(os.environ, {"TELESCOPE_CLIPS_TOKEN": token}):
            self.assertTrue(self.server._verify_clips_token(self.credentials(token)))
            with self.assertRaises(HTTPException) as error:
                self.server._verify_clips_token(self.credentials("synthetic-cafe"))
            self.assertEqual(error.exception.status_code, 401)

    def test_unconfigured_token_keeps_legacy_access(self):
        with patch.dict(os.environ, {"TELESCOPE_CLIPS_TOKEN": ""}):
            with self.assertLogs("src.web_server", level="WARNING") as captured:
                self.assertTrue(self.server._verify_clips_token(None))
                self.assertTrue(self.server._verify_clips_token(None))
            self.assertEqual(len(captured.output), 1)
