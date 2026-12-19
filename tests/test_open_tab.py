"""Offline unit tests for learning form hints from an open Chrome tab."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import tests.sdlc_core  # noqa: F401  (must run before the sdlc_rag_mcp imports)
from job_hunter.open_tab import learn_from_open_tab


class TestLearnFromOpenTab(unittest.TestCase):
    def test_learn_from_open_tab_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            playbook_path = root / ".cache" / "domain_playbooks.json"

            with self.subTest(case="happy_path_learn_from_open_tab_excludes_passwords"):
                secret_pw = "DoNotReadThisPassword!99"
                fake_snapshot = {
                    "has_password": True,
                    "controls": [
                        {"tag": "input", "type": "email", "label": "Work Email", "required": True},
                        {"tag": "input", "type": "password", "label": "Password", "required": True},
                    ],
                }
                fake_page = SimpleNamespace(
                    url="https://jobs.lever.co/acme/apply?token=secret_tok",
                    title=lambda: "Acme Login for alice@example.com",
                    evaluate=lambda _js: fake_snapshot,
                )
                browser_closed = {"value": False}
                fake_ctx = SimpleNamespace(pages=[fake_page])
                fake_browser = SimpleNamespace(
                    contexts=[fake_ctx],
                    close=lambda: browser_closed.__setitem__("value", True),
                )

                class _FakePWCM:
                    def __enter__(self):
                        return SimpleNamespace(
                            chromium=SimpleNamespace(connect_over_cdp=lambda _url: fake_browser)
                        )

                    def __exit__(self, *_a):
                        return False

                learned = learn_from_open_tab(
                    cdp_url="http://127.0.0.1:9222",
                    domain="jobs.lever.co",
                    playbook_path=playbook_path,
                    sync_playwright_fn=lambda: _FakePWCM(),
                )
                self.assertEqual(learned["domain"], "jobs.lever.co")
                self.assertTrue(learned["requires_login"])
                self.assertEqual(learned["controls_count"], 2)
                self.assertFalse(browser_closed["value"])
                serialized = json.dumps(learned)
                self.assertNotIn(secret_pw, serialized)
                self.assertNotIn("alice@example.com", serialized)

            with self.subTest(case="two_step_auth_signin_detection"):
                auth_cases = [
                    ("url_auth", "https://secure.indeed.com/auth?hl=en", "Accounts", True),
                    ("url_signin", "https://example.com/signin", "Portal", True),
                    ("url_login", "https://example.com/login", "Portal", True),
                    ("title_sign_in", "https://example.com/step1", "Sign In | Indeed Accounts", True),
                    ("normal_job_page", "https://example.com/jobs/123", "Senior Python Dev", False),
                ]
                for label, url, title, expected_login in auth_cases:
                    with self.subTest(auth_case=label):
                        pb_file = root / f"pb_{label}.json"
                        fake_page = SimpleNamespace(
                            url=url,
                            title=lambda t=title: t,
                            evaluate=lambda _js: {
                                "has_password": False,
                                "controls": [{"tag": "input", "type": "email", "label": "Email", "required": True}],
                            },
                        )
                        fake_browser = SimpleNamespace(contexts=[SimpleNamespace(pages=[fake_page])])

                        class _PWCMAuth:
                            def __enter__(self):
                                return SimpleNamespace(
                                    chromium=SimpleNamespace(connect_over_cdp=lambda _u: fake_browser)
                                )

                            def __exit__(self, *_a):
                                return False

                        res = learn_from_open_tab(
                            cdp_url="http://127.0.0.1:9222",
                            domain="example.com",
                            playbook_path=pb_file,
                            sync_playwright_fn=lambda: _PWCMAuth(),
                        )
                        self.assertEqual(res["requires_login"], expected_login, label)

            with self.subTest(case="runs_in_worker_thread_when_asyncio_loop_active"):
                import asyncio
                import threading

                caller_thread = threading.get_ident()
                pw_thread = {"id": None}

                class _PWCMThread:
                    def __enter__(self):
                        pw_thread["id"] = threading.get_ident()
                        fake_page = SimpleNamespace(
                            url="https://example.com/jobs/1",
                            title=lambda: "Job",
                            evaluate=lambda _js: {"has_password": False, "controls": []},
                        )
                        return SimpleNamespace(
                            chromium=SimpleNamespace(
                                connect_over_cdp=lambda _u: SimpleNamespace(
                                    contexts=[SimpleNamespace(pages=[fake_page])]
                                )
                            )
                        )

                    def __exit__(self, *_a):
                        return False

                async def _invoke_in_loop():
                    return learn_from_open_tab(
                        cdp_url="http://127.0.0.1:9222",
                        domain="example.com",
                        playbook_path=root / "pb_thread.json",
                        sync_playwright_fn=lambda: _PWCMThread(),
                    )

                thread_res = asyncio.run(_invoke_in_loop())
                self.assertEqual(thread_res["domain"], "example.com")
                self.assertIsNotNone(pw_thread["id"])
                self.assertNotEqual(pw_thread["id"], caller_thread)


if __name__ == "__main__":
    unittest.main()
