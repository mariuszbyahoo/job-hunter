"""Offline unit tests for CredentialVault and zero-LLM-leakage fill_credential."""

from __future__ import annotations

import os
import stat
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.browser.form_executor import FormExecutor
from src.browser.form_planner import FormPlanner
from src.models import CandidateContext, ControlMetadata, Opportunity
from src.schemas import FormAction, OpportunityEvaluation
from src.vault import CredentialVault, VaultError, normalize_domain


class _FakeLocator:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    @property
    def first(self) -> _FakeLocator:
        return self

    def count(self) -> int:
        return 1

    def fill(self, value: str) -> None:
        self.calls.append(("fill", value))


class _FakePage:
    def __init__(self, url: str, locators: dict[str, _FakeLocator]) -> None:
        self.url = url
        self._locators = locators

    def locator(self, selector: str) -> _FakeLocator:
        return self._locators[selector]


class TestCredentialVaultAndFillCredential(unittest.TestCase):
    def test_vault_roundtrip_normalization_errors_and_zero_llm_leakage(self) -> None:
        secret_pw = "SuperSecret!VaultPass#99"
        secret_user = "alice.vault@example.com"

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            key_path = root / "nested" / "vault.key"
            vault_path = root / "nested" / "credentials.enc"
            vault = CredentialVault(key_path=key_path, vault_path=vault_path)

            with self.subTest(case="boundary_missing_vault"):
                self.assertFalse(vault.has_credential("https://www.Example.com/login"))
                self.assertIsNone(vault.get_credential("example.com"))
                self.assertEqual(vault.list_domains(), [])

            with self.subTest(case="happy_path_encrypt_decrypt_and_permissions"):
                stored = vault.set_credential(
                    "https://www.Example.COM/careers/apply?step=1",
                    secret_user,
                    secret_pw,
                    notes="ATS account",
                )
                self.assertEqual(stored.domain, "example.com")
                self.assertNotIn(secret_pw, repr(stored))
                mode = stat.S_IMODE(os.stat(key_path).st_mode)
                self.assertEqual(mode, 0o600)
                self.assertTrue(vault.has_credential("https://example.com/login"))
                self.assertEqual(vault.list_domains(), ["example.com"])

                loaded = vault.get_credential("example.com")
                self.assertIsNotNone(loaded)
                assert loaded is not None
                self.assertEqual(loaded.username, secret_user)
                self.assertEqual(loaded.password, secret_pw)
                self.assertNotIn(secret_pw, vault_path.read_text(encoding="utf-8"))

            with self.subTest(case="domain_normalization_cases"):
                for raw, expected in (
                    ("https://www.LinkedIn.com/jobs/123", "linkedin.com"),
                    ("http://sub.example.org:8080/path", "sub.example.org"),
                    ("WWW.WORKDAY.COM", "workday.com"),
                    ("", ""),
                ):
                    self.assertEqual(normalize_domain(raw), expected)

            with self.subTest(case="invalid_empty_domain_raises"):
                with self.assertRaises(VaultError):
                    vault.set_credential("", secret_user, secret_pw)

            with self.subTest(case="security_tampered_ciphertext_and_missing_key"):
                tampered = CredentialVault(key_path=key_path, vault_path=root / "tampered.enc")
                (root / "tampered.enc").write_text("not-valid-fernet-token", encoding="utf-8")
                with self.assertRaises(VaultError) as ctx_err:
                    tampered.get_credential("example.com")
                self.assertNotIn(secret_pw, str(ctx_err.exception))

                missing_key_vault = CredentialVault(
                    key_path=root / "missing.key",
                    vault_path=vault_path,
                )
                with self.assertRaises(VaultError):
                    missing_key_vault.get_credential("example.com")

            with self.subTest(case="zero_llm_leakage_in_planner_prompt"):
                ctrl_user = ControlMetadata(
                    field_id="f_user",
                    frame_idx=0,
                    frame_url="https://example.com/login",
                    tag="input",
                    role="",
                    control_type="text",
                    name="email",
                    element_id="email",
                    label="Email",
                    placeholder="",
                    required=True,
                    current_value="",
                )
                prompt = FormPlanner._build_prompt(
                    controls=[ctrl_user],
                    candidate_context=CandidateContext(profile=None, resume_text="Python dev"),
                    opportunity=Opportunity(
                        id="o1",
                        title="Backend",
                        organization="Example",
                        apply_url="https://example.com/login",
                        opportunity_description="Python",
                    ),
                    evaluation=OpportunityEvaluation(
                        fit_score=90,
                        opportunity_type="software_engineer",
                        should_apply=True,
                        summary="Good",
                    ),
                    previous_steps=(),
                    vault_has_credentials_for_domain=True,
                )
                self.assertIn("vault_has_credentials_for_domain: true", prompt)
                self.assertIn("fill_credential", prompt)
                self.assertNotIn(secret_pw, prompt)
                self.assertNotIn(secret_user, prompt)

            with self.subTest(case="executor_fill_credential_and_log_guardrail"):
                user_loc = _FakeLocator()
                pw_loc = _FakeLocator()
                ctrl_pw = ControlMetadata(
                    field_id="f_pw",
                    frame_idx=0,
                    frame_url="https://example.com/login",
                    tag="input",
                    role="",
                    control_type="password",
                    name="password",
                    element_id="password",
                    label="Password",
                    placeholder="",
                    required=True,
                    current_value="",
                )
                page = _FakePage(
                    "https://www.example.com/login",
                    {
                        '[data-ai-field-id="f_user"]': user_loc,
                        '[data-ai-field-id="f_pw"]': pw_loc,
                    },
                )
                executor = FormExecutor(action_wait_ms=0, vault=vault)
                with self.assertLogs("src.browser.form_executor", level="INFO") as log_ctx:
                    result = executor.execute(
                        page=page,  # type: ignore[arg-type]
                        frame_map={0: page},  # type: ignore[dict-item]
                        controls=[ctrl_user, ctrl_pw],
                        cv_pdf_path=None,
                        actions=[
                            FormAction(
                                field_id="f_user",
                                action="fill_credential",
                                value="username",
                                reasoning="Fill vault username",
                            ),
                            FormAction(
                                field_id="f_pw",
                                action="fill_credential",
                                value="password",
                                reasoning="Fill vault password",
                            ),
                            FormAction(
                                field_id="f_pw",
                                action="fill_credential",
                                value="invalid_kind",
                                reasoning="Invalid kind must be skipped",
                            ),
                        ],
                    )
                self.assertEqual(user_loc.calls, [("fill", secret_user)])
                self.assertEqual(pw_loc.calls, [("fill", secret_pw)])
                self.assertEqual(
                    result.executed_actions,
                    (
                        "fill_credential(f_user, kind=username)",
                        "fill_credential(f_pw, kind=password)",
                    ),
                )
                self.assertEqual(result.filled_fields_delta, 2)
                joined_logs = "\n".join(log_ctx.output)
                self.assertNotIn(secret_pw, joined_logs)
                self.assertNotIn(secret_user, joined_logs)


if __name__ == "__main__":
    unittest.main()
