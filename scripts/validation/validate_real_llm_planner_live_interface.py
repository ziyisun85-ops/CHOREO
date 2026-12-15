"""Validate the real LLM planner live-call boundary without external APIs.

The test injects a fake Anthropic-like client so no network request is made.
It verifies that the production planner is API-key-gated, calls the client with
the CHOREO skill-planning prompt, parses JSON, and returns a schema-valid plan.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from task_plan.plan_schema import assert_valid
from task_plan.planner_interface import PlannerError
from task_plan.planner import RealLLMPlanner


DEFAULT_FAKE_RESPONSE_TEXT = """
```json
{
  "schema_version": 1,
  "task_text": "walk forward and wave right hand",
  "planner_type": "real_llm",
  "skills": [
    {
      "intent": "walk forward",
      "canonical_skill": "walk_forward",
      "params": {"distance": "short"},
      "constraints": {
        "start_state": "stand_ready",
        "end_state": "stand_ready_or_moving"
      },
      "fallback": {
        "on_missing": "invoke_motion_source_selector",
        "on_failure": "recover_to_stand"
      }
    },
    {
      "intent": "wave right hand",
      "canonical_skill": "diffusion_mdm_wave_right_hand",
      "params": {"side": "right"},
      "constraints": {
        "start_state": "stand_ready",
        "end_state": "stand_ready"
      },
      "fallback": {
        "on_missing": "invoke_motion_source_selector",
        "on_failure": "recover_to_stand"
      }
    }
  ],
  "warnings": []
}
```
"""


class _TextBlock:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeResponse:
    def __init__(self, text: str, stop_reason: str = "end_turn") -> None:
        self.content = [_TextBlock(text)]
        self.stop_reason = stop_reason


class _FakeMessages:
    def __init__(self, response_text: str = DEFAULT_FAKE_RESPONSE_TEXT) -> None:
        self.calls = []
        self.response_text = response_text

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return _FakeResponse(self.response_text)


class _FakeClient:
    def __init__(self, response_text: str = DEFAULT_FAKE_RESPONSE_TEXT) -> None:
        self.messages = _FakeMessages(response_text)


class _BudgetRetryMessages:
    def __init__(self) -> None:
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) < 4:
            return _FakeResponse("", stop_reason="max_tokens")
        return _FakeResponse(DEFAULT_FAKE_RESPONSE_TEXT)


class _BudgetRetryClient:
    def __init__(self) -> None:
        self.messages = _BudgetRetryMessages()


def main() -> None:
    env_name = "CHOREO_TEST_ANTHROPIC_API_KEY"
    os.environ.pop(env_name, None)
    os.environ.pop("CHOREO_LLM_API_URL", None)
    os.environ.pop("CHOREO_LLM_API_VERSION", None)

    with tempfile.TemporaryDirectory() as tmp:
        try:
            RealLLMPlanner(
                model="test-model",
                api_key_env=env_name,
                dry_run=False,
                client=_FakeClient(),
                repo_root=Path(tmp),
            ).plan_structured("walk forward")
        except PlannerError as exc:
            assert "missing API key" in str(exc), str(exc)
        else:
            raise AssertionError("missing API key did not block live real_llm planner")

    direct_key_client = _FakeClient()
    direct_key_plan = RealLLMPlanner(
        model="test-model",
        api_key="direct-test-key",
        api_key_env=env_name,
        dry_run=False,
        client=direct_key_client,
        repo_root=REPO_ROOT,
    ).plan_structured("walk forward and wave right hand")
    assert_valid(direct_key_plan.to_dict())
    assert direct_key_client.messages.calls, "direct API key did not reach live client path"

    os.environ[env_name] = "environment-test-key"
    env_key_client = _FakeClient()
    RealLLMPlanner(
        model="test-model",
        api_key_env=env_name,
        dry_run=False,
        client=env_key_client,
        repo_root=REPO_ROOT,
    ).plan_structured("walk forward")
    assert env_key_client.messages.calls, "environment API key did not reach live client path"
    os.environ.pop(env_name, None)

    variant_plan = RealLLMPlanner(
        model="test-model",
        api_key="direct-test-key",
        api_key_env=env_name,
        dry_run=False,
        client=_FakeClient(
            """
            {
              "schema_version": 1,
              "task_text": "walk forward",
              "planner_type": "Skill",
              "skills": [
                {
                  "intent": "walk forward",
                  "canonical_skill": "walk_forward",
                  "params": null,
                  "constraints": ["stand_ready", "short_distance"],
                  "fallback": {}
                }
              ],
              "warnings": []
            }
            """
        ),
        repo_root=REPO_ROOT,
    ).plan_structured("walk forward")
    variant_raw = variant_plan.to_dict()
    assert_valid(variant_raw)
    assert variant_raw["planner_type"] == "real_llm"
    assert variant_raw["skills"][0]["params"] == {}
    assert variant_raw["skills"][0]["constraints"] == {
        "items": ["stand_ready", "short_distance"]
    }
    assert variant_raw["skills"][0]["fallback"] == {
        "on_missing": "invoke_motion_source_selector",
    }

    fallback_cases = [
        ("missing_fallback", None, "invoke_motion_source_selector", True),
        ("empty_on_missing", {"on_missing": ""}, "invoke_motion_source_selector", True),
        ("fail_on_missing", {"on_missing": "fail"}, "fail", True),
        (
            "selector_on_missing",
            {"on_missing": "invoke_motion_source_selector"},
            "invoke_motion_source_selector",
            True,
        ),
        ("invalid_on_missing", {"on_missing": "retry_later"}, "retry_later", False),
    ]
    for case_name, fallback, expected_on_missing, should_pass in fallback_cases:
        step = {
            "intent": case_name,
            "canonical_skill": "walk_forward",
            "params": {},
            "constraints": {},
        }
        if fallback is not None:
            step["fallback"] = fallback
        response_text = {
            "schema_version": 1,
            "task_text": case_name,
            "planner_type": "real_llm",
            "skills": [step],
            "warnings": [],
        }
        planner = RealLLMPlanner(
            model="test-model",
            api_key="direct-test-key",
            api_key_env=env_name,
            dry_run=False,
            client=_FakeClient(__import__("json").dumps(response_text)),
            repo_root=REPO_ROOT,
        )
        if should_pass:
            raw_case = planner.plan_structured(case_name).to_dict()
            assert_valid(raw_case)
            assert (
                raw_case["skills"][0]["fallback"]["on_missing"] == expected_on_missing
            ), case_name
        else:
            try:
                planner.plan_structured(case_name)
            except PlannerError as exc:
                assert "fallback.on_missing" in str(exc), str(exc)
                assert expected_on_missing in str(exc), str(exc)
            else:
                raise AssertionError(f"{case_name} unexpectedly passed")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        (tmp_root / "configs").mkdir()
        (tmp_root / "configs" / "skills.yaml").write_bytes(
            (REPO_ROOT / "configs" / "skills.yaml").read_bytes()
        )
        (tmp_root / "configs" / "local_llm_credentials.py").write_text(
            "\n".join(
                [
                    'ANTHROPIC_API_KEY = "local-code-key"',
                    'CHOREO_LLM_API_URL = "https://local.example/v1/messages"',
                    'CHOREO_LLM_API_VERSION = "2025-02-03"',
                    'CHOREO_LLM_MODEL = "local-code-model"',
                ]
            ),
            encoding="utf-8",
        )
        local_client = _FakeClient()
        local_planner = RealLLMPlanner(
            api_key_env=env_name,
            dry_run=False,
            client=local_client,
            repo_root=tmp_root,
        )
        assert local_planner.local_api_key == "local-code-key"
        assert local_planner.api_url == "https://local.example/v1/messages"
        assert local_planner.api_version == "2025-02-03"
        assert local_planner.model == "local-code-model"
        local_plan = local_planner.plan_structured("walk forward and wave right hand")
        assert_valid(local_plan.to_dict())
    assert local_client.messages.calls, "local code API key did not reach live path"

    retry_client = _BudgetRetryClient()
    retry_plan = RealLLMPlanner(
        model="test-model",
        api_key="direct-test-key",
        dry_run=False,
        client=retry_client,
        repo_root=REPO_ROOT,
    ).plan_structured("walk forward and wave right hand")
    assert_valid(retry_plan.to_dict())
    assert [call["max_tokens"] for call in retry_client.messages.calls] == [
        1024,
        2048,
        4096,
        8192,
    ]

    os.environ["CHOREO_LLM_API_URL"] = "https://provider.example/v1/messages"
    os.environ["CHOREO_LLM_API_VERSION"] = "2024-01-01"
    env_configured = RealLLMPlanner(
        model="test-model",
        api_key="direct-test-key",
        api_key_env=env_name,
        dry_run=False,
        client=_FakeClient(),
        repo_root=REPO_ROOT,
    )
    assert env_configured.api_url == "https://provider.example/v1/messages"
    assert env_configured.api_version == "2024-01-01"

    custom_url = "https://custom-provider.example/anthropic/v1/messages"
    custom_client = RealLLMPlanner(
        model="test-model",
        api_key="direct-test-key",
        dry_run=False,
        repo_root=REPO_ROOT,
        api_url=custom_url,
    )._make_client("direct-test-key")
    assert custom_client.messages.api_url == custom_url

    deepseek_anthropic_client = RealLLMPlanner(
        model="test-model",
        api_key="direct-test-key",
        dry_run=False,
        repo_root=REPO_ROOT,
        api_url="https://api.deepseek.com/anthropic",
    )._make_client("direct-test-key")
    assert (
        deepseek_anthropic_client.messages.api_url
        == "https://api.deepseek.com/anthropic/v1/messages"
    )

    openai_compatible_client = RealLLMPlanner(
        model="test-model",
        api_key="direct-test-key",
        dry_run=False,
        repo_root=REPO_ROOT,
        api_url="https://api.deepseek.com",
    )._make_client("direct-test-key")
    assert (
        openai_compatible_client.messages.api_url
        == "https://api.deepseek.com/chat/completions"
    )
    assert (
        RealLLMPlanner._extract_response_text(
            {"choices": [{"message": {"content": '{"skills": []}'}}]}
        )
        == '{"skills": []}'
    )

    help_output = subprocess.check_output(
        [sys.executable, str(REPO_ROOT / "scripts" / "plan_choreo_task.py"), "--help"],
        cwd=str(REPO_ROOT),
        text=True,
    )
    assert "--llm-api-url" in help_output, help_output
    assert "--llm-api-version" in help_output, help_output

    os.environ[env_name] = "test-key"
    fake_client = _FakeClient()
    planner = RealLLMPlanner(
        model="test-model",
        api_key="test-key",
        api_key_env=env_name,
        dry_run=False,
        client=fake_client,
        repo_root=REPO_ROOT,
    )
    plan = planner.plan_structured("walk forward and wave right hand")
    raw = plan.to_dict()
    assert_valid(raw)
    assert raw["planner_type"] == "real_llm", raw
    assert [step["canonical_skill"] for step in raw["skills"]] == [
        "walk_forward",
        "diffusion_mdm_wave_right_hand",
    ]
    assert fake_client.messages.calls, "fake client was not called"
    call = fake_client.messages.calls[0]
    assert call["model"] == "test-model", call
    assert "walk forward and wave right hand" in call["messages"][0]["content"], call
    assert "walk_forward" in call["messages"][0]["content"], call

    deepseek_controls_client = _FakeClient()
    RealLLMPlanner(
        model="test-model",
        api_key="test-key",
        dry_run=False,
        client=deepseek_controls_client,
        repo_root=REPO_ROOT,
        api_url="https://api.deepseek.com",
    ).plan_structured("walk forward and wave right hand")
    deepseek_call = deepseek_controls_client.messages.calls[0]
    assert deepseek_call["thinking"] == {"type": "disabled"}
    assert deepseek_call["response_format"] == {"type": "json_object"}

    os.environ.pop(env_name, None)
    os.environ.pop("CHOREO_LLM_API_URL", None)
    os.environ.pop("CHOREO_LLM_API_VERSION", None)
    print("Real LLM planner live interface validation passed.")


if __name__ == "__main__":
    main()
