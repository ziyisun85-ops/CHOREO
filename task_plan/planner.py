"""Real LLM task planner boundary for CHOREO.

The default mode is still dry-run and makes no external calls. When explicitly
constructed with ``dry_run=False`` this class is API-key-gated, calls an
Anthropic-compatible messages client, and validates the returned JSON before it
can reach retrieval or runtime.
"""
from __future__ import annotations

import json
import copy
import os
from collections import OrderedDict
from pathlib import Path
import re
from typing import Any, Dict, List, Optional
import urllib.error
import urllib.parse
import urllib.request

from task_plan.plan_schema import assert_valid
from task_plan.plan_schema import ON_MISSING
from task_plan.planner_interface import (
    LLMTaskPlan,
    LLMSkillStep,
    PlannerError,
)


DEFAULT_MODEL = "deepseek-v4-flash"
DEFAULT_API_KEY = ""  # Local key is loaded from ignored configs/local_llm_credentials.py.
DEFAULT_API_URL = "https://api.deepseek.com/anthropic"
DEFAULT_API_VERSION = "2023-06-01"
API_URL_ENV = "CHOREO_LLM_API_URL"
API_VERSION_ENV = "CHOREO_LLM_API_VERSION"
MODEL_ENV = "CHOREO_LLM_MODEL"
LOCAL_CREDENTIALS_PATH = Path("configs") / "local_llm_credentials.py"


def _anthropic_messages_url(api_url: str) -> str:
    cleaned = str(api_url or "").strip().rstrip("/")
    if not cleaned or cleaned.endswith("/messages"):
        return cleaned
    if cleaned.endswith("/v1"):
        return f"{cleaned}/messages"
    return f"{cleaned}/v1/messages"


class _RawAnthropicMessages:
    def __init__(
        self,
        api_key: str,
        api_url: str,
        api_version: str,
        timeout: float,
    ) -> None:
        self.api_key = api_key
        self.api_url = _anthropic_messages_url(api_url)
        self.api_version = api_version
        self.timeout = float(timeout)

    def create(self, **kwargs: Any) -> Dict[str, Any]:
        payload = json.dumps(kwargs).encode("utf-8")
        request = urllib.request.Request(
            self.api_url,
            data=payload,
            method="POST",
            headers={
                "content-type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": self.api_version,
            },
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))


class _RawAnthropicClient:
    """Small stdlib fallback so the live path does not require vendored SDKs."""

    def __init__(
        self,
        api_key: str,
        api_url: str = DEFAULT_API_URL,
        api_version: str = DEFAULT_API_VERSION,
        timeout: float = 60.0,
    ) -> None:
        self.messages = _RawAnthropicMessages(api_key, api_url, api_version, timeout)


def _openai_chat_completions_url(api_url: str) -> str:
    cleaned = str(api_url or "").strip().rstrip("/")
    if not cleaned:
        return cleaned
    if cleaned.endswith("/chat/completions"):
        return cleaned
    return f"{cleaned}/chat/completions"


def _uses_anthropic_messages_api(api_url: str) -> bool:
    parsed = urllib.parse.urlparse(str(api_url or "").strip())
    host = parsed.netloc.lower()
    path = parsed.path.rstrip("/").lower()
    return (
        host == "api.anthropic.com"
        or path.endswith("/messages")
        or "/anthropic" in path
    )


class _RawOpenAICompatibleMessages:
    """OpenAI Chat Completions adapter with the same create() shape upstream."""

    def __init__(
        self,
        api_key: str,
        api_url: str,
        timeout: float,
    ) -> None:
        self.api_key = api_key
        self.api_url = _openai_chat_completions_url(api_url)
        self.timeout = float(timeout)

    def create(self, **kwargs: Any) -> Dict[str, Any]:
        messages: List[Dict[str, Any]] = []
        system = kwargs.get("system")
        if system:
            messages.append({"role": "system", "content": str(system)})
        for item in kwargs.get("messages") or []:
            if not isinstance(item, dict):
                continue
            messages.append(
                {
                    "role": str(item.get("role") or "user"),
                    "content": item.get("content") if item.get("content") is not None else "",
                }
            )

        payload_dict: Dict[str, Any] = {
            "model": kwargs.get("model"),
            "messages": messages,
            "stream": False,
        }
        for key in ["max_tokens", "temperature", "thinking", "response_format"]:
            if kwargs.get(key) is not None:
                payload_dict[key] = kwargs[key]

        payload = json.dumps(payload_dict).encode("utf-8")
        request = urllib.request.Request(
            self.api_url,
            data=payload,
            method="POST",
            headers={
                "content-type": "application/json",
                "authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))


class _RawOpenAICompatibleClient:
    def __init__(
        self,
        api_key: str,
        api_url: str,
        timeout: float = 60.0,
    ) -> None:
        self.messages = _RawOpenAICompatibleMessages(api_key, api_url, timeout)


class RealLLMPlanner:
    planner_type = "real_llm"

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        api_key_env: str = "ANTHROPIC_API_KEY",
        dry_run: bool = False,
        repo_root: Optional[Path] = None,
        client: Optional[Any] = None,
        # TaskPlan JSON is intentionally short; keep the normal response
        # budget small and let the retry path grow it only when necessary.
        max_tokens: int = 1024,
        timeout: float = 60.0,
        api_url: Optional[str] = None,
        api_version: Optional[str] = None,
        # Four attempts are required for the default exponential schedule to
        # actually reach max_tokens_cap: 1024, 2048, 4096, 8192.  Keeping this
        # at three made the declared cap unreachable for reasoning providers
        # that can consume the smaller budgets before emitting JSON.
        max_attempts: int = 4,
        max_tokens_cap: int = 8192,
        plan_cache_size: int = 128,
        thinking_mode: str = "disabled",
    ) -> None:
        self.repo_root = Path(repo_root or Path(__file__).resolve().parents[1])
        local_config = self._load_local_config(self.repo_root)
        self.model = (
            model
            or os.environ.get(MODEL_ENV)
            or local_config.get("CHOREO_LLM_MODEL")
            or DEFAULT_MODEL
        )
        self.api_key = (
            api_key
            or os.environ.get(api_key_env)
            or self._local_config_value(local_config, "ANTHROPIC_API_KEY")
            or DEFAULT_API_KEY
        )
        self.api_key_env = api_key_env
        self.dry_run = bool(dry_run)
        self.client = client
        self.plan_cache_size = max(0, int(plan_cache_size))
        self._plan_cache: OrderedDict[str, LLMTaskPlan] = OrderedDict()
        self._client_cache: Dict[str, Any] = {}
        self.max_tokens = int(max_tokens)
        self.max_attempts = max(1, int(max_attempts))
        self.max_tokens_cap = max(int(max_tokens), int(max_tokens_cap))
        self.timeout = float(timeout)
        self.thinking_mode = str(thinking_mode).strip().lower()
        if self.thinking_mode not in {"enabled", "disabled"}:
            raise ValueError("thinking_mode must be 'enabled' or 'disabled'")
        self.local_api_key = self._local_config_value(local_config, "ANTHROPIC_API_KEY")
        self.api_url = self._config_value(
            api_url,
            API_URL_ENV,
            DEFAULT_API_URL,
            local_config.get("CHOREO_LLM_API_URL"),
        )
        self.api_version = self._config_value(
            api_version,
            API_VERSION_ENV,
            DEFAULT_API_VERSION,
            local_config.get("CHOREO_LLM_API_VERSION"),
        )
        self.prompt_template = (
            self.repo_root
            / "task_plan"
            / "prompts"
            / "skill_sequence_v1.txt"
        )
        self._prompt_template_cache: Optional[str] = None
        self._skill_catalog_cache: Optional[str] = None
        self.skill_registry = None

    def set_skill_registry(self, registry) -> None:
        """Use the same action catalog as the TaskPlan agent and runtime."""
        self.skill_registry = registry
        self.clear_cache()

    def plan_structured(self, task_text: str) -> LLMTaskPlan:
        if self.dry_run:
            raise PlannerError(
                "real_llm_dry_run_removed: fixed/mock task planning has been removed; "
                "use --planner real_llm --llm-live with an API key and API URL"
            )
        text = str(task_text or "").strip()
        cached = self._plan_cache.get(text) if self.plan_cache_size > 0 else None
        if cached is not None:
            self._plan_cache.move_to_end(text)
            return copy.deepcopy(cached)
        planned = self._plan_live(text)
        if self.plan_cache_size > 0:
            self._plan_cache[text] = copy.deepcopy(planned)
            self._plan_cache.move_to_end(text)
            while len(self._plan_cache) > self.plan_cache_size:
                self._plan_cache.popitem(last=False)
        return copy.deepcopy(planned)

    def clear_cache(self) -> None:
        """Clear plans and config-derived prompt data after a config change."""
        self._plan_cache.clear()
        self._prompt_template_cache = None
        self._skill_catalog_cache = None

    def _plan_live(self, task_text: str) -> LLMTaskPlan:
        if not task_text or not str(task_text).strip():
            raise PlannerError("task_text must be non-empty")
        task_text_clean = str(task_text).strip()
        api_key = self.api_key
        if not api_key:
            raise PlannerError(
                f"real_llm_unavailable: missing API key; pass api_key, set {self.api_key_env}, "
                "or configure configs/local_llm_credentials.py"
            )
        prompt = self._build_user_prompt(task_text_clean)
        client = self.client or self._get_client(api_key)
        plan_dict = self._request_plan_dict(client, prompt)
        plan_dict = self._normalize_plan_dict(plan_dict, task_text_clean)
        try:
            assert_valid(plan_dict)
        except Exception as exc:
            raise PlannerError(f"real_llm_invalid_plan: {exc}") from exc
        return self._task_plan_from_dict(plan_dict)

    def _request_plan_dict(self, client: Any, prompt: str) -> Dict[str, Any]:
        """Call the provider, retrying with a larger token budget when the
        response is empty, truncated (stop_reason=max_tokens), or unparseable."""
        budget = self.max_tokens
        issues: List[str] = []
        last_text = ""
        for attempt in range(self.max_attempts):
            response = self._call_messages(client, prompt, budget)
            last_text = self._extract_response_text(response)
            stop_reason = self._stop_reason(response)
            if not last_text.strip():
                issues.append(f"attempt {attempt + 1}: empty response (stop_reason={stop_reason or 'none'})")
                budget = min(budget * 2, self.max_tokens_cap)
                continue
            if stop_reason == "max_tokens":
                issues.append(f"attempt {attempt + 1}: truncated at max_tokens={budget}")
                budget = min(budget * 2, self.max_tokens_cap)
                continue
            try:
                return self._parse_json_plan(last_text)
            except PlannerError as exc:
                issues.append(f"attempt {attempt + 1}: {exc}")
                budget = min(budget * 2, self.max_tokens_cap)
        snippet = last_text.strip().replace("\n", " ")[:400]
        raise PlannerError(
            "real_llm_invalid_plan: provider did not return a valid JSON plan after "
            f"{self.max_attempts} attempt(s) ({'; '.join(issues)}); "
            f"last response snippet: {snippet!r}"
        )

    def _call_messages(self, client: Any, prompt: str, max_tokens: int) -> Any:
        try:
            request: Dict[str, Any] = {
                "model": self.model,
                "max_tokens": int(max_tokens),
                "temperature": 0,
                "system": self._system_prompt(),
                "messages": [{"role": "user", "content": prompt}],
            }
            request.update(self._provider_output_controls())
            return client.messages.create(**request)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise PlannerError(f"real_llm_unavailable: provider HTTP error {exc.code}: {detail}") from exc
        except PlannerError:
            raise
        except Exception as exc:
            raise PlannerError(f"real_llm_unavailable: provider call failed: {exc}") from exc

    @staticmethod
    def _stop_reason(response: Any) -> str:
        if isinstance(response, dict):
            if response.get("stop_reason"):
                return str(response["stop_reason"])
            choices = response.get("choices")
            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                finish = choices[0].get("finish_reason")
                if finish == "length":
                    return "max_tokens"
                if finish:
                    return str(finish)
            return ""
        return str(getattr(response, "stop_reason", "") or "")

    def complete_json(self, system: str, user: str, *, max_tokens: Optional[int] = None) -> Dict[str, Any]:
        """Generic JSON completion over the same client/config the task planner uses.

        Reused by middle-layer agents (e.g. asset onboarding) so they call the
        identical LLM API. Returns the parsed JSON object; raises PlannerError on
        missing key / provider failure / non-JSON response.
        """
        api_key = self.api_key
        if not api_key:
            raise PlannerError(
                "real_llm_unavailable: missing code-configured API key; set "
                "DEFAULT_API_KEY in task_plan/planner.py or pass api_key directly"
            )
        client = self.client or self._get_client(api_key)
        try:
            request: Dict[str, Any] = {
                "model": self.model,
                "max_tokens": int(max_tokens or self.max_tokens),
                "temperature": 0,
                "system": system,
                "messages": [{"role": "user", "content": user}],
            }
            request.update(self._provider_output_controls())
            response = client.messages.create(**request)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise PlannerError(f"real_llm_unavailable: provider HTTP error {exc.code}: {detail}") from exc
        except Exception as exc:
            raise PlannerError(f"real_llm_unavailable: provider call failed: {exc}") from exc
        return self._parse_json_plan(self._extract_response_text(response))

    def _provider_output_controls(self) -> Dict[str, Any]:
        """Use documented provider controls for concise deterministic JSON.

        DeepSeek V4 defaults to thinking mode, whose reasoning tokens share the
        output budget and can consume it before the TaskPlan JSON is emitted.
        Task planning needs structured inference, not hidden test-time search,
        so the frozen evaluation explicitly selects DeepSeek's documented
        non-thinking mode.  JSON Output is available on its OpenAI-compatible
        endpoint and complements the existing prompt/schema validation.
        """
        host = urllib.parse.urlparse(self.api_url).netloc.lower()
        if host != "api.deepseek.com":
            return {}
        controls: Dict[str, Any] = {
            "thinking": {"type": self.thinking_mode},
        }
        if not _uses_anthropic_messages_api(self.api_url):
            controls["response_format"] = {"type": "json_object"}
        return controls

    def _make_client(self, api_key: str) -> Any:
        if not _uses_anthropic_messages_api(self.api_url):
            return _RawOpenAICompatibleClient(
                api_key=api_key,
                api_url=self.api_url,
                timeout=self.timeout,
            )
        if self.api_url != DEFAULT_API_URL or self.api_version != DEFAULT_API_VERSION:
            return _RawAnthropicClient(
                api_key=api_key,
                api_url=self.api_url,
                api_version=self.api_version,
                timeout=self.timeout,
            )
        try:
            import anthropic  # type: ignore
        except Exception:
            return _RawAnthropicClient(
                api_key=api_key,
                api_url=self.api_url,
                api_version=self.api_version,
                timeout=self.timeout,
            )
        return anthropic.Anthropic(api_key=api_key)

    def _get_client(self, api_key: str) -> Any:
        client = self._client_cache.get(api_key)
        if client is None:
            client = self._make_client(api_key)
            self._client_cache[api_key] = client
        return client

    @staticmethod
    def _config_value(
        value: Optional[str],
        env_name: str,
        default: str,
        local_value: Optional[str] = None,
    ) -> str:
        configured = (
            value
            if value is not None
            else os.environ.get(env_name) or local_value
        )
        configured = str(configured or "").strip()
        return configured or default

    @classmethod
    def _load_local_config(cls, repo_root: Path) -> Dict[str, str]:
        path = Path(repo_root) / LOCAL_CREDENTIALS_PATH
        if not path.exists():
            return {}
        namespace: Dict[str, Any] = {}
        try:
            exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), namespace)
        except Exception as exc:
            raise PlannerError(f"real_llm_local_credentials_invalid: {path}: {exc}") from exc
        keys = [
            "ANTHROPIC_API_KEY",
            "CHOREO_LLM_API_URL",
            "CHOREO_LLM_API_VERSION",
            "CHOREO_LLM_MODEL",
        ]
        return {
            key: cls._local_config_value(namespace, key)
            for key in keys
            if cls._local_config_value(namespace, key)
        }

    @staticmethod
    def _local_config_value(config: Dict[str, Any], key: str) -> str:
        return str(config.get(key) or "").strip()

    def _system_prompt(self) -> str:
        return (
            "You are the CHOREO Skill task planner. Return only JSON. "
            "You output skill-level plans, never qpos, trajectories, or prose."
        )

    def _build_user_prompt(self, task_text: str) -> str:
        template = self._read_prompt_template()
        skills = self._skill_catalog_text()
        return (
            f"{template}\n\n"
            "Available canonical Skill names and labels:\n"
            f"{skills}\n\n"
            "If no listed skill matches an intent, set canonical_skill to an "
            "empty string and fallback.on_missing to "
            "invoke_motion_source_selector. Runtime recovery is not part of "
            "the task plan.\n\n"
            f"Task instruction:\n{task_text}\n"
        )

    def _normalize_plan_dict(self, plan_dict: Dict[str, Any], task_text: str) -> Dict[str, Any]:
        normalized = dict(plan_dict)
        normalized.setdefault("schema_version", 1)
        normalized["task_text"] = str(normalized.get("task_text") or task_text).strip()
        normalized["planner_type"] = self.planner_type

        warnings = normalized.get("warnings")
        if isinstance(warnings, list):
            normalized["warnings"] = warnings
        elif warnings:
            normalized["warnings"] = [str(warnings)]
        else:
            normalized["warnings"] = []

        skills = normalized.get("skills")
        if not isinstance(skills, list):
            return normalized

        normalized_skills: List[Any] = []
        for raw_step in skills:
            if not isinstance(raw_step, dict):
                normalized_skills.append(raw_step)
                continue
            step = dict(raw_step)
            step["params"] = self._mapping_or_wrapped_value(step.get("params"))
            step["constraints"] = self._mapping_or_wrapped_value(step.get("constraints"))
            fallback = step.get("fallback") if isinstance(step.get("fallback"), dict) else {}
            step["fallback"] = {
                "on_missing": self._normalize_on_missing(fallback.get("on_missing"))
            }
            normalized_skills.append(step)
        normalized["skills"] = normalized_skills
        return normalized

    @staticmethod
    def _normalize_on_missing(value: Any) -> Any:
        if value is None:
            return "invoke_motion_source_selector"
        if isinstance(value, str) and not value.strip():
            return "invoke_motion_source_selector"
        if value in ON_MISSING:
            return value
        return value

    @staticmethod
    def _mapping_or_wrapped_value(value: Any) -> Dict[str, Any]:
        if isinstance(value, dict):
            return dict(value)
        if value is None or value == "":
            return {}
        if isinstance(value, list):
            return {"items": value}
        return {"value": value}

    def _read_prompt_template(self) -> str:
        if self._prompt_template_cache is not None:
            return self._prompt_template_cache
        try:
            value = self.prompt_template.read_text(encoding="utf-8").strip()
        except OSError:
            value = (
                "Convert a short robot task instruction into JSON with "
                "schema_version=1, task_text, planner_type, skills, and warnings."
            )
        self._prompt_template_cache = value
        return value

    def _skill_catalog_text(self) -> str:
        if self._skill_catalog_cache is not None:
            return self._skill_catalog_cache
        try:
            from task_plan.skill_registry import SkillRegistry

            registry = self.skill_registry or SkillRegistry.from_yaml(
                self.repo_root / "configs" / "skills.yaml"
            )
            entries = registry.mainline_actions()
        except (OSError, ValueError) as exc:
            raise PlannerError(f"action_catalog_unavailable: {exc}") from exc

        lines: List[str] = []
        for name, entry in entries.items():
            # Names and aliases are sufficient for canonicalization and are
            # substantially cheaper than sending every registry description.
            parts = [f"- {name}"]
            if entry.aliases:
                parts.append("(" + ",".join(entry.aliases) + ")")
            lines.append(" ".join(parts))
        self._skill_catalog_cache = "\n".join(lines) if lines else "(no validated task actions)"
        return self._skill_catalog_cache

    @staticmethod
    def _extract_response_text(response: Any) -> str:
        if isinstance(response, dict):
            choices = response.get("choices")
            if isinstance(choices, list) and choices:
                first = choices[0]
                if isinstance(first, dict):
                    message = first.get("message")
                    if isinstance(message, dict):
                        content = message.get("content")
                        if isinstance(content, str):
                            return content
                    text = first.get("text")
                    if isinstance(text, str):
                        return text
            content = response.get("content")
        else:
            content = getattr(response, "content", None)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            chunks: List[str] = []
            for item in content:
                if isinstance(item, dict):
                    value = item.get("text") or item.get("content")
                else:
                    value = getattr(item, "text", None)
                if value:
                    chunks.append(str(value))
            return "\n".join(chunks)
        if response is None:
            return ""
        return str(response)

    @staticmethod
    def _parse_json_plan(text: str) -> Dict[str, Any]:
        if not text or not str(text).strip():
            raise PlannerError("real_llm_invalid_plan: empty provider response")
        cleaned = str(text).strip()
        fence = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL | re.IGNORECASE)
        if fence:
            cleaned = fence.group(1).strip()
        else:
            # Balanced, string-aware scan from the first '{' so trailing prose
            # (or a stray '}' inside it) cannot corrupt the extracted object.
            cleaned = RealLLMPlanner._extract_json_object(cleaned)
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            repaired = re.sub(r",(\s*[}\]])", r"\1", cleaned)  # tolerate trailing commas
            try:
                parsed = json.loads(repaired)
            except json.JSONDecodeError as exc:
                raise PlannerError(f"real_llm_invalid_plan: response is not JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise PlannerError("real_llm_invalid_plan: JSON root must be an object")
        return parsed

    @staticmethod
    def _extract_json_object(text: str) -> str:
        """Return the first balanced {...} object, ignoring braces inside strings
        and any text before/after it. Truncated input returns the remainder so the
        caller's JSON parse fails with a clear error."""
        start = text.find("{")
        if start < 0:
            return text
        depth = 0
        in_str = False
        escape = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
        return text[start:]

    def _task_plan_from_dict(self, plan_dict: Dict[str, Any]) -> LLMTaskPlan:
        steps = [
            LLMSkillStep(
                intent=str(step.get("intent", "")),
                canonical_skill=str(step.get("canonical_skill", "")),
                params=dict(step.get("params") or {}),
                constraints=dict(step.get("constraints") or {}),
                fallback=dict(step.get("fallback") or {}),
                action_category=str(step.get("action_category", "") or ""),
            )
            for step in plan_dict.get("skills", [])
        ]
        return LLMTaskPlan(
            task_text=str(plan_dict["task_text"]),
            planner_type=self.planner_type,
            skills=steps,
            warnings=[str(item) for item in plan_dict.get("warnings") or []],
            schema_version=int(plan_dict.get("schema_version", 1)),
        )
