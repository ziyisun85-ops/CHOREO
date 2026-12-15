import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from execution_runtime.skill_resolver import SkillResolver
from execution_runtime.transition.registry import TransitionRegistry
from execution_runtime.tracker.registry import configure_tracker_selection, tracker_catalog
from task_plan.plan_schema import assert_valid, validate_llm_plan
from task_plan.planner_interface import PlannerError
from task_plan.skill_retriever import SkillRetriever
from execution_runtime.plan_compiler import (
    PlannedSkillSpec,
    PlannedSkillStep,
    StructuredTaskPlan,
    write_task_plan_bundle,
)
from task_plan.skill_plan import parse_task_sequence
from task_plan.skill_registry import SkillRegistry


def _slug(value: str) -> str:
    keep = []
    for char in str(value).lower().strip():
        if char.isalnum():
            keep.append(char)
        elif char in {" ", "_", "-"}:
            keep.append("_")
    slug = "".join(keep).strip("_")
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug[:80] or "task"


def _validate_required_skills(bundle) -> None:
    skill_plan = parse_task_sequence(str(bundle.sequence_yaml))
    skill_registry = SkillRegistry.from_yaml(str(bundle.skills_yaml))
    transition_registry = TransitionRegistry.from_yaml(str(bundle.transitions_yaml))
    config = yaml.safe_load(bundle.harness_yaml.read_text(encoding="utf-8"))
    resolver = SkillResolver(
        library_root=config.get("skill", {}).get("library_root", "assets/actions/skills")
    )
    resolver.ensure_available(
        skill_registry=skill_registry,
        skill_plan=skill_plan,
        transition_registry=transition_registry,
        config=config,
    )


def _planned_spec_from_retrieval(retriever: SkillRetriever, skill_name: str, source_type: str) -> PlannedSkillSpec:
    spec = retriever.spec_for(skill_name)
    role = "planner_resolved"
    raw = getattr(spec, "__dict__", {})
    library_root = getattr(spec, "library_root", None)
    # Generated/onboarded skills live outside the curated library; carry their
    # library_root into the bundle so the runtime resolver finds them.
    generated = bool(library_root) and "assets/actions/skills" not in str(library_root).replace("\\", "/").split("/")
    return PlannedSkillSpec(
        skill=skill_name,
        library_entry=spec.library_entry,
        source_type=str(getattr(spec, "source_type", None) or source_type or "skill"),
        role=str(raw.get("group") or role),
        fps=float(spec.fps),
        description=spec.description or f"Planner-resolved Skill {skill_name}.",
        source_config=getattr(spec, "source_config", None),
        matching_mode=spec.matching_mode,
        default_start_frame=int(spec.default_start_frame),
        default_end_frame=spec.default_end_frame,
        library_root=str(library_root) if library_root else None,
        generated=generated,
        entry_contract=dict(getattr(spec, "entry_contract", None) or {}),
        exit_contract=dict(getattr(spec, "exit_contract", None) or {}),
    )


def _step_num(params, *keys):
    for key in keys:
        if params.get(key) is not None:
            try:
                return float(params[key])
            except (TypeError, ValueError):
                return None
    return None


def _planned_spec_from_dynamic(dyn: dict) -> PlannedSkillSpec:
    """Build a planner skill spec for a dynamically generated + audited skill,
    pointing library_root at the bundle-local candidate dir so the runtime
    resolver loads it like any curated entry."""
    entry = dyn.get("library_entry") or dyn.get("skill")
    return PlannedSkillSpec(
        skill=entry,
        library_entry=entry,
        source_type=str(dyn.get("source_type") or "diffusion_generated"),
        role="generated",
        fps=float(dyn.get("fps") or 30.0),
        description=f"Dynamically generated Skill ({dyn.get('source_type')}).",
        library_root=dyn.get("library_root"),
        generated=True,
        entry_contract={},
        exit_contract={},
    )


def _neighbor_name(steps, records, index):
    if index < 0 or index >= len(steps):
        return None
    matched = getattr(records[index], "matched_skill", None)
    return matched or (getattr(steps[index], "canonical_skill", "") or None)


def _task_context_for(steps, records, index):
    """Build TaskContext with real adjacent skills and category-derived flags."""
    from source_adapter.generation.missing_skill import TaskContext

    step = steps[index]
    category = str(getattr(step, "action_category", "") or "").strip().lower()
    intent = str(getattr(step, "intent", "") or "").lower()
    requires_locomotion = category == "locomotion" or "walk" in intent or "run" in intent
    requires_contact_change = (
        category in {"upper_body_strike", "full_body_expressive", "high_dynamics_contact"}
        or any(word in intent for word in ["jump", "kick", "dance", "box", "punch", "strike"])
    )
    return TaskContext(
        previous_skill=_neighbor_name(steps, records, index - 1),
        next_skill=_neighbor_name(steps, records, index + 1),
        requires_locomotion=requires_locomotion,
        requires_contact_change=requires_contact_change,
    )


def _lower_resolved_plan(task_text, llm_plan, retriever, records, dynamic_results=None) -> StructuredTaskPlan:
    dynamic_results = dynamic_results or {}
    sequence = []
    specs = {}
    sources = []
    for index, (step, record) in enumerate(zip(llm_plan.skills, records)):
        params = getattr(step, "params", None) or {}
        status = "pending_generation"
        failure_reason = None
        if record.status == "available" and record.matched_skill:
            skill_name = record.matched_skill
            spec = _planned_spec_from_retrieval(
                retriever, skill_name, record.source_type or "skill"
            )
            status = "ready"
        else:
            dyn = dynamic_results.get(index)
            if dyn and dyn.get("status") == "inserted":
                skill_name = dyn.get("library_entry") or dyn.get("skill")
                spec = _planned_spec_from_dynamic(dyn)
                status = "generated"
            else:
                skill_name = str(getattr(step, "canonical_skill", "") or getattr(step, "intent", "") or f"missing_skill_{index}")
                spec = None
                if dyn:
                    status = (
                        "pending_generation"
                        if dyn.get("status") in {"dry_run", "pending"}
                        else "failed_generation"
                    )
                    failure_reason = dyn.get("failure_reason") or dyn.get("reason") or dyn.get("status")
                else:
                    failure_reason = "pending_generation"

        sequence.append(
            PlannedSkillStep(
                skill_name,
                step.intent,
                duration=_step_num(params, "duration_seconds", "duration"),
                speed=_step_num(params, "speed"),
                start_offset=_step_num(params, "start_offset_seconds", "start_offset"),
                action_category=str(getattr(step, "action_category", "") or ""),
                constraints=dict(getattr(step, "constraints", {}) or {}),
                fallback=dict(getattr(step, "fallback", {}) or {}),
                status=status,
                failure_reason=failure_reason,
                temporal_contract=(
                    dict(params.get("temporal_contract") or {})
                    if isinstance(params.get("temporal_contract"), dict)
                    else None
                ),
            )
        )
        if spec is not None:
            specs[skill_name] = spec
            if spec.source_type not in sources:
                sources.append(spec.source_type)

    if "stable_stand_bridge" not in specs and "stable_stand_bridge" in retriever.entries:
        record_spec = _planned_spec_from_retrieval(
            retriever, "stable_stand_bridge", "qpos_clip"
        )
        specs["stable_stand_bridge"] = record_spec
    for bridge_skill in [
        "walk_to_double_support_stop",
        "crouch_to_stand_ready",
        "kick_recover_to_stand",
        "rl_stabilize_stand",
    ]:
        if bridge_skill not in specs and bridge_skill in retriever.entries:
            specs[bridge_skill] = _planned_spec_from_retrieval(
                retriever, bridge_skill, "qpos_clip"
            )

    return StructuredTaskPlan(
        task_id=_slug(task_text),
        original_task=task_text,
        normalized_task=_slug(task_text).replace("_", " "),
        sequence=sequence,
        skill_specs=specs,
        sources_required=sources,
        limitations=[
            "planner_outputs_skill_level_sequence_not_qpos",
        ],
    )


def _classify_unresolved(steps, records, dynamic_results):
    """Split the lowered plan's unresolved steps. Returns (still_missing,
    hard_fail): still_missing = steps with no available skill and no inserted
    dynamic result; hard_fail = the subset whose fallback.on_missing == 'fail'
    (the CLI must exit nonzero for these, not just print and return)."""
    dynamic_results = dynamic_results or {}
    still_missing = []
    for index, (step, record) in enumerate(zip(steps, records)):
        if record.status == "available":
            continue
        dyn = dynamic_results.get(index)
        if dyn and dyn.get("status") == "inserted":
            continue
        still_missing.append((index, step, dyn))
    hard_fail = [
        item for item in still_missing
        if str((item[1].fallback or {}).get("on_missing", "")) == "fail"
    ]
    return still_missing, hard_fail


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _run_structured_planner(args) -> None:
    task_text = args.text
    if not task_text:
        raise PlannerError("--text is required")
    from task_plan.planner import RealLLMPlanner

    planner = RealLLMPlanner(
        model=args.llm_model,
        api_key=args.llm_api_key,
        api_key_env=args.llm_api_key_env,
        dry_run=False,
        repo_root=REPO_ROOT,
        api_url=args.llm_api_url,
        api_version=args.llm_api_version,
    )
    llm_plan = planner.plan_structured(task_text)
    plan_dict = llm_plan.to_dict()
    schema_errors = validate_llm_plan(plan_dict)
    if schema_errors:
        assert_valid(plan_dict)

    output_root = Path(args.output_root or (REPO_ROOT / "outputs" / "llm_plans"))
    output_dir = output_root / _slug(task_text)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "llm_plan.json", plan_dict)
    _write_json(
        output_dir / "schema_report.json",
        {"status": "PASS", "errors": schema_errors},
    )

    retriever = SkillRetriever(
        planner_skills_config=REPO_ROOT / "configs" / "skills.yaml",
        library_root=REPO_ROOT / "assets/actions/skills",
    )
    records = [retriever.resolve(step) for step in llm_plan.skills]
    # Decomposition Repair Loop: try to expand still-missing (possibly compound)
    # steps into retrievable sub-steps before falling through to missing/generation.
    repair_report = []
    repaired = False
    if any(record.status != "available" for record in records):
        from task_plan.decomposition_repair import repair_decomposition

        llm_plan, records, repair_report = repair_decomposition(
            llm_plan, records, retriever, planner
        )
        repaired = any(entry.get("replaced_parent") for entry in repair_report)
    _write_json(output_dir / "decomposition_repair_report.json", repair_report)
    # Repaired (executable) plan written separately from the original llm_plan.json
    # so debugging never confuses the planner's raw output with what actually runs.
    repaired_plan_dict = llm_plan.to_dict()
    _write_json(output_dir / "repaired_llm_plan.json", repaired_plan_dict)
    retrieval = [record.to_dict() for record in records]
    missing = [item for item in retrieval if item["status"] != "available"]
    _write_json(output_dir / "retrieval_report.json", retrieval)
    _write_json(output_dir / "missing_skills.json", missing)
    source_decisions = []
    candidate_results = []
    dynamic_results = {}
    if missing:
        from source_adapter.generation.dynamic_generator import DynamicSkillGenerator
        from source_adapter.generation.missing_skill import MissingSkillRequest
        from source_adapter.generation.source_selector import RuleBasedSourceSelector

        steps = list(llm_plan.skills)
        do_generate = args.execute and not args.dry_run
        selector = RuleBasedSourceSelector()
        auditor = None
        registrar = None
        if do_generate:
            from source_adapter.generation.tracker_audit import gmt_tracker_audit
            from source_adapter.validation_gate import ApprovedSkillRegistrar

            def auditor(library_root, entry):
                return gmt_tracker_audit(library_root, entry, repo_root=REPO_ROOT)
            registrar = ApprovedSkillRegistrar()
        dynamic = DynamicSkillGenerator(tracker_auditor=auditor, registrar=registrar)
        for index, (step, record) in enumerate(zip(steps, records)):
            if record.status == "available":
                continue
            context = _task_context_for(steps, records, index)
            request = MissingSkillRequest.from_retrieval_record(record, step, context)
            decision = selector.select(request)
            source_decisions.append(
                {"request": request.to_dict(), "decision": decision.to_dict()}
            )
            if args.generate:
                dyn = dynamic.generate_and_audit(
                    request, decision, execute=do_generate
                ).to_dict()
                candidate_results.append(dyn)
                dynamic_results[index] = dyn
    _write_json(output_dir / "source_decisions.json", source_decisions)
    _write_json(output_dir / "candidate_results.json", candidate_results)

    print("Original task text")
    print(task_text)
    print("\nOriginal LLM plan (planner raw output)")
    print(json.dumps(plan_dict, indent=2))
    if repaired:
        print("\nRepaired executable plan (after decomposition repair)")
        print(json.dumps(repaired_plan_dict, indent=2))
    else:
        print("\nDecomposition repair: no changes (executable plan == original LLM plan)")
    print("\nSchema validation")
    print("PASS")
    print("\nSkill retrieval result")
    print(json.dumps(retrieval, indent=2))
    print("\nMissing-skill result")
    print(json.dumps(missing, indent=2))
    if source_decisions:
        print("\nMotion source decision")
        print(json.dumps(source_decisions, indent=2))
    if candidate_results:
        print("\nCandidate generation result")
        print(json.dumps(candidate_results, indent=2))
    print("\nFinal executable or dry-run skill sequence")

    resolved_plan = _lower_resolved_plan(
        task_text, llm_plan, retriever, records, dynamic_results
    )
    still_missing, hard_fail = _classify_unresolved(
        llm_plan.skills, records, dynamic_results
    )
    if hard_fail:
        message = (
            f"NOT EXECUTABLE: {len(hard_fail)} missing skills with on_missing=fail "
            f"({len(still_missing)} unresolved total)"
        )
        print(message)
        _write_json(
            output_dir / "sequence_preview.json",
            {
                "task_id": resolved_plan.task_id,
                "sequence": [{"skill": step.skill} for step in resolved_plan.sequence],
                "executable": False,
                "dropped_skills": [
                    {
                        "canonical_skill": item[1].canonical_skill,
                        "status": (item[2] or {}).get("status", "missing"),
                        "failure_reason": (item[2] or {}).get("failure_reason"),
                    }
                    for item in still_missing
                ],
            },
        )
        raise SystemExit(2)
    if still_missing:
        print(
            f"replan_remaining_skills: dropping {len(still_missing)} unresolved skill(s) "
            "(on_missing!=fail); continuing with the resolved sequence"
        )
    bundle = write_task_plan_bundle(
        resolved_plan,
        output_dir=output_dir,
        repo_root=REPO_ROOT,
        python_executable=sys.executable,
        planner_name=llm_plan.planner_type,
        planner_kind=llm_plan.planner_type,
        external_llm_api=True,
        base_config=Path(args.config),
        tracker_id=args.tracker,
    )
    _validate_required_skills(bundle)
    print(yaml.safe_dump({"task_id": resolved_plan.task_id, "sequence": [
        {"skill": step.skill} for step in resolved_plan.sequence
    ]}, sort_keys=False))
    print("run command:")
    print(bundle.command_text)
    if args.execute and not args.dry_run:
        subprocess.check_call(bundle.command, cwd=str(REPO_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plan CHOREO tasks into schema-validated Skill YAML."
    )
    parser.add_argument("--config", default="configs/harness.yaml", help="base Runtime configuration saved into the task bundle")
    parser.add_argument("--tracker", help="auto selects frozen Trackers with admission guards; a profile such as sonic_g1 pins the whole task; omit to use configured routing")
    parser.add_argument("--list-trackers", action="store_true", help="list Tracker profiles without calling the LLM")
    parser.add_argument("--check-trackers", action="store_true", help="check Tracker resources without calling the LLM or loading policies")
    parser.add_argument("--text", default=None, help="free-form task text for LLM planning")
    parser.add_argument(
        "--planner",
        choices=["real_llm"],
        default="real_llm",
    )
    parser.add_argument("--dry-run", action="store_true", help="plan and resolve without runtime execution")
    parser.add_argument(
        "--llm-live",
        action="store_true",
        help=(
            "call the configured external LLM API; required because fixed/mock "
            "task planners have been removed"
        ),
    )
    parser.add_argument(
        "--llm-model",
        default=None,
        help="model name for --planner real_llm --llm-live; defaults to CHOREO_LLM_MODEL or planner default",
    )
    parser.add_argument(
        "--llm-api-key-env",
        default="ANTHROPIC_API_KEY",
        help="environment variable containing the API key for --planner real_llm --llm-live",
    )
    parser.add_argument(
        "--llm-api-key",
        default=None,
        help=(
            "direct API key for --planner real_llm --llm-live; "
            "takes precedence over --llm-api-key-env and is not written to outputs"
        ),
    )
    parser.add_argument(
        "--llm-api-url",
        default=None,
        help=(
            "provider API URL for --planner real_llm --llm-live; supports "
            "Anthropic Messages endpoints and OpenAI-compatible chat base URLs; "
            "defaults to CHOREO_LLM_API_URL or the built-in Anthropic endpoint"
        ),
    )
    parser.add_argument(
        "--llm-api-version",
        default=None,
        help=(
            "Anthropic-compatible API version header for --planner real_llm --llm-live; "
            "defaults to CHOREO_LLM_API_VERSION or 2023-06-01"
        ),
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="for missing structured-planner skills, write candidate dry-run records under assets/actions/candidates/generated/",
    )
    parser.add_argument(
        "--output-root",
        default=None,
        help="directory where generated task plan bundles are written",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="run the generated sequence through scripts/run_harness_sequence.py",
    )
    args = parser.parse_args()
    try:
        config = configure_tracker_selection(
            yaml.safe_load(Path(args.config).read_text(encoding="utf-8")), args.tracker
        )
        if args.list_trackers or args.check_trackers:
            catalog = tracker_catalog(config, repo_root=REPO_ROOT, check_resources=args.check_trackers)
            print(json.dumps(catalog, indent=2))
            if args.check_trackers and not catalog["resources_ready"]:
                raise SystemExit(1)
            return
    except (KeyError, ValueError, OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if not args.llm_live:
        parser.error("--llm-live is required; fixed/mock task planners have been removed")
    try:
        _run_structured_planner(args)
    except PlannerError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
