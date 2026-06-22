import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from middle_architecture.motion_resolver import SkillMotionResolver
from middle_architecture.transition_registry import TransitionRegistry
from task_plan.llm_planner.plan_schema import assert_valid, validate_llm_plan
from task_plan.llm_planner.planner_interface import PlannerError
from task_plan.llm_planner.skill_retriever import SkillRetriever
from task_plan.llm_planner.task_plan_bundle import (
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


def _validate_required_skillmotions(bundle) -> None:
    skill_plan = parse_task_sequence(str(bundle.sequence_yaml))
    skill_registry = SkillRegistry.from_yaml(str(bundle.skills_yaml))
    transition_registry = TransitionRegistry.from_yaml(str(bundle.transitions_yaml))
    config = yaml.safe_load(bundle.harness_yaml.read_text(encoding="utf-8"))
    resolver = SkillMotionResolver(
        library_root=config.get("skillmotion", {}).get("library_root", "skillmotion_library")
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
    return PlannedSkillSpec(
        skill=skill_name,
        library_entry=spec.library_entry,
        source_type=source_type or "skillmotion",
        role=str(raw.get("group") or role),
        fps=float(spec.fps),
        description=spec.description or f"Planner-resolved SkillMotion {skill_name}.",
        matching_mode=spec.matching_mode,
        default_start_frame=int(spec.default_start_frame),
        default_end_frame=spec.default_end_frame,
    )


def _lower_resolved_plan(task_text, llm_plan, retriever, records) -> StructuredTaskPlan:
    sequence = []
    specs = {}
    sources = []
    for step, record in zip(llm_plan.skills, records):
        if record.status != "available" or not record.matched_skill:
            continue
        sequence.append(PlannedSkillStep(record.matched_skill, step.intent))
        spec = _planned_spec_from_retrieval(
            retriever, record.matched_skill, record.source_type or "skillmotion"
        )
        specs[record.matched_skill] = spec
        if spec.source_type not in sources:
            sources.append(spec.source_type)

    if "stable_stand_bridge" not in specs and "stable_stand_bridge" in retriever.entries:
        record_spec = _planned_spec_from_retrieval(
            retriever, "stable_stand_bridge", "qpos_clip"
        )
        specs["stable_stand_bridge"] = record_spec

    return StructuredTaskPlan(
        task_id=_slug(task_text),
        original_task=task_text,
        normalized_task=_slug(task_text).replace("_", " "),
        sequence=sequence,
        skill_specs=specs,
        sources_required=sources,
        limitations=[
            "llm_planner_path_is_schema_dry_run_or_mock",
            "planner_outputs_skill_level_sequence_not_qpos",
        ],
    )


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _run_structured_planner(args) -> None:
    task_text = args.text
    if not task_text:
        raise PlannerError("--text is required")
    from task_plan.llm_planner.real_llm_planner import RealLLMPlanner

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
        planner_skills_config=REPO_ROOT / "configs" / "final_planner_skills.yaml",
        library_root=REPO_ROOT / "skillmotion_library",
    )
    records = [retriever.resolve(step) for step in llm_plan.skills]
    retrieval = [record.to_dict() for record in records]
    missing = [item for item in retrieval if item["status"] != "available"]
    _write_json(output_dir / "retrieval_report.json", retrieval)
    _write_json(output_dir / "missing_skills.json", missing)
    source_decisions = []
    candidate_results = []
    if missing:
        from middle_architecture.motion_generation.candidate_generator import CandidateGenerator
        from middle_architecture.motion_generation.missing_skill import (
            MissingSkillRequest,
            TaskContext,
        )
        from middle_architecture.motion_generation.source_selector import RuleBasedSourceSelector

        selector = RuleBasedSourceSelector()
        generator = CandidateGenerator()
        for step, record in zip(llm_plan.skills, records):
            if record.status == "available":
                continue
            context = TaskContext(
                previous_skill=None,
                next_skill=None,
                requires_locomotion=("walk" in step.intent.lower() or "run" in step.intent.lower()),
                requires_contact_change=(
                    "jump" in step.intent.lower()
                    or "kick" in step.intent.lower()
                    or "dance" in step.intent.lower()
                ),
            )
            request = MissingSkillRequest.from_retrieval_record(record, step, context)
            decision = selector.select(request)
            source_decisions.append(
                {"request": request.to_dict(), "decision": decision.to_dict()}
            )
            if args.generate:
                candidate_results.append(
                    generator.generate(
                        request,
                        decision,
                        execute=False,
                    ).to_dict()
                )
    _write_json(output_dir / "source_decisions.json", source_decisions)
    _write_json(output_dir / "candidate_results.json", candidate_results)

    print("Original task text")
    print(task_text)
    print("\nPlanner output")
    print(json.dumps(plan_dict, indent=2))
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

    resolved_plan = _lower_resolved_plan(task_text, llm_plan, retriever, records)
    if missing:
        print(f"NOT EXECUTABLE: {len(missing)} missing skills")
        _write_json(
            output_dir / "sequence_preview.json",
            {
                "task_id": resolved_plan.task_id,
                "sequence": [{"skill": step.skill} for step in resolved_plan.sequence],
                "executable": False,
            },
        )
        return
    bundle = write_task_plan_bundle(
        resolved_plan,
        output_dir=output_dir,
        repo_root=REPO_ROOT,
        python_executable=sys.executable,
        planner_name=llm_plan.planner_type,
        planner_kind=llm_plan.planner_type,
        external_llm_api=True,
    )
    _validate_required_skillmotions(bundle)
    print(yaml.safe_dump({"task_id": resolved_plan.task_id, "sequence": [
        {"skill": step.skill} for step in resolved_plan.sequence
    ]}, sort_keys=False))
    print("run command:")
    print(bundle.command_text)
    if args.execute and not args.dry_run:
        subprocess.check_call(bundle.command, cwd=str(REPO_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plan CHOREO tasks into schema-validated SkillMotion YAML."
    )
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
        help="for missing structured-planner skills, write candidate dry-run records under generated_motions/",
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
    if not args.llm_live:
        parser.error("--llm-live is required; fixed/mock task planners have been removed")
    try:
        _run_structured_planner(args)
    except PlannerError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
