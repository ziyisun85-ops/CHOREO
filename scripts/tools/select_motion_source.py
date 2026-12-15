"""Dry-run CHOREO missing-motion source selection and candidate generation."""
import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source_adapter.generation.candidate_generator import CandidateGenerator
from source_adapter.generation.missing_skill import (
    GenerationConstraints,
    MissingSkillRequest,
    TaskContext,
)
from source_adapter.generation.source_selector import RuleBasedSourceSelector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intent", required=True)
    parser.add_argument("--canonical-skill", default=None)
    parser.add_argument("--previous-skill", default=None)
    parser.add_argument("--next-skill", default=None)
    parser.add_argument("--requires-locomotion", action="store_true")
    parser.add_argument("--requires-contact-change", action="store_true")
    parser.add_argument("--must-return-to-stand", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--candidate-only", action="store_true")
    args = parser.parse_args()

    request = MissingSkillRequest(
        intent=args.intent,
        canonical_skill=args.canonical_skill or args.intent.replace(" ", "_"),
        params={},
        task_context=TaskContext(
            previous_skill=args.previous_skill,
            next_skill=args.next_skill,
            requires_locomotion=args.requires_locomotion,
            requires_contact_change=args.requires_contact_change,
        ),
        constraints=GenerationConstraints(
            must_return_to_stand=bool(args.must_return_to_stand)
        ),
        library_matches=[],
        motion_semantics=args.canonical_skill or args.intent.replace(" ", "_"),
        complete_event=True,
    )
    selector = RuleBasedSourceSelector()
    decision = selector.select(request)
    print("MissingSkillRequest")
    print(json.dumps(request.to_dict(), indent=2))
    print("\nSourceDecision")
    print(json.dumps(decision.to_dict(), indent=2))

    if args.generate:
        result = CandidateGenerator().generate(
            request,
            decision,
            execute=not args.dry_run and not args.candidate_only,
        )
        print("\nCandidateResult")
        print(json.dumps(result.to_dict(), indent=2))


if __name__ == "__main__":
    main()
