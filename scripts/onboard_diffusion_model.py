"""CLI: author a configs/sources/diffusion_<name>.yaml from diffusion-model info.

Given a diffusion model's metadata + generation command template, writes a source
config the SourceSelector/CandidateGenerator can pick for missing skills whose
action_category is in --supported-action-categories. The generation command should
contain literal {prompt} {seed} {output_dir} tokens; they are substituted per
missing skill at generation time (no fixed prompt).

Example:
  python scripts/onboard_diffusion_model.py \
    --model-name momask \
    --model-dir external/motion_sources/diffusion_models/momask/repo \
    --checkpoint-path external/.../momask/checkpoints/g1.pt \
    --generation-command "python gen.py --text {prompt} --seed {seed} --out {output_dir}" \
    --raw-output-format robot_qpos_npz \
    --supported-action-categories full_body_expressive locomotion \
    --retarget-profile none \
    --example-prompt "a person walks forward"
"""
import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source_adapter.onboarding.diffusion_source_builder import (
    build_diffusion_source,
    write_diffusion_source,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--model-dir", required=True, help="local repo/clone dir for the model")
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--generation-command", required=True,
                        help="argv template; should contain {prompt} {seed} {output_dir}")
    parser.add_argument("--raw-output-format", required=True,
                        help="mdm_results_npy | joint_positions_array | robot_qpos_npz | robot_qpos_npy")
    parser.add_argument("--supported-action-categories", required=True, nargs="+",
                        help="action categories this model can synthesize")
    parser.add_argument("--retarget-profile", required=True,
                        help="human->G1 retarget profile (e.g. upper_body_wave_v1) or 'none' for robot_qpos")
    parser.add_argument("--example-prompt", required=True)
    parser.add_argument("--skeleton", default=None, help="required for human outputs (e.g. humanml3d_22)")
    parser.add_argument("--skill-type", default=None)
    parser.add_argument("--recovery-tag", default="normal")
    parser.add_argument("--repository", default="")
    parser.add_argument("--license", default="unknown")
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--output-fps", type=float, default=None)
    parser.add_argument("--output-dir", default=str(REPO_ROOT / "configs" / "sources"))
    args = parser.parse_args()

    if "{prompt}" not in args.generation_command:
        print("warning: --generation-command has no {prompt} token; the model will "
              "always run with the example prompt (per-skill generation disabled).",
              file=sys.stderr)

    spec = build_diffusion_source(
        model_name=args.model_name,
        model_dir=args.model_dir,
        checkpoint_path=args.checkpoint_path,
        generation_command=args.generation_command,
        raw_output_format=args.raw_output_format,
        supported_action_categories=args.supported_action_categories,
        retarget_profile=args.retarget_profile,
        example_prompt=args.example_prompt,
        skeleton=args.skeleton,
        skill_type=args.skill_type,
        recovery_tag=args.recovery_tag,
        repository=args.repository,
        license=args.license,
        fps=args.fps,
        output_fps=args.output_fps,
    )
    path = write_diffusion_source(spec, output_dir=args.output_dir)
    print(f"wrote diffusion source config: {path}")
    print(f"  supported_action_categories: {spec['supported_action_categories']}")
    print(f"  representation: {spec['output']['representation']}  "
          f"raw_output_format: {spec['output']['raw_output_format']}")


if __name__ == "__main__":
    main()
