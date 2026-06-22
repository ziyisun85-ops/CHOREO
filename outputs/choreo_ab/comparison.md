# CHOREO Registry Alias vs SkillMotion Comparison

- Historical qpos registry runtime: removed from this branch.
- Deprecated command alias: `--motion-source registry` resolves through SkillMotion.
- Registry alias output: `G:\Code\Python\HumaSkill\outputs\choreo_ab\registry_alias\demo_walk_kick_crouch_stand`
- SkillMotion output: `G:\Code\Python\HumaSkill\outputs\choreo_ab\skillmotion\demo_walk_kick_crouch_stand`
- Overall pass: `True`

| Segment | Pass | Alias Success | SkillMotion Success | Start | End | Margin diff | MAJE diff |
|---|---:|---:|---:|---:|---:|---:|---:|
| stabilization_000_stand_ready | yes | yes | yes | yes | yes | 0.000e+00 | 0.000e+00 |
| skill_001_walk_forward | yes | yes | yes | yes | yes | 0.000e+00 | 0.000e+00 |
| transition_001_walk_forward_to_kick_leg_body | yes | yes | yes | yes | yes | 0.000e+00 | 0.000e+00 |
| transition_001_walk_forward_to_kick_leg_post | yes | yes | yes | yes | yes | 0.000e+00 | 0.000e+00 |
| skill_002_kick_leg | yes | yes | yes | yes | yes | 0.000e+00 | 0.000e+00 |
| transition_002_kick_leg_to_crouch_down | yes | yes | yes | yes | yes | 0.000e+00 | 0.000e+00 |
| skill_003_crouch_down | yes | yes | yes | yes | yes | 0.000e+00 | 0.000e+00 |
| transition_003_crouch_down_to_stand_up | yes | yes | yes | yes | yes | 0.000e+00 | 0.000e+00 |
| skill_004_stand_up | yes | yes | yes | yes | yes | 0.000e+00 | 0.000e+00 |
