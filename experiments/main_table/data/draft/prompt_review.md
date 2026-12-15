# Draft Prompt Review

Automated count, uniqueness, ordering, vocabulary, and pair checks passed. The following items require evidence-based review after baseline acquisition.

## High-risk physical actions

- `crouch_down`: crouch down
- `horse_squat`: hold a horse squat
- `squat_back`: squat backward
- `sit_down`: sit down
- `front_kick`: perform a front kick
- `sidekick_left`: perform a left side kick
- `sidekick_right`: perform a right side kick
- `spinning_back_kick`: perform a spinning back kick
- `back_kick`: perform a back kick
- `axe_kick`: perform an axe kick
- `roundhouse_left`: perform a leading left roundhouse kick
- `crescent_kick_left`: perform a left crescent kick
- `roundhouse_body_left`: perform a left roundhouse kick to body height
- `roundhouse_body_right`: perform a right roundhouse kick to body height
- `push_kick_left`: perform a left push kick
- `push_kick_right`: perform a right push kick
- `reverse_spin_crescent_left`: perform a reverse-spin left crescent kick
- `reverse_spin_crescent_right`: perform a reverse-spin right crescent kick
- `kick_while_walking`: kick and then walk backward
- `run_to_crouch`: change from running to a crouch
- `walk_to_crouch`: change from walking to a crouch
- `run_jump_walk`: jump during a run and continue walking
- `run_hop_walk`: hop during a run and continue walking

## Composite or transition-labelled source clips

- `at_ease_then_step_back` → `at_ease_then_step_back`
- `step_back_right_face_diagonal` → `step_back_right_face_right_diagonal`
- `walk_turn_left_45` → `b10_-_walk_turn_left_45_stageii`
- `walk_turn_left_90` → `b9_-_walk_turn_left_90_stageii`
- `walk_turn_left_135` → `b11_-_walk_turn_left_135_stageii`
- `walk_turn_right_45` → `b13_-_walk_turn_right_45_stageii`
- `walk_turn_right_90` → `b12_-_walk_turn_right_90_stageii`
- `walk_turn_right_135` → `b14_-_walk_turn_right_135_stageii`
- `walk_turn_around` → `walk_b15_-_walk_turn_around_stageii`
- `run_turn_left_90` → `c11_-_run_turn_left_90_stageii`
- `run_turn_left_135` → `c13_-_run_turn_left_135_stageii`
- `run_turn_right_45` → `c15_-_run_turn_right_45_stageii`
- `run_turn_right_90` → `c14_-_run_turn_right_90_stageii`
- `run_turn_right_135` → `c16_-_run_turn_right_135_stageii`
- `hop_while_walking` → `b17_-_walk_to_hop_to_walk1_stageii`
- `walk_to_run` → `c5_-_walk_to_run_stageii`
- `run_to_walk` → `c4_-_run_to_walk1_stageii`
- `run_to_stand` → `c2_-_run_to_stand_stageii`
- `walk_to_stand` → `b2_-_walk_to_stand_stageii`
- `stand_to_walk` → `b1_-_stand_to_walk_stageii`
- `stand_to_walk_backward` → `b4_-_stand_to_walk_back_stageii`
- `walk_backward_turn_forward` → `b7_-_walk_backwards_turn_forwards_stageii`
- `run_backward_turn_forward` → `c9_-_run_backwards_turn_run_forward_stageii`
- `run_backward_stop_run_forward` → `c10_-_run_backwards_stop_run_forward_stageii`
- `raise_and_spread_both_arms` → `raise_and_spread_both_arms`
- `swing_arms_standing` → `general_a3_-_swing_arms_while_stand_stageii`
- `step_forward_torso_twist` → `step_forward_then_torso_twist`
- `raise_arms_lean_forward` → `raise_arms_then_lean_forward`
- `jolt_then_stand_tall` → `jolt_then_stand_tall`
- `walk_with_box` → `b20_-_walk_with_box_stageii`
- `run_with_box` → `c22_-_run_with_box_stageii`
- `put_down_box_then_walk` → `b21_-_put_down_box_to_walk_stageii`
- `walk_to_pick_up_box` → `b19_-_walk_to_pick_up_box_stageii`
- `run_to_pick_up_box` → `c21_-_run_to_pick_up_box_stageii`
- `catch_and_throw` → `0021_catching_and_throwing_stageii`
- `throw_and_catch` → `throwcatch_3_stageii`
- `kick_while_walking` → `kick_walk`
- `run_to_crouch` → `c26_-_run_to_crouch_stageii`
- `walk_to_crouch` → `b24_-_walk_to_crouch_stageii`
- `run_jump_walk` → `c20_-_run_to_jump_to_walk_stageii`
- `run_hop_walk` → `c19_-_run_to_hop_to_walk_stageii`

No prompt contains method names, API field names, asset IDs, qpos terminology, or checkpoint terminology.
