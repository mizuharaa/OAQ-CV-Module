# Pre-CAD Computer Vision Implementation Summary

## Scope

This MVP covers computer-vision detection, board-state counting, dataset collection,
dataset separation, evaluation, and latency testing. Robot manipulation recovery is
not implemented yet. The current fallback is deliberately non-manipulative and safe
for child interaction.

## What changed

1. **The existing board layout stays simple.** All 12 cell IDs and normalized center
   coordinates remain unchanged in `configs/board.yaml`. A detected cube is assigned
   to the nearest center. No rectangular or oval bounds were invented before the CAD
   dimensions exist.

2. **YOLO26n remains the fine-tuning base.** `configs/train.yaml` still starts from
   `yolo26n.pt`. This gives transfer-learning benefits without treating the generic
   COCO model as a valid O An Quan detector.

3. **Inference has a custom-model fallback.** Runtime first loads `models/best.pt`.
   If it is missing, it may load `models/last_known_good.pt`. Both paths are reserved
   for fine-tuned OAQ checkpoints; stock YOLO weights are never returned as a valid
   board result. The promotion command preserves the previous custom model before
   replacing the active model.

4. **Bad observations no longer become confident guesses.** The pipeline marks a
   result `uncertain` when a cube touches the outer image edge, is nearly equally
   close to two cell centers, has low confidence, overlaps another detection, falls
   outside the valid image, has an unknown class, or otherwise cannot be assigned.
   Counts are still returned for debugging, but they are explicitly provisional.

5. **The temporary child-safe recovery path is explicit.** On an uncertain result,
   the consumer must keep the last confirmed board state, capture three new frames,
   and, if ambiguity remains, ask the child to move the cube inside a cell or separate
   a stack. This avoids an incorrect robot move while manipulation recovery is still
   out of scope.

6. **Vertical stacks are treated honestly.** Visible overlapping cubes may trigger
   the overlap warning. A cube completely hidden below another cube cannot be counted
   reliably from one top-view RGB frame, so the output states that the hidden stack
   count is not observable. Such images belong in the challenge set and must not be
   silently accepted.

7. **Dataset capture and labeling are now structured.** The capture tool saves the
   raw image, rectified image, session metadata, and an unreviewed annotation template
   containing every cell. The labeling helper records exact ordinary/Mandarin counts
   and edge conditions. A zero-filled template cannot become ground truth until a
   person sets `reviewed: true`.

8. **Data leakage protections are stronger.** Splits are made by complete capture
   session, so adjacent frames from one recording cannot appear in both training and
   evaluation. Explicit `train`, `val`, `test`, and `challenge` roles are supported.
   The materializer rejects a session crossing splits, duplicate image IDs, identical
   image bytes across splits, malformed labels, missing files, and accidental mixing
   with an existing prepared dataset.

9. **A separate challenge set is supported.** Deliberate outer-edge, between-cell,
   stacked, partially occluded, hand-present, glare, and motion cases should use the
   `challenge` role. Challenge images are evaluated separately and never copied into
   the YOLO training folders.

10. **Evaluation now measures safe operation as well as raw correctness.** Reports
    contain exact-board accuracy, exact-cell accuracy, count error, missing results,
    latency percentiles, uncertainty rate, custom-fallback usage, and operational
    acceptance. An exact count marked uncertain is useful diagnostically but is not
    counted as an operationally accepted board.

11. **Grafana k6 latency testing is included.** A lightweight HTTP wrapper keeps one
    model loaded in memory. The k6 scenario measures end-to-end HTTP p95 and internal
    pipeline p95, with default targets of 300 ms and 250 ms. Single-VU testing measures
    perception latency; higher VU counts expose queueing and overload behavior.

## Why this design works before CAD

The facts known today are the 12 stable cell IDs, approximate center positions, two
piece classes, and the required per-cell count output. Center assignment is extremely
cheap for only 12 cells. The code therefore keeps that representation and adds safety
around it instead of guessing physical cell boundaries.

When the board CAD arrives, recalibrate the 12 centers from a rectified top view and
set a maximum assignment distance. Bounds or polygons can be added later only if real
images show that center distance is insufficient. The capture records, labels, split
rules, trained classes, inference response, challenge tests, and latency tests remain
usable.

## Recommended dataset separation

- **Train:** normal play, varied legal cube layouts, several lighting conditions, and
  multiple independent capture sessions.
- **Validation:** different sessions from training, used only for model selection and
  threshold tuning.
- **Test:** different sessions recorded later or under a held-out setup, used only for
  final accuracy reporting.
- **Challenge:** deliberately messy child-interaction cases such as edge placement,
  stacks, partial occlusion, hands, motion blur, glare, and ambiguous counts.

Do not extract train and test frames from the same video or rapid capture burst. For a
stronger final test, change at least the capture day and board placement; where
possible, also vary the child, camera mounting, and lighting.

## Current limitations

- The actual trained checkpoint and photographed dataset do not exist yet, so real
  accuracy and RB8 latency cannot be claimed.
- The current edge thresholds are pre-CAD starting values and must be calibrated using
  real rectified images.
- A fully hidden cube requires another view, depth sensing, a child prompt, or future
  robot manipulation. No detector can recover pixels that the camera cannot see.
