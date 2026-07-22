# Pre-CAD CV Pipeline Changes

- Kept YOLO26n as the fine-tuning base and added a last-known-good custom checkpoint fallback.
- Preserved the existing 12 cell IDs and center-based counting before CAD calibration.
- Added safe `uncertain` handling for edge, overlap, stack, low-confidence, rejected, and ambiguous detections.
- Added raw/rectified capture, reviewed board-state labels, dataset validation, and session-separated train/validation/test/challenge splits.
- Added duplicate-content and cross-session leakage protection when building the YOLO dataset.
- Added exact-board and operational-safety evaluation, including latency and uncertainty metrics.
- Added a persistent inference API and a Grafana k6 latency scenario.
- Added automated tests and English setup/operation documentation.

The trained checkpoint, photographed dataset, CAD calibration, and real Qualcomm RB8 latency measurements are still pending.
