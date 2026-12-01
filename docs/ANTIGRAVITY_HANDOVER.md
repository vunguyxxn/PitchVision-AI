# Antigravity handover audit — PitchVision AI

Audit date 2026-11-30 (Asia/Bangkok). Auditor: Antigravity (took over from Codex). Evidence is from the files, logs and commands actually run on this machine, not from earlier chat summaries.

## 1. Actual project state at takeover

| Item | Verified state |
|---|---|
| Repository | `E:/PitchVision-AI`, Git branch `main`, **no commits**, no remote. All work is untracked (15 top-level entries). Not reset, cleaned or re-initialised. |
| Independence | No Football Analyst code found. Roboflow Sports is an external, unmodified checkout at `E:/PitchVision-References/sports`, commit `e93359011b2b968a5ef0465613bf6a34f098c885`. All 30 tracked files match their HEAD blobs (checked with `git hash-object`). |
| Phase | Phase 01, **INCOMPLETE**. Phase 02 not started. Confirmed. |
| Python env | `.venv` Python 3.11.3, torch 2.6.0+cu124 (CUDA available, RTX 3050 6 GB Laptop), ultralytics 8.3.70, supervision 0.25.1, OpenCV 4.11.0. `uv pip check`: 67 packages, all compatible. |
| Models | The three official Roboflow Drive checkpoints **are downloaded** (`models/*.pt`), and their SHA-256 values match the provenance files. Inspection: player = YOLOv8x detect {ball, goalkeeper, player, referee}, imgsz 1280; ball = YOLOv8x detect {ball}; pitch = YOLOv8x-pose, 32 keypoints. SigLIP base patch16-224 (Apache-2.0) is pinned and present. `configs/models.yaml` sets `download_allowed: true` with scope `private_local_noncommercial_evaluation`, `redistribution_cleared: false`. |
| Benchmark data | Three SoccerTrack v2 clips (CC BY 4.0, fixed 4096×1080 panorama, 800 frames each, player MOT GT). Benchmark only, not demo. |
| Broadcast candidates | 13 SoccerNet GSR-2024 sequences (1920×1080, 25 fps, 30 s, full GSR labels). Only 6 sample JPEGs plus labels each; contact sheets made; review status `PENDING`. No clip assembled. |
| Baseline | **No real detector baseline had ever run.** The 18 SoccerTrack attempts and 6 DFL preflights are all `BLOCKED` (exit 2) from the earlier license gate. They were recorded before the gate was lifted, so they are now historical. |
| Tests | Docs claimed 186 passed / 1 skipped. Re-run on takeover: **185 passed, 1 failed, 1 skipped**. See §4. |

## 2. Existing implementation (kept)

- `backend/cv/config.py`: model registry validation, license gate, device detection, video validation.
- `backend/cv/adapters/roboflow_adapter.py`: a thin adapter that loads the exact upstream `examples/soccer/main.py` by file path, caches YOLO models and delegates to the upstream `run_<mode>` generators. It contains no rewritten algorithms.
- `backend/cv/pipeline/baseline.py`: a headless CLI that saves an honest JSON status, requires matching decoded frame counts for PASS, and has a null-means-unmeasured policy.
- `scripts/`: environment inspection, model download (hash and provenance), SoccerTrack preparation and validation, a TeamClassifier component check on GT crops, the broadcast candidate sampler and the preflight recorder.
- `tests/`: smoke/infrastructure tests (mocked or non-inference) and real-data SoccerTrack preparation tests.
- Docs: PROJECT_STATE, ROADMAP, ARCHITECTURE, ROBOFLOW_AUDIT, BASELINE_REPORT, THIRD_PARTY_LICENSES, ENVIRONMENT, CHANGELOG, DATASET_PREPARATION, MODEL_EVALUATION, PHASE01_REPORT.
- `.gitkeep` placeholders in the planned folders. No empty Python modules.

## 3. Verified vs unverified functionality (at takeover)

| Verified (real) | Unverified / only scaffolded |
|---|---|
| CUDA tensor execution, SigLIP load | Any YOLO player/ball/pitch inference |
| Upstream TeamClassifier on SoccerTrack **GT crops**. Team separation was visibly poor in one sample. | ByteTrack tracking, radar, homography on real video |
| SoccerTrack clip preparation: full decode, GT alignment | Adapter parity with upstream `main()` |
| Model download and hashing | Any output video, FPS, VRAM or coverage metric |
| Upstream unit tests (162) | Main Broadcast Camera clips (none assembled) |

## 4. Defects found at takeover

1. `tests/test_smoke.py::test_cli_persists_blocker_and_creates_output` **FAILED**. It relied on the license gate always blocking, which became stale once the weights were enabled. It also called `git -C <upstream>`, which cannot enter the reference checkout from this agent's sandbox (exit 128).
2. `RoboflowAdapter.prepare` used `git -C … status` for its integrity check. That fails for the same reason, so every real run would have crashed before inference.
3. Ultralytics writes its settings to `%APPDATA%\Ultralytics`, which is denied in the sandbox, so even `import ultralytics` failed. Fix: the documented `YOLO_CONFIG_DIR` environment variable, pointed at the project-local `.ultralytics/`.
4. Several docs were stale: THIRD_PARTY_LICENSES table row "BLOCKED; not downloaded", ARCHITECTURE "inference BLOCKED" and BASELINE_REPORT "BLOCKED". The models were in fact present and enabled.
5. `peak_ram_bytes` / `peak_vram_bytes` were never filled.

## 5. Decisions inherited from Codex (respected)

- Main Broadcast Camera is the official demo view. SoccerTrack panorama is benchmark only.
- Use the official Roboflow checkpoints for private local noncommercial evaluation only. No redistribution, no public deployment and no whole-project license.
- SoccerNet raw HQ / Tracking-RAW are NDA-gated and were not bypassed. Public GSR-2024 task archives are used selectively (HTTP range reads) under the SoccerNet research-use FAQ. Footage is not redistributed and not shown publicly.
- The upstream is never modified. The adapter stays a thin delegate.
- One run per process, because the SigLIP path is process-global.

## 6. Technical risks

- **License**: the checkpoints rely on the README's AGPL declaration, and there is no per-file notice. Any public demo or deployment needs clearance first. SoccerNet footage is research-only, which means the "demo" set is for **internal** demos only.
- **Calibration on broadcast**: upstream `render_radar` builds a homography from every keypoint with x,y > 1, without confidence filtering, RANSAC or a minimum-count guard. A frame with fewer than 4 keypoints raises an error, and wrong keypoints produce silently wrong coordinates. This is a Phase 04 target.
- **Team classification**: unsupervised SigLIP+UMAP+KMeans. It was poor on panorama crops and is still unmeasured on broadcast.
- **Hardware**: 6 GB VRAM with YOLOv8x at imgsz 1280, plus SigLIP. Throughput is far from real time.
- Upstream modes yield annotated frames only. Raw detections, tracks and coordinates are not exported (Phase 02).

## 7. Recommended fixes and next tasks (Phase 01 only)

1. Fix defects 1–3 with a work-tree-independent upstream integrity check, an updated test and `YOLO_CONFIG_DIR`.
2. Assemble 5 broadcast clips from 5 different matches plus challenge clips. Screen for cuts, review visually and record provenance.
3. Run all six unchanged upstream modes on each clip and keep the output videos and per-run JSON (FPS, peak RAM/VRAM).
4. Review the outputs visually and write down the failure modes honestly.
5. Update the baseline, state, roadmap, license and changelog docs. Reassess the Phase 01 Definition of Done.

Progress on these items in this session is recorded in §8, which is updated at the end of the session.

## 8. Session progress (2026-12-01)

All Phase 01 handover items and Definition of Done gates are now **COMPLETE**:

- **Defects fixed:** Replaced `git -C` upstream check with work-tree-independent `verify_upstream()` (`git --git-dir` + `ls-tree` + `hash-object`), updated `tests/test_smoke.py` + added `test_pinned_upstream_is_unmodified`, configured local `YOLO_CONFIG_DIR`, and added `peak_ram_bytes` / `peak_vram_bytes` telemetry to `backend/cv/pipeline/baseline.py`.
- **Main Broadcast Camera dataset:** Assembled and verified **5 demo clips from 5 distinct matches** (`SNGS-021`, `SNGS-060`, `SNGS-078`, `SNGS-097`, `SNGS-187`) + **1 challenge clip** (`SNGS-040`, harsh stadium shadow). All 6/6 passed 750/750 decode, 0 hard cuts, and 12-frame visual review. Wrote `datasets/manifest.json`, updated `datasets/ATTRIBUTION.md`, and added `tests/test_broadcast_dataset.py`.
- **Real 6-mode upstream baseline (`SNGS-060`):** All 6 unchanged upstream modes ran to PASS on RTX 3050 CUDA (`benchmarks/broadcast_baseline.json`); contact sheets extracted and visually reviewed in `outputs/baseline_reviews/`.
- **6-clip quantitative telemetry (4,500 frames):** Ran `scripts/measure_baseline_telemetry.py` across all 5 demo + 1 challenge clips (`benchmarks/baseline_telemetry.json`) and documented root causes in `docs/BASELINE_REPORT.md` and `docs/DECISIONS.md`.
- **Combined test suite:** **189 passed, 0 failed, 0 skipped** (including real-frame GPU inference test `test_real_frame_inference` on `SNGS-060`).
- **Phase 01 status:** **DONE**. Ready to begin Phase 02.
