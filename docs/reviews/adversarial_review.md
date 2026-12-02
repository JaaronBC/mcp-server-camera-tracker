COUNTER-UAS / INDEPENDENT REPOSITORY REVIEW
Counter-UAS Platform
Adversarial Repository Review
Source-of-truth verification | Detection and tracking | Security | Scope and readiness
Repository: mcp-server-camera-tracker
Assessment date: November 18, 2026
Decision summary
Readiness. Capable prototype / research integration testbed. Not substantiated as a reliable live drone-identification, metric-
depth, or operational threat-assessment system.
Primary concern. The active model resolver does not select the project’s custom drone model. Separately, an evidence
resolver accepts path-traversal references in a controlled local proof of concept.
Positive baseline. YOLO-to-ByteTrack wiring, multi-agent contracts, tracking-state publishing, evidence workflows, and
extensive unit-level scaffolding exist. Fifty-four selected local tests pass.
Deployment gate. Do not represent current outputs as confirmed drone identity, physical distance/altitude, or a validated
security threat until the corresponding validation gates pass.
Assessment boundaries
●
Git commit history, a raw diff, original issue tickets, pull requests, and acceptance criteria were not available for this
assessment; commit-specific source-of-truth verification therefore remains unverified.
●
Training recipes, data manifests, labels, model cards, and held-out performance artifacts were not available for this
assessment. Model weights were inventoried and hashed but not deserialized or executed.
●
No webcam, external provider, full test suite, or live UAV trial was executed. The repository instructions request explicit
approval for those actions.
Severity reflects likely impact if the present code path is used in the described system.
“Confirmed” means directly established from inspected code
or a contained proof;
“Gap” means missing implementation/evidence;
“Risk” is a realistic scenario requiring further test.
18 NOV 2026 • CODE-SNAPSHOT ASSESSMENT | 1
COUNTER-UAS / INDEPENDENT REPOSITORY REVIEW

1. Executive assessment
   Dimension Assessment Supporting fact
   Perception HIGH-RISK DEFECT Generic YOLO model selection; custom droneModel.pt not referenced at live
   inference.
   Persistent identity PARTIAL / DISABLED
   DEFAULT
   ByteTrack returns IDs; separate application registry and stable-ID presentation are
   feature-flagged off.
   Depth / geolocation PROXY ONLY 2D bounding-box image geometry; no stereo triangulation or verified altitude.
   Behavior / risk PARTIAL / NOT VALIDATED 2-point speed heuristic + narrative assessments; no protected-zone assessment
   pipeline.
   C2 workflow DEMO ONLY Radar/operator dashboard exists; no complete review/acknowledge/escalate
   workflow.
   Security CONCRETE FILE-
   BOUNDARY ISSUE Evidence references permit relative-path traversal to sibling JSON metadata.
   Reliability & scale NEEDS GATES Non-atomic JSON snapshots, file-log growth, simulated fallback, no live load
   benchmark.
   Maintainability SIGNIFICANT DRIFT Legacy dog README, conflicting stage definitions, duplicated models, deep
   wrapper chains.
   Evidence/test quality UNIT TESTS PRESENT;
   VALIDATION ABSENT
   54 targeted tests pass; no deployed model metrics, hard-negative evaluation, or
   end-to-end live proof.
   Ship/no-ship interpretation
   The requirement is to transform real or simulated observations into a trustworthy, explainable operational airspace picture.
   Current implementation should be presented as a prototype showing perception, tracking, agent collaboration and visualization
   —not as a confirmed drone classifier or operational counter-UAS decision-support capability. The most efficient next step is to
   repair model provenance and build a falsification-focused evaluation before adding further LLM autonomy.
   What to prioritize first
   ●
   Repair model selection with explicit, fail-closed custom checkpoint configuration and asserted class mapping; add a startup
   test that fails if the drone model is absent.
   ●
   Close evidence path traversal and add regression tests for ../, absolute-like paths, URL escaping, and symlink boundaries.
   ●
   Create a drone vs non-drone evaluation suite covering classroom/fire-alarm/shirt examples, sky clutter, birds, aircraft,
   occlusion and low-light scenes.
   ●
   Make relative-depth / synthetic estimates impossible to confuse with metric depth, physical speed, or live observations.
   ●
   Deliver minimum operator risk workflow with observable facts, uncertainty, zone context, human acknowledgment, and
   auditable actions.
2. Evidence inventory and review method
   Reviewed 194 repository items (including directories and binary assets), approximately 73.8k text lines across code/docs/tests,
   key runtime call sites, project guidance and selected unit tests. Findings are based on direct source inspection rather than
   project claims or the README alone. Binary weights were not loaded because checkpoint deserialization and live execution
   were outside this static/safe review.
   Artifact Verified inventory
   Production package agents/ with dashboard, tracking, observation, reasoning, orchestration modules; main.py and server.py.
   Test surface 60 test
   \_

- .py modules with approximately 795 test methods; quality varies and many use mocks.
  Weights
  YoloModels/droneModel.pt (5,453,338 bytes); two byte-identical yolo26s-depth.pt copies (26,764,887 bytes
  each).
  Video asset One repository MP4 (64,711,711 bytes); not a labeled detector-validation corpus.
  Workflow rules
  .github/copilot-instructions.md; phase2SKILL.md; tests/developmentRoadmap.md; architecture
  documentation.
  Missing primary sources
  Git history/diff, issue tickets, model training script, training run metadata, evaluation report, hardware
  calibration data, zone policy, or production deployment manifest were not available for review.
  Release and commit identification
  No verified release tag or Git commit identifier was available for this source assessment.
  18 NOV 2026 • CODE-SNAPSHOT ASSESSMENT | 2
  COUNTER-UAS / INDEPENDENT REPOSITORY REVIEW
  Verification performed
  ●
  Static compilation: python -m compileall -q agents main.py server.py tests tools captures/probes/stage2a_dry_probe.py —
  PASS.
  ●
  Selected isolated unit modules: 54 tests in 0.542 seconds — PASS. Includes geometry, calibration, coordinator behavior,
  frame transform, estimate proposals/validation, and evidence protection.
  ●
  Broader targeted imports: test_provider_call_budget could not load due to absent OpenAI SDK;
  test_tracking_identity_registry could not load due to absent Ultralytics. These are environment blockers, not demonstrated
  source-code failures.
  ●
  Security proof: synthetic evidence://detection/../probe_canary was accepted by TrackingEvidenceResolver and returned
  marker content from a JSON file outside refs/. No privileged or real user data was accessed.
  ●
  Not performed: camera/video inference, model loading, GPU profiling, endpoint calls, accuracy benchmarking, multi-
  process races, user acceptance, full regression suite, model provenance verification.
  18 NOV 2026 • CODE-SNAPSHOT ASSESSMENT | 3
  COUNTER-UAS / INDEPENDENT REPOSITORY REVIEW

3. Requirement-to-implementation contract matrix
   Status key: Present = directly supported in code; Partial = scaffold or prototype with important omissions; Absent = not located
   in inspected snapshot; Unverified = behavior asserted in notes but not established by artifacts.
   Requirement Status Directly observed evidence / limitation
   Detect drones from EO/IR or recorded
   data PARTIAL Camera/video input and YOLO inference exist; actual resolver points to generic
   model, not droneModel.pt.
   Track multiple objects and maintain
   identity PARTIAL ByteTrack persist=True and ID registry exist; durable registry off by default, no
   IDF1/HOTA run.
   Distinguish non-drones / classify drone
   type
   ABSENT /
   UNVERIFIED
   One-class detection assumption and no subtype label taxonomy or hard-
   negative evidence.
   Stereo / metric depth / altitude ABSENT No dual-camera calibration, sync, correspondence, triangulation or error budget
   located.
   Trajectory, velocity, behavior PARTIAL 2D history and two-point planar speed; no documented physical units without a
   valid mapping.
   Loitering, anomalous paths UNVERIFIED Reasoning prompts/hypotheses exist; no calibrated detector with measured
   false alarms.
   Protected-area proximity and risk ABSENT Roadmap Phase 5; no integrated zone policy/alert geometry with validated
   metrics.
   Explainable agent assessments PARTIAL Observation/reasoning schemas, provenance IDs, fallbacks; truth of narratives
   not independently verified.
   Multi-sensor fusion / Remote ID OPTIONAL / ABSENT Spec permits one sensing modality; no claim that fusion is implemented.
   Operator-facing airspace picture PARTIAL Live camera/radar/track detail UI; no durable acknowledgment and response
   lifecycle.
   Human decision support only PRESENT INTENT No autonomous physical neutralization path located; recommended to
   preserve.
   Data integrity & trustworthy availability PARTIAL Local state JSON+UDP, health checking; atomicity and simulation boundary
   gaps.
   Operational evaluation ABSENT No formal FP/hour, recall, ID switch, latency, depth/zone benchmark report.
   Source-of-truth conflicts
   ●
   README.md:1–3 calls the project a “Dog Behavior MCP Server,” while config.py:15 names a Counter-UAS dashboard.
   This is an incompatible product claim, not just branding.
   ●
   README.md:47–50 asserts agents/dashboard has been removed, yet agents/dashboard/tracking_loop.py and
   live_tracking_display.py are active runtime modules.
   ●
   phase2SKILL.md defines Phase 3 as latency/performance; tests/developmentRoadmap.md:47–48 defines Phase 3 as
   autonomous multi-agent tool calling. Neither is clearly designated canonical.
   ●
   docs/architecture_simplification_audit.md:66–71 describes a cleanup short-circuit. Current main.py:923–935 and runtime/
   app.py:83–108 independently attempt cleanup for both components; treat the older audit claim as outdated, not a current
   defect.
   ●
   Project notes report training on 50 videos, accuracy in real videos, use of UAVSwarm for training, and tracking of each
   drone. Those claims are not independently reproducible from the available training/evaluation evidence; model weights
   and test scaffolding alone do not prove them.
4. Detailed adversarial findings
   Findings are ordered by impact. Every item includes source location(s), the failure mechanism, a minimal remediation, and an acceptance test.
   “Gap”
   indicates an absence of evidence in the reviewed code, not proof that no alternative implementation exists elsewhere.
   F-01 Live inference does not select the drone detector
   P0 / CRITICAL | Confirmed code defect
   YoloModels/droneModel.pt; agents/dashboard/tracking*
   loop.py:395–404, 424–433, 1894–1896
   Why it matters. The resolver chooses local yolo11n.pt or yolov8n.pt and never uses the repository’s drone checkpoint. If
   ordinary COCO weights are selected, class index 0 denotes “person,” so detection classes=[0] can be semantically wrong for
   UAVs. The fallback name also permits model auto-download rather than proving local provenance.
   18 NOV 2026 • CODE-SNAPSHOT ASSESSMENT | 4
   COUNTER-UAS / INDEPENDENT REPOSITORY REVIEW
   Required change. Coordinate with the partner/model owner (phase2SKILL boundary). Make model path mandatory or
   explicitly configurable, validate file and hash, inspect loaded class names and task, and fail closed on unexpected class
   mapping. Log resolved checkpoint/version at startup.
   Acceptance / challenge test. Mock the model loader and assert path resolves to YoloModels/droneModel.pt; assert
   model.names[0] == drone label (or explicit mapping); test missing/incorrect checkpoint is a startup failure. Run held-out UAV/
   non-UAV clips only after approval.
   F-02 Evidence references escape their expected directory
   P0 / HIGH | Confirmed synthetic proof; access impact depends on trust boundary
   agents/tracking/evidence
   *
   store.py:735–756 (similar parser at 374–400); agents/observation/
   evidence
   _
   consumption.py:60–77
   Why it matters. Reference parser accepts “../” in an untrusted ref_id; \_load_metadata composes an unchecked filesystem
   path. Controlled test returned sibling JSON data from evidence://detection/../probe_canary; the result had valid=True and
   status=ok. The issue can reveal accessible JSON metadata if an attacker can influence resolver inputs.
   Required change. Allowlist reference ID characters and expected prefixes; reject separators, dots-as-segments and control
   bytes; resolve under refs root and enforce relative_to(root); apply same validation to envelope message_id and write paths.
   Treat local JSON metadata as untrusted input.
   Acceptance / challenge test. Test traversal, encoded separators, nested paths, symlinks, absolute paths and legitimate
   generated IDs; assert all outside-root resolutions are denied before reading. Restrict access to MCP/tools, evidence directories
   and service account.
   F-03 Low-confidence evidence trigger is unreachable
   P1 / HIGH | Confirmed logic contradiction
   agents/dashboard/tracking_
   loop.py:426–433; agents/tracking/frame
   _
   transformer.py:204–205
   Why it matters. Detection rejects inference scores below 0.65, yet tracking-candidate event generation requests
   “low_detection_confidence” only below 0.5. Under ordinary Ultralytics threshold semantics, the event cannot occur for retained
   detections. This masks useful uncertainty signals while leaving false positive behavior untuned.
   Required change. Use explicit per-purpose thresholds: detection admission, ByteTrack association, alert presentation and
   verification. Preserve low-score candidates where needed for verification without presenting them as validated drones; make
   trigger reachable or remove the misleading branch.
   Acceptance / challenge test. Boundary tests at 0.49/0.50/0.64/0.65/0.69/0.70, plus class mapping checks and scene-
   dependent precision/recall. Verify the verification queue receives expected ambiguous cases.
   F-04 Pseudo-depth can be mistaken for 3D position or physical speed
   P1 / HIGH | Confirmed mathematical mismatch
   agents/tracking/runtime
   _
   support.py:89–113; frame
   _
   transformer.py:51–61, 66–126; agents/coordinator.py:125–160, 194–
   209
   Why it matters. Depth is a weighted combination of box-bottom location and normalized box height: 0.7·vertical + 0.3·scale.
   This is a 2D heuristic, not stereo depth, range in meters or altitude. “Ground” uses bbox bottom/homography; airborne drones
   are not necessarily on the mapped ground plane. The speed gate >2.0 applies to whatever coordinate units arrive, including
   relative units.
   Required change. Split position into pixel/relative estimate/calibrated planar intersection/metric 3D, each with unit,
   confidence, provenance and validity. Never assign physical speed or threat severity from image-derived relative units.
   Implement stereo only after camera intrinsics/extrinsics, synchronization and measured triangulation error are established.
   Acceptance / challenge test. Create counterexample scenes: same drone varying bbox size with zoom; drone above/below a
   calibrated ground plane; target crossing at fixed range. Assert displayed metric range/altitude stays “unknown” without valid
   stereo or sensor measurement.
   18 NOV 2026 • CODE-SNAPSHOT ASSESSMENT | 5
   COUNTER-UAS / INDEPENDENT REPOSITORY REVIEW
   F-05 Recorded-video velocity depends on processing rate
   P1 / HIGH | Confirmed timestamp design / risk to behavior analyses
   agents/dashboard/tracking_
   loop.py:2062–2084, 2092–2110; agents/coordinator.py:125–140
   Why it matters. Video frames are processed sequentially without using frame presentation timestamps or FPS to advance
   event time. The timestamp after inference is wall-clock time. Identical footage processed on different hardware/inference loads
   will yield different calculated velocities, loitering durations and estimated approach times.
   Required change. Attach frame capture time or media presentation timestamp to every observation. Maintain distinct capture/
   event time, inference completion time and agent processing time. Use event-time for motion calculations and wall time for
   freshness/latency.
   Acceptance / challenge test. Run identical labeled video at different CPU/GPU speeds and with injected inference delays;
   measured displacement and motion-derived risk must remain invariant, within tolerance.
   F-06 Synthetic data may replace stalled live observations
   P1 / HIGH | Confirmed behavior with conditional operator-confusion risk
   agents/dashboard/radar
   _
   loop.py:108–134; agents/tracking/state
   \_publisher.py:24–71; agents/orchestration/tools/
   health.py:131–141
   Why it matters. Any camera error or live-frame gap >2 seconds activates moving synthetic tracks. The path labels
   simulation_fallback and simulated_data (good), but the default contract check classifies simulation as a warning unless
   require_live_pipeline=True. A slow GPU warm-up, blocked camera or crash can create apparent continued tracks in the demo.
   Required change. Split demonstration simulation from operational live mode; simulation must never publish to live alerts or
   live risk channels. Default live readiness should require real, fresh sensor provenance. Add visible persistent “SIMULATED —
   NOT LIVE” indicator and monotonic source run IDs.
   Acceptance / challenge test. Inject camera disconnect, 3-second inference pause and file end; assert alerts are suppressed,
   UI and API show degraded/live-unavailable, and no simulation track is assessed as actual UAV.
   F-07 ByteTrack IDs are not a proven drone identity
   P1 / HIGH | Verified implementation limitation; improvement gates missing
   agents/dashboard/tracking_
   loop.py:426–433; agents/dashboard/config.py:128–149; agents/tracking/
   identity*
   registry.py:46–84
   Why it matters. ByteTrack assigns track IDs based on detections, with potential switches and fragmentation under occlusion.
   The repository has a separate persistent identity registry and reassociation paths, but IDENTITY_REGISTRY_ENABLED and
   stable display feature flags default to false. An ID label is not proof of UAV identity or class.
   Required change. Display tracking confidence separately from semantic class confidence and app-level identity certainty.
   Default-on validated identity registry only after comparative tests; preserve explicit unknown/provisional status. Test re-entry,
   complete occlusion, crossing drones and camera movement.
   Acceptance / challenge test. Report IDF1, HOTA/MOTA, ID-switches per 1,000 track-minutes, fragmentation, re-association
   precision and latency using held-out annotated swarm sequences.
   F-08 Shared JSON snapshots can be torn during concurrent reads
   P1 / HIGH | Confirmed unsafe write/read pattern; race not load-reproduced
   agents/tracking/state
   \_publisher.py:13–15, 146–177; agents/reasoning/tools/
   *
   shared.py:231–239; agents/dashboard/
   radar
   _
   loop.py:135–152
   Why it matters. write_text truncates and rewrites shared radar JSON with no atomic replacement; reasoning loads using
   read_text/json.loads and does not catch decode errors at that site. Readers may see a partial file. Radar publisher also ignores
   OSError, making persistence failure hard to diagnose.
   Required change. Write temporary file in same directory, fsync as needed, os.replace atomically; include schema_version,
   snapshot sequence, writer run ID and capture age. Readers should tolerate missing/stale/bad snapshots with a clearly logged
   degraded status, not stale success.
   18 NOV 2026 • CODE-SNAPSHOT ASSESSMENT | 6
   COUNTER-UAS / INDEPENDENT REPOSITORY REVIEW
   Acceptance / challenge test. Concurrent writer/reader stress test at high frame rate; zero JSONDecodeError, monotonic
   snapshot generations, explicit failure counters and no silent state corruption.
   F-09 Long-running instrumentation grows without enforced retention
   P1 / HIGH | Confirmed unbounded path; capacity impact unmeasured
   agents/dashboard/config.py:18–21; agents/dashboard/radar
   _
   loop.py:104–156; agents/tracking/state
   _publisher.py:18–21,
   179–185; agents/orchestration/tools/ops.py:78–98
   Why it matters. At SIM_UPDATE_HZ=10, radar_depth_coverage_history.jsonl receives 10 entries/sec while running
   (~864,000 per day). Event reads split the entire file before retaining the last N lines, causing memory/latency to grow with log
   size. Although a manual pruning tool exists for some event logs, no automatic rotation is shown for the depth-coverage history.
   Required change. Apply time/byte-bounded rotation and retention to all capture/log artifacts; stream/tail event logs rather than
   read entire content; expose disk usage, dropped samples, data-retention status, and cleanup failures.
   Acceptance / challenge test. 24–72 hour synthetic run with disk quota, interrupted writes, log rotation and 100x event
   volume; bounded disk, memory and p95 cycle latency.
   F-10 Captured video frames can be sent to an LLM endpoint without a visible data-
   handling policy
   P1 / HIGH | Confirmed data flow / governance gap
   agents/tracking/agent
   _
   tracking.py:44, 732–777, 850–851, 929–946, 1623–1629; README.md:25–30
   Why it matters. The tracking agent embeds JPEG data in a chat request to a configured OpenAI-compatible endpoint when
   frame*reference is present and credentials are configured. The repository lacks an explicit operator consent, masking/
   redaction, retention, access logging policy or data classification for footage. This is a data-exposure boundary, not proof of
   current unauthorized access.
   Required change. Use an approved internal inference service or documented opt-in outbound policy; mask non-target
   persons/identifiers where feasible, require HTTPS and deployment trust review, and log only metadata, not raw frames. Fail
   closed when provider provenance is unknown.
   Acceptance / challenge test. Privacy test: a staged frame containing personal information must be blocked/redacted under
   restrictive policy; verify egress allowlist, endpoint audit trail and data deletion procedure.
   F-11 No reproducible proof of false-positive performance or training provenance
   P1 / HIGH | Evidence gap; not a demonstrated model defect
   YoloModels/droneModel.pt; repository MP4; tests/ (no dataset/train/eval manifest located); project notes (“50
   videos”)
   Why it matters. The reviewed repository contains one custom model checkpoint, but no training code/config, train-val-test
   split, hard-negative labels, confusion matrix, model card, metrics or checkpoint provenance. Accuracy in open-sky videos
   cannot establish reliability in classroom scenes with a fire alarm, shirt texture, birds or foreground clutter.
   Required change. Collect provenance for UAVSwarm subset and any additional 50 videos; prevent scene/flight leakage
   across train/test; include non-drone-only scenes and adversarial hard negatives. Report performance by background, size,
   range and camera.
   Acceptance / challenge test. Publish model version/hash, dataset and split manifests, precision-recall curves, recall at
   chosen FP/hour, calibration/abstention and independent blinded tests. Reject unsupported generalization claims.
   F-12 Threat/criticality lacks a validated zone-based decision contract
   P1 / HIGH | Scope gap
   agents/coordinator.py:184–220; tests/developmentRoadmap.md:195–215
   Why it matters. Current deterministic fallback labels rapid relative planar motion “requires_review” based on >2.0, with no
   zone intersection, authorization context, altitude, confidence bounds or documented false-alert rate. The roadmap explicitly
   defers trajectories and critical-area risk to later phases. Narrative LLM explanations cannot establish hostile intent.
   18 NOV 2026 • CODE-SNAPSHOT ASSESSMENT | 7
   COUNTER-UAS / INDEPENDENT REPOSITORY REVIEW
   Required change. Implement an evidence-first risk state machine: unknown/non-UAS; suspected UAS; verified observation;
   observed zone approach; observed entry; predicted entry with uncertainty; operator escalation. Keep threat severity distinct
   from identity and uncertainty; no autonomous countermeasure.
   Acceptance / challenge test. Scenario tests for normal corridor, crossing, loitering, camera movement, birds, miscalibration,
   authorized flight and missing sensor. Report alert precision/recall, lead time, uncertainty and operator audit trace.
   F-13 Operator interface is not a complete C2 workflow
   P1 / HIGH | Confirmed UX scope gap
   agents/dashboard/live
   *
   tracking*
   display.py:63–85; agents/dashboard/rendering.py; README.md:145–151, 203–207
   Why it matters. Current UI renders a camera/radar/track detail demo and navigation keys but lacks demonstrated alert
   queues, configured critical zones, event acknowledgment, evidence review, escalation notes, exportable incident records and
   operator authority roles. The dashboard is useful for research, but does not meet the full command-and-control workflow.
   Required change. Create an operator review queue showing track evidence, source quality, current assessment, alternative
   explanations and “unknown” states. Add acknowledge/dismiss/escalate actions with actor, timestamp, reason, and unchanged
   raw evidence; test accessibility.
   Acceptance / challenge test. Human-in-the-loop walkthrough: operator can identify uncertain object, request evidence,
   acknowledge an alert, document a response and replay the audit trail without physical intervention.
   F-14 Camera and worker lifecycle degrade silently or abruptly
   P2 / MEDIUM | Confirmed operational risk; no live reproduction
   agents/dashboard/tracking*
   loop.py:411–420, 1894–1904, 2191–2245; agents/dashboard/live
   _
   tracking_
   display.py:68–85;
   agents/tracking/evidence
   _
   store.py:84–90
   Why it matters. Webcam read errors retry in a loop while other inference errors break; there is no explicit camera
   reconnection policy or backoff circuit. Dashboard threads are daemonized and joined with only 2 seconds; evidence worker
   joins for 1 second. Slow shutdown could leave incomplete writes and misleading readiness.
   Required change. Define restart/recovery state machine with bounded exponential backoff, source generation and failure
   counters. Use staged drain for evidence queues and cancellable inference; publish explicit clean/incomplete shutdown status.
   Acceptance / challenge test. Inject 10% camera read failures, unplug/replug, hung inference, full evidence queue and
   SIGTERM during writes; assert bounded recovery/cleanup and no silent loss.
   F-15 Packaging and specifications are not reproducible
   P2 / MEDIUM | Confirmed artifact mismatch
   requirements.txt:1–74; uv.lock; root file inventory; README.md:5–44
   Why it matters. requirements.txt contains broad exact pins and uv.lock, but there is no pyproject.toml in the reviewed
   repository to tie a uv-managed project to the lock. Two identical depth checkpoints are present. There is no model license/
   provenance card, inference configuration snapshot or deterministic one-command smoke test.
   Required change. Choose a canonical dependency resolution workflow; validate reproducible install in CI on supported OS/
   Python. Deduplicate model assets, store hashes, model metadata, licensing/redistribution checks and runtime inference config.
   Pin tracker config as an artifact.
   Acceptance / challenge test. From a clean environment without network fallback for weights, install dependencies, assert
   model checksum, run deterministic smoke test, report Python/Ultralytics/Torch/platform versions.
   F-16 Documentation describes incompatible architectures and phases
   P2 / MEDIUM | Confirmed inconsistency
   README.md:1–3, 47–61, 240–268; phase2SKILL.md:80–104; tests/developmentRoadmap.md:47–48, 195–215
   Why it matters. The same package is presented as dog analytics, a removed dashboard package and counter-drone agent
   system. Phase 3 is latency optimization in one file but autonomous tools in another; obsolete architecture/audit statements may
   be mistaken for the present code. This undermines definition of done.
   18 NOV 2026 • CODE-SNAPSHOT ASSESSMENT | 8
   COUNTER-UAS / INDEPENDENT REPOSITORY REVIEW
   Required change. Write canonical architecture.md and current phase/acceptance matrix; archive or amend stale directions
   and mark historical audit findings fixed/not fixed. Retain authorship boundaries for the partner-owned detector.
   Acceptance / challenge test. New contributor setup challenge: independently describe exact entrypoint, model path, live-vs-
   demo boundary, active agents, data formats and phase exit gates from canonical docs alone.
   F-17 Maintainability and MCP interface surface obscure true ownership
   P2 / MEDIUM | Confirmed structural debt
   main.py; agents/orchestration/runtime/{core,callbacks,flow}.py; agents/orchestration/tools/
   {control,ops,metrics}.py; agents/coordinator.py; docs/architecture
   _
   simplification
   _
   audit.md:40–88
   Why it matters. Large cross-file callback chains, near-duplicate wrappers and overloaded classes named AgentCoordinator
   cause indirection. Orchestration and dashboard-prefixed alias APIs coexist; changes may be applied to the wrong place. This is
   not proof of incorrect output, but increases regression and onboarding risk.
   Required change. Define explicit module owners for acquisition, track state, evidence, reasoning, operator workflow. Keep a
   canonical tool schema and deprecated aliases with tests. Extract pure calculations and reduce pass-through layers only with
   behavior-preserving tests.
   Acceptance / challenge test. Contract snapshot tests for tool registration count/names and input/output schemas; onboarding
   task and modification-lead-time measurements.
   F-18 Untrusted UDP/metadata are insufficiently authenticated if deployment widens
   P2 / MEDIUM | Conditional security hardening gap
   agents/tracking/state
   \_publisher.py:82–101; agents/orchestration/tools/detect
   _
   objects.py:12–55; agents/dashboard/
   config.py:164–165
   Why it matters. Tracking frames are published over local UDP with no message authenticity, source sequencing or replay
   guard; consumer accepts any packet received at requested bind address and parses JSON. Loopback makes this principally a
   local trust-domain risk today; exposure changes if network bindings/proxies are broadened.
   Required change. Keep binding loopback for demo; prefer authenticated local IPC or signed/versioned messages with explicit
   max size, schema validation, source id, sequence and age. Restrict tools and filesystem permissions by role before remote
   deployment.
   Acceptance / challenge test. Spoofed/replayed/malformed UDP frame tests from a separate local process; verify source
   authentication or strict rejection and clear monitoring.
   F-19 No concurrency/load SLO proves real-time behavior
   P2 / MEDIUM | Missing benchmark and overload contract
   agents/tracking/evidence
   _
   store.py:75–77, 101–168; agents/dashboard/radar
   _
   loop.py:104–156; agents/dashboard/
   tracking\_
   loop.py:2056–2189; tests/developmentRoadmap.md:24–34
   Why it matters. The pipeline includes asynchronous evidence writes and some provider budgets, but per-frame inference plus
   work registration has no end-to-end SLO with camera latency, candidate counts, queue backlog, dropped frames and alert
   freshness under load. A 32-slot evidence queue can drop records; models and storage can saturate.
   Required change. Add monitored per-stage queues, bounded sampling/decimation, age-based discard, fair scheduling
   across tracks, and explicit overload state. Keep frame inference/render isolated from VLM/provider calls and cap per-track
   work.
   Acceptance / challenge test. Benchmark one/three cameras when supported, 1/5/20 drones, 10-minute overload, provider
   outage, disk full and abrupt restarts. Report capture-to-display p50/p95/p99, end-to-end alert time, FPS and drop rate.
5. Architecture challenge: what the system can legitimately claim
   A robust research architecture should separate detection confidence (“this pixel region resembles a drone”), track confidence
   (“these observations belong to one moving target”), characterization (“probable type, behavior and geometry”), security context
   (“where it is relative to authorized zones”), and response (“what human operator chooses”). Present code sometimes promotes
   18 NOV 2026 • CODE-SNAPSHOT ASSESSMENT | 9
   COUNTER-UAS / INDEPENDENT REPOSITORY REVIEW
   a synthetic or relative position into a physical-sounding assessment too early. Correct sequencing and confidence boundaries
   matter more than additional LLM prompts.
   Stage Required contract Current snapshot concern
   A. Sensor ingestion Sensor_id; capture/PTS; calibration; source status; raw
   provenance
   One active camera source, no stereo metadata or strict live/sim
   split.
   B. Detector Weights hash; class map; score/calibration; bbox;
   unknown option Wrong checkpoint resolution; class [0] semantics unchecked.
   C. Tracker Frame identity; stable track identity; confidence and
   occlusion state
   ByteTrack present, advanced identity optional and not validated
   live.
   D. Geometry Unit; coordinate frame; transform uncertainty and valid
   range
   Relative 2D geometry resembles distance and ground position.
   E. Behavior Speed/trajectory/loiter with event time and uncertainty Two-point wall-time-derived speed; no validated anomaly
   thresholds.
   F. Risk engine Zone context; policy; observed vs predicted; calibrated
   evidence Not in current integrated system; later roadmap phase.
   G. C2 interface Evidence, uncertainty, provenance, role, review and audit Visualization only; no complete action/acknowledge loop.
   Key architectural decisions to challenge
   ●
   Why use an LLM for track identity reassociation instead of a measured motion + appearance association baseline?
   Require ablation gains over ByteTrack and no corruption of the primary tracker.
   ●
   Why use monocular bbox position to feed physical threat assessment? The geometry is underdetermined for airborne
   objects. Accept “unknown” over fabricated range/altitude.
   ●
   Why is simulation fallback allowed in the same state path as live monitoring? Demo fallback must not accidentally create
   operational evidence or alerts.
   ●
   Why trigger agent reasoning before validating the detector’s class and source? One false detection should not turn into
   multiple confidence-boosting summaries.
   ●
   How is delayed model feedback prevented from overwriting newer state? Retain existing generation/freshness checks and
   verify under race and dropout scenarios before enabling optional reassociation.
   ●
   Where is the real-time SLO enforced? Use deterministic scheduling, queue deadlines and telemetry; provider budget limits
   are not sufficient for a safe end-to-end deadline.
6. Negative-test and adversarial evaluation protocol
   Benchmark using held-out clips and human-annotated ground truth. For repeatability, keep one immutable raw clip per scenario
   and log model hash, calibration and camera settings. Do not mix train and held-out footage from the same continuous scene or
   flight.
   Scenario / attack Expected observable result Metrics / assertion
   Classroom smoke detector / fire alarm / shirt
   texture
   Unknown / not UAV; no false incident False alarms/hour, precision at chosen
   threshold
   Clear sky drone, size 8–20 pixels Detect with uncertainty; avoid hallucinated identity Recall by bbox size, score calibration
   Birds, kites, aircraft, lights, distant dots Non-drone / ambiguous labels; review if uncertain False positives by object category
   Drone across trees, buildings, foreground
   objects
   Graceful occlusion, recover without identity pollution IDF1, HOTA, fragmentation, switch rate
   Two drones crossing / >10 simultaneous Track separate identities; admit unknown if ambiguous ID swaps, throughput, queue delay
   Camera shake / zoom / changing exposure No fabricated approach speed or depth Velocity drift, depth abstention
   Recorded replay at 0.25×–4× execution speed Event-time motion consistent Speed and trajectory equivalence test
   Camera offline for >3 sec / provider down Degraded, no live claims; recovered state correct Detection freshness, fallback integrity, p95
   restore
   Untrusted evidence path traversal / symlink Filesystem escape denied without metadata returned Path boundary unit + security regression
   Concurrent snapshot readers / writers No truncated reads or stale success
   0 decode errors; monotonically increasing
   seq
   Disk quota; evidence queue saturated Bounded resource use, explicit dropped evidence Disk, memory, evidence-drop count
   Zone approach vs authorized corridor /
   unknown coordinates
   Explainable risk state with operator review Alert precision/recall, time-to-alert, abstention
   Minimum quantitative release evidence
   ●
   Detection: AP50, precision-recall curve, recall by range/object size, independently measured false alarms per hour, and
   held-out indoor/outdoor negative scenes.
   18 NOV 2026 • CODE-SNAPSHOT ASSESSMENT | 10
   COUNTER-UAS / INDEPENDENT REPOSITORY REVIEW
   ●
   Tracking: IDF1, HOTA/MOTA, ID switches, track fragmentation, association recovery after occlusion, plus source/time-
   linked track logs.
   ●
   Depth and motion: metric error against measured ground truth if 3D sensor exists, uncertainty coverage, valid range,
   speed error versus capture timestamps, and explicit abstention otherwise.
   ●
   Risk/C2: false incident rate, missed zone entries, predicted-versus-observed separation, decision latency, operator
   agreement and audit completeness.
   ●
   Engineering: camera-to-render and observation-to-assessment p50/p95/p99 latency, FPS, dropped frames, evidence
   queue utilization, disk footprint, provider failure rate, recovery time.
7. Remediation roadmap and ownership
   Order Owner / deliverable Exit gate
   R0: Stop false
   claims
   Detection-model owner + runtime owner: checkpoint config, hard
   fail, model/class proof; secure evidence IDs
   Startup fails on wrong model; traversal tests fail closed;
   false live claims disabled.
   R1: Evidence ML owner: dataset manifests and hard-negative benchmark; core
   team: immutable sensor/event-time schema
   Reproducible negative and positive metrics; thresholds
   justified by FP/hour and recall.
   R2: Tracking Tracking owner: continuity/occlusion benchmarks, optional
   registry evaluation; separate source/session IDs
   IDF1/ID switch improvements demonstrated or feature
   remains off with known limits.
   R3: Physical
   context
   Geometry owner: calibrated 2D/3D approach, stereo only with
   hardware + sync + range ground truth
   Metric coordinates/altitude released only with error
   budget; unknown when unobservable.
   R4: Reasoning
   and C2
   Risk owner: zones, explainable finite states; UI owner: operator
   review and incident audit
   Repeatable benign/approach/entry scenarios; no
   autonomous intervention.
   R5: Hardening Platform owner: atomic snapshots, log rotation, egress policy,
   load and recovery CI
   SLO/load/retention/permissions verified; regression suite
   and runbook ready.
   Risk-scoring framework for the project (not an implemented claim)
   Risk must represent impact under uncertainty, not malicious intent inferred from visual motion. Recommended evidence-first
   fields: object_type_status (unverified/suspected/verified), sensor_integrity, provenance_age, position_frame, unit,
   position_uncertainty, velocity_uncertainty, zone_relationship, flight_authorization_status (known/unknown), event_type
   (observation/prediction), supporting_observations, conflicting_evidence, recommended_human_action, operator_decision and
   audit timestamps.
   Example policy: if class or sensor quality is inconclusive, record “needs verification”; if drone evidence is credible but no verified
   geometry exists, request monitoring/extra evidence; if a calibrated trajectory enters an operator-defined zone, produce
   “observed restricted-zone entry” with supporting coordinates; predicted entry must be explicitly hypothetical and uncertainty-
   bounded. An alert should recommend review, contacting authorized site personnel or documenting an incident—not automatic
   physical countermeasures.
8. Test strategy and CI blueprint
   ●
   Pure unit tests: boundary conditions for class filters and thresholds, coordinate units, speed event time, missing frames,
   no-data/simulation source, path sanitation, evidence metadata, model config and schema validators.
   ●
   Integration tests: camera/video replay through detector mock and actual custom checkpoint (separately), ByteTrack,
   identity registry, published state, reasoner and operator queue. Assert provenance across each hop.
   ●
   Race/fault tests: two writers and multiple readers, synthetic provider timeouts, stale results, full queues, evidence retention
   expiry, interrupted writes, directory permission failures, restart and corrupt snapshot recovery.
   ●
   Model QA: scene-disjoint positive/hard-negative data, labeled ground truth, confusion categories, calibration, repeated
   outdoor/indoor sessions and adversarial perturbations that remain physically realistic.
   ●
   Operations: 24–72 hour soak, config version report, dependency/scanned SBOM, least-privilege filesystem and MCP
   access, log redaction, incident review workflow. Live-provider and camera tests require authorization.
   Suggested pipeline. CI stage A: formatting/types/security lint + unit tests. B: deterministic integration tests and contract
   schema snapshots. C: offline replay performance on a fixed evaluation corpus. D: restricted authorized live hardware validation
   with measured latency and scenario evidence. Stage D is not a default CI job.
   18 NOV 2026 • CODE-SNAPSHOT ASSESSMENT | 11
   COUNTER-UAS / INDEPENDENT REPOSITORY REVIEW
9. Scope analysis: what is in, what is out
   Capability Recommended commitment Reason
   EO camera drone detector CORE / must validate Existing code path and repository custom weights; fixes
   fundamental correctness.
   Multi-drone tracking & ID continuity CORE / quantify Necessary for behavior and temporal assessment.
   Monocular relative position CORE, labeled as relative only Usable for display/relative motion without inventing 3D
   range.
   Stereo 3D range / altitude STRETCH, gated by hardware Two synchronized calibrated cameras and error budget
   are required.
   Drone type/model attribution STRETCH; default “unknown” No annotated subtype dataset or model evidence in the
   reviewed repository.
   Behavior/anomaly analysis CORE, conservative rules + uncertainty Can reason from trajectory with clear event-time and
   evidence limits.
   Zone risk / operator assessment CORE, modest MVP Project explicitly requires contextual assessment and an
   explainable operator workflow.
   RF / radar / Remote ID / acoustic fusion OUT OF MVP unless available Spec allows a deep single modality; fusion expands
   integration/test surface.
   Autonomous neutralization or electronic
   intervention OUT OF SCOPE Human-in-the-loop decision support and lawful/authorized
   response only.
   A successful minimum demonstration should show: (1) real, explicitly identified custom drone detector; (2) negative-scene
   abstention; (3) tracked objects with continuity uncertainty; (4) relative trajectories with no false metric claims; (5) operator-
   defined zone in a clearly documented coordinate system; (6) risk explanation grounded to observed evidence; (7) an operator
   acknowledgment/audit entry; and (8) safe degradation when source/model/provider is unavailable.
10. Final disposition
    Architecture. The layered tracking/observation/reasoning/orchestration concept is aligned with the project description, and
    there is meaningful contractual and testing infrastructure. However, the active perception configuration is not aligned with the
    team’s reported drone model, and the observable pipeline does not yet support trustworthy metric depth or threat assessment.
    Severity. Treat F-01 and F-02 as immediate blockers; F-03 to F-13 as pre-demo accuracy/safety or scope gates; F-14 to F-19
    as hardening and maintainability work. Exact criticality should be recalibrated against the intended MCP deployment trust
    boundary.
    Recommended grading / stakeholder statement. “We have a working multi-agent perception-and-tracking prototype with
    unit-tested geometry, coordination and evidence components. We have identified model-selection and safety issues, and we
    have not yet validated live drone discrimination, metric depth, or security risk.” This is both accurate and defensible.
    Evidence still required. Full repo Git history and diff, original issue acceptance criteria, model training metadata, UAVSwarm
    subset/splits and 50 video list, authorized hardware/dual-camera calibration, site zone policy, negative datasets, full
    dependencies and live performance results.
    Appendix A. Repository files reviewed and useful source anchors
    Purpose Primary source anchor
    Perception selection + tracker call agents/dashboard/tracking*loop.py:395–444; 1867–1905; 2037–2114
    Tracker/radar output agents/tracking/frame_transformer.py:35–61, 127–223
    Depth heuristic and position units agents/tracking/runtime_support.py:60–113; agents/tracking/geometry.py:14–35
    Calibration agents/tracking/calibration.py:17–75
    Identity lifecycle agents/tracking/identity_registry.py:46–84; dashboard/config.py:128–149
    Simulation + published state agents/dashboard/radar_loop.py:104–156; agents/tracking/state_publisher.py:13–21, 146–185
    Velocity/rule fallback agents/coordinator.py:91–161, 184–220
    Evidence path handling agents/tracking/evidence_store.py:374–400, 729–760; observation/evidence_consumption.py:60–
    77
    Evidence retention/worker agents/tracking/evidence_store.py:38–90, 101–168
    Agent outbound images agents/tracking/agent_tracking.py:722–777, 850–851, 929–946
    MCP and runtime control server.py; main.py:900–940; orchestration/runtime/app.py:69–109
    Standards and phase rules phase2SKILL.md; tests/developmentRoadmap.md; .github/copilot-instructions.md
    18 NOV 2026 • CODE-SNAPSHOT ASSESSMENT | 12
    COUNTER-UAS / INDEPENDENT REPOSITORY REVIEW
    Appendix B. External fact checks and limitations
    ●
    UAVSwarm dataset (official GitHub): thirteen scenes, >19 UAV types, 12,598 annotated images, and a single annotated
    UAV object category. This does not prove that the reviewed custom weights were trained on that dataset or include
    sufficient negatives. https://github.com/UAVSwarm/UAVSwarm-dataset
    ●
    Ultralytics tracking docs: ByteTrack uses association with no appearance ReID and persist=True carries track state across
    frames of the same stream. Tracker IDs are not ground-truth identity. https://docs.ultralytics.com/modes/track
    ●
    Ultralytics YOLO/COCO dataset docs: default COCO class 0 is person; custom model class indices depend on training
    metadata and must be validated at runtime. https://docs.ultralytics.com/datasets/detect/coco
    ●
    These links provide external context, not a substitute for source inspection or missing evaluation data. Library versions and
    linked documentation should be rechecked for the eventual deployment.
    Appendix C. Reproducible commands and captured results
    python -m compileall -q agents main.py server.py tests tools captures/probes/stage2a
    *
    dry*probe.py
    Result: PASS (syntax compilation only; does not establish runtime dependency availability).
    python -m unittest tests.test
    \_geometry tests.test
    *
    calibration tests.test
    _
    agent
    _
    coordinator
    tests.test
    _
    tracking_
    frame
    _
    transformer tests.test
    _
    tracking*
    estimate
    \_proposals
    tests.test
    *
    tracking*
    estimate
    *
    validation tests.test
    _
    tracking_
    evidence
    _protection
    \_phase1 -q
    Result: Ran 54 tests in 0.542s; OK. No webcam, model loading or external provider invocation.
    python -m unittest tests.test
    \_provider
    _
    call
    _
    budget -v
    Exploratory import blocker: ModuleNotFoundError: No module named openai. Not counted as a failing test assertion.
    python -m unittest tests.test
    _
    tracking*
    identity*
    registry -v
    Exploratory import blocker: ModuleNotFoundError: No module named ultralytics. Not counted as a failing test assertion.
    PoC: evidence://detection/../probe
    _
    canary -> TrackingEvidenceResolver(...).resolve
    _
    reference(...)
    Controlled result: valid=True, status=ok; metadata marker from a JSON file in evidence root but outside refs/. The synthetic test was contained
    entirely in a temporary directory. No actual sensitive file access attempted.
    Weight hashes for immutable inventory (not trust attestations)
    droneModel.pt: 485a0d35a33e1e13937ed72163e1bb0ea08f3b94f62086b3fa9f37086c0e793e
    yolo26s-depth.pt (both copies): 0ab8fa24504a5efa8dd8dd46870c25146ebd22508c64f5e29656e17c59bc24dd
    18 NOV 2026 • CODE-SNAPSHOT ASSESSMENT | 13
