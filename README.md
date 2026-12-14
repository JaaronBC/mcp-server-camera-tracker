# MCP Camera Tracker

An MCP server and runtime for detecting, tracking and reasoning about drones in a live camera feed
or video file.

The pipeline has three layers:

1. **Perception.** A YOLO drone detector with timestamp-aware ByteTrack produces tracks. A CLIP
   classifier labels each new track with a likely drone model and its physical size.
2. **Agents.** LLM-backed Tracking, Observation and Reasoning agents look at the tracks and
   produce association proposals, behaviour summaries and assessments. A coordinator validates
   everything they return.
3. **Control plane.** An MCP server exposes the whole system as tools, so you can drive it from an
   MCP client such as Claude Desktop or from the bundled runtime (`main.py`).

A dashboard window shows the camera feed with overlays, a radar-style top-down view, and the
status of the tracks and the agents.

---

## Contents

- [Quick start](#quick-start)
- [Requirements](#requirements)
- [Setup](#setup)
- [Running](#running)
- [Drone detection and identification](#drone-detection-and-identification)
- [Configuration](#configuration)
- [MCP tools](#mcp-tools)
- [Output files](#output-files)
- [Ground-plane calibration](#ground-plane-calibration)
- [Testing](#testing)
- [Project layout](#project-layout)
- [Further documentation](#further-documentation)

---

## Quick start

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt   # or requirements-gpu.txt for NVIDIA GPUs

# Dashboard only (webcam):
python agents/dashboard/live_tracking_display.py

# Dashboard on a video file:
python agents/dashboard/live_tracking_display.py --video-path path\to\clip.mp4

# Full runtime (MCP server + dashboard + agent heartbeat):
python main.py
```

The LLM agents need an endpoint and API key (see [Configuration](#configuration)). Without them,
detection and tracking still work, and the agents fall back gracefully.

---

## Requirements

- Python 3.12 or newer
- A webcam or a video file
- Optional: an NVIDIA GPU with CUDA for faster inference
- Optional: Node.js/npm (for the MCP Inspector via `mcp dev`) and [`uv`](https://docs.astral.sh/uv/)
  (used in the Claude Desktop config below)
- Access to an OpenAI-compatible LLM endpoint, for the agent layer

---

## Setup

### Python environment

**Windows**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### GPU support (Windows + NVIDIA)

Install the CUDA builds of PyTorch instead:

```powershell
python -m pip install -r requirements-gpu.txt
```

Check that PyTorch can see the GPU:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

YOLO and CLIP both use CUDA device 0 when it is available and fall back to the CPU otherwise. The
dashboard logs which device it picked.

### LLM endpoint

Put these in your environment or in a `.env` file in the project root (`*.env` is git-ignored):

```dotenv
OPENROUTER_API_KEY=<your_api_key>
OPENAI_BASE_URL=https://128.171.10.83:9443/v1
```

If `OPENAI_BASE_URL` is unset, it defaults to `https://128.171.10.83:9443/v1`.

## Running

### Dashboard only

```powershell
python agents/dashboard/live_tracking_display.py [--video-path <file>]
```

This runs the capture, detection, tracking, radar and rendering loops without the MCP runtime.

**Dashboard controls**

| Key | Action                  |
| --- | ----------------------- |
| `q` | Quit                    |
| `n` | Select the next track     |
| `p` | Select the previous track |

The window shows:

- the camera feed with YOLO/ByteTrack boxes, track IDs and drone-model labels;
- a radar panel with track markers and short trails;
- a status line: camera, detector, active tracks, last observation and mapping mode;
- the latest validated assessment: status, label, handoff quality and freshness;
- a detail panel for the selected track: ID, timestamp, pixel position, ground estimate and
  quality flags;
- a header with rolling 120-frame timings: capture read, YOLO, post-processing, publish and frame
  age, plus the number of frames dropped before inference.

If the webcam or detector is unavailable, the radar switches to clearly labelled **simulated**
tracks, so the demo still runs.

### Full runtime

```powershell
python main.py
```

`main.py` launches `server.py` as an MCP stdio server and connects to it as a client. It runs
startup checks, starts the dashboard process through the `live_tracking` tool, and then runs a
periodic "agent ops" heartbeat. The heartbeat evaluates active tracks, logs events and prints
health summaries. It also runs the verification queue and the identity reassociation feedback
loops.

**CLI flags**

| Flag | Purpose |
| --- | --- |
| `--disable-agent-ops-heartbeat` | Don't run the periodic reasoning cycle |
| `--agent-ops-interval-seconds N` | Heartbeat interval |
| `--agent-ops-max-tracks N` | Maximum tracks evaluated per cycle |
| `--agent-ops-summary-every-cycles N` | Print a health summary every N cycles (`0` turns it off) |
| `--agent-ops-summary-window-size N` | Event window used for health summaries |
| `--handoff-degraded-warn-rate R` | Warning threshold for the degraded-handoff rate |
| `--handoff-degraded-critical-rate R` | Critical threshold for the degraded-handoff rate |
| `--disable-depth-coverage-summary` | Don't print the depth-coverage summary |
| `--depth-coverage-summary-every-cycles N` | Depth-coverage summary interval |
| `--depth-coverage-sample-limit N` | Sample window for the depth trend |
| `--no-startup-depth-snapshot` | Skip the one-off depth baseline at startup |
| `--quiet-startup-banner` | Don't print the startup banner |

Example:

```powershell
python main.py --agent-ops-interval-seconds 2.5 --agent-ops-max-tracks 4 --agent-ops-summary-every-cycles 3
```

### MCP server only

```powershell
python server.py          # stdio transport
mcp dev server.py         # with the MCP Inspector (needs Node.js)
```

---

## Drone detection and identification

### Detector

Live tracking loads the YOLO checkpoint returned by `resolve_model_path()` in
[agents/dashboard/tracking_loop.py](agents/dashboard/tracking_loop.py). That is currently
`YoloModels/droneModel.pt`, a lightweight drone checkpoint that is committed to the repo.
Inference settings:

- `conf=0.1` and `imgsz=640`, with no test-time augmentation;
- capped at **10 inference frames per second**;
- capture runs on its own thread and keeps only the newest frame, so stale frames are dropped
  rather than queued;
- video files are read at their reported frame rate;
- ByteTrack ([bytetrack.yaml](agents/dashboard/bytetrack.yaml)) moves motion prediction forward
  and expires lost tracks by capture timestamp, with a **1.5 s** retention window rather than a
  count of detector calls.

#### Alternative: YOLO11x drone detector

A larger single-class model is available
([Hugging Face](https://huggingface.co/doguilmak/Drone-Detection-YOLOv11x), via the
[Drone-Detection project](https://github.com/harshagarwalnyu/Drone-Detection)). It is git-ignored,
so you need to download it yourself:

```powershell
Invoke-WebRequest `
  -Uri "https://huggingface.co/doguilmak/Drone-Detection-YOLOv11x/resolve/main/weight/best.pt" `
  -OutFile "YoloModels\drone-yolo11x.pt"
```

Its SHA-256 is `8762f0759ddab1cdcf5a39fe95ff8ef676e90d0f4406394ce75ff50bb25aca4a`. To use it,
point `resolve_model_path()` at `drone-yolo11x.pt`.

On one unlabelled 341-frame 1080p clip on an RTX 5050, 640 px input found a drone in 341/341
frames at 28.0 ms/frame, and 960 px found one in 339/341 at 47.3 ms/frame. Because the clip has no
ground-truth labels, this is not a formal accuracy measurement. Validate against footage like
yours before you rely on it.

### Model identification (CLIP)

[agents/drone_identification.py](agents/drone_identification.py) runs an
[OpenCLIP](https://github.com/mlfoundations/open_clip) `ViT-B-32` (`laion2b_s34b_b79k`) zero-shot
classifier on padded crops of each track. It runs on a single background worker, so it never
blocks the tracking loop. The first run downloads the CLIP weights from Hugging Face.

Each track is identified from several crops, not just one (`AggregationConfig`):

- a track is sampled every 5 inference frames, up to 15 crops, and crops whose short side is
  under 64 px are skipped;
- per-crop class probabilities are combined as a weighted geometric mean, with each crop weighted
  by its size and sharpness;
- the result is **`unknown` (abstain)** unless the top model has a probability of at least 0.5
  and leads the runner-up by at least 0.2. These thresholds are provisional; see
  [docs/eval_baseline.md](docs/eval_baseline.md);
- a track stops being sampled once a confident decision has been stable for 5 samples. A track
  that is still abstaining keeps being sampled up to the limit.

The overlay always shows the current best estimate for each track.

Candidates: DJI Mini 4 Pro, Air 3, Mavic 3, Phantom 3 Professional, Phantom 4 and FPV; Autel EVO;
and Parrot Anafi. Each result has an `identification_level` of `exact_model`, `model_family` or
`unknown`, plus a confidence.

To measure accuracy, use the evaluation harness (`scripts/eval_drone_id.py`). It needs crops
labelled with the drone model, split by video; see [docs/eval_baseline.md](docs/eval_baseline.md).

When a model is recognised, the label includes its length from
[agents/drone_specifications.py](agents/drone_specifications.py). That file lists length, width and
height for each model, with source URLs. It also records whether each size was measured in flying
or folded configuration. For `model_family` matches, the label says that the base model's
dimensions were used.

To add a drone, add a `_DroneCandidate` to `_DRONE_CANDIDATES` and a matching entry to
`DRONE_SPECS`, using the same `model_id`.

---

## Configuration

Everything is optional except the LLM credentials.

### LLM agents

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | – | API key for the LLM endpoint |
| `OPENAI_BASE_URL` | `https://128.171.10.83:9443/v1` | OpenAI-compatible endpoint |
| `OBSERVATION_AGENT_MODEL` | `gpt-oss-120b` | Observation/behaviour agent model |
| `OBSERVATION_VISUAL_AGENT_MODEL` | `qwen-3.8-27b` | Visual verification model |
| `REASONING_AGENT_MODEL` | `gpt-oss-120b` | Reasoning/decision-support agent model |
| `DASHBOARD_AGENT_LLM_TIMEOUT_SECONDS` | `8.0` | Shared per-call timeout |
| `DASHBOARD_AGENT_LLM_RETRY_LIMIT` | `1` | Retries per call (`1` = up to 2 attempts) |
| `DASHBOARD_AGENT_LLM_RETRY_BACKOFF_SECONDS` | – | Delay between retries |
| `TRACKING_AGENT_REQUEST_TIMEOUT_SECONDS` | `1.0` | Tracking-agent (VLM) request timeout |
| `TRACKING_AGENT_MAX_OUTPUT_TOKENS` | `384` | Output-token cap |
| `OBSERVATION_AGENT_MAX_OUTPUT_TOKENS` | `448` | Output-token cap |
| `REASONING_AGENT_MAX_OUTPUT_TOKENS` | `512` | Output-token cap |
| `VERIFICATION_REQUEST_TIMEOUT_SECONDS` | `8.0` | Visual verification queue timeout |
| `TRACKING_SKILL_ENABLED` / `TRACKING_SKILL_PATH` | off | Load a system-prompt skill file for the tracking agent |
| `OBSERVATION_VISUAL_SKILL_PATH` | – | Override the visual-verification skill file |

### Provider call budget

`PROVIDER_CALL_BUDGET_ENABLED` and `PROVIDER_CALL_BUDGET_TOTAL_LIMIT` put a hard limit on the total
number of LLM calls. This is useful for long unattended runs. The `PROVIDER_CALL_BUDGET_*_PATH`
variables move the budget's state, log and lock files.

### User experience improvements
The following drive contains several drone videos to test the program:
Videos: https://drive.google.com/drive/folders/1GYsM96Twc2AP8u6inUcszxpK3l-PkEsZ?usp=sharing 
Download the videos and input path when prompted by the console
The sample video provides a consistent input source for demonstrating and evaluating the application without requiring access to a physical webcam.

The following yolo11x model improves the performance of the program through a more trained setup. Switch from the default yolo model (YoloModels/droneModel.pt) and change line 491 in agents/tracking_loop.py to use the better model.
Accessible here: https://drive.google.com/file/d/1OnoUD0Ut2KmPbc9ZkeFtK0BUABd2RySn/view?usp=sharing 

### Dashboard

| Variable | Default | Purpose |
| --- | --- | --- |
| `DASHBOARD_MAX_GROUND_Z` | `20.0` | Radar depth (away-from-camera) range |
| `DASHBOARD_RADAR_STATE_MAX_AGE_SECONDS` | – | Maximum age of radar state that the reasoning tools accept |

Example:

```bash
OBSERVATION_AGENT_MODEL=gpt-oss-120b DASHBOARD_AGENT_LLM_TIMEOUT_SECONDS=10 python main.py
```

On PowerShell, set each variable first with `$env:NAME = "value"`.

---

## MCP tools

The server is registered as **"Object Behavior Assistant"**
([agents/registry.py](agents/registry.py)). Most control-plane tools come in two forms with the
same behaviour: `orchestration_*` (the canonical name) and `dashboard_*` (kept for compatibility).
The table lists the `dashboard_*` form.

**Lifecycle**

| Tool | Description |
| --- | --- |
| `live_tracking(video_path=None)` | Start the dashboard process on the webcam or a video file |
| `start_dashboard_demo()` / `stop_dashboard_demo(force=False)` | Start or stop the dashboard process |
| `dashboard_demo_status()` | Whether it is running, plus its PID and exit code |
| `start_dashboard_and_wait_ready(...)` | Start, then wait for fresh observations |
| `stop_dashboard_and_confirm(...)` | Stop, then confirm the process has exited |
| `restart_dashboard_and_wait_ready(...)` | Stop, confirm, start and wait |
| `dashboard_lifecycle_status(...)` | Combined process, health and calibration snapshot, with a ready flag |
| `dashboard_bootstrap(calibration=None, ...)` | Optionally apply calibration, then start or restart and return the lifecycle snapshot |

**Health and metrics**

| Tool | Description |
| --- | --- |
| `dashboard_health_status()` | Camera and detector status, mapping mode, track count, observation age |
| `wait_for_dashboard_ready(...)` | Poll until observations are fresh |
| `verify_dashboard_pipeline_contract(...)` | Check freshness, simulation mode, track schema and coordinate units |
| `dashboard_latency_continuity_metrics()` | Update latency and tracking continuity |
| `dashboard_depth_coverage_metrics(sample_limit=50)` | Relative-depth coverage and its trend |
| `dashboard_tracking_quality_report(...)` | Combined quality report |
| `detect_objects(...)` | Read the latest detections from the UDP stream |

**Agents**

| Tool | Description |
| --- | --- |
| `simulate_visual_tracking_association(detections, ...)` | Run the tracking agent; returns validated association updates |
| `simulate_observation_summary(track_id)` | Observation/behaviour summary for a track |
| `simulate_reasoning_assessment(track_id, ...)` | Reasoning assessment, with an optional evidence request |
| `simulate_evidence_request(track_id, reason)` | Bounded evidence request |
| `get_tracking_visual_evidence(...)` / `verify_tracking_visual_evidence(...)` | Fetch or independently verify packaged visual evidence for a track |

**Agent ops**

| Tool | Description |
| --- | --- |
| `run_reasoning_cycle_and_log(...)` | Evaluate active tracks and append the results to the event log |
| `get_recent_agent_events(limit=20)` | Read recent events |
| `summarize_agent_event_health(window_size=100)` | Success and error rates, latency percentiles, label counts |
| `prune_agent_event_log(...)` | Trim the event log, optionally archiving what was removed |

**Calibration**

`set_ground_plane_calibration(calibration)`, `get_ground_plane_calibration()`,
`validate_ground_plane_calibration()`, `clear_ground_plane_calibration()`

---

## Output files

Runtime output is written to `captures/`, which is git-ignored apart from `captures/probes/`.

| File | Contents |
| --- | --- |
| `latest_tracking_frame.json` | Latest detections and tracks |
| `latest_radar_state.json` | Radar state: tracks, tracking-agent observation, coordinate system, `relative_depth_coverage` |
| `radar_depth_coverage_history.jsonl` | Depth-coverage trend samples |
| `agent_events.jsonl` | Per-track agent events: status, latency, handoff validation |
| `latest_verification_queue_*.json` | Visual verification submissions and results |
| `operator_tracking_feedback.json` | Feedback from verification to tracking |
| `tracking_evidence/` | Packaged frames and evidence envelopes |
| `ground_plane_calibration.json` | Optional calibration (see below) |

The dashboard also sends each frame as UDP JSON to `127.0.0.1:5005`, in the form
`{"time": <unix-seconds>, "detections": [...]}`. `detect_objects` and `main.py` read from this
stream.

**Coordinate semantics.** Pixel coordinates are image-plane measurements. `relative_depth` is an
image-geometry estimate from `0.0` (near) to `1.0` (far), marked with the quality flag
`relative_depth_estimate:image_geometry`. Calibrated ground-plane positions are labelled
separately. Uncalibrated estimates are never presented as true 3D world positions.

---

## Ground-plane calibration

If `captures/ground_plane_calibration.json` exists and is valid, ground positions are mapped with
a homography. Otherwise the dashboard falls back to a relative mapping derived from the image and
labels it as such. You can supply either of these formats.

**Point correspondences** (at least 4):

```json
{
  "image_points":  [[120, 460], [540, 460], [610, 320], [60, 320]],
  "ground_points": [[-3.0, 1.0], [3.0, 1.0], [3.5, 9.0], [-3.5, 9.0]],
  "ground_coordinate_unit": "meters"
}
```

**An explicit 3×3 homography:**

```json
{ "matrix": [[...], [...], [...]], "ground_coordinate_unit": "meters" }
```

You can also manage calibration through the calibration MCP tools.

---

## Testing

The default test run uses mocked model responses and doesn't need network access:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

Live checks against the LLM endpoint are opt-in and need `OPENROUTER_API_KEY`:

```bash
RUN_LIVE_LLM_TESTS=1 python -m unittest tests.test_orchestration_reasoning_live_llm -v
```

Diagnostic scripts in [tools/](tools/) (run them as modules, for example
`python -m tools.tracking_agent_latency_diagnostic`):

- `tracking_agent_baseline_runner.py`: baseline runs for the tracking agent
- `tracking_agent_latency_diagnostic.py`: latency profiling for the tracking agent
- `tracking_agent_phase1_validation.py`: phase-1 validation harness
- `vision_model_compatibility_probe.py`: checks whether an endpoint model accepts image input

---

## Project layout

```text
main.py                     Runtime entry point: MCP client, startup checks, agent-ops heartbeat
server.py                   MCP server: imports every tool module and runs the stdio server
agents/
  registry.py               Shared MCPServer instance
  contracts.py              Typed contracts between agents
  coordinator.py            Validates agent proposals and hand-offs
  llm_call.py               Shared LLM client helpers (model, timeout and retry resolution)
  provider_call_budget.py   Global LLM call budget
  latency_instrumentation.py
  drone_identification.py   CLIP drone-model classifier (async, per track)
  drone_specifications.py   Physical dimensions for each drone model
  dashboard/                Capture, YOLO and ByteTrack, radar, rendering (separate process)
  tracking/                 Tracking agent, identity registry, evidence packaging, geometry
  observation/              Observation agent, visual evidence verification
  reasoning/                Reasoning agent and its MCP tool wrappers
  orchestration/            Control-plane tools and the runtime used by main.py
skills/                     System-prompt skill files for the agents
docs/                       Architecture notes
tools/                      Diagnostic and benchmark scripts
tests/                      unittest suite
YoloModels/                 Detector checkpoints
```

### Pipeline trace (frame to assessment)

1. **Capture and track.** `run_live_tracking_loop` in
   [agents/dashboard/tracking_loop.py](agents/dashboard/tracking_loop.py) runs YOLO and ByteTrack,
   builds per-track evidence and submits new tracks for CLIP identification.
2. **Tracking agent.** `LLMVisualTrackingAgent` in
   [agents/tracking/agent_tracking.py](agents/tracking/agent_tracking.py) proposes associations for
   selected frames. The coordinator validates them and keeps YOLO detections as the primary
   measurements.
3. **Shared state.** `run_radar_loop` in
   [agents/dashboard/radar_loop.py](agents/dashboard/radar_loop.py) writes
   `latest_radar_state.json`.
4. **Observation and reasoning.** In
   [agents/reasoning/tools/_shared.py](agents/reasoning/tools/_shared.py), `_load_radar_state` and
   `_ingest_latest_tracks` load the state, `_build_observation_llm_input` builds the Observation
   agent's input, and `_build_reasoning_handoff_payload` checks the supporting observation IDs
   before the Reasoning agent runs.
5. **Ops log.** `run_reasoning_cycle_and_log` in
   [agents/orchestration/tools/ops.py](agents/orchestration/tools/ops.py) appends the results to
   `agent_events.jsonl`.

---

## Further documentation

- [docs/main_runtime_execution_flow.md](docs/main_runtime_execution_flow.md): a detailed walk
  through what `main.py` does at startup and while running
- [docs/architecture_simplification_audit.md](docs/architecture_simplification_audit.md)
- [skills/independent-track-verification/SKILL.md](skills/independent-track-verification/SKILL.md):
  the contract for visual verification
- [tests/developmentRoadmap.md](tests/developmentRoadmap.md)
