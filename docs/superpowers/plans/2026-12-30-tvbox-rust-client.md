# TV Box Rust CLI Client (`faceRecognition`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rewrite `faceRecognition` as a tiny, headless, statically-linked (`musl`) Rust CLI daemon for Armbian TV Boxes with USB webcams that detects faces locally, tracks them passively without blocking human flow, filters blur/size, and uploads padded JPEG crops over HTTPS to `faceRecognition-server`.

**Architecture:** Pure-Rust pipeline (`v4l` direct V4L2 ioctl → `MotionGate` with periodic heartbeat → `tract-onnx` UltraFace detector → per-face IoU/centroid `FaceTracker` → Laplacian sharpness + padded JPEG cropper → bounded-channel `reqwest` + `rustls` uploader thread). All heavy ML recognition stays on the server; the TV Box ships as a single ~10 MB static binary plus a ~1.2 MB ONNX model file.

**Tech Stack:** Rust (`cargo`), `clap` (CLI + env), `v4l` (pure-Rust Linux V4L2), `tract-onnx` (pure-Rust ONNX inference), `image` (JPEG decode/encode + resize), `reqwest` (`blocking`, `rustls-tls`, `multipart`, `json`), `chrono`, `tracing`, `ctrlc`, Docker/`cross` for Armbian `musl` cross-compilation, `systemd`.

**Spec:** `../faceRecognition-server/docs/superpowers/specs/2026-12-30-system-redesign-design.md`

## Global Constraints

- Zero Python, OpenCV, `dlib`, `libv4l`, `libonnxruntime.so`, or OpenSSL runtime dependencies on the TV Box; pure-Rust crate choices so static `musl` cross-compilation works for both `aarch64-unknown-linux-musl` and `armv7-unknown-linux-musleabihf`.
- Passive operation: must never interrupt people walking by; supports both doorway and whole-classroom placement via configurable ONNX model (`version-RFB-320.onnx` default, `version-RFB-640.onnx` optional) and per-face tracking (no global cooldown).
- Crop padding defaults to `0.35` (35% per side, clamped to frame bounds), minimum face size `48` px, default FPS cap `3.0`, force-check interval `5s`, track TTL `2.0s`, per-track cooldown `15s`, bounded upload queue capacity `12` (drops oldest when full), HTTP timeout `10s`.
- Upload contract matches `faceRecognition-server`: `POST {server_url}/api/v1/detections` with header `Authorization: Bearer {api_key}` and multipart fields `room`, `captured_at` (RFC 3339 UTC), and `image` (JPEG).
- Must never crash on USB webcam disconnect or internet outage: reconnect V4L2 with exponential backoff (`2s` → `30s`) and keep O(1) memory while offline.
- Remove legacy Python 3.10 venv (`bin/`, `lib64/`, `pyvenv.cfg`), `tkinter`/`pynput`/`pymongo` source files (`src/`, `requirements.txt`, `faceRecognition.log`, `.vscode/`), and update `.gitignore`.

## Review Focus

1. **Two people walking in back-to-back (no global cooldown starvation):** Per-face tracker must emit independent upload decisions for Face A and Face B even when they appear 200ms apart (pinned in Task 3).
2. **Stationary seated student with zero frame motion:** `MotionGate` must still trigger detection after `force_check_secs` elapses, while `FaceTracker` suppresses re-uploading that seated face until `track_cooldown_secs` elapses (pinned in Tasks 2 & 3).
3. **Face touching frame edges + blurry or tiny webcam detections:** `pad_and_clamp_bbox` must clamp safely to frame bounds without panicking, and `crop_and_encode_jpeg` must reject faces `< min_face_px` or blurry crops `< min_sharpness` (pinned in Task 2).
4. **Internet outage / slow server backpressure:** When the server is down or stalls, the bounded upload queue (cap 12) must drop the oldest crop without blocking capture or growing RAM, and resume delivering once the server recovers (pinned in Task 5).
5. **Corrupt MJPEG frame or USB webcam unplug/replug:** `V4lCamera` and the pipeline must ignore corrupt frames and reconnect via bounded exponential backoff (`2s` → `30s`) without panicking or exiting (pinned in Tasks 5 & 6).

---

## File Structure

- Clean up: remove `bin/`, `lib64/`, `pyvenv.cfg`, `requirements.txt`, `faceRecognition.log`, `.vscode/`, `images/`, `src/`; update `.gitignore`.
- `Cargo.toml` — Crate `face-recognition-client` with pure-Rust dependencies.
- `src/config.rs` — CLI flags + env vars (`Config`), validation, and defaults from spec.
- `src/motion.rs` — `MotionGate` (80×60 grayscale mean abs diff + `force_check_secs` timer).
- `src/quality.rs` — `Rect`, `pad_and_clamp_bbox`, `laplacian_variance`, `crop_and_encode_jpeg`.
- `src/tracker.rs` — `FaceTracker` (IoU + centroid matching, per-track TTL, per-track cooldown, single sharpness-upgrade re-send).
- `src/detector.rs` — `Detection`, `FaceDetector` trait, `UltraFaceDetector` (`tract-onnx` + preprocessing + NMS).
- `src/camera.rs` — `FrameSource` trait, `CameraError`, `Backoff`, `V4lCamera` (MJPEG preferred with YUYV→RGB fallback, auto-reconnect).
- `src/uploader.rs` — `UploadJob`, `UploadQueue` (bounded cap 12, drop-oldest), `spawn_uploader` background thread using `reqwest` (`rustls-tls`).
- `src/pipeline.rs` — `run_pipeline` (main loop + `--dry-run`) and `run_test_camera` diagnostic mode.
- `src/main.rs` — Entrypoint, `tracing` setup, `ctrlc` graceful shutdown.
- `models/README.md`, `scripts/download-models.sh` — Downloads UltraFace ONNX models (`version-RFB-320.onnx`, `version-RFB-640.onnx`).
- `scripts/build-armbian.sh` — Docker cross-compile script producing `aarch64-unknown-linux-musl` and `armv7-unknown-linux-musleabihf` release binaries.
- `deploy/face-recognition.service`, `.env.example`, `README.md`.

---

### Task 1: Repo Cleanup, Cargo Scaffold & CLI/Env Configuration

**Files:**
- Delete: `bin/`, `lib64/`, `pyvenv.cfg`, `requirements.txt`, `faceRecognition.log`, `.vscode/`, `src/` (old Python files)
- Modify: `.gitignore`
- Create: `Cargo.toml`, `.env.example`, `src/lib.rs`, `src/config.rs`
- Test: unit tests in `src/config.rs`

**Interfaces:**
- Produces:
  - `Config` struct in `src/config.rs` deriving `clap::Parser` with fields: `server_url: String`, `api_key: String`, `room: String`, `device: String` (`"/dev/video0"`), `width: u32` (`640`), `height: u32` (`480`), `fps: f32` (`3.0`), `model: PathBuf` (`"models/version-RFB-320.onnx"`), `model_input_width: usize` (`320`), `model_input_height: usize` (`240`), `confidence: f32` (`0.75`), `min_face_px: u32` (`48`), `min_sharpness: f64` (`40.0`), `crop_padding: f32` (`0.35`), `jpeg_quality: u8` (`85`), `motion_threshold: f32` (`4.0`), `force_check_secs: u64` (`5`), `track_ttl_secs: f32` (`2.0`), `track_cooldown_secs: u64` (`15`), `upload_timeout_secs: u64` (`10`), `dry_run: bool`, `test_camera: bool`, `test_camera_secs: u64` (`10`).
  - `Config::validate(&self) -> anyhow::Result<()>` (allows empty `server_url`/`api_key` when `--test-camera` or `--dry-run` is set; requires them in normal mode).

- [ ] **Step 1: Clean legacy Python files, update `.gitignore`, create `Cargo.toml` and `.env.example`**

Remove legacy files (`bin/`, `lib64/`, `pyvenv.cfg`, `requirements.txt`, `faceRecognition.log`, `.vscode/`, old `src/`). Add `/target`, `.env`, `models/*.onnx` to `.gitignore`.
Configure `Cargo.toml` with `default-features = false` on `reqwest` (`features = ["blocking", "rustls-tls", "multipart", "json"]`) and `v4l` (`features = ["v4l2"]` / direct ioctl, no `libv4l`), plus `tract-onnx`, `image` (`default-features = false, features = ["jpeg"]`), `clap` (`derive`, `env`), `chrono`, `tracing`, `tracing-subscriber`, `anyhow`, `ctrlc`.

- [ ] **Step 2: Write failing unit tests in `src/config.rs`**

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn parses_defaults_for_normal_mode() {
        let cfg = Config::try_parse_from([
            "face-recognition-client",
            "--server-url", "https://srv.example.com",
            "--api-key", "secret",
            "--room", "sala-101",
        ]).unwrap();
        assert!(cfg.validate().is_ok());
        assert_eq!(cfg.width, 640);
        assert_eq!(cfg.min_face_px, 48);
        assert_eq!(cfg.track_cooldown_secs, 15);
    }

    #[test]
    fn test_camera_mode_does_not_require_server_credentials() {
        let cfg = Config::try_parse_from([
            "face-recognition-client",
            "--test-camera",
        ]).unwrap();
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn normal_mode_rejects_missing_server_url_or_api_key() {
        let cfg = Config::try_parse_from([
            "face-recognition-client",
            "--room", "sala-101",
        ]).unwrap();
        assert!(cfg.validate().is_err());
    }
}
```

- [ ] **Step 3: Run tests to verify failure, implement `src/config.rs` and `src/lib.rs`, verify pass, and commit**

Run: `cargo test --lib config`
Expected: 3 passed.

```bash
git add -A
git commit -m "chore: replace legacy Python client with Rust scaffold and CLI config"
```

---

### Task 2: Motion Gate & Face Quality / Padded Crop / JPEG Encoding

**Files:**
- Create: `src/motion.rs`, `src/quality.rs`
- Modify: `src/lib.rs` (export `motion`, `quality`)
- Test: unit tests in `src/motion.rs` and `src/quality.rs`

**Interfaces:**
- Produces:
  - `MotionGate::new(threshold: f32, force_check_interval: Duration) -> Self` and `MotionGate::should_run_detector(&mut self, frame: &RgbImage, now: Instant) -> bool` in `src/motion.rs`.
  - `Rect { pub x1: f32, pub y1: f32, pub x2: f32, pub y2: f32 }` in `src/quality.rs`.
  - `pad_and_clamp_bbox(bbox: Rect, frame_w: u32, frame_h: u32, padding: f32) -> (u32, u32, u32, u32)` returning `(x, y, width, height)`.
  - `laplacian_variance(gray: &GrayImage) -> f64`.
  - `CropResult { pub jpeg: Vec<u8>, pub sharpness: f64, pub face_w: u32, pub face_h: u32 }`.
  - `crop_and_encode_jpeg(frame: &RgbImage, bbox: Rect, padding: f32, min_face_px: u32, min_sharpness: f64, jpeg_quality: u8) -> Option<CropResult>`.

- [ ] **Step 1: Write failing unit tests in `src/motion.rs` and `src/quality.rs`**

In `src/motion.rs`:
- `first_frame_always_triggers_detector`
- `identical_frames_skip_until_force_check_elapses` (verifies Review Focus #2: seated person with zero motion triggers again once `now >= last_check + force_check_interval`)
- `significant_frame_change_triggers_immediately`

In `src/quality.rs`:
- `pad_and_clamp_handles_edges_without_overflow` (bbox touching `(0, 0)` and `(frame_w, frame_h)` clamps cleanly — Review Focus #3)
- `sharp_checkerboard_has_higher_laplacian_than_flat_or_blurred_image`
- `crop_rejects_small_or_blurry_faces_and_encodes_valid_jpeg` (verifies tiny face `< 48px` returns `None`, flat/blurry face `< min_sharpness` returns `None`, sharp face returns `Some(CropResult)` whose `jpeg` starts with `0xFF, 0xD8` and decodes back with `image::load_from_memory` — Review Focus #3)

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib motion && cargo test --lib quality`
Expected: FAIL (modules not defined).

- [ ] **Step 3: Implement `src/motion.rs` and `src/quality.rs`**

`MotionGate`: downsample frame to `80×60` luminance (`(77*r + 150*g + 29*b) >> 8`), compute mean absolute difference against previous thumbnail; trigger if first frame, `mad >= threshold`, or `now.duration_since(last_run) >= force_check_interval`.
`quality`: standard 4-neighbor discrete Laplacian kernel (`[0, 1, 0; 1, -4, 1; 0, 1, 0]`) variance over the cropped grayscale patch; JPEG encode via `image::codecs::jpeg::JpegEncoder::new_with_quality`.

- [ ] **Step 4: Run tests and commit**

Run: `cargo test --lib motion && cargo test --lib quality`
Expected: all tests pass.

```bash
git add src/lib.rs src/motion.rs src/quality.rs
git commit -m "feat: add motion gate with heartbeat and sharpness-filtered JPEG cropper"
```

---

### Task 3: Per-Face IoU/Centroid Tracker (`FaceTracker`)

**Files:**
- Create: `src/tracker.rs`
- Modify: `src/lib.rs` (export `tracker`)
- Test: unit tests in `src/tracker.rs`

**Interfaces:**
- Consumes: `Rect` from `src/quality.rs`.
- Produces:
  - `TrackObservation { pub bbox: Rect, pub sharpness: f64 }`
  - `TrackDecision { pub track_id: u64, pub should_send: bool, pub reason: &'static str }`
  - `FaceTracker::new(ttl: Duration, cooldown: Duration) -> Self`
  - `FaceTracker::update(&mut self, observations: &[TrackObservation], now: Instant) -> Vec<TrackDecision>` (1-to-1 with `observations` order).

- [ ] **Step 1: Write failing unit tests in `src/tracker.rs`**

Tests:
- `two_people_entering_back_to_back_both_send`: Frame 1 has Face A on left → `should_send=true`; Frame 2 (200ms later) has Face A shifted slightly + Face B entering on right → Face A `should_send=false`, Face B `should_send=true` with distinct `track_id` (Review Focus #1).
- `seated_person_suppressed_until_cooldown_elapses`: Same bbox across 10s with `cooldown=15s` stays `should_send=false`; at `t=16s` returns `should_send=true` (Review Focus #2).
- `sharper_frame_within_initial_window_triggers_single_upgrade_send`: Track sent initially with sharpness `50.0`; 500ms later same track arrives with sharpness `120.0` (>= 1.5× initial and within first 3s of track, not yet upgraded) → triggers one upgrade `should_send=true`; subsequent sharper frame within cooldown stays `false`.
- `expired_track_pruned_after_ttl`: After `ttl` without sightings, track is removed and re-entering face gets a new `track_id` and `should_send=true`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib tracker`
Expected: FAIL.

- [ ] **Step 3: Implement `src/tracker.rs`**

Match observations greedily to active tracks by best IoU (`>= 0.25`) or normalized centroid distance (`<= 0.8 * max(diag_a, diag_b)`), update matched track bbox & `last_seen`, prune tracks older than `ttl`, and compute `should_send` per track (`first_send`, `sharpness_upgrade`, or `cooldown_elapsed`).

- [ ] **Step 4: Run tests and commit**

Run: `cargo test --lib tracker`
Expected: 4 passed.

```bash
git add src/lib.rs src/tracker.rs
git commit -m "feat: add per-face IoU/centroid tracker with cooldown and sharpness upgrade"
```

---

### Task 4: UltraFace ONNX Detector (`tract-onnx`) & Model Download Script

**Files:**
- Create: `src/detector.rs`, `models/README.md`, `scripts/download-models.sh`
- Modify: `src/lib.rs` (export `detector`)
- Test: unit tests in `src/detector.rs`

**Interfaces:**
- Consumes: `Rect` from `src/quality.rs`.
- Produces:
  - `Detection { pub bbox: Rect, pub confidence: f32 }`
  - `FaceDetector` trait: `fn detect(&self, frame: &RgbImage) -> anyhow::Result<Vec<Detection>>`.
  - `nms(detections: Vec<Detection>, iou_threshold: f32) -> Vec<Detection>`
  - `decode_ultraface_outputs(scores: &[f32], boxes: &[f32], num_anchors: usize, frame_w: u32, frame_h: u32, confidence_threshold: f32, iou_threshold: f32) -> Vec<Detection>`
  - `UltraFaceDetector::load(model_path: &Path, input_w: usize, input_h: usize, confidence_threshold: f32) -> anyhow::Result<Self>` implementing `FaceDetector`.

- [ ] **Step 1: Write failing unit tests for UltraFace preprocessing/postprocessing and NMS**

In `src/detector.rs`:
- `nms_suppresses_overlapping_lower_confidence_box_and_keeps_distinct_faces`: 2 overlapping boxes (IoU > 0.4) + 1 separate box → returns 2 boxes (highest confidence of pair + distinct box).
- `decode_ultraface_outputs_scales_normalized_boxes_and_filters_confidence`: synthetic UltraFace output tensors (`[bg, face]` pairs + `[x1, y1, x2, y2]` normalized `[0..1]`) produce pixel coordinates scaled to `(640, 480)` and drop below-threshold anchors.
- `load_missing_model_returns_helpful_error`: `UltraFaceDetector::load(Path::new("/nonexistent.onnx"), 320, 240, 0.75)` returns `Err` mentioning the missing path / download script.

- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test --lib detector`
Expected: FAIL.

- [ ] **Step 3: Implement `src/detector.rs`, `models/README.md`, and `scripts/download-models.sh`**

`UltraFaceDetector::load` builds an optimized `tract_onnx::onnx()` model with fixed input shape `(1, 3, input_h, input_w)` (`f32`).
`detect()` resizes `frame` to `(input_w, input_h)`, normalizes RGB channels to `(px - 127.0) / 128.0` in NCHW layout, runs `model.run(...)`, extracts `scores` (`[1, N, 2]`) and `boxes` (`[1, N, 4]`), and delegates to `decode_ultraface_outputs(..., iou_threshold=0.35)`.
Create `scripts/download-models.sh` (`chmod +x`) downloading `version-RFB-320.onnx` (and optionally `--640` for `version-RFB-640.onnx`) from the official UltraFace release into `models/`.

- [ ] **Step 4: Run tests and commit**

Run: `cargo test --lib detector`
Expected: 3 passed.

```bash
git add src/lib.rs src/detector.rs models/README.md scripts/download-models.sh
git commit -m "feat: add pure-Rust UltraFace ONNX detector via tract-onnx"
```

---

### Task 5: Resilient Bounded-Queue HTTP Uploader & V4L2 Camera Capture

**Files:**
- Create: `src/uploader.rs`, `src/camera.rs`
- Modify: `src/lib.rs` (export `uploader`, `camera`)
- Test: unit tests in `src/uploader.rs` and `src/camera.rs`

**Interfaces:**
- Produces:
  - `UploadJob { pub jpeg: Vec<u8>, pub room: String, pub captured_at: DateTime<Utc>, pub track_id: u64 }` in `src/uploader.rs`.
  - `UploadQueue` (`enqueue_drop_oldest(&self, job: UploadJob) -> bool` returning `true` if an older item was dropped) + `spawn_uploader(server_url: String, api_key: String, timeout: Duration, capacity: usize) -> (UploadQueue, JoinHandle<()>)`.
  - `FrameSource` trait in `src/camera.rs`: `fn next_frame(&mut self) -> Result<RgbImage, CameraError>`, `fn format_description(&self) -> String`.
  - `Backoff` struct (`2s` doubling to `30s`, `reset()`).
  - `yuyv_to_rgb(yuyv: &[u8], width: u32, height: u32) -> anyhow::Result<RgbImage>`.
  - `V4lCamera::open(device_path: &str, width: u32, height: u32) -> Result<Self, CameraError>` (negotiates `MJPG` first, falls back to `YUYV`, decodes to `RgbImage`).

- [ ] **Step 1: Write failing unit tests in `src/uploader.rs` and `src/camera.rs`**

In `src/uploader.rs`:
- `queue_drops_oldest_when_full_without_blocking`: enqueue 15 jobs into capacity-12 `UploadQueue` with no consumer; verify queue length is 12 and popped track IDs are `4..=15` (oldest 3 dropped — Review Focus #4).
- `uploader_posts_multipart_with_bearer_token_and_recovers_after_error`: spin up an ephemeral `std::net::TcpListener` mock HTTP server on `127.0.0.1:0` that returns `500` on request 1 and `200 {"faces_found":1,"results":[]}` on request 2; assert request headers contain `Authorization: Bearer test-key`, multipart contains `room` and `captured_at` and JPEG bytes, and worker stays alive after the `500` to deliver request 2 (Review Focus #4).

In `src/camera.rs`:
- `backoff_doubles_and_caps_at_30s_and_resets`: `2s → 4s → 8s → 16s → 30s → 30s`, then `reset()` returns `2s` (Review Focus #5).
- `yuyv_to_rgb_converts_valid_buffer_and_rejects_short_buffer`: converts a valid 2×2 YUYV buffer into a 2×2 `RgbImage`, rejects truncated slice.
- `decode_mjpeg_rejects_corrupt_bytes_without_panic`: corrupt bytes return `Err(CameraError::CorruptFrame(_))` (Review Focus #5).

- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test --lib uploader && cargo test --lib camera`
Expected: FAIL.

- [ ] **Step 3: Implement `src/uploader.rs` and `src/camera.rs`**

In `src/uploader.rs`: implement `UploadQueue` using `Arc<(Mutex<VecDeque<UploadJob>>, Condvar)>` with `capacity` (`pop_front` when full + `close()` for graceful shutdown). Worker thread uses `reqwest::blocking::Client::builder().timeout(timeout).build()` sending multipart form (`room`, `captured_at`, `image` as `face.jpg` `image/jpeg`) with `Authorization: Bearer {api_key}`.
In `src/camera.rs`: implement `V4lCamera` using `v4l::Device::with_path`, trying `FourCC::new(b"MJPG")` first and falling back to `FourCC::new(b"YUYV")`, streaming via `v4l::io::mmap::Stream`.

- [ ] **Step 4: Run tests and commit**

Run: `cargo test --lib uploader && cargo test --lib camera`
Expected: all tests pass.

```bash
git add src/lib.rs src/uploader.rs src/camera.rs
git commit -m "feat: add bounded-queue HTTP uploader and V4L2 camera capture"
```

---

### Task 6: Headless Pipeline, `--test-camera`, Signal Handling, Armbian `musl` Build & `systemd`

**Files:**
- Create: `src/pipeline.rs`, `src/main.rs`, `scripts/build-armbian.sh`, `deploy/face-recognition.service`, `README.md`
- Modify: `src/lib.rs` (export `pipeline`)
- Test: integration tests in `src/pipeline.rs`

**Interfaces:**
- Consumes: `Config`, `FrameSource`, `FaceDetector`, `MotionGate`, `FaceTracker`, `crop_and_encode_jpeg`, `UploadQueue`.
- Produces:
  - `run_pipeline_with<F, D>(config: &Config, open_camera: F, detector: &D, queue: Option<&UploadQueue>, stop: Arc<AtomicBool>) -> anyhow::Result<PipelineStats>`
  - `run_test_camera_with<F, D>(config: &Config, open_camera: F, detector: &D, stop: Arc<AtomicBool>) -> anyhow::Result<CameraTestReport>`

- [ ] **Step 1: Write failing integration tests in `src/pipeline.rs`**

Tests using fake `FrameSource` and fake `FaceDetector`:
- `pipeline_processes_frames_tracks_faces_and_enqueues_jpegs`: feeds 3 frames with 2 distinct sharp faces → verifies `enqueued == 2`, `frames_processed == 3`.
- `pipeline_recovers_from_corrupt_frame_and_camera_disconnect`: fake `FrameSource` returns `Err(CameraError::CorruptFrame)` then `Err(CameraError::Disconnected)` then valid frame on reopen → verifies pipeline reconnects and processes the valid frame without returning `Err` (Review Focus #5).
- `dry_run_mode_detects_without_enqueuing`: `dry_run=true` runs detector and quality checks with `queue=None` and reports `faces_detected > 0`, `enqueued == 0`.

- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test --lib pipeline`
Expected: FAIL.

- [ ] **Step 3: Implement `src/pipeline.rs`, `src/main.rs`, `scripts/build-armbian.sh`, `deploy/face-recognition.service`, and `README.md`**

In `src/main.rs`: parse `Config`, validate, initialize `tracing_subscriber`, register `ctrlc` handler setting `Arc<AtomicBool>` stop flag, load `UltraFaceDetector`, run either `run_test_camera_with` or `run_pipeline_with` (spawning `UploadQueue` when `!config.dry_run`), close queue and join uploader thread on shutdown.
In `scripts/build-armbian.sh` (`chmod +x`): Docker-based static `musl` cross-compile script supporting `aarch64` (`aarch64-unknown-linux-musl`) and `armv7` (`armv7-unknown-linux-musleabihf`), outputting binaries into `dist/`.
In `deploy/face-recognition.service`: hardened `systemd` unit (`Restart=always`, `RestartSec=5`, `SupplementaryGroups=video`, `EnvironmentFile=/etc/face-recognition/client.env`).
In `README.md`: step-by-step instructions for Armbian deployment, downloading UltraFace model, running `--test-camera` to calibrate placement/sharpness, and enabling the `systemd` service.

- [ ] **Step 4: Run full Rust test suite + release check and commit**

Run: `cargo test && cargo build --release`
Expected: all unit and integration tests pass and release binary compiles cleanly.

```bash
git add src/lib.rs src/pipeline.rs src/main.rs scripts/build-armbian.sh deploy/face-recognition.service README.md
git commit -m "feat: add headless pipeline, test-camera diagnostics, and Armbian deploy files"
```
