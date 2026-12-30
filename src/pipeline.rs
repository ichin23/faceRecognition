use crate::camera::{Backoff, CameraError, FrameSource};
use crate::config::Config;
use crate::detector::FaceDetector;
use crate::motion::MotionGate;
use crate::quality::crop_and_encode_jpeg;
use crate::tracker::{FaceTracker, TrackObservation};
use crate::uploader::{UploadJob, UploadQueue};
use anyhow::Result;
use chrono::Utc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tracing::{debug, info, warn};

const MAX_CONSECUTIVE_CORRUPT_FRAMES: u32 = 30;

#[derive(Debug, Default, Clone, PartialEq)]
pub struct PipelineStats {
    pub frames_processed: u64,
    pub faces_detected: u64,
    pub enqueued: u64,
    pub reconnects: u64,
}

#[derive(Debug, Default, Clone)]
pub struct CameraTestReport {
    pub format: String,
    pub frames_captured: u64,
    pub faces_detected: u64,
    pub max_sharpness: f64,
    pub min_sharpness: f64,
}

fn interruptible_sleep(duration: Duration, stop: &AtomicBool) {
    let deadline = Instant::now() + duration;
    while !stop.load(Ordering::Relaxed) {
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        let step = (deadline - now).min(Duration::from_millis(50));
        std::thread::sleep(step);
    }
}

pub fn run_pipeline_with<C, F, D>(
    config: &Config,
    mut open_camera: F,
    detector: &D,
    queue: Option<&UploadQueue>,
    stop: Arc<AtomicBool>,
) -> Result<PipelineStats>
where
    C: FrameSource,
    F: FnMut() -> std::result::Result<C, CameraError>,
    D: FaceDetector,
{
    let mut stats = PipelineStats::default();
    let frame_interval = Duration::from_secs_f32(1.0 / config.fps.max(0.1));
    let mut motion = MotionGate::new(
        config.motion_threshold,
        Duration::from_secs(config.force_check_secs),
    );
    let mut tracker = FaceTracker::new(
        Duration::from_secs_f32(config.track_ttl_secs.max(0.1)),
        Duration::from_secs(config.track_cooldown_secs),
    );
    let mut backoff = Backoff::new(Duration::from_secs(2), Duration::from_secs(30));

    let mut camera: Option<C> = None;
    let mut consecutive_corrupt: u32 = 0;

    while !stop.load(Ordering::Relaxed) {
        if camera.is_none() {
            match open_camera() {
                Ok(cam) => {
                    info!(format = %cam.format_description(), device = %config.device, "Camera opened");
                    backoff.reset();
                    consecutive_corrupt = 0;
                    camera = Some(cam);
                }
                Err(err) => {
                    let delay = backoff.next_delay();
                    warn!(error = %err, retry_secs = delay.as_secs(), "Failed to open camera; backing off");
                    interruptible_sleep(delay, &stop);
                    continue;
                }
            }
        }

        let loop_start = Instant::now();
        let cam = camera.as_mut().unwrap();
        let frame = match cam.next_frame() {
            Ok(frame) => {
                consecutive_corrupt = 0;
                frame
            }
            Err(CameraError::CorruptFrame(msg)) => {
                consecutive_corrupt += 1;
                if consecutive_corrupt >= MAX_CONSECUTIVE_CORRUPT_FRAMES {
                    let delay = backoff.next_delay();
                    warn!(
                        error = %msg,
                        count = consecutive_corrupt,
                        retry_secs = delay.as_secs(),
                        "Too many consecutive corrupt frames; reconnecting camera"
                    );
                    camera = None;
                    consecutive_corrupt = 0;
                    stats.reconnects += 1;
                    interruptible_sleep(delay, &stop);
                } else {
                    debug!(error = %msg, "Skipping corrupt camera frame");
                }
                continue;
            }
            Err(CameraError::Disconnected(msg)) | Err(CameraError::OpenFailed(msg)) => {
                let delay = backoff.next_delay();
                warn!(error = %msg, retry_secs = delay.as_secs(), "Camera disconnected; will reconnect");
                camera = None;
                consecutive_corrupt = 0;
                stats.reconnects += 1;
                interruptible_sleep(delay, &stop);
                continue;
            }
        };

        stats.frames_processed += 1;
        let now = Instant::now();
        if !motion.should_run_detector(&frame, now) {
            tracker.keep_alive(now);
            let elapsed = loop_start.elapsed();
            if elapsed < frame_interval {
                interruptible_sleep(frame_interval - elapsed, &stop);
            }
            continue;
        }

        let detections = match detector.detect(&frame) {
            Ok(dets) => dets,
            Err(err) => {
                warn!(error = %err, "Face detection error on frame");
                continue;
            }
        };
        stats.faces_detected += detections.len() as u64;

        let mut valid_crops = Vec::new();
        let mut observations = Vec::new();
        for det in detections {
            if let Some(crop) = crop_and_encode_jpeg(
                &frame,
                det.bbox,
                config.crop_padding,
                config.min_face_px,
                config.min_sharpness,
                config.jpeg_quality,
            ) {
                observations.push(TrackObservation {
                    bbox: det.bbox,
                    sharpness: crop.sharpness,
                });
                valid_crops.push(crop);
            }
        }

        let decisions = tracker.update(&observations, now);
        for (crop, decision) in valid_crops.into_iter().zip(decisions.into_iter()) {
            if !decision.should_send {
                continue;
            }
            if config.dry_run || queue.is_none() {
                info!(
                    track_id = decision.track_id,
                    reason = decision.reason,
                    face_w = crop.face_w,
                    face_h = crop.face_h,
                    sharpness = format!("{:.1}", crop.sharpness),
                    bytes = crop.jpeg.len(),
                    "[dry-run] Would upload face crop"
                );
                continue;
            }
            if let Some(q) = queue {
                let dropped = q.enqueue_drop_oldest(UploadJob {
                    jpeg: crop.jpeg,
                    room: config.room.clone(),
                    captured_at: Utc::now(),
                    track_id: decision.track_id,
                });
                if dropped {
                    warn!("Upload queue full (capacity 12); dropped oldest pending crop");
                }
                stats.enqueued += 1;
            }
        }

        let elapsed = loop_start.elapsed();
        if elapsed < frame_interval {
            interruptible_sleep(frame_interval - elapsed, &stop);
        }
    }

    Ok(stats)
}

pub fn run_test_camera_with<C, F, D>(
    config: &Config,
    mut open_camera: F,
    detector: &D,
    stop: Arc<AtomicBool>,
) -> Result<CameraTestReport>
where
    C: FrameSource,
    F: FnMut() -> std::result::Result<C, CameraError>,
    D: FaceDetector,
{
    let mut cam = open_camera().map_err(|e| anyhow::anyhow!("{e}"))?;
    let format = cam.format_description();
    info!(format = %format, secs = config.test_camera_secs, "Starting camera diagnostic test");

    let mut report = CameraTestReport {
        format,
        frames_captured: 0,
        faces_detected: 0,
        max_sharpness: 0.0,
        min_sharpness: f64::INFINITY,
    };

    let deadline = Instant::now() + Duration::from_secs(config.test_camera_secs.max(1));
    while Instant::now() < deadline && !stop.load(Ordering::Relaxed) {
        let frame = match cam.next_frame() {
            Ok(f) => f,
            Err(CameraError::CorruptFrame(msg)) => {
                warn!(error = %msg, "Corrupt frame during test");
                continue;
            }
            Err(err) => return Err(anyhow::anyhow!("{err}")),
        };
        report.frames_captured += 1;

        let dets = detector.detect(&frame)?;
        report.faces_detected += dets.len() as u64;
        for det in dets {
            if let Some(crop) = crop_and_encode_jpeg(
                &frame,
                det.bbox,
                config.crop_padding,
                1,
                0.0,
                config.jpeg_quality,
            ) {
                if crop.sharpness > report.max_sharpness {
                    report.max_sharpness = crop.sharpness;
                }
                if crop.sharpness < report.min_sharpness {
                    report.min_sharpness = crop.sharpness;
                }
                info!(
                    face_w = crop.face_w,
                    face_h = crop.face_h,
                    confidence = format!("{:.2}", det.confidence),
                    sharpness = format!("{:.1}", crop.sharpness),
                    jpeg_bytes = crop.jpeg.len(),
                    "Test detection"
                );
            }
        }
    }

    if !report.min_sharpness.is_finite() {
        report.min_sharpness = 0.0;
    }

    info!(
        format = %report.format,
        frames = report.frames_captured,
        faces = report.faces_detected,
        min_sharpness = format!("{:.1}", report.min_sharpness),
        max_sharpness = format!("{:.1}", report.max_sharpness),
        "Camera diagnostic complete"
    );

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detector::Detection;
    use crate::quality::Rect;
    use clap::Parser;
    use image::{Rgb, RgbImage};
    use std::collections::VecDeque;

    fn sharp_frame() -> RgbImage {
        let mut img = RgbImage::new(320, 240);
        for y in 0..240 {
            for x in 0..320 {
                let v = if (x / 2 + y / 2) % 2 == 0 { 230 } else { 20 };
                img.put_pixel(x, y, Rgb([v, v, v]));
            }
        }
        img
    }

    struct FakeSource {
        events: VecDeque<std::result::Result<RgbImage, CameraError>>,
        stop_on_empty: Arc<AtomicBool>,
    }

    impl FrameSource for FakeSource {
        fn next_frame(&mut self) -> std::result::Result<RgbImage, CameraError> {
            match self.events.pop_front() {
                Some(ev) => ev,
                None => {
                    self.stop_on_empty.store(true, Ordering::Relaxed);
                    Err(CameraError::CorruptFrame("end of test stream".into()))
                }
            }
        }

        fn format_description(&self) -> String {
            "320x240 (TEST)".into()
        }
    }

    struct FakeDetector {
        dets: Vec<Detection>,
    }

    impl FaceDetector for FakeDetector {
        fn detect(&self, _frame: &RgbImage) -> Result<Vec<Detection>> {
            Ok(self.dets.clone())
        }
    }

    fn test_config() -> Config {
        Config::try_parse_from([
            "face-recognition-client",
            "--server-url",
            "http://127.0.0.1:8000",
            "--api-key",
            "k",
            "--room",
            "sala-101",
            "--fps",
            "1000",
            "--force-check-secs",
            "0",
        ])
        .unwrap()
    }

    #[test]
    fn pipeline_processes_frames_tracks_faces_and_enqueues_jpegs() {
        let cfg = test_config();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_src = Arc::clone(&stop);
        let queue = UploadQueue::new(12);

        let detector = FakeDetector {
            dets: vec![
                Detection {
                    bbox: Rect { x1: 20.0, y1: 20.0, x2: 100.0, y2: 100.0 },
                    confidence: 0.95,
                },
                Detection {
                    bbox: Rect { x1: 200.0, y1: 20.0, x2: 280.0, y2: 100.0 },
                    confidence: 0.92,
                },
            ],
        };

        let mut opened = false;
        let stats = run_pipeline_with(
            &cfg,
            || {
                assert!(!opened);
                opened = true;
                Ok(FakeSource {
                    events: VecDeque::from([Ok(sharp_frame()), Ok(sharp_frame()), Ok(sharp_frame())]),
                    stop_on_empty: Arc::clone(&stop_src),
                })
            },
            &detector,
            Some(&queue),
            stop,
        )
        .unwrap();

        assert_eq!(stats.frames_processed, 3);
        assert_eq!(stats.enqueued, 2);
        assert_eq!(queue.len(), 2);
    }

    #[test]
    fn pipeline_recovers_from_corrupt_frame_and_camera_disconnect() {
        let cfg = test_config();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_src = Arc::clone(&stop);
        let queue = UploadQueue::new(12);

        let detector = FakeDetector {
            dets: vec![Detection {
                bbox: Rect { x1: 40.0, y1: 40.0, x2: 120.0, y2: 120.0 },
                confidence: 0.9,
            }],
        };

        let mut open_count = 0usize;
        let stats = run_pipeline_with(
            &cfg,
            || {
                open_count += 1;
                if open_count == 1 {
                    Ok(FakeSource {
                        events: VecDeque::from([
                            Err(CameraError::CorruptFrame("bad jpeg".into())),
                            Err(CameraError::Disconnected("usb unplugged".into())),
                        ]),
                        stop_on_empty: Arc::clone(&stop_src),
                    })
                } else {
                    Ok(FakeSource {
                        events: VecDeque::from([Ok(sharp_frame())]),
                        stop_on_empty: Arc::clone(&stop_src),
                    })
                }
            },
            &detector,
            Some(&queue),
            stop,
        )
        .unwrap();

        assert_eq!(open_count, 2);
        assert_eq!(stats.reconnects, 1);
        assert_eq!(stats.frames_processed, 1);
        assert_eq!(stats.enqueued, 1);
    }

    #[test]
    fn dry_run_mode_detects_without_enqueuing() {
        let mut cfg = test_config();
        cfg.dry_run = true;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_src = Arc::clone(&stop);

        let detector = FakeDetector {
            dets: vec![Detection {
                bbox: Rect { x1: 40.0, y1: 40.0, x2: 120.0, y2: 120.0 },
                confidence: 0.95,
            }],
        };

        let stats = run_pipeline_with(
            &cfg,
            || {
                Ok(FakeSource {
                    events: VecDeque::from([Ok(sharp_frame())]),
                    stop_on_empty: Arc::clone(&stop_src),
                })
            },
            &detector,
            None,
            stop,
        )
        .unwrap();

        assert!(stats.faces_detected > 0);
        assert_eq!(stats.enqueued, 0);
    }

    #[test]
    fn pipeline_reconnects_after_consecutive_corrupt_frames() {
        let cfg = test_config();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_src = Arc::clone(&stop);
        let queue = UploadQueue::new(12);
        let detector = FakeDetector { dets: vec![] };

        let mut open_count = 0usize;
        let stats = run_pipeline_with(
            &cfg,
            || {
                open_count += 1;
                if open_count == 1 {
                    let mut events = VecDeque::new();
                    for _ in 0..35 {
                        events.push_back(Err(CameraError::CorruptFrame("stuck".into())));
                    }
                    Ok(FakeSource {
                        events,
                        stop_on_empty: Arc::clone(&stop_src),
                    })
                } else {
                    Ok(FakeSource {
                        events: VecDeque::from([Ok(sharp_frame())]),
                        stop_on_empty: Arc::clone(&stop_src),
                    })
                }
            },
            &detector,
            Some(&queue),
            stop,
        )
        .unwrap();

        assert_eq!(open_count, 2);
        assert_eq!(stats.reconnects, 1);
        assert_eq!(stats.frames_processed, 1);
    }
}
