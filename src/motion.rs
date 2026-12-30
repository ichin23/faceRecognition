use image::RgbImage;
use std::time::{Duration, Instant};

const THUMB_W: usize = 80;
const THUMB_H: usize = 60;

pub struct MotionGate {
    threshold: f32,
    force_check_interval: Duration,
    prev_thumb: Option<Vec<u8>>,
    last_trigger: Option<Instant>,
}

impl MotionGate {
    pub fn new(threshold: f32, force_check_interval: Duration) -> Self {
        Self {
            threshold,
            force_check_interval,
            prev_thumb: None,
            last_trigger: None,
        }
    }

    pub fn should_run_detector(&mut self, frame: &RgbImage, now: Instant) -> bool {
        let thumb = downsample_luma(frame);
        let trigger = match (&self.prev_thumb, self.last_trigger) {
            (None, _) | (_, None) => true,
            (Some(prev), Some(last)) => {
                if now.saturating_duration_since(last) >= self.force_check_interval {
                    true
                } else {
                    mean_abs_diff(prev, &thumb) >= self.threshold
                }
            }
        };

        self.prev_thumb = Some(thumb);
        if trigger {
            self.last_trigger = Some(now);
        }
        trigger
    }
}

fn downsample_luma(frame: &RgbImage) -> Vec<u8> {
    let fw = frame.width() as usize;
    let fh = frame.height() as usize;
    let mut out = vec![0u8; THUMB_W * THUMB_H];
    if fw == 0 || fh == 0 {
        return out;
    }
    let raw = frame.as_raw();
    for ty in 0..THUMB_H {
        let sy = (ty * fh) / THUMB_H;
        for tx in 0..THUMB_W {
            let sx = (tx * fw) / THUMB_W;
            let idx = (sy * fw + sx) * 3;
            let r = raw[idx] as u32;
            let g = raw[idx + 1] as u32;
            let b = raw[idx + 2] as u32;
            out[ty * THUMB_W + tx] = ((77 * r + 150 * g + 29 * b) >> 8) as u8;
        }
    }
    out
}

fn mean_abs_diff(a: &[u8], b: &[u8]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 255.0;
    }
    let sum: u64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| x.abs_diff(y) as u64)
        .sum();
    sum as f32 / a.len() as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn first_frame_always_triggers_detector() {
        let mut gate = MotionGate::new(4.0, Duration::from_secs(5));
        let frame = RgbImage::from_pixel(160, 120, Rgb([50, 50, 50]));
        assert!(gate.should_run_detector(&frame, Instant::now()));
    }

    #[test]
    fn identical_frames_skip_until_force_check_elapses() {
        let mut gate = MotionGate::new(4.0, Duration::from_secs(5));
        let frame = RgbImage::from_pixel(160, 120, Rgb([80, 80, 80]));
        let t0 = Instant::now();
        assert!(gate.should_run_detector(&frame, t0));
        assert!(!gate.should_run_detector(&frame, t0 + Duration::from_secs(2)));
        assert!(!gate.should_run_detector(&frame, t0 + Duration::from_secs(4)));
        assert!(gate.should_run_detector(&frame, t0 + Duration::from_secs(5)));
    }

    #[test]
    fn significant_frame_change_triggers_immediately() {
        let mut gate = MotionGate::new(4.0, Duration::from_secs(30));
        let frame1 = RgbImage::from_pixel(160, 120, Rgb([20, 20, 20]));
        let frame2 = RgbImage::from_pixel(160, 120, Rgb([120, 120, 120]));
        let t0 = Instant::now();
        assert!(gate.should_run_detector(&frame1, t0));
        assert!(gate.should_run_detector(&frame2, t0 + Duration::from_millis(200)));
    }
}
