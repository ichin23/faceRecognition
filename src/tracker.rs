use crate::quality::Rect;
use std::time::{Duration, Instant};

const MIN_MATCH_IOU: f32 = 0.25;
const MAX_CENTROID_RATIO: f32 = 0.8;
const UPGRADE_WINDOW_SECS: u64 = 3;
const UPGRADE_SHARPNESS_FACTOR: f64 = 1.5;

#[derive(Debug, Clone, Copy)]
pub struct TrackObservation {
    pub bbox: Rect,
    pub sharpness: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrackDecision {
    pub track_id: u64,
    pub should_send: bool,
    pub reason: &'static str,
}

struct Track {
    id: u64,
    bbox: Rect,
    created_at: Instant,
    last_seen: Instant,
    last_sent: Instant,
    last_sent_sharpness: f64,
    upgraded: bool,
}

pub struct FaceTracker {
    ttl: Duration,
    cooldown: Duration,
    next_id: u64,
    tracks: Vec<Track>,
}

impl FaceTracker {
    pub fn new(ttl: Duration, cooldown: Duration) -> Self {
        Self {
            ttl,
            cooldown,
            next_id: 1,
            tracks: Vec::new(),
        }
    }

    /// Marks active tracks as still seen during quiet frames skipped by `MotionGate`,
    /// preventing seated/stationary people from expiring before `force_check_secs` fires.
    pub fn keep_alive(&mut self, now: Instant) {
        for track in &mut self.tracks {
            track.last_seen = now;
        }
    }

    pub fn update(&mut self, observations: &[TrackObservation], now: Instant) -> Vec<TrackDecision> {
        // Prune expired tracks
        self.tracks
            .retain(|t| now.saturating_duration_since(t.last_seen) <= self.ttl);

        // Global descending-score matching: IoU matches (score in 1.25..2.0) always outrank
        // centroid-only matches (score in 0.2..1.0), preventing a newcomer from stealing a
        // neighbor's track just because it arrived earlier in confidence order.
        let mut pairs: Vec<(usize, usize, f32)> = Vec::new();
        for (obs_idx, obs) in observations.iter().enumerate() {
            let (cx, cy) = obs.bbox.center();
            let obs_diag = obs.bbox.diagonal();
            for (track_idx, track) in self.tracks.iter().enumerate() {
                let iou = obs.bbox.iou(&track.bbox);
                if iou >= MIN_MATCH_IOU {
                    pairs.push((obs_idx, track_idx, 1.0 + iou));
                    continue;
                }
                let (tx, ty) = track.bbox.center();
                let dist = ((cx - tx).powi(2) + (cy - ty).powi(2)).sqrt();
                let max_diag = obs_diag.max(track.bbox.diagonal()).max(1.0);
                let ratio = dist / max_diag;
                if ratio <= MAX_CENTROID_RATIO {
                    pairs.push((obs_idx, track_idx, 1.0 - ratio));
                }
            }
        }
        pairs.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));

        let mut matched_track_for_obs: Vec<Option<usize>> = vec![None; observations.len()];
        let mut claimed_tracks = vec![false; self.tracks.len()];
        for (obs_idx, track_idx, _score) in pairs {
            if matched_track_for_obs[obs_idx].is_none() && !claimed_tracks[track_idx] {
                matched_track_for_obs[obs_idx] = Some(track_idx);
                claimed_tracks[track_idx] = true;
            }
        }

        let mut decisions = Vec::with_capacity(observations.len());

        for (obs_idx, obs) in observations.iter().enumerate() {
            if let Some(idx) = matched_track_for_obs[obs_idx] {
                let track = &mut self.tracks[idx];
                track.bbox = obs.bbox;
                track.last_seen = now;

                let since_sent = now.saturating_duration_since(track.last_sent);
                let since_created = now.saturating_duration_since(track.created_at);

                if since_sent >= self.cooldown {
                    track.last_sent = now;
                    track.last_sent_sharpness = obs.sharpness;
                    track.upgraded = false;
                    decisions.push(TrackDecision {
                        track_id: track.id,
                        should_send: true,
                        reason: "cooldown_elapsed",
                    });
                } else if !track.upgraded
                    && since_created <= Duration::from_secs(UPGRADE_WINDOW_SECS)
                    && obs.sharpness >= track.last_sent_sharpness * UPGRADE_SHARPNESS_FACTOR
                {
                    track.last_sent = now;
                    track.last_sent_sharpness = obs.sharpness;
                    track.upgraded = true;
                    decisions.push(TrackDecision {
                        track_id: track.id,
                        should_send: true,
                        reason: "sharpness_upgrade",
                    });
                } else {
                    decisions.push(TrackDecision {
                        track_id: track.id,
                        should_send: false,
                        reason: "cooldown_active",
                    });
                }
            } else {
                let id = self.next_id;
                self.next_id += 1;
                self.tracks.push(Track {
                    id,
                    bbox: obs.bbox,
                    created_at: now,
                    last_seen: now,
                    last_sent: now,
                    last_sent_sharpness: obs.sharpness,
                    upgraded: false,
                });
                decisions.push(TrackDecision {
                    track_id: id,
                    should_send: true,
                    reason: "first_send",
                });
            }
        }

        decisions
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn obs(x1: f32, y1: f32, x2: f32, y2: f32, sharpness: f64) -> TrackObservation {
        TrackObservation {
            bbox: Rect { x1, y1, x2, y2 },
            sharpness,
        }
    }

    #[test]
    fn two_people_entering_back_to_back_both_send() {
        let mut tracker = FaceTracker::new(Duration::from_secs(2), Duration::from_secs(15));
        let t0 = Instant::now();

        let d1 = tracker.update(&[obs(20.0, 20.0, 100.0, 100.0, 80.0)], t0);
        assert_eq!(d1.len(), 1);
        assert!(d1[0].should_send);

        let d2 = tracker.update(
            &[
                obs(25.0, 22.0, 105.0, 102.0, 82.0),
                obs(300.0, 20.0, 380.0, 100.0, 90.0),
            ],
            t0 + Duration::from_millis(200),
        );
        assert_eq!(d2.len(), 2);
        assert_eq!(d2[0].track_id, d1[0].track_id);
        assert!(!d2[0].should_send);
        assert_ne!(d2[1].track_id, d1[0].track_id);
        assert!(d2[1].should_send);
    }

    #[test]
    fn seated_person_suppressed_until_cooldown_elapses() {
        let mut tracker = FaceTracker::new(Duration::from_secs(10), Duration::from_secs(15));
        let t0 = Instant::now();
        let box_a = obs(100.0, 100.0, 180.0, 180.0, 100.0);

        assert!(tracker.update(&[box_a], t0)[0].should_send);
        assert!(!tracker.update(&[box_a], t0 + Duration::from_secs(5))[0].should_send);
        assert!(!tracker.update(&[box_a], t0 + Duration::from_secs(10))[0].should_send);
        assert!(tracker.update(&[box_a], t0 + Duration::from_secs(16))[0].should_send);
    }

    #[test]
    fn sharper_frame_within_initial_window_triggers_single_upgrade_send() {
        let mut tracker = FaceTracker::new(Duration::from_secs(2), Duration::from_secs(15));
        let t0 = Instant::now();

        let d1 = tracker.update(&[obs(100.0, 100.0, 180.0, 180.0, 50.0)], t0);
        assert!(d1[0].should_send);

        let d2 = tracker.update(
            &[obs(102.0, 100.0, 182.0, 180.0, 120.0)],
            t0 + Duration::from_millis(500),
        );
        assert_eq!(d2[0].track_id, d1[0].track_id);
        assert!(d2[0].should_send);
        assert_eq!(d2[0].reason, "sharpness_upgrade");

        let d3 = tracker.update(
            &[obs(104.0, 100.0, 184.0, 180.0, 250.0)],
            t0 + Duration::from_millis(900),
        );
        assert!(!d3[0].should_send);
    }

    #[test]
    fn expired_track_pruned_after_ttl() {
        let mut tracker = FaceTracker::new(Duration::from_secs(2), Duration::from_secs(15));
        let t0 = Instant::now();
        let box_a = obs(100.0, 100.0, 180.0, 180.0, 90.0);

        let d1 = tracker.update(&[box_a], t0);
        let d2 = tracker.update(&[box_a], t0 + Duration::from_secs(3));
        assert_ne!(d2[0].track_id, d1[0].track_id);
        assert!(d2[0].should_send);
    }

    #[test]
    fn high_confidence_newcomer_does_not_steal_neighbor_track() {
        let mut tracker = FaceTracker::new(Duration::from_secs(2), Duration::from_secs(15));
        let t0 = Instant::now();

        // Face A enters on left -> track 1
        let d1 = tracker.update(&[obs(20.0, 20.0, 100.0, 100.0, 90.0)], t0);
        assert!(d1[0].should_send);

        // Next frame: Face B appears close beside A (within centroid radius) and arrives FIRST
        // (e.g., higher detector confidence), while Face A has high IoU with its own track.
        let d2 = tracker.update(
            &[
                obs(105.0, 20.0, 185.0, 100.0, 95.0), // Face B (newcomer)
                obs(22.0, 20.0, 102.0, 100.0, 90.0),  // Face A (existing)
            ],
            t0 + Duration::from_millis(300),
        );
        // Face B MUST be treated as new (should_send=true), Face A MUST keep track 1 (cooldown)
        assert!(d2[0].should_send);
        assert_ne!(d2[0].track_id, d1[0].track_id);
        assert_eq!(d2[1].track_id, d1[0].track_id);
        assert!(!d2[1].should_send);
    }

    #[test]
    fn seated_student_with_default_ttl_and_force_check_respects_cooldown() {
        use crate::motion::MotionGate;
        use image::{Rgb, RgbImage};

        // Defaults: force_check_secs=5, track_ttl_secs=2.0, track_cooldown_secs=15
        let mut gate = MotionGate::new(4.0, Duration::from_secs(5));
        let mut tracker = FaceTracker::new(Duration::from_secs(2), Duration::from_secs(15));
        let static_frame = RgbImage::from_pixel(160, 120, Rgb([100, 100, 100]));
        let seated = obs(40.0, 20.0, 120.0, 100.0, 90.0);
        let t0 = Instant::now();

        let mut sends = 0usize;
        for sec in 0..=16u64 {
            let now = t0 + Duration::from_secs(sec);
            if gate.should_run_detector(&static_frame, now) {
                let d = tracker.update(&[seated], now);
                if d[0].should_send {
                    sends += 1;
                }
            } else {
                tracker.keep_alive(now);
            }
        }
        // Sent at t=0s and t=15s ONLY (not at t=5s and t=10s!)
        assert_eq!(sends, 2);
    }
}
