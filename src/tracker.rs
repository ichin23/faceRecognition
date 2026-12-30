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

    pub fn update(&mut self, observations: &[TrackObservation], now: Instant) -> Vec<TrackDecision> {
        // Prune expired tracks
        self.tracks
            .retain(|t| now.saturating_duration_since(t.last_seen) <= self.ttl);

        let mut claimed_tracks = vec![false; self.tracks.len()];
        let mut decisions = Vec::with_capacity(observations.len());

        for obs in observations {
            let matched_idx = self.find_best_track(obs.bbox, &claimed_tracks);
            if let Some(idx) = matched_idx {
                claimed_tracks[idx] = true;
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
                claimed_tracks.push(true);
                decisions.push(TrackDecision {
                    track_id: id,
                    should_send: true,
                    reason: "first_send",
                });
            }
        }

        decisions
    }

    fn find_best_track(&self, bbox: Rect, claimed: &[bool]) -> Option<usize> {
        let (cx, cy) = bbox.center();
        let obs_diag = bbox.diagonal();

        let mut best_idx: Option<usize> = None;
        let mut best_score = 0.0f32;

        for (i, track) in self.tracks.iter().enumerate() {
            if claimed[i] {
                continue;
            }
            let iou = bbox.iou(&track.bbox);
            if iou >= MIN_MATCH_IOU {
                let score = 1.0 + iou;
                if score > best_score {
                    best_score = score;
                    best_idx = Some(i);
                }
                continue;
            }

            let (tx, ty) = track.bbox.center();
            let dist = ((cx - tx).powi(2) + (cy - ty).powi(2)).sqrt();
            let max_diag = obs_diag.max(track.bbox.diagonal()).max(1.0);
            let ratio = dist / max_diag;
            if ratio <= MAX_CENTROID_RATIO {
                let score = 1.0 - ratio;
                if score > best_score {
                    best_score = score;
                    best_idx = Some(i);
                }
            }
        }

        best_idx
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
}
