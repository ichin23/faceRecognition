use chrono::{DateTime, Utc};
use reqwest::blocking::multipart::{Form, Part};
use reqwest::blocking::Client;
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;
use tracing::{info, warn};

#[derive(Debug, Clone)]
pub struct UploadJob {
    pub jpeg: Vec<u8>,
    pub room: String,
    pub captured_at: DateTime<Utc>,
    pub track_id: u64,
}

struct QueueState {
    items: VecDeque<UploadJob>,
    closed: bool,
}

#[derive(Clone)]
pub struct UploadQueue {
    inner: Arc<(Mutex<QueueState>, Condvar)>,
    capacity: usize,
}

impl UploadQueue {
    pub fn new(capacity: usize) -> Self {
        Self {
            inner: Arc::new((
                Mutex::new(QueueState {
                    items: VecDeque::with_capacity(capacity.max(1)),
                    closed: false,
                }),
                Condvar::new(),
            )),
            capacity: capacity.max(1),
        }
    }

    /// Enqueues a job; if the queue is full, drops the oldest pending job so RAM stays O(1).
    /// Returns `true` if an older item was dropped.
    pub fn enqueue_drop_oldest(&self, job: UploadJob) -> bool {
        let (lock, cvar) = &*self.inner;
        let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
        if state.closed {
            return false;
        }
        let dropped = if state.items.len() >= self.capacity {
            state.items.pop_front();
            true
        } else {
            false
        };
        state.items.push_back(job);
        cvar.notify_one();
        dropped
    }

    pub fn pop_blocking(&self) -> Option<UploadJob> {
        let (lock, cvar) = &*self.inner;
        let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(job) = state.items.pop_front() {
                return Some(job);
            }
            if state.closed {
                return None;
            }
            state = cvar.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    pub fn len(&self) -> usize {
        let (lock, _) = &*self.inner;
        lock.lock().unwrap_or_else(|e| e.into_inner()).items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn close(&self) {
        let (lock, cvar) = &*self.inner;
        let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
        state.closed = true;
        cvar.notify_all();
    }

    /// Closes the queue and drops any unsent pending crops so daemon shutdown
    /// finishes promptly without draining up to capacity * timeout seconds.
    pub fn close_discard_pending(&self) {
        let (lock, cvar) = &*self.inner;
        let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
        state.items.clear();
        state.closed = true;
        cvar.notify_all();
    }
}

pub fn spawn_uploader(
    server_url: String,
    api_key: String,
    timeout: Duration,
    capacity: usize,
) -> (UploadQueue, JoinHandle<()>) {
    let queue = UploadQueue::new(capacity);
    let worker_queue = queue.clone();
    let endpoint = format!("{}/api/v1/detections", server_url.trim_end_matches('/'));

    let handle = thread::spawn(move || {
        let client = match Client::builder().timeout(timeout).build() {
            Ok(c) => c,
            Err(err) => {
                warn!(error = %err, "Failed to initialize HTTP client for uploader");
                return;
            }
        };

        while let Some(job) = worker_queue.pop_blocking() {
            let part = match Part::bytes(job.jpeg)
                .file_name("face.jpg")
                .mime_str("image/jpeg")
            {
                Ok(p) => p,
                Err(err) => {
                    warn!(track_id = job.track_id, error = %err, "Failed to build multipart image");
                    continue;
                }
            };

            let form = Form::new()
                .text("room", job.room.clone())
                .text("captured_at", job.captured_at.to_rfc3339())
                .part("image", part);

            match client
                .post(&endpoint)
                .bearer_auth(&api_key)
                .multipart(form)
                .send()
            {
                Ok(resp) => {
                    let status = resp.status();
                    if status.is_success() {
                        let body = resp.text().unwrap_or_default();
                        info!(
                            track_id = job.track_id,
                            room = %job.room,
                            status = status.as_u16(),
                            response = %body,
                            "Uploaded face crop"
                        );
                    } else {
                        let body = resp.text().unwrap_or_default();
                        warn!(
                            track_id = job.track_id,
                            room = %job.room,
                            status = status.as_u16(),
                            response = %body,
                            "Server returned non-success status"
                        );
                    }
                }
                Err(err) => {
                    warn!(
                        track_id = job.track_id,
                        room = %job.room,
                        error = %err,
                        "Failed to upload face crop (will continue on next detection)"
                    );
                }
            }
        }
    });

    (queue, handle)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    fn make_job(track_id: u64) -> UploadJob {
        UploadJob {
            jpeg: vec![0xFF, 0xD8, 0xFF, 0xD9],
            room: "sala-101".to_string(),
            captured_at: Utc::now(),
            track_id,
        }
    }

    #[test]
    fn queue_drops_oldest_when_full_without_blocking() {
        let q = UploadQueue::new(12);
        let mut drops = 0usize;
        for id in 1..=15 {
            if q.enqueue_drop_oldest(make_job(id)) {
                drops += 1;
            }
        }
        assert_eq!(drops, 3);
        assert_eq!(q.len(), 12);
        q.close();

        let mut popped = Vec::new();
        while let Some(job) = q.pop_blocking() {
            popped.push(job.track_id);
        }
        assert_eq!(popped, (4..=15).collect::<Vec<_>>());
    }

    #[test]
    fn uploader_posts_multipart_with_bearer_token_and_recovers_after_error() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let received = Arc::new(Mutex::new(Vec::<String>::new()));
        let received_srv = Arc::clone(&received);

        let srv = std::thread::spawn(move || {
            for idx in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                let mut data = Vec::new();
                let mut chunk = [0u8; 4096];
                let mut expected_total: Option<usize> = None;
                loop {
                    let n = match stream.read(&mut chunk) {
                        Ok(0) => break,
                        Ok(n) => n,
                        Err(_) => break,
                    };
                    data.extend_from_slice(&chunk[..n]);
                    if expected_total.is_none() {
                        if let Some(pos) = data.windows(4).position(|w| w == b"\r\n\r\n") {
                            let header_str = String::from_utf8_lossy(&data[..pos]).to_lowercase();
                            let cl = header_str
                                .lines()
                                .find_map(|line| {
                                    line.strip_prefix("content-length:")
                                        .and_then(|v| v.trim().parse::<usize>().ok())
                                })
                                .unwrap_or(0);
                            expected_total = Some(pos + 4 + cl);
                        }
                    }
                    if let Some(total) = expected_total {
                        if data.len() >= total {
                            break;
                        }
                    }
                }
                let text = String::from_utf8_lossy(&data).to_string();
                received_srv.lock().unwrap().push(text);
                let resp = if idx == 0 {
                    "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 5\r\nConnection: close\r\n\r\nerror"
                } else {
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 30\r\nConnection: close\r\n\r\n{\"faces_found\":1,\"results\":[]}"
                };
                let _ = stream.write_all(resp.as_bytes());
            }
        });

        let (queue, handle) = spawn_uploader(
            format!("http://{}", addr),
            "test-key".to_string(),
            Duration::from_secs(5),
            12,
        );
        queue.enqueue_drop_oldest(make_job(1));
        queue.enqueue_drop_oldest(make_job(2));
        queue.close();

        handle.join().unwrap();
        srv.join().unwrap();

        let reqs = received.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        assert!(reqs[0].to_lowercase().contains("authorization: bearer test-key"));
        assert!(reqs[0].contains("POST /api/v1/detections "));
        assert!(reqs[1].contains("sala-101"));
    }

    #[test]
    fn close_discard_pending_drops_queued_items_for_fast_shutdown() {
        let q = UploadQueue::new(12);
        for id in 1..=5 {
            q.enqueue_drop_oldest(make_job(id));
        }
        assert_eq!(q.len(), 5);
        q.close_discard_pending();
        assert_eq!(q.len(), 0);
        assert!(q.pop_blocking().is_none());
    }
}
