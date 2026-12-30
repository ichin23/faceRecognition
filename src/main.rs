use anyhow::Result;
use clap::Parser;
use face_recognition_client::camera::V4lCamera;
use face_recognition_client::config::Config;
use face_recognition_client::detector::UltraFaceDetector;
use face_recognition_client::pipeline::{run_pipeline_with, run_test_camera_with};
use face_recognition_client::uploader::spawn_uploader;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tracing::info;
use tracing_subscriber::EnvFilter;

const UPLOAD_QUEUE_CAPACITY: usize = 12;

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let config = Config::parse();
    config.validate()?;

    let stop = Arc::new(AtomicBool::new(false));
    let stop_signal = Arc::clone(&stop);
    ctrlc::set_handler(move || {
        stop_signal.store(true, Ordering::Relaxed);
    })?;

    info!(
        model = %config.model.display(),
        input = format!("{}x{}", config.model_input_width, config.model_input_height),
        "Loading UltraFace ONNX model"
    );
    let detector = UltraFaceDetector::load(
        &config.model,
        config.model_input_width,
        config.model_input_height,
        config.confidence,
    )?;

    let device = config.device.clone();
    let width = config.width;
    let height = config.height;
    let fps = config.fps;
    let open_cam = move || V4lCamera::open(&device, width, height, fps);

    if config.test_camera {
        run_test_camera_with(&config, open_cam, &detector, stop)?;
        return Ok(());
    }

    let uploader = if config.dry_run {
        None
    } else {
        Some(spawn_uploader(
            config.server_url.clone(),
            config.api_key.clone(),
            Duration::from_secs(config.upload_timeout_secs),
            UPLOAD_QUEUE_CAPACITY,
        ))
    };

    let queue_ref = uploader.as_ref().map(|(q, _)| q);
    let stats = run_pipeline_with(&config, open_cam, &detector, queue_ref, stop)?;

    if let Some((q, handle)) = uploader {
        q.close_discard_pending();
        let _ = handle.join();
    }

    info!(
        frames = stats.frames_processed,
        faces = stats.faces_detected,
        enqueued = stats.enqueued,
        reconnects = stats.reconnects,
        "Client shut down cleanly"
    );
    Ok(())
}
