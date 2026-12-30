use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;

#[derive(Debug, Clone, Parser)]
#[command(name = "face-recognition-client", version, about)]
pub struct Config {
    #[arg(long, env = "SERVER_URL", default_value = "")]
    pub server_url: String,

    #[arg(long, env = "API_KEY", default_value = "")]
    pub api_key: String,

    #[arg(long, env = "ROOM", default_value = "")]
    pub room: String,

    #[arg(long, env = "DEVICE", default_value = "/dev/video0")]
    pub device: String,

    #[arg(long, env = "WIDTH", default_value_t = 640)]
    pub width: u32,

    #[arg(long, env = "HEIGHT", default_value_t = 480)]
    pub height: u32,

    #[arg(long, env = "FPS", default_value_t = 3.0)]
    pub fps: f32,

    #[arg(long, env = "MODEL", default_value = "models/version-RFB-320.onnx")]
    pub model: PathBuf,

    #[arg(long, env = "MODEL_INPUT_WIDTH", default_value_t = 320)]
    pub model_input_width: usize,

    #[arg(long, env = "MODEL_INPUT_HEIGHT", default_value_t = 240)]
    pub model_input_height: usize,

    #[arg(long, env = "CONFIDENCE", default_value_t = 0.75)]
    pub confidence: f32,

    #[arg(long, env = "MIN_FACE_PX", default_value_t = 48)]
    pub min_face_px: u32,

    #[arg(long, env = "MIN_SHARPNESS", default_value_t = 40.0)]
    pub min_sharpness: f64,

    #[arg(long, env = "CROP_PADDING", default_value_t = 0.35)]
    pub crop_padding: f32,

    #[arg(long, env = "JPEG_QUALITY", default_value_t = 85)]
    pub jpeg_quality: u8,

    #[arg(long, env = "MOTION_THRESHOLD", default_value_t = 4.0)]
    pub motion_threshold: f32,

    #[arg(long, env = "FORCE_CHECK_SECS", default_value_t = 5)]
    pub force_check_secs: u64,

    #[arg(long, env = "TRACK_TTL_SECS", default_value_t = 2.0)]
    pub track_ttl_secs: f32,

    #[arg(long, env = "TRACK_COOLDOWN_SECS", default_value_t = 15)]
    pub track_cooldown_secs: u64,

    #[arg(long, env = "UPLOAD_TIMEOUT_SECS", default_value_t = 10)]
    pub upload_timeout_secs: u64,

    #[arg(long, default_value_t = false)]
    pub dry_run: bool,

    #[arg(long, default_value_t = false)]
    pub test_camera: bool,

    #[arg(long, default_value_t = 10)]
    pub test_camera_secs: u64,
}

impl Config {
    pub fn validate(&self) -> Result<()> {
        if self.width == 0 || self.height == 0 {
            anyhow::bail!("width and height must be > 0");
        }
        if self.fps <= 0.0 || !self.fps.is_finite() {
            anyhow::bail!("fps must be a positive finite number");
        }
        if self.model_input_width == 0 || self.model_input_height == 0 {
            anyhow::bail!("model input dimensions must be > 0");
        }
        if !(0.0..=1.0).contains(&self.confidence) {
            anyhow::bail!("confidence must be within [0.0, 1.0]");
        }
        if self.crop_padding < 0.0 || !self.crop_padding.is_finite() {
            anyhow::bail!("crop_padding must be >= 0");
        }
        if !(1..=100).contains(&self.jpeg_quality) {
            anyhow::bail!("jpeg_quality must be in 1..=100");
        }
        if !self.test_camera && !self.dry_run {
            if self.server_url.trim().is_empty() {
                anyhow::bail!("--server-url (or SERVER_URL) is required unless --test-camera or --dry-run is set");
            }
            if self.api_key.trim().is_empty() {
                anyhow::bail!("--api-key (or API_KEY) is required unless --test-camera or --dry-run is set");
            }
            if self.room.trim().is_empty() {
                anyhow::bail!("--room (or ROOM) is required unless --test-camera or --dry-run is set");
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn parses_defaults_for_normal_mode() {
        let cfg = Config::try_parse_from([
            "face-recognition-client",
            "--server-url",
            "https://srv.example.com",
            "--api-key",
            "secret",
            "--room",
            "sala-101",
        ])
        .unwrap();
        assert!(cfg.validate().is_ok());
        assert_eq!(cfg.width, 640);
        assert_eq!(cfg.min_face_px, 48);
        assert_eq!(cfg.track_cooldown_secs, 15);
    }

    #[test]
    fn test_camera_mode_does_not_require_server_credentials() {
        let cfg = Config::try_parse_from(["face-recognition-client", "--test-camera"]).unwrap();
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn normal_mode_rejects_missing_server_url_or_api_key() {
        let cfg = Config::try_parse_from(["face-recognition-client", "--room", "sala-101"]).unwrap();
        assert!(cfg.validate().is_err());
    }
}
