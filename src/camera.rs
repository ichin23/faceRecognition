use anyhow::{bail, Result};
use image::RgbImage;
use std::time::Duration;
use thiserror::Error;
use v4l::buffer::Type;
use v4l::io::mmap::Stream;
use v4l::io::traits::CaptureStream;
use v4l::video::capture::Parameters;
use v4l::video::Capture;
use v4l::{Device, FourCC};

const V4L_POLL_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug, Error)]
pub enum CameraError {
    #[error("camera open/configuration failed: {0}")]
    OpenFailed(String),
    #[error("camera disconnected or read failed: {0}")]
    Disconnected(String),
    #[error("corrupt camera frame: {0}")]
    CorruptFrame(String),
}

pub trait FrameSource {
    fn next_frame(&mut self) -> std::result::Result<RgbImage, CameraError>;
    fn format_description(&self) -> String;
}

pub struct Backoff {
    initial: Duration,
    max: Duration,
    current: Duration,
}

impl Backoff {
    pub fn new(initial: Duration, max: Duration) -> Self {
        Self {
            initial,
            max,
            current: initial,
        }
    }

    pub fn next_delay(&mut self) -> Duration {
        let delay = self.current;
        let doubled = self.current.saturating_mul(2);
        self.current = doubled.min(self.max);
        delay
    }

    pub fn reset(&mut self) {
        self.current = self.initial;
    }
}

pub fn yuyv_to_rgb(yuyv: &[u8], width: u32, height: u32) -> Result<RgbImage> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(2))
        .unwrap_or(0);
    if width == 0 || height == 0 || yuyv.len() < expected {
        bail!(
            "YUYV buffer too short: got {} bytes, need {} for {}x{}",
            yuyv.len(),
            expected,
            width,
            height
        );
    }

    let mut rgb = vec![0u8; (width as usize) * (height as usize) * 3];
    let mut out_idx = 0usize;

    for chunk in yuyv[..expected].chunks_exact(4) {
        let y0 = chunk[0] as f32;
        let u = chunk[1] as f32 - 128.0;
        let y1 = chunk[2] as f32;
        let v = chunk[3] as f32 - 128.0;

        for y in [y0, y1] {
            let r = (y + 1.402 * v).clamp(0.0, 255.0) as u8;
            let g = (y - 0.344136 * u - 0.714136 * v).clamp(0.0, 255.0) as u8;
            let b = (y + 1.772 * u).clamp(0.0, 255.0) as u8;
            rgb[out_idx] = r;
            rgb[out_idx + 1] = g;
            rgb[out_idx + 2] = b;
            out_idx += 3;
        }
    }

    RgbImage::from_raw(width, height, rgb)
        .ok_or_else(|| anyhow::anyhow!("Failed to construct RGB image from YUYV buffer"))
}

pub fn slice_valid_frame_bytes(
    buf: &[u8],
    bytesused: u32,
) -> std::result::Result<&[u8], CameraError> {
    let n = bytesused as usize;
    if n == 0 || n > buf.len() {
        return Err(CameraError::CorruptFrame(format!(
            "invalid V4L2 bytesused={} (buffer len={})",
            bytesused,
            buf.len()
        )));
    }
    Ok(&buf[..n])
}

pub fn decode_mjpeg(bytes: &[u8]) -> std::result::Result<RgbImage, CameraError> {
    image::load_from_memory_with_format(bytes, image::ImageFormat::Jpeg)
        .map(|dyn_img| dyn_img.to_rgb8())
        .map_err(|e| CameraError::CorruptFrame(e.to_string()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PixelFormat {
    Mjpeg,
    Yuyv,
}

pub struct V4lCamera {
    stream: Stream<'static>,
    width: u32,
    height: u32,
    pixel_format: PixelFormat,
}

impl V4lCamera {
    pub fn open(
        device_path: &str,
        width: u32,
        height: u32,
        target_fps: f32,
    ) -> std::result::Result<Self, CameraError> {
        let dev = Device::with_path(device_path)
            .map_err(|e| CameraError::OpenFailed(format!("{device_path}: {e}")))?;

        let mut fmt = dev
            .format()
            .map_err(|e| CameraError::OpenFailed(format!("read format: {e}")))?;
        fmt.width = width;
        fmt.height = height;
        fmt.fourcc = FourCC::new(b"MJPG");

        let negotiated = match dev.set_format(&fmt) {
            Ok(f) if f.fourcc == FourCC::new(b"MJPG") => (f, PixelFormat::Mjpeg),
            _ => {
                fmt.fourcc = FourCC::new(b"YUYV");
                let f = dev
                    .set_format(&fmt)
                    .map_err(|e| CameraError::OpenFailed(format!("set YUYV format: {e}")))?;
                if f.fourcc != FourCC::new(b"YUYV") && f.fourcc != FourCC::new(b"MJPG") {
                    return Err(CameraError::OpenFailed(format!(
                        "unsupported negotiated FourCC: {}",
                        f.fourcc
                    )));
                }
                let pf = if f.fourcc == FourCC::new(b"MJPG") {
                    PixelFormat::Mjpeg
                } else {
                    PixelFormat::Yuyv
                };
                (f, pf)
            }
        };

        // Best-effort camera FPS configuration to avoid stale frames queuing in ring buffers
        let req_fps = target_fps.ceil().clamp(1.0, 60.0) as u32;
        let _ = dev.set_params(&Parameters::with_fps(req_fps));

        let mut stream = Stream::with_buffers(&dev, Type::VideoCapture, 2)
            .map_err(|e| CameraError::OpenFailed(format!("start mmap stream: {e}")))?;
        stream.set_timeout(V4L_POLL_TIMEOUT);

        Ok(Self {
            stream,
            width: negotiated.0.width,
            height: negotiated.0.height,
            pixel_format: negotiated.1,
        })
    }
}

impl FrameSource for V4lCamera {
    fn next_frame(&mut self) -> std::result::Result<RgbImage, CameraError> {
        let (buf, meta) = self
            .stream
            .next()
            .map_err(|e| CameraError::Disconnected(e.to_string()))?;

        let valid = slice_valid_frame_bytes(buf, meta.bytesused)?;
        match self.pixel_format {
            PixelFormat::Mjpeg => decode_mjpeg(valid),
            PixelFormat::Yuyv => yuyv_to_rgb(valid, self.width, self.height)
                .map_err(|e| CameraError::CorruptFrame(e.to_string())),
        }
    }

    fn format_description(&self) -> String {
        let pf = match self.pixel_format {
            PixelFormat::Mjpeg => "MJPEG",
            PixelFormat::Yuyv => "YUYV",
        };
        format!("{}x{} ({})", self.width, self.height, pf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backoff_doubles_and_caps_at_30s_and_resets() {
        let mut b = Backoff::new(Duration::from_secs(2), Duration::from_secs(30));
        assert_eq!(b.next_delay(), Duration::from_secs(2));
        assert_eq!(b.next_delay(), Duration::from_secs(4));
        assert_eq!(b.next_delay(), Duration::from_secs(8));
        assert_eq!(b.next_delay(), Duration::from_secs(16));
        assert_eq!(b.next_delay(), Duration::from_secs(30));
        assert_eq!(b.next_delay(), Duration::from_secs(30));
        b.reset();
        assert_eq!(b.next_delay(), Duration::from_secs(2));
    }

    #[test]
    fn yuyv_to_rgb_converts_valid_buffer_and_rejects_short_buffer() {
        let buf = [128u8, 128, 128, 128, 128, 128, 128, 128];
        let img = yuyv_to_rgb(&buf, 2, 2).unwrap();
        assert_eq!(img.dimensions(), (2, 2));
        let p = img.get_pixel(0, 0).0;
        assert!((p[0] as i32 - 128).abs() <= 2);
        assert!((p[1] as i32 - 128).abs() <= 2);
        assert!((p[2] as i32 - 128).abs() <= 2);

        assert!(yuyv_to_rgb(&buf[..4], 2, 2).is_err());
    }

    #[test]
    fn decode_mjpeg_rejects_corrupt_bytes_without_panic() {
        let err = decode_mjpeg(b"not-a-valid-jpeg").unwrap_err();
        assert!(matches!(err, CameraError::CorruptFrame(_)));
    }

    #[test]
    fn slice_valid_frame_bytes_enforces_bytesused_bounds() {
        let buf = [1u8, 2, 3, 4, 5, 6];
        assert_eq!(slice_valid_frame_bytes(&buf, 4).unwrap(), &[1, 2, 3, 4]);
        assert!(matches!(
            slice_valid_frame_bytes(&buf, 0),
            Err(CameraError::CorruptFrame(_))
        ));
        assert!(matches!(
            slice_valid_frame_bytes(&buf, 10),
            Err(CameraError::CorruptFrame(_))
        ));
    }
}
