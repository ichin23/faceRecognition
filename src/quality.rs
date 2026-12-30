use image::codecs::jpeg::JpegEncoder;
use image::imageops;
use image::{ColorType, GrayImage, RgbImage};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

impl Rect {
    pub fn width(&self) -> f32 {
        (self.x2 - self.x1).max(0.0)
    }

    pub fn height(&self) -> f32 {
        (self.y2 - self.y1).max(0.0)
    }

    pub fn center(&self) -> (f32, f32) {
        ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)
    }

    pub fn diagonal(&self) -> f32 {
        let w = self.width();
        let h = self.height();
        (w * w + h * h).sqrt()
    }

    pub fn iou(&self, other: &Rect) -> f32 {
        let ix1 = self.x1.max(other.x1);
        let iy1 = self.y1.max(other.y1);
        let ix2 = self.x2.min(other.x2);
        let iy2 = self.y2.min(other.y2);
        let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
        let union = self.width() * self.height() + other.width() * other.height() - inter;
        if union <= 1e-6 {
            0.0
        } else {
            inter / union
        }
    }
}

#[derive(Debug, Clone)]
pub struct CropResult {
    pub jpeg: Vec<u8>,
    pub sharpness: f64,
    pub face_w: u32,
    pub face_h: u32,
}

pub fn pad_and_clamp_bbox(
    bbox: Rect,
    frame_w: u32,
    frame_h: u32,
    padding: f32,
) -> (u32, u32, u32, u32) {
    if frame_w == 0 || frame_h == 0 {
        return (0, 0, 0, 0);
    }
    let bw = bbox.width();
    let bh = bbox.height();
    let pad_x = bw * padding.max(0.0);
    let pad_y = bh * padding.max(0.0);

    let x1 = (bbox.x1 - pad_x).clamp(0.0, frame_w as f32).floor() as u32;
    let y1 = (bbox.y1 - pad_y).clamp(0.0, frame_h as f32).floor() as u32;
    let x2 = (bbox.x2 + pad_x).clamp(0.0, frame_w as f32).ceil() as u32;
    let y2 = (bbox.y2 + pad_y).clamp(0.0, frame_h as f32).ceil() as u32;

    let x1 = x1.min(frame_w);
    let y1 = y1.min(frame_h);
    let w = x2.saturating_sub(x1).min(frame_w - x1);
    let h = y2.saturating_sub(y1).min(frame_h - y1);
    (x1, y1, w, h)
}

pub fn laplacian_variance(gray: &GrayImage) -> f64 {
    let w = gray.width() as usize;
    let h = gray.height() as usize;
    if w < 3 || h < 3 {
        return 0.0;
    }
    let raw = gray.as_raw();
    let count = ((w - 2) * (h - 2)) as f64;
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;

    for y in 1..(h - 1) {
        let row_above = (y - 1) * w;
        let row_curr = y * w;
        let row_below = (y + 1) * w;
        for x in 1..(w - 1) {
            let lap = raw[row_above + x] as f64
                + raw[row_below + x] as f64
                + raw[row_curr + x - 1] as f64
                + raw[row_curr + x + 1] as f64
                - 4.0 * raw[row_curr + x] as f64;
            sum += lap;
            sum_sq += lap * lap;
        }
    }

    let mean = sum / count;
    (sum_sq / count - mean * mean).max(0.0)
}

pub fn crop_and_encode_jpeg(
    frame: &RgbImage,
    bbox: Rect,
    padding: f32,
    min_face_px: u32,
    min_sharpness: f64,
    jpeg_quality: u8,
) -> Option<CropResult> {
    let face_w = bbox.width().round().max(0.0) as u32;
    let face_h = bbox.height().round().max(0.0) as u32;
    if face_w < min_face_px || face_h < min_face_px {
        return None;
    }

    // Score sharpness strictly on the clamped unpadded face bbox so textured background
    // inside the +35% alignment margin cannot mask a motion-blurred face.
    let (fx, fy, fw, fh) = pad_and_clamp_bbox(bbox, frame.width(), frame.height(), 0.0);
    if fw < 3 || fh < 3 {
        return None;
    }
    let face_gray = imageops::grayscale(&imageops::crop_imm(frame, fx, fy, fw, fh).to_image());
    let sharpness = laplacian_variance(&face_gray);
    if sharpness < min_sharpness {
        return None;
    }

    let (x, y, w, h) = pad_and_clamp_bbox(bbox, frame.width(), frame.height(), padding);
    if w == 0 || h == 0 {
        return None;
    }

    let cropped = imageops::crop_imm(frame, x, y, w, h).to_image();

    let mut jpeg = Vec::with_capacity((w * h / 4) as usize);
    let mut encoder = JpegEncoder::new_with_quality(&mut jpeg, jpeg_quality.clamp(1, 100));
    encoder
        .encode(cropped.as_raw(), w, h, ColorType::Rgb8.into())
        .ok()?;

    Some(CropResult {
        jpeg,
        sharpness,
        face_w,
        face_h,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Luma, Rgb};

    #[test]
    fn pad_and_clamp_handles_edges_without_overflow() {
        let (x, y, w, h) = pad_and_clamp_bbox(
            Rect { x1: 0.0, y1: 0.0, x2: 100.0, y2: 100.0 },
            640,
            480,
            0.35,
        );
        assert_eq!(x, 0);
        assert_eq!(y, 0);
        assert_eq!(w, 135);
        assert_eq!(h, 135);

        let (x2, y2, w2, h2) = pad_and_clamp_bbox(
            Rect { x1: 580.0, y1: 420.0, x2: 640.0, y2: 480.0 },
            640,
            480,
            0.35,
        );
        assert!(x2 + w2 <= 640);
        assert!(y2 + h2 <= 480);
        assert!(w2 > 0 && h2 > 0);
    }

    #[test]
    fn sharp_checkerboard_has_higher_laplacian_than_flat_image() {
        let flat = GrayImage::from_pixel(64, 64, Luma([128]));
        let mut sharp = GrayImage::new(64, 64);
        for y in 0..64 {
            for x in 0..64 {
                let v = if (x + y) % 2 == 0 { 240 } else { 15 };
                sharp.put_pixel(x, y, Luma([v]));
            }
        }
        assert!(laplacian_variance(&flat) < 1.0);
        assert!(laplacian_variance(&sharp) > 1000.0);
    }

    #[test]
    fn crop_rejects_small_or_blurry_faces_and_encodes_valid_jpeg() {
        let flat_frame = RgbImage::from_pixel(320, 240, Rgb([100, 100, 100]));
        let small_box = Rect { x1: 10.0, y1: 10.0, x2: 40.0, y2: 40.0 };
        assert!(crop_and_encode_jpeg(&flat_frame, small_box, 0.35, 48, 40.0, 85).is_none());

        let normal_box = Rect { x1: 80.0, y1: 60.0, x2: 160.0, y2: 140.0 };
        assert!(crop_and_encode_jpeg(&flat_frame, normal_box, 0.35, 48, 40.0, 85).is_none());

        let mut sharp_frame = RgbImage::new(320, 240);
        for y in 0..240 {
            for x in 0..320 {
                let v = if (x / 2 + y / 2) % 2 == 0 { 220 } else { 30 };
                sharp_frame.put_pixel(x, y, Rgb([v, v, v]));
            }
        }
        let crop = crop_and_encode_jpeg(&sharp_frame, normal_box, 0.35, 48, 40.0, 85)
            .expect("sharp face should pass");
        assert_eq!(&crop.jpeg[..2], &[0xFF, 0xD8]);
        assert!(crop.sharpness >= 40.0);
        assert!(image::load_from_memory(&crop.jpeg).is_ok());
    }

    #[test]
    fn blurry_face_on_sharp_textured_background_is_rejected() {
        // High-contrast checkerboard everywhere EXCEPT a flat (blurry) face bbox
        let mut frame = RgbImage::new(320, 240);
        for y in 0..240 {
            for x in 0..320 {
                let in_face = (100..180).contains(&x) && (80..160).contains(&y);
                let v = if in_face {
                    128
                } else if (x / 2 + y / 2) % 2 == 0 {
                    240
                } else {
                    15
                };
                frame.put_pixel(x, y, Rgb([v, v, v]));
            }
        }
        let face_box = Rect { x1: 100.0, y1: 80.0, x2: 180.0, y2: 160.0 };
        assert!(crop_and_encode_jpeg(&frame, face_box, 0.35, 48, 40.0, 85).is_none());
    }
}
