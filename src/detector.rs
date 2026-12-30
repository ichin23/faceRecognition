use crate::quality::Rect;
use anyhow::{bail, Context, Result};
use image::imageops::FilterType;
use image::RgbImage;
use std::path::Path;
use tract_onnx::prelude::*;

const DEFAULT_NMS_IOU: f32 = 0.35;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Detection {
    pub bbox: Rect,
    pub confidence: f32,
}

pub trait FaceDetector {
    fn detect(&self, frame: &RgbImage) -> Result<Vec<Detection>>;
}

pub fn nms(mut detections: Vec<Detection>, iou_threshold: f32) -> Vec<Detection> {
    detections.sort_by(|a, b| {
        b.confidence
            .partial_cmp(&a.confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut kept: Vec<Detection> = Vec::new();
    for det in detections {
        if kept.iter().all(|k| det.bbox.iou(&k.bbox) < iou_threshold) {
            kept.push(det);
        }
    }
    kept
}

pub fn decode_ultraface_outputs(
    scores: &[f32],
    boxes: &[f32],
    num_anchors: usize,
    frame_w: u32,
    frame_h: u32,
    confidence_threshold: f32,
    iou_threshold: f32,
) -> Vec<Detection> {
    let mut candidates = Vec::new();
    let fw = frame_w as f32;
    let fh = frame_h as f32;

    for i in 0..num_anchors {
        let s_idx = i * 2;
        let b_idx = i * 4;
        if s_idx + 1 >= scores.len() || b_idx + 3 >= boxes.len() {
            break;
        }
        let face_conf = scores[s_idx + 1];
        if face_conf < confidence_threshold {
            continue;
        }
        let x1 = (boxes[b_idx] * fw).clamp(0.0, fw);
        let y1 = (boxes[b_idx + 1] * fh).clamp(0.0, fh);
        let x2 = (boxes[b_idx + 2] * fw).clamp(0.0, fw);
        let y2 = (boxes[b_idx + 3] * fh).clamp(0.0, fh);
        if x2 <= x1 || y2 <= y1 {
            continue;
        }
        candidates.push(Detection {
            bbox: Rect { x1, y1, x2, y2 },
            confidence: face_conf,
        });
    }

    nms(candidates, iou_threshold)
}

type RunnableModel = SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>;

pub struct UltraFaceDetector {
    model: RunnableModel,
    input_w: usize,
    input_h: usize,
    confidence_threshold: f32,
}

impl UltraFaceDetector {
    pub fn load(
        model_path: &Path,
        input_w: usize,
        input_h: usize,
        confidence_threshold: f32,
    ) -> Result<Self> {
        if !model_path.is_file() {
            bail!(
                "ONNX model not found at '{}'. Download it first with ./scripts/download-models.sh",
                model_path.display()
            );
        }
        let model = tract_onnx::onnx()
            .model_for_path(model_path)
            .with_context(|| format!("Failed to load ONNX model '{}'", model_path.display()))?
            .with_input_fact(0, f32::fact([1, 3, input_h, input_w]).into())
            .context("Failed to set UltraFace input tensor shape")?
            .into_optimized()
            .context("Failed to optimize UltraFace ONNX graph")?
            .into_runnable()
            .context("Failed to build runnable UltraFace plan")?;

        Ok(Self {
            model,
            input_w,
            input_h,
            confidence_threshold,
        })
    }
}

impl FaceDetector for UltraFaceDetector {
    fn detect(&self, frame: &RgbImage) -> Result<Vec<Detection>> {
        let resized = image::imageops::resize(
            frame,
            self.input_w as u32,
            self.input_h as u32,
            FilterType::Triangle,
        );
        let plane = self.input_w * self.input_h;
        let mut nchw = vec![0.0f32; 3 * plane];
        let raw = resized.as_raw();

        for i in 0..plane {
            let p = i * 3;
            nchw[i] = (raw[p] as f32 - 127.0) / 128.0;
            nchw[plane + i] = (raw[p + 1] as f32 - 127.0) / 128.0;
            nchw[2 * plane + i] = (raw[p + 2] as f32 - 127.0) / 128.0;
        }

        let input = tract_ndarray::Array4::from_shape_vec(
            (1, 3, self.input_h, self.input_w),
            nchw,
        )?
        .into_tensor();

        let outputs = self
            .model
            .run(tvec!(input.into()))
            .context("UltraFace inference failed")?;

        if outputs.len() < 2 {
            bail!("Unexpected UltraFace ONNX output count: {}", outputs.len());
        }

        let out0 = outputs[0].to_array_view::<f32>()?;
        let out1 = outputs[1].to_array_view::<f32>()?;
        let last0 = *out0.shape().last().unwrap_or(&0);
        let last1 = *out1.shape().last().unwrap_or(&0);

        let (scores_view, boxes_view) = match (last0, last1) {
            (2, 4) => (out0, out1),
            (4, 2) => (out1, out0),
            _ => bail!("Unexpected UltraFace output shapes: {:?} and {:?}", out0.shape(), out1.shape()),
        };

        let scores_slice = scores_view.as_slice().context("Non-contiguous scores tensor")?;
        let boxes_slice = boxes_view.as_slice().context("Non-contiguous boxes tensor")?;
        let num_anchors = scores_slice.len() / 2;

        Ok(decode_ultraface_outputs(
            scores_slice,
            boxes_slice,
            num_anchors,
            frame.width(),
            frame.height(),
            self.confidence_threshold,
            DEFAULT_NMS_IOU,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nms_suppresses_overlapping_lower_confidence_box_and_keeps_distinct_faces() {
        let dets = vec![
            Detection {
                bbox: Rect { x1: 10.0, y1: 10.0, x2: 110.0, y2: 110.0 },
                confidence: 0.80,
            },
            Detection {
                bbox: Rect { x1: 15.0, y1: 12.0, x2: 115.0, y2: 112.0 },
                confidence: 0.95,
            },
            Detection {
                bbox: Rect { x1: 300.0, y1: 10.0, x2: 400.0, y2: 110.0 },
                confidence: 0.88,
            },
        ];
        let kept = nms(dets, 0.35);
        assert_eq!(kept.len(), 2);
        assert!((kept[0].confidence - 0.95).abs() < 1e-6);
        assert!((kept[1].confidence - 0.88).abs() < 1e-6);
    }

    #[test]
    fn decode_ultraface_outputs_scales_normalized_boxes_and_filters_confidence() {
        let scores = [
            0.90, 0.10, // ignored
            0.05, 0.95, // kept
            0.10, 0.90, // kept (distinct)
        ];
        let boxes = [
            0.0, 0.0, 0.2, 0.2,
            0.1, 0.2, 0.3, 0.5,
            0.6, 0.2, 0.8, 0.5,
        ];
        let dets = decode_ultraface_outputs(&scores, &boxes, 3, 640, 480, 0.75, 0.35);
        assert_eq!(dets.len(), 2);
        assert!((dets[0].bbox.x1 - 64.0).abs() < 1e-3);
        assert!((dets[0].bbox.y1 - 96.0).abs() < 1e-3);
        assert!((dets[0].bbox.x2 - 192.0).abs() < 1e-3);
        assert!((dets[0].bbox.y2 - 240.0).abs() < 1e-3);
    }

    #[test]
    fn load_missing_model_returns_helpful_error() {
        let err = UltraFaceDetector::load(Path::new("/nonexistent/model.onnx"), 320, 240, 0.75)
            .err()
            .expect("should fail on missing model");
        let msg = format!("{err:#}");
        assert!(msg.contains("nonexistent/model.onnx"));
    }
}
