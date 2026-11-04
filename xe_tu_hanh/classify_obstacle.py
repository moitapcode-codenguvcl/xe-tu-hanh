#!/usr/bin/env python3
"""Node B: CNN Obstacle Classifier (`classify_obstacle.py`).

Subscribes to `/camera/image_raw` (sensor_msgs/msg/Image, rgb8), runs CPU inference
at ~3 Hz (configurable via `config/cnn_params.yaml`) using the 3-layer PyTorch CNN
(`ObstacleCNN`), and publishes:
  1. `/obstacle_class` (std_msgs/msg/String) formatted as `"label:confidence"`
     (e.g. `"person:0.95"`), where confidence is the softmax probability of the
     predicted class.
  2. `/camera/annotated` (sensor_msgs/msg/Image, rgb8) with a HUD banner showing
     the predicted class, softmax confidence, and inference latency (ms) for RViz2.

Architectural Limitations (documented per project requirements):
  - Whole-image classification without 2D/3D localization: This CNN classifies the
    entire camera frame into one of 5 classes (`none`, `box`, `cylinder`, `person`,
    `vehicle`) rather than predicting bounding boxes or depth per object.
  - Sensor association assumption in Node A: Node A (`avoid_obstacle`) assumes that
    the closest obstacle detected in the front LiDAR sector (`[-30 deg, +30 deg]`)
    corresponds to the object classified by Node B in the camera's 60-deg horizontal
    FOV. This assumption breaks down when two different obstacles sit side-by-side
    or at different depths within the front FOV (e.g. a low box closer to LiDAR in
    front of a person visible in the camera).
"""

import json
import os
import time
from typing import List, Optional

from ament_index_python.packages import get_package_share_directory
import numpy as np
from PIL import Image as PILImage, ImageDraw
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image as RosImage
from std_msgs.msg import String
import torch
import torch.nn as nn


class ObstacleCNN(nn.Module):
    """Compact 3-layer CNN (Conv2d + BatchNorm2d + ReLU + Pool) + FC for 5 obstacle classes."""

    def __init__(self, num_classes: int = 5) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(9, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(48, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(96, 160, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(160),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.20),
            nn.Linear(160 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dx = torch.zeros_like(x)
        dx[:, :, :, 1:] = (x[:, :, :, 1:] - x[:, :, :, :-1]) * 12.0
        d2x = torch.zeros_like(x)
        d2x[:, :, :, 1:-1] = (x[:, :, :, 2:] - 2.0 * x[:, :, :, 1:-1] + x[:, :, :, :-2]) * 20.0
        feat_in = torch.cat([x, torch.clamp(dx, -2.0, 2.0), torch.clamp(d2x, -2.0, 2.0)], dim=1)
        return self.classifier(self.features(feat_in))


class ClassifyObstacleNode(Node):
    """ROS 2 Node B for CNN-based obstacle classification on `/camera/image_raw`."""

    def __init__(self) -> None:
        super().__init__("classify_obstacle")

        self.declare_parameter("image_topic", "/camera/image_raw")
        self.declare_parameter("class_topic", "/obstacle_class")
        self.declare_parameter("annotated_topic", "/camera/annotated")
        self.declare_parameter("image_size", 64)
        self.declare_parameter("inference_rate_hz", 3.0)
        self.declare_parameter("confidence_threshold", 0.60)
        self.declare_parameter("model_rel_path", "models/cnn/obstacle_cnn.pt")
        self.declare_parameter("meta_rel_path", "models/cnn/obstacle_cnn_meta.json")
        self.declare_parameter("classes", ["none", "box", "cylinder", "person", "vehicle"])
        self.declare_parameter("min_image_mean", 8.0)
        self.declare_parameter("min_image_std", 3.0)
        self.declare_parameter("max_adjacent_noise_diff", 35.0)

        self.image_topic = str(self.get_parameter("image_topic").value)
        self.class_topic = str(self.get_parameter("class_topic").value)
        self.annotated_topic = str(self.get_parameter("annotated_topic").value)
        self.image_size = int(self.get_parameter("image_size").value)
        self.inference_rate_hz = float(self.get_parameter("inference_rate_hz").value)
        self.confidence_threshold = float(self.get_parameter("confidence_threshold").value)
        self.model_rel_path = str(self.get_parameter("model_rel_path").value)
        self.meta_rel_path = str(self.get_parameter("meta_rel_path").value)
        self.classes: List[str] = [str(c) for c in self.get_parameter("classes").value]
        self.min_image_mean = float(self.get_parameter("min_image_mean").value)
        self.min_image_std = float(self.get_parameter("min_image_std").value)
        self.max_adjacent_noise_diff = float(self.get_parameter("max_adjacent_noise_diff").value)

        torch.set_num_threads(1)

        model_path = self._resolve_path(self.model_rel_path)
        meta_path = self._resolve_path(self.meta_rel_path)
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as mf:
                meta = json.load(mf)
                self.classes = list(meta.get("classes", self.classes))
                self.image_size = int(meta.get("image_size", self.image_size))

        self.model = ObstacleCNN(num_classes=len(self.classes))
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            self.classes = list(ckpt.get("classes", self.classes))
            self.image_size = int(ckpt.get("image_size", self.image_size))
            self.model.load_state_dict(ckpt["state_dict"])
        else:
            self.model.load_state_dict(ckpt)
        self.model.eval()

        self.latest_msg: Optional[RosImage] = None
        self.last_accepted_mono: float = -1.0
        self.min_period: float = 1.0 / max(0.5, self.inference_rate_hz)
        self.frames_received: int = 0
        self.frames_dropped_pre_decode: int = 0
        self.frames_processed: int = 0

        self.sub = self.create_subscription(RosImage, self.image_topic, self._image_cb, 1)
        self.pub_class = self.create_publisher(String, self.class_topic, 10)
        self.pub_annotated = self.create_publisher(RosImage, self.annotated_topic, 10)

        self.timer = self.create_timer(self.min_period, self._inference_timer_cb)

        self.get_logger().info(
            f"Node B (classify_obstacle) ready: model={model_path}, "
            f"image_size={self.image_size}x{self.image_size}, rate={self.inference_rate_hz:.1f} Hz, "
            f"classes={self.classes}"
        )

    def _resolve_path(self, rel_or_abs: str) -> str:
        if os.path.isabs(rel_or_abs) and os.path.exists(rel_or_abs):
            return rel_or_abs
        try:
            share_dir = get_package_share_directory("xe_tu_hanh")
            cand = os.path.join(share_dir, rel_or_abs)
            if os.path.exists(cand):
                return cand
        except Exception:
            pass
        # Fallback relative to source workspace
        here = os.path.dirname(os.path.abspath(__file__))
        cand_src = os.path.abspath(os.path.join(here, "..", rel_or_abs))
        return cand_src

    def _image_cb(self, msg: RosImage) -> None:
        self.frames_received += 1
        now_mono = time.monotonic()
        # Throttle BEFORE decoding: if we already accepted a frame recently within this
        # 3 Hz cycle and it hasn't been consumed by inference yet, drop this 10 Hz frame immediately.
        if (
            self.latest_msg is not None
            and self.last_accepted_mono > 0.0
            and (now_mono - self.last_accepted_mono) < (self.min_period * 0.85)
        ):
            self.frames_dropped_pre_decode += 1
            return
        self.latest_msg = msg
        self.last_accepted_mono = now_mono

    def _check_camera_degraded(self, rgb_arr: np.ndarray) -> Optional[str]:
        """Detect occluded (all-black/uniform) or pure uncorrelated white-noise images."""
        # Subsample 2x2 for fast statistics without scanning all 230,400 bytes
        sub = rgb_arr[::2, ::2, :].astype(np.float32)
        mean_val = float(sub.mean())
        std_val = float(sub.std())
        if mean_val < self.min_image_mean or std_val < self.min_image_std:
            return "occluded_dark"
        # Measure horizontal + vertical pixel-to-pixel high-frequency difference on full grid step
        f_arr = rgb_arr[::2, :, :].astype(np.float32)
        dh = float(np.abs(f_arr[:, 1:, :] - f_arr[:, :-1, :]).mean())
        dv = float(np.abs(sub[1:, :, :] - sub[:-1, :, :]).mean())
        if 0.5 * (dh + dv) > self.max_adjacent_noise_diff:
            return "corrupted_noise"
        return None

    def _inference_timer_cb(self) -> None:
        msg = self.latest_msg
        if msg is None:
            return
        # Consume message so we never re-decode or re-annotate the same frame twice
        self.latest_msg = None
        self.frames_processed += 1

        t0 = time.perf_counter()
        # Decode rgb8 directly via numpy ONLY at ~3 Hz inference rate
        rgb = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)

        degraded_reason = self._check_camera_degraded(rgb)
        if degraded_reason is not None:
            pred_label = "none"
            pred_conf = 0.20
        else:
            pil_img = PILImage.fromarray(rgb).resize(
                (self.image_size, self.image_size), PILImage.Resampling.BILINEAR
            )
            arr = np.asarray(pil_img, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)
            tensor = (tensor - 0.5) / 0.5
            with torch.no_grad():
                logits = self.model(tensor)
                probs = torch.softmax(logits, dim=1)[0]
                conf_val, idx_val = torch.max(probs, dim=0)
                pred_label = self.classes[int(idx_val.item())]
                pred_conf = float(conf_val.item())

        infer_ms = (time.perf_counter() - t0) * 1000.0

        out_str = String()
        out_str.data = f"{pred_label}:{pred_conf:.2f}"
        self.pub_class.publish(out_str)

        # Render annotated image for RViz2 ONLY when a new inference is produced (~3 Hz)
        annot_pil = PILImage.fromarray(rgb.copy())
        draw = ImageDraw.Draw(annot_pil)
        banner_color = (25, 110, 45) if pred_conf >= self.confidence_threshold else (140, 85, 20)
        if pred_label in ("person", "vehicle") and pred_conf >= self.confidence_threshold:
            banner_color = (165, 35, 35)
        draw.rectangle([(0, 0), (msg.width, 26)], fill=banner_color)
        status_txt = f"CNN: {pred_label}:{pred_conf:.2f} ({infer_ms:.1f}ms)"
        if degraded_reason:
            status_txt += f" [{degraded_reason}]"
        draw.text((8, 6), status_txt, fill=(255, 255, 255))

        annot_arr = np.asarray(annot_pil, dtype=np.uint8)
        annot_msg = RosImage()
        annot_msg.header = msg.header
        annot_msg.height = msg.height
        annot_msg.width = msg.width
        annot_msg.encoding = "rgb8"
        annot_msg.is_bigendian = 0
        annot_msg.step = msg.width * 3
        annot_msg.data = annot_arr.tobytes()
        self.pub_annotated.publish(annot_msg)


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = ClassifyObstacleNode()
    try:
        # Pace spin_once at ~50 Hz so 1000 Hz /clock from Gazebo does not wake Python 1000 times/sec
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.02)
            time.sleep(0.015)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
