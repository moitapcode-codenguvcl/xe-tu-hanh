#!/usr/bin/env python3
"""Node B: Optimized CNN Obstacle Classifier (`classify_obstacle.py`)."""

import json
import os
import time
from typing import List, Optional

from ament_index_python.packages import get_package_share_directory
import cv2
import numpy as np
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

    def fuse_bn(self) -> None:
        """Fold BatchNorm2d into preceding Conv2d layers for faster eval-mode inference."""
        layers = list(self.features.children())
        fused: List[nn.Module] = []
        i = 0
        while i < len(layers):
            if (i + 1 < len(layers)
                    and isinstance(layers[i], nn.Conv2d)
                    and isinstance(layers[i + 1], nn.BatchNorm2d)):
                conv, bn = layers[i], layers[i + 1]
                new_conv = nn.Conv2d(
                    conv.in_channels, conv.out_channels, conv.kernel_size,
                    stride=conv.stride, padding=conv.padding, dilation=conv.dilation,
                    groups=conv.groups, bias=True,
                )
                with torch.no_grad():
                    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
                    new_conv.weight.copy_(conv.weight * scale.view(-1, 1, 1, 1))
                    base_bias = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
                    new_conv.bias.copy_(bn.bias + (base_bias - bn.running_mean) * scale)
                fused.append(new_conv)
                i += 2
            else:
                fused.append(layers[i])
                i += 1
        self.features = nn.Sequential(*fused)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dx = torch.zeros_like(x)
        dx[:, :, :, 1:] = (x[:, :, :, 1:] - x[:, :, :, :-1]) * 12.0
        d2x = torch.zeros_like(x)
        d2x[:, :, :, 1:-1] = (x[:, :, :, 2:] - 2.0 * x[:, :, :, 1:-1] + x[:, :, :, :-2]) * 20.0
        feat_in = torch.cat((x, dx.clamp_(-2.0, 2.0), d2x.clamp_(-2.0, 2.0)), dim=1)
        return self.classifier(self.features(feat_in))


class ClassifyObstacleNode(Node):
    """ROS 2 Node B for CNN-based obstacle classification on `/camera/image_raw`."""

    def __init__(self) -> None:
        super().__init__('classify_obstacle')
        defaults = {
            'image_topic': '/camera/image_raw',
            'class_topic': '/obstacle_class',
            'annotated_topic': '/camera/annotated',
            'image_size': 64,
            'inference_rate_hz': 3.0,
            'confidence_threshold': 0.60,
            'model_rel_path': 'models/cnn/obstacle_cnn.pt',
            'meta_rel_path': 'models/cnn/obstacle_cnn_meta.json',
            'classes': ['none', 'box', 'cylinder', 'person', 'vehicle'],
            'min_image_mean': 8.0,
            'min_image_std': 3.0,
            'max_adjacent_noise_diff': 35.0,
        }
        for k, v in defaults.items():
            self.declare_parameter(k, v)

        self.image_topic = str(self.get_parameter('image_topic').value)
        self.class_topic = str(self.get_parameter('class_topic').value)
        self.annotated_topic = str(self.get_parameter('annotated_topic').value)
        self.image_size = int(self.get_parameter('image_size').value)
        self.inference_rate_hz = float(self.get_parameter('inference_rate_hz').value)
        self.confidence_threshold = float(self.get_parameter('confidence_threshold').value)
        self.classes: List[str] = [str(c) for c in self.get_parameter('classes').value]
        self.min_image_mean = float(self.get_parameter('min_image_mean').value)
        self.min_image_std = float(self.get_parameter('min_image_std').value)
        self.max_adjacent_noise_diff = float(self.get_parameter('max_adjacent_noise_diff').value)

        torch.set_num_threads(1)

        model_path = self._resolve_path(str(self.get_parameter('model_rel_path').value))
        meta_path = self._resolve_path(str(self.get_parameter('meta_rel_path').value))
        if os.path.exists(meta_path):
            with open(meta_path, 'r', encoding='utf-8') as mf:
                meta = json.load(mf)
                self.classes = list(meta.get('classes', self.classes))
                self.image_size = int(meta.get('image_size', self.image_size))

        self.model = ObstacleCNN(num_classes=len(self.classes))
        ckpt = torch.load(model_path, map_location='cpu', weights_only=False)
        if isinstance(ckpt, dict) and 'state_dict' in ckpt:
            self.classes = list(ckpt.get('classes', self.classes))
            self.image_size = int(ckpt.get('image_size', self.image_size))
            self.model.load_state_dict(ckpt['state_dict'])
        else:
            self.model.load_state_dict(ckpt)
        self.model.eval()
        self.model.fuse_bn()

        self.latest_msg: Optional[RosImage] = None
        self.last_accepted_mono = -1.0
        self.min_period = 1.0 / max(0.5, self.inference_rate_hz)

        self.create_subscription(RosImage, self.image_topic, self._image_cb, 1)
        self.pub_class = self.create_publisher(String, self.class_topic, 10)
        self.pub_annotated = self.create_publisher(RosImage, self.annotated_topic, 10)
        self.create_timer(self.min_period, self._inference_timer_cb)

    def _resolve_path(self, rel_or_abs: str) -> str:
        if os.path.isabs(rel_or_abs) and os.path.exists(rel_or_abs):
            return rel_or_abs
        try:
            cand = os.path.join(get_package_share_directory('xe_tu_hanh'), rel_or_abs)
            if os.path.exists(cand):
                return cand
        except Exception:
            pass
        return os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', rel_or_abs))

    def _image_cb(self, msg: RosImage) -> None:
        now_mono = time.monotonic()
        if (self.latest_msg is not None and self.last_accepted_mono > 0.0
                and (now_mono - self.last_accepted_mono) < self.min_period * 0.85):
            return
        self.latest_msg = msg
        self.last_accepted_mono = now_mono

    def _check_camera_degraded(self, rgb: np.ndarray) -> Optional[str]:
        sub = rgb[::4, ::4, :].astype(np.float32)
        if float(sub.mean()) < self.min_image_mean or float(sub.std()) < self.min_image_std:
            return 'occluded_dark'
        f_arr = rgb[::4, ::2, :].astype(np.float32)
        dh = float(np.abs(f_arr[:, 1:, :] - f_arr[:, :-1, :]).mean())
        dv = float(np.abs(sub[1:, :, :] - sub[:-1, :, :]).mean())
        if 0.5 * (dh + dv) > self.max_adjacent_noise_diff:
            return 'corrupted_noise'
        return None

    def _inference_timer_cb(self) -> None:
        msg = self.latest_msg
        if msg is None:
            return
        self.latest_msg = None

        t0 = time.perf_counter()
        rgb = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)

        degraded = self._check_camera_degraded(rgb)
        if degraded is not None:
            pred_label, pred_conf = 'none', 0.20
        else:
            resized = cv2.resize(rgb, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
            tensor = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0).float().mul_(2.0 / 255.0).sub_(1.0)
            with torch.inference_mode():
                probs = torch.softmax(self.model(tensor), dim=1)[0]
                conf_val, idx_val = torch.max(probs, dim=0)
                pred_label = self.classes[int(idx_val.item())]
                pred_conf = float(conf_val.item())

        self.pub_class.publish(String(data=f'{pred_label}:{pred_conf:.2f}'))

        # Only render and publish /camera/annotated when a subscriber (e.g. RViz2) is attached
        if self.pub_annotated.get_subscription_count() > 0:
            infer_ms = (time.perf_counter() - t0) * 1000.0
            annot = rgb.copy()
            color = (25, 110, 45) if pred_conf >= self.confidence_threshold else (140, 85, 20)
            if pred_label in ('person', 'vehicle') and pred_conf >= self.confidence_threshold:
                color = (165, 35, 35)
            cv2.rectangle(annot, (0, 0), (msg.width, 26), color, -1)
            txt = f'CNN: {pred_label}:{pred_conf:.2f} ({infer_ms:.1f}ms)' + (f' [{degraded}]' if degraded else '')
            cv2.putText(annot, txt, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            out = RosImage()
            out.header, out.height, out.width = msg.header, msg.height, msg.width
            out.encoding, out.is_bigendian, out.step = 'rgb8', 0, msg.width * 3
            out.data = annot.tobytes()
            self.pub_annotated.publish(out)


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = ClassifyObstacleNode()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
