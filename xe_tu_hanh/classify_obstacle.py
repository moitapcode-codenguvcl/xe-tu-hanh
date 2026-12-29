#!/usr/bin/env python3
"""Node B: CNN Obstacle Classifier (`classify_obstacle.py`)."""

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
    """Compact 3-layer CNN + FC for 5 obstacle classes (keeps exact weight layout)."""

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
        feat_in = torch.cat((x, dx.clamp_(-2.0, 2.0), d2x.clamp_(-2.0, 2.0)), dim=1)
        return self.classifier(self.features(feat_in))


class ClassifyObstacleNode(Node):
    """ROS 2 Node B for CNN-based obstacle classification on `/camera/image_raw`."""

    def __init__(self) -> None:
        super().__init__('classify_obstacle')
        defaults = {
            'image_topic': '/camera/image_raw',
            'class_topic': '/obstacle_class',
            'image_size': 64,
            'inference_rate_hz': 3.0,
            'model_rel_path': 'models/cnn/obstacle_cnn.pt',
            'meta_rel_path': 'models/cnn/obstacle_cnn_meta.json',
            'classes': ['none', 'box', 'cylinder', 'person', 'vehicle'],
            'min_image_mean': 8.0,
            'min_image_std': 3.0,
            'max_adjacent_noise_diff': 35.0,
        }
        for k, v in defaults.items():
            self.declare_parameter(k, v)

        self.image_size = int(self.get_parameter('image_size').value)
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

        self.latest_msg: Optional[RosImage] = None
        self.last_accepted_mono = -1.0
        self.min_period = 1.0 / max(0.5, float(self.get_parameter('inference_rate_hz').value))

        self.create_subscription(RosImage, str(self.get_parameter('image_topic').value), self._image_cb, 1)
        self.pub_class = self.create_publisher(String, str(self.get_parameter('class_topic').value), 10)
        self.create_timer(self.min_period, self._inference_timer_cb)

    @staticmethod
    def _resolve_path(rel_or_abs: str) -> str:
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
        now = time.monotonic()
        if self.latest_msg is not None and self.last_accepted_mono > 0.0 and (now - self.last_accepted_mono) < self.min_period * 0.85:
            return
        self.latest_msg, self.last_accepted_mono = msg, now

    def _is_degraded(self, rgb: np.ndarray) -> bool:
        sub = rgb[::4, ::4, :].astype(np.float32)
        if float(sub.mean()) < self.min_image_mean or float(sub.std()) < self.min_image_std:
            return True
        f_arr = rgb[::4, ::2, :].astype(np.float32)
        dh = float(np.abs(f_arr[:, 1:, :] - f_arr[:, :-1, :]).mean())
        dv = float(np.abs(sub[1:, :, :] - sub[:-1, :, :]).mean())
        return 0.5 * (dh + dv) > self.max_adjacent_noise_diff

    def _inference_timer_cb(self) -> None:
        msg = self.latest_msg
        if msg is None:
            return
        self.latest_msg = None
        rgb = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)

        if self._is_degraded(rgb):
            pred_label, pred_conf = 'none', 0.20
        else:
            resized = cv2.resize(rgb, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
            tensor = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0).float().mul_(2.0 / 255.0).sub_(1.0)
            with torch.inference_mode():
                probs = torch.softmax(self.model(tensor), dim=1)[0]
                conf_val, idx_val = torch.max(probs, dim=0)
                pred_label, pred_conf = self.classes[int(idx_val.item())], float(conf_val.item())

        self.pub_class.publish(String(data=f'{pred_label}:{pred_conf:.2f}'))


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = ClassifyObstacleNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
