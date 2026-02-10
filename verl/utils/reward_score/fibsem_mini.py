# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS FOR A PARTICULAR PURPOSE.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Reward for fibsem_mini: compare model output JSON to ground truth JSON.
Ground truth format: {"action": "move_needle", "params": {"x", "y", "z"}, "reason": "..."}.
Score 1.0 when action matches and params within tolerance; partial score by params distance.
"""

import json
import re


def _extract_json(text: str) -> str | None:
    """Extract JSON from model output, optionally inside ```json ... ```."""
    text = (text or "").strip()
    # Strip markdown code block
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if m:
        text = m.group(1).strip()
    # Try to find first { ... } block
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def _parse_ground_truth(ground_truth: str) -> dict | None:
    """Parse ground_truth string to dict. May be already a dict in extra_info flow."""
    if isinstance(ground_truth, dict):
        return ground_truth
    # support np.str_, bytes, etc.
    if not isinstance(ground_truth, (str, bytes)):
        return None
    s = ground_truth.decode("utf-8") if isinstance(ground_truth, bytes) else str(ground_truth)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return None


def _params_distance(pred: dict, gt: dict, tol: float = 5.0) -> tuple[float, bool]:
    """
    L2 distance between params (x, y, z). Returns (distance, within_tolerance).
    If keys missing, distance is infinity.
    """
    px = pred.get("params") or {}
    gx = gt.get("params") or {}
    if not isinstance(px, dict) or not isinstance(gx, dict):
        return float("inf"), False
    keys = ["x", "y", "z"]
    try:
        d = 0.0
        for k in keys:
            a = float(px.get(k, 0))
            b = float(gx.get(k, 0))
            d += (a - b) ** 2
        dist = d**0.5
        return dist, dist <= tol
    except (TypeError, ValueError):
        return float("inf"), False


def compute_score(solution_str: str, ground_truth: str, params_tolerance: float = 5.0, **kwargs) -> float:
    """
    Compare model output JSON to ground truth JSON.

    - Parses solution_str (supports ```json ... ``` or raw JSON).
    - Compares action (must match), then params (x,y,z) with L2 distance.
    - Returns 1.0 if action matches and params within params_tolerance pixels;
      otherwise 1.0 / (1 + distance) for same action, or 0.0 if action wrong / parse fail.

    Args:
        solution_str: Model output (may contain markdown).
        ground_truth: Standard answer JSON string or dict.
        params_tolerance: Max L2 distance in (x,y,z) for full score (default 5.0).
    """
    gt = _parse_ground_truth(ground_truth)
    if gt is None:
        return 0.0

    raw = _extract_json(solution_str)
    if not raw:
        return 0.0
    try:
        pred = json.loads(raw)
    except json.JSONDecodeError:
        return 0.0

    if not isinstance(pred, dict):
        return 0.0

    gt_action = (gt.get("action") or "").strip()
    pred_action = (pred.get("action") or "").strip()
    if pred_action != gt_action:
        return 0.0

    dist, within = _params_distance(pred, gt, tol=params_tolerance)
    if within:
        return 1.0
    # Same action but params off: soft score 1/(1+dist)
    return 1.0 / (1.0 + dist)
