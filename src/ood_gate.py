"""Module 2: Multi-signal Out-of-Distribution (OOD) Gate with NegLabel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class OODDecision:
    """Structured routing decision emitted by OODGate."""

    is_ood: bool
    reasons: List[str]
    top1_idx: int
    top1_prob: float
    top2_idx: int
    top2_prob: float
    score_id: float
    s_max: float
    h_norm: float
    margin: float
    topk: List[Tuple[int, float, float]]


class OODGate:
    """Detects unknown/unseen samples using NegLabel competition, max similarity, entropy, and margin."""

    def __init__(
        self,
        temperature: float = 0.01,
        tau_ood: float = 0.50,
        tau_sim: float = 0.22,
        tau_ent: float = 0.60,
        tau_margin: float = 0.15,
    ) -> None:
        if temperature <= 0:
            raise ValueError(f"temperature must be positive, got {temperature}")
        self.temperature = float(temperature)
        self.tau_ood = float(tau_ood)
        self.tau_sim = float(tau_sim)
        self.tau_ent = float(tau_ent)
        self.tau_margin = float(tau_margin)

    def evaluate(
        self,
        s_known: np.ndarray,
        s_neg: Optional[np.ndarray] = None,
    ) -> OODDecision:
        """Evaluate whether a sample belongs to the known distribution or should be intercepted."""
        known = np.asarray(s_known, dtype=np.float64).reshape(-1)
        if known.size == 0:
            raise ValueError("s_known must be non-empty.")

        # Stable softmax over known classes
        scaled_known = known / self.temperature
        scaled_known_shifted = scaled_known - np.max(scaled_known)
        exp_known = np.exp(scaled_known_shifted)
        probs = exp_known / np.sum(exp_known)

        s_max = float(np.max(known))

        # Normalized Shannon entropy in [0, 1]
        if known.size > 1:
            clipped = np.clip(probs, 1e-12, 1.0)
            h_norm = float(-np.sum(probs * np.log(clipped)) / np.log(known.size))
        else:
            h_norm = 0.0

        order = np.argsort(-probs, kind="stable")
        top1_idx = int(order[0])
        top1_prob = float(probs[top1_idx])

        if order.size > 1:
            top2_idx = int(order[1])
            top2_prob = float(probs[top2_idx])
            margin = float(top1_prob - top2_prob)
        else:
            top2_idx = top1_idx
            top2_prob = 0.0
            margin = float(top1_prob)

        topk = [
            (int(idx), float(known[idx]), float(probs[idx]))
            for idx in order[: min(5, order.size)]
        ]

        # NegLabel competition score: positive softmax weight vs. negative anchors
        if s_neg is not None:
            neg = np.asarray(s_neg, dtype=np.float64).reshape(-1)
        else:
            neg = np.empty((0,), dtype=np.float64)

        if neg.size > 0:
            m = max(float(np.max(known)), float(np.max(neg))) / self.temperature
            sum_pos = float(np.sum(np.exp(known / self.temperature - m)))
            sum_neg = float(np.sum(np.exp(neg / self.temperature - m)))
            score_id = float(sum_pos / (sum_pos + sum_neg + 1e-12))
        else:
            score_id = 1.0

        reasons: List[str] = []
        if score_id < self.tau_ood:
            reasons.append("low_neglabel_score")
        if s_max < self.tau_sim:
            reasons.append("low_max_similarity")
        if h_norm > self.tau_ent and margin < self.tau_margin:
            reasons.append("high_entropy_low_margin")

        return OODDecision(
            is_ood=len(reasons) > 0,
            reasons=reasons,
            top1_idx=top1_idx,
            top1_prob=top1_prob,
            top2_idx=top2_idx,
            top2_prob=top2_prob,
            score_id=score_id,
            s_max=s_max,
            h_norm=h_norm,
            margin=margin,
            topk=topk,
        )
