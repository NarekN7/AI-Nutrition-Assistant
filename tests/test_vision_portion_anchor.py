"""Tests for optional total-meal-gram anchoring on vision outputs."""

from __future__ import annotations

from agents.schemas import VisionFoodLine
from agents.vision import scale_food_grams_to_target


def test_scale_preserves_relative_shares_and_exact_total():
    foods = [
        VisionFoodLine(name="apple", estimated_grams=50, confidence=0.9, reasoning=""),
        VisionFoodLine(name="banana", estimated_grams=100, confidence=0.9, reasoning=""),
        VisionFoodLine(name="tangerine", estimated_grams=50, confidence=0.9, reasoning=""),
    ]
    scaled, before = scale_food_grams_to_target(foods, 300.0)
    assert before == 200.0
    total = sum(f.estimated_grams for f in scaled)
    assert abs(total - 300.0) < 0.05
    assert abs(scaled[0].estimated_grams - 75.0) < 0.05
    assert abs(scaled[1].estimated_grams - 150.0) < 0.05
    assert abs(scaled[2].estimated_grams - 75.0) < 0.05


def test_scale_equal_split_when_model_sum_zero():
    foods = [
        VisionFoodLine(name="a", estimated_grams=0, confidence=0.5, reasoning=""),
        VisionFoodLine(name="b", estimated_grams=0, confidence=0.5, reasoning=""),
    ]
    scaled, before = scale_food_grams_to_target(foods, 300.0)
    assert before == 0.0
    assert abs(sum(f.estimated_grams for f in scaled) - 300.0) < 0.05


def test_scale_noop_when_target_invalid():
    foods = [VisionFoodLine(name="x", estimated_grams=100, confidence=1.0, reasoning="")]
    scaled, before = scale_food_grams_to_target(foods, 0.0)
    assert before == 100.0
    assert scaled[0].estimated_grams == 100.0
