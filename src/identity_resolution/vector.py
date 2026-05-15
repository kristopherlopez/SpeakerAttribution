from __future__ import annotations

from math import sqrt


def dot(left: list[float], right: list[float]) -> float:
    assert_same_dimension(left, right)
    return sum(a * b for a, b in zip(left, right, strict=True))


def magnitude(vector: list[float]) -> float:
    return sqrt(sum(value * value for value in vector))


def cosine_similarity(left: list[float], right: list[float]) -> float:
    assert_same_dimension(left, right)
    left_mag = magnitude(left)
    right_mag = magnitude(right)
    if left_mag == 0 or right_mag == 0:
        return 0.0
    return dot(left, right) / (left_mag * right_mag)


def centroid(vectors: list[list[float]]) -> list[float]:
    if not vectors:
        raise ValueError("Cannot calculate a centroid for an empty vector list.")
    dimension = len(vectors[0])
    if any(len(vector) != dimension for vector in vectors):
        raise ValueError("All vectors must have the same dimension.")
    return [sum(vector[index] for vector in vectors) / len(vectors) for index in range(dimension)]


def assert_same_dimension(left: list[float], right: list[float]) -> None:
    if len(left) != len(right):
        raise ValueError(f"Vector dimensions differ: {len(left)} != {len(right)}")

