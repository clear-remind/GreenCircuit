"""LLMPIDTuner closed-loop evaluation reconstructed from arXiv:2607.26594.

Sections 2.2.1 and S1–S2 specify the acceptance criteria and discrete
simulator. The response parser follows the aliases and fallback in S5.3.
See https://arxiv.org/abs/2607.26594 and the reference project at
https://github.com/ZJUChEPSE/LLMPIDTuner-public.
"""

from __future__ import annotations

from collections.abc import Mapping
from math import ceil, isfinite
import re
import unicodedata


TIME_STEP = 0.1
HORIZON = 4000.0
SAMPLES = round(HORIZON / TIME_STEP) + 1
SETTLING_BAND_FRACTION = 0.05
OVERSHOOT_LIMIT_PCT = 15.0
SSE_LIMIT_PCT = 1.0
SSE_TAIL_SAMPLES = 100
OUTPUT_DIVERGENCE_LIMIT = 3.0

_NUMBER = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
_NUMBER_PATTERN = re.compile(rf"(?<![\w.]){_NUMBER}(?![\w.])")
_LABEL_PATTERN = re.compile(
    rf"(?<!\w)(?:k[_\s]?)?([pid])\*{{0,2}}\s*[:=]\s*\*{{0,2}}\s*"
    rf"({_NUMBER})(?![\w.])",
    re.IGNORECASE,
)
_CANONICAL_PATTERN = re.compile(
    rf"(?:p\s*[:=]\s*{_NUMBER}\s*;\s*i\s*[:=]\s*{_NUMBER}\s*;\s*d\s*[:=]\s*{_NUMBER}"
    rf"|kp\s*=\s*{_NUMBER}\s*,\s*ki\s*=\s*{_NUMBER}\s*,\s*kd\s*=\s*{_NUMBER})",
    re.IGNORECASE,
)


def parse_pid(completion: str) -> tuple[float, float, float] | None:
    """Extract the last explicitly labelled value for each gain, or use the short numeric fallback."""
    normalized = unicodedata.normalize("NFKC", completion).replace("−", "-").strip()
    gains = {label.lower(): float(value) for label, value in _LABEL_PATTERN.findall(normalized)}
    if len(gains) == 3:
        result = gains["p"], gains["i"], gains["d"]
    elif gains or len(normalized) > 120:
        return None
    else:
        numbers = _NUMBER_PATTERN.findall(normalized)
        if not 3 <= len(numbers) <= 5:
            return None
        result = float(numbers[0]), float(numbers[1]), float(numbers[2])
    return result if all(map(isfinite, result)) else None


def _response_metrics(plant: Mapping[str, object], gains: tuple[float, float, float]) -> dict:
    process_gain = float(plant["k"])
    delay = float(plant["time_delay"])
    setpoint = float(plant.get("setpoint", 1.0))
    plant_type = plant["plant_type"]
    if plant_type == "first_order":
        lag1, lag2 = float(plant["t"]), None
    elif plant_type == "second_order":
        lag1, lag2 = float(plant["tau1"]), float(plant["tau2"])
    else:
        raise ValueError(f"Unsupported plant_type {plant_type!r}")
    if (
        not all(map(isfinite, (process_gain, delay, setpoint, lag1)))
        or delay < 0
        or setpoint <= 0
        or lag1 <= 0
        or (lag2 is not None and (not isfinite(lag2) or lag2 <= 0))
    ):
        raise ValueError(f"Invalid plant metadata {dict(plant)!r}")

    kp, ki, kd = gains
    # For fractional delay, the first possible input is the next full sample.
    # Example: delay=0.15 s, sample=2 means interpolating u at sample index 0.5.
    delay_steps = delay / TIME_STEP
    delay_samples = ceil(delay_steps)
    delay_fraction = delay_samples - delay_steps
    lag1_step = TIME_STEP / lag1
    lag2_step = TIME_STEP / lag2 if lag2 is not None else None
    settling_band = SETTLING_BAND_FRACTION * setpoint

    history = []
    first_lag_state = output = integral = 0.0
    previous_error = setpoint
    last_outside = -1
    max_output = 0.0
    abs_error_sum = tail_sum = 0.0
    for sample in range(SAMPLES):
        error = setpoint - output
        integral += error * TIME_STEP
        derivative = (error - previous_error) / TIME_STEP
        control = kp * error + ki * integral + kd * derivative
        if not (isfinite(output) and isfinite(error) and isfinite(control)) or abs(output) > OUTPUT_DIVERGENCE_LIMIT:
            return {
                "finite": False,
                "settled": False,
                "overshoot_pct": None,
                "steady_state_error_pct": None,
                "settling_time": None,
                "iae": None,
            }

        previous_error = error
        abs_error_sum += abs(error)
        max_output = max(max_output, output)
        if abs(error) > settling_band:
            last_outside = sample
        if sample >= SAMPLES - SSE_TAIL_SAMPLES:
            tail_sum += output

        history.append(control)
        delayed_sample = sample - delay_samples
        if delayed_sample < 0:
            delayed_control = 0.0
        else:
            delayed_control = history[delayed_sample]
            if delay_fraction > 0.0:
                next_control = history[delayed_sample + 1]
                delayed_control += delay_fraction * (next_control - delayed_control)

        first_lag_state += lag1_step * (process_gain * delayed_control - first_lag_state)
        if lag2_step is None:
            output = first_lag_state
        else:
            output += lag2_step * (first_lag_state - output)

    settled = last_outside < SAMPLES - 1
    return {
        "finite": True,
        "settled": settled,
        "overshoot_pct": max(0.0, (max_output - setpoint) / setpoint * 100.0),
        "steady_state_error_pct": abs(tail_sum / SSE_TAIL_SAMPLES - setpoint) / setpoint * 100.0,
        "settling_time": (last_outside + 1) * TIME_STEP if settled else None,
        "iae": abs_error_sum * TIME_STEP,
    }


def evaluate_pid(completion: str, plant: Mapping[str, object]) -> dict:
    """Parse a generated PID triplet and evaluate all four closed-loop acceptance criteria."""
    gains = parse_pid(completion)
    if gains is None:
        return {
            "parsed": False,
            "canonical_format": False,
            "accepted": False,
            "finite": None,
            "settled": None,
            "overshoot_pct": None,
            "steady_state_error_pct": None,
            "settling_time": None,
            "iae": None,
            "kp": None,
            "ki": None,
            "kd": None,
            "failure_reason": "unparseable",
        }

    metrics = _response_metrics(plant, gains)
    failures = []
    if not metrics["finite"]:
        failures.append("non_finite_response")
    else:
        if not metrics["settled"]:
            failures.append("unsettled")
        if metrics["overshoot_pct"] >= OVERSHOOT_LIMIT_PCT:
            failures.append("overshoot_limit")
        if metrics["steady_state_error_pct"] >= SSE_LIMIT_PCT:
            failures.append("steady_state_error_limit")
    kp, ki, kd = gains
    return {
        "parsed": True,
        "canonical_format": _CANONICAL_PATTERN.fullmatch(completion.strip()) is not None,
        "accepted": not failures,
        "kp": kp,
        "ki": ki,
        "kd": kd,
        "failure_reason": ",".join(failures) or None,
        **metrics,
    }
