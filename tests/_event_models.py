# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

"""Models of the refined-run tests: an RK4 oscillator stopping on a moving surface ``x = a t``, exact free fall to the ground,
a damped pendulum on a moving wall and the kernels a refined run refuses."""

from __future__ import annotations

import hawk
from hawk import Mutable, Param, Scalar, Terminated
from hawk import math as hm
from hawk.ext import Guard, Kind

GRAVITY = 9.81


@hawk.kernel(steps=1, time="t", time_step="dt")
def oscillator(dt: Param, w: Param, a: Param, terminated: Terminated,
               x: Mutable[Scalar], v: Mutable[Scalar], t: Mutable[Scalar]):
    w2 = w * w
    k1x = v
    k1v = -w2 * x
    k2x = v + 0.5 * dt * k1v
    k2v = -w2 * (x + 0.5 * dt * k1x)
    k3x = v + 0.5 * dt * k2v
    k3v = -w2 * (x + 0.5 * dt * k2x)
    k4x = v + dt * k3v
    k4v = -w2 * (x + dt * k3x)
    xn = x + dt / 6.0 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
    vn = v + dt / 6.0 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
    x = xn
    v = vn
    tn = t + dt
    t = tn
    terminated = xn <= a * tn


@hawk.kernel(steps=1, time="t", time_step="dt")
def fall(dt: Param, g: Param, terminated: Terminated, y: Mutable[Scalar], v: Mutable[Scalar], t: Mutable[Scalar]):
    yn = y + dt * v - 0.5 * g * dt * dt
    v = v - g * dt
    y = yn
    t = t + dt
    terminated = yn < 0.0


@hawk.kernel(kind=Kind("fall_over_a_set", guard=Guard(active_set=True)), steps=1, time="t", time_step="dt")
def fall_over_a_set(dt: Param, g: Param, terminated: Terminated, y: Mutable[Scalar], v: Mutable[Scalar], t: Mutable[Scalar]):
    yn = y + dt * v - 0.5 * g * dt * dt
    v = v - g * dt
    y = yn
    t = t + dt
    terminated = yn < 0.0


@hawk.kernel(steps=1, time="t", time_step="dt")
def pendulum(dt: Param, c: Param, a: Param, terminated: Terminated,
             x: Mutable[Scalar], v: Mutable[Scalar], t: Mutable[Scalar]):
    k1x = v
    k1v = -hm.sin(x) - c * v
    k2x = v + 0.5 * dt * k1v
    k2v = -hm.sin(x + 0.5 * dt * k1x) - c * k2x
    k3x = v + 0.5 * dt * k2v
    k3v = -hm.sin(x + 0.5 * dt * k2x) - c * k3x
    k4x = v + dt * k3v
    k4v = -hm.sin(x + dt * k3x) - c * k4x
    xn = x + dt / 6.0 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
    vn = v + dt / 6.0 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
    x = xn
    v = vn
    tn = t + dt
    t = tn
    terminated = xn <= a * tn


@hawk.kernel(steps=1, time="t", time_step="dt")
def stepwise(dt: Param, terminated: Terminated, x: Mutable[Scalar], t: Mutable[Scalar]):
    xn = x - dt
    x = xn
    t = t + dt
    terminated = hm.floor(xn) < 0.0


@hawk.kernel(steps=1, time="t", time_step="dt")
def tangent(dt: Param, terminated: Terminated, x: Mutable[Scalar], t: Mutable[Scalar]):
    x = x + dt
    tn = t + dt
    t = tn
    d = tn - 1.0
    terminated = d * d * d >= 0.0


@hawk.kernel(steps=1, time="t", time_step="dt")
def two_rules(dt: Param, big_t: Param, terminated: Terminated,
              x: Mutable[Scalar], v: Mutable[Scalar], t: Mutable[Scalar]):
    vn = v - dt * 4.0 * x
    xn = x + dt * v
    x = xn
    v = vn
    tn = t + dt
    t = tn
    terminated = hm.logical_or(xn <= 0.0, tn >= big_t)


@hawk.kernel(steps=1)
def untimed(dt: Param, terminated: Terminated, y: Mutable[Scalar]):
    yn = y - dt
    y = yn
    terminated = yn < 0.0


@hawk.kernel(steps=1, time="t", time_step="dt")
def rise(dt: Param, g: Param, terminated: Terminated, y: Mutable[Scalar], v: Mutable[Scalar], t: Mutable[Scalar]):
    vn = v - g * dt
    y = y + dt * v - 0.5 * g * dt * dt
    v = vn
    t = t + dt
    terminated = vn <= 0.0


@hawk.kernel
def bounce(e: Scalar, v_in: Scalar, v: Mutable[Scalar]):
    v = -e * v_in
