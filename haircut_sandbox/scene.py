"""Builds the MuJoCo scene: a chair-height head and N ceiling-mounted 6-DoF arms.

Everything is generated as MJCF text so the number and placement of robots is
a parameter, not a hand-edited file.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .head import HeadBase


@dataclass
class RobotMount:
    base_pos: tuple[float, float, float]
    yaw: float = 0.0  # radians, rotation of the base about world z


def default_mounts(n_robots: int, ring_radius: float = 0.42, height: float = 1.10) -> list[RobotMount]:
    """One robot directly overhead, or N robots evenly around the head."""
    if n_robots == 1:
        return [RobotMount((0.0, 0.0, height + 0.05))]
    mounts = []
    for k in range(n_robots):
        ang = 2 * np.pi * k / n_robots + np.pi / n_robots
        mounts.append(RobotMount((ring_radius * np.cos(ang), ring_radius * np.sin(ang), height), ang))
    return mounts


# link lengths (m)
SHOULDER, UPPER, FORE, WRIST, TOOL = 0.08, 0.30, 0.28, 0.07, 0.06
HOME_Q = np.array([0.0, 0.5, -1.6, 0.0, -0.9, 0.0])  # elbow out, tool beside own base


def _arm_xml(i: int, m: RobotMount, n: int) -> str:
    p = " ".join(f"{v:.4f}" for v in m.base_pos)
    c = f"0.{2 + i % 7} 0.{5 + (i * 3) % 5} 0.8 1"
    # collision bits: robot i is bit i+1 and only collides with *other* robots
    own = 1 << (i + 1)
    others = sum(1 << (k + 1) for k in range(n) if k != i)
    return f"""
    <body name="r{i}_base" pos="{p}" euler="0 0 {m.yaw:.4f}">
      <geom type="cylinder" size="0.05 0.02" rgba="0.3 0.3 0.3 1" class="robot" contype="{own}" conaffinity="{others}"/>
      <body name="r{i}_l1" pos="0 0 -0.02">
        <joint name="r{i}_j1" axis="0 0 1" range="-3.14 3.14"/>
        <geom type="capsule" fromto="0 0 0 0 0 -{SHOULDER}" size="0.035" rgba="{c}" class="robot" contype="{own}" conaffinity="{others}"/>
        <body name="r{i}_l2" pos="0 0 -{SHOULDER}">
          <joint name="r{i}_j2" axis="0 1 0" range="-2.4 2.4"/>
          <geom type="capsule" fromto="0 0 0 0 0 -{UPPER}" size="0.03" rgba="{c}" class="robot" contype="{own}" conaffinity="{others}"/>
          <body name="r{i}_l3" pos="0 0 -{UPPER}">
            <joint name="r{i}_j3" axis="0 1 0" range="-2.6 2.6"/>
            <geom type="capsule" fromto="0 0 0 0 0 -{FORE}" size="0.025" rgba="{c}" class="robot" contype="{own}" conaffinity="{others}"/>
            <body name="r{i}_l4" pos="0 0 -{FORE}">
              <joint name="r{i}_j4" axis="0 0 1" range="-3.14 3.14"/>
              <geom type="sphere" size="0.027" rgba="{c}" class="robot" contype="{own}" conaffinity="{others}"/>
              <body name="r{i}_l5" pos="0 0 0">
                <joint name="r{i}_j5" axis="0 1 0" range="-2.6 2.6"/>
                <geom type="capsule" fromto="0 0 0 0 0 -{WRIST}" size="0.02" rgba="{c}" class="robot" contype="{own}" conaffinity="{others}"/>
                <body name="r{i}_l6" pos="0 0 -{WRIST}">
                  <joint name="r{i}_j6" axis="0 0 1" range="-3.14 3.14"/>
                  <geom type="box" size="0.012 0.02 {TOOL / 2}" pos="0 0 -{TOOL / 2}" rgba="0.85 0.85 0.9 1" class="robot" contype="{own}" conaffinity="{others}"/>
                  <site name="r{i}_tool" pos="0 0 -{TOOL}" size="0.008" rgba="1 0.2 0.2 1"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>"""


def build_mjcf(head: HeadBase, mounts: list[RobotMount]) -> tuple[str, dict[str, bytes]]:
    """Returns (MJCF xml, asset files for ``MjModel.from_xml_string(xml, assets)``)."""
    head_asset, head_geom, assets = head.mjcf()
    arms = "".join(_arm_xml(i, m, len(mounts)) for i, m in enumerate(mounts))
    acts = "".join(
        f'<position name="r{i}_a{j}" joint="r{i}_j{j}" kp="2000" kv="80"/>'
        for i in range(len(mounts)) for j in range(1, 7)
    )
    return f"""
<mujoco model="haircut_sandbox">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 0" integrator="implicitfast"/>
  <default>
    <joint damping="2" armature="0.02"/>
    <!-- robots collide with each other but not with themselves or the head:
         arm/head contact is tracked as a safety violation, not a physical push -->
    <default class="robot"><geom density="800"/></default>
  </default>
  <visual><global offwidth="1280" offheight="960"/></visual>
  <asset>{head_asset}</asset>
  <worldbody>
    <light pos="0 -1 2" dir="0 0.5 -1"/>
    <geom type="plane" size="1.5 1.5 0.01" rgba="0.9 0.9 0.9 1" contype="0" conaffinity="0"/>
    <body name="client">
      {head_geom}
      <geom name="neck" type="capsule" fromto="{head.center[0] - 0.045:.3f} 0 {head.center[2] - 0.09:.3f} {head.center[0] - 0.05:.3f} 0 {head.center[2] - 0.25:.3f}" size="0.045" rgba="0.95 0.8 0.7 1" contype="0" conaffinity="0"/>
      <geom name="torso" type="box" pos="{head.center[0] - 0.05:.3f} 0 {head.center[2] - 0.45:.3f}" size="0.12 0.2 0.2" rgba="0.2 0.3 0.5 1" contype="0" conaffinity="0"/>
    </body>
    {arms}
  </worldbody>
  <actuator>{acts}</actuator>
</mujoco>""", assets
