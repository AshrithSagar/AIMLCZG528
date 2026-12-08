"""Writes warehouse.yaml as a Gazebo world (SDF), so RViz, our simulator and Gazebo all share one map."""

from __future__ import annotations

from pathlib import Path

from .models import Box, WarehouseMap


class GazeboWorldWriter:
    WALL_HEIGHT, SHELF_HEIGHT = 0.5, 1.5

    def write(self, world: WarehouseMap, path: Path) -> Path:
        path.write_text(self.render(world))
        return path

    def render(self, world: WarehouseMap) -> str:
        models = "\n".join(self._box(b) for b in world.boxes)
        return f"""<?xml version="1.0"?>
<!-- Generated from warehouse.yaml by GazeboWorldWriter: edit the YAML, not this file. -->
<sdf version="1.9">
  <world name="warehouse">
    <physics name="default" type="ode"><max_step_size>0.004</max_step_size><real_time_factor>1.0</real_time_factor></physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
    <light type="directional" name="sun">
      <pose>0 0 10 0 0 0</pose><diffuse>0.8 0.8 0.8 1</diffuse><direction>-0.5 0.1 -0.9</direction>
    </light>
    <model name="floor"><static>true</static>
      <link name="link">
        <collision name="c"><geometry><plane><normal>0 0 1</normal><size>40 40</size></plane></geometry></collision>
        <visual name="v"><geometry><plane><normal>0 0 1</normal><size>40 40</size></plane></geometry></visual>
      </link>
    </model>
{models}
  </world>
</sdf>
"""

    def _box(self, b: Box) -> str:
        wall = b.name.startswith("wall")
        h = self.WALL_HEIGHT if wall else self.SHELF_HEIGHT
        colour = "0.6 0.6 0.6 1" if wall else "0.85 0.55 0.2 1"
        geometry = (
            f"<geometry><box><size>{b.size_x} {b.size_y} {h}</size></box></geometry>"
        )
        return f"""    <model name="{b.name}"><static>true</static><pose>{b.x} {b.y} {h / 2} 0 0 0</pose>
      <link name="link">
        <collision name="c">{geometry}</collision>
        <visual name="v">{geometry}<material><ambient>{colour}</ambient><diffuse>{colour}</diffuse></material></visual>
      </link>
    </model>"""
