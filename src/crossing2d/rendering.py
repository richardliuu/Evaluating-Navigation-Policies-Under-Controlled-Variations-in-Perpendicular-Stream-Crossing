"""Matplotlib view of a simulator State, used by scripts/inspect_episode.py."""

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

from crossing2d.simulator import ID, SPEED, X, Y


class Renderer:
    """Redraws one State per call. Drawing never changes the simulation."""

    def __init__(self, config, stream_y, width_px=1200, height_px=460):
        self.config = config
        self.stream_y = stream_y
        self.pedestrian_x = config["pedestrian"]["start"][0]
        self.radius = config["pedestrian"]["radius_m"]
        self.vehicle_half_extent = config["vehicle"]["half_extent"]
        self.figure, self.axes = plt.subplots(figsize=(width_px / 100.0, height_px / 100.0), dpi=100, num="Crossing 2D")
        self.figure.patch.set_facecolor("white")
        self._set_world_bounds()

    def show(self):
        plt.show(block=False)

    @property
    def is_open(self):
        return plt.fignum_exists(self.figure.number)

    def process_events(self, seconds):
        if self.is_open:
            plt.pause(seconds)

    def draw(self, state, paused=False):
        self.axes.clear()
        self._set_world_bounds()
        self._draw_environment()
        for vehicle in state.vehicles.tolist():
            self._draw_vehicle(vehicle)
        self._draw_pedestrian(state)

        dt = self.config["world"]["timestep_s"]
        active_ticks = max(0, state.tick - self.config["episode"]["warmup_ticks"])
        title = f"Simulation: {state.tick * dt:.2f} s | Active: {active_ticks * dt:.2f} s"
        if paused:
            title += " (paused)"
        self.axes.set_title(title, fontsize=12, fontweight="normal")
        self.figure.canvas.draw_idle()
        self.figure.canvas.flush_events()

    def save(self, path, dpi=150):
        self.figure.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")

    def close(self):
        plt.close(self.figure)

    def _set_world_bounds(self):
        road_min, road_max = self.config["world"]["road_min"], self.config["world"]["road_max"]
        goal_top = self.config["goal"]["center"][1] + self.config["goal"]["size_m"][1] / 2.0
        self.axes.set_xlim(
            min(road_min[0], self.config["vehicle"]["spawn_x"] - 2.0),
            max(road_max[0], self.config["vehicle"]["despawn_x"] + 2.0),
        )
        self.axes.set_ylim(
            min(road_min[1], self.config["pedestrian"]["start"][1] - 2.0), max(road_max[1], goal_top + 1.0)
        )
        self.axes.set_aspect("equal", adjustable="box")
        self.axes.set_xlabel("x (m)")
        self.axes.set_ylabel("y (m)")
        self.axes.tick_params(direction="out", length=3, width=0.8)
        for spine in self.axes.spines.values():
            spine.set_linewidth(0.8)

    def _draw_stream_lines(self):
        for y in self.stream_y:
            self.axes.axhline(y, color="0.82", linewidth=0.7, linestyle=(0, (5, 7)), zorder=0)

    def _draw_environment(self):
        road_min, road_max = self.config["world"]["road_min"], self.config["world"]["road_max"]
        road = Rectangle(
            road_min, road_max[0] - road_min[0], road_max[1] - road_min[1], fill=False, edgecolor="0.55", linewidth=0.8
        )
        road.set_zorder(0)
        self.axes.add_patch(road)
        self._draw_stream_lines()
        goal = self.config["goal"]["center"]
        self.axes.plot(goal[0], goal[1], marker="x", markersize=6, markeredgewidth=1.0, color="black", zorder=3)

    def _draw_vehicle(self, vehicle, label=None):
        half_width, half_height = self.vehicle_half_extent
        self.axes.add_patch(
            Rectangle(
                (vehicle[X] - half_width, vehicle[Y] - half_height),
                half_width * 2.0,
                half_height * 2.0,
                facecolor="white",
                edgecolor="black",
                linewidth=0.9,
                label=label,
                zorder=2,
            )
        )
        if label is None:  # the live view shows vehicle IDs
            self.axes.text(
                vehicle[X], vehicle[Y], str(int(vehicle[ID])), ha="center", va="center", fontsize=8, zorder=4
            )
        self._draw_velocity((vehicle[X], vehicle[Y]), (vehicle[SPEED], 0.0), duration_s=0.30)

    def _draw_pedestrian(self, state):
        position = (self.pedestrian_x, state.pedestrian_y)
        self.axes.add_patch(Circle(position, self.radius, facecolor="0.88", edgecolor="black", linewidth=0.9, zorder=3))
        self._draw_velocity(position, (0.0, state.pedestrian_speed), duration_s=0.45)

    def _draw_velocity(self, position, velocity, duration_s):
        if abs(velocity[0]) <= 1e-12 and abs(velocity[1]) <= 1e-12:
            return
        self.axes.arrow(
            position[0],
            position[1],
            velocity[0] * duration_s,
            velocity[1] * duration_s,
            width=0.0,
            head_width=0.18,
            head_length=0.28,
            length_includes_head=True,
            color="0.35",
            linewidth=0.8,
            zorder=5,
        )
