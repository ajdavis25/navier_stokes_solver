"""
interactive visualization / GUI for the upgraded fluid simulation.

major features
--------------
* mouse-driven injection of momentum, dye, and temperature
* realtime diagnostics (CFL, divergence) and vorticity glow
* modernized control panel with styled sliders, buttons, and toggles
* optional PNG/mp4/npz exports and Taichi-backed video output
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.widgets import Button, CheckButtons, RadioButtons, Slider
from scipy.ndimage import gaussian_filter

try:  # optional GPU acceleration
    import taichi as ti
except Exception:  # pragma: no cover - Taichi optional
    ti = None

from simulation import FluidSimulation


class FluidVisualizer:
    """Matplotlib/GUI front-end for the MAC solver."""

    def __init__(self, config):
        self.cfg = config
        self.sim = FluidSimulation(config)
        self.color_mode = (
            config.initial_color_mode
            if config.initial_color_mode in config.color_modes
            else config.color_modes[0]
        )

        if config.ffmpeg_path:
            mpl.rcParams["animation.ffmpeg_path"] = str(config.ffmpeg_path)

        self.png_dir = Path(config.png_dir)
        self.snapshot_dir = Path(config.snapshot_dir)
        self.last_mouse_pos: tuple[float, float] | None = None
        self.drag_active = False

        plt.style.use("dark_background")
        self.fig = plt.figure(figsize=config.figsize)
        self.ax = self.fig.add_axes([0.05, 0.08, 0.62, 0.86])
        self.ax.set_xlim(0, config.L)
        self.ax.set_ylim(0, config.L)
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.ax.set_title("stable fluids playground", fontsize=12)
        self.panel_bounds = {"left": 0.7, "bottom": 0.08, "width": 0.27, "height": 0.86}
        self._panel_patch = None

        self._setup_plot_elements()
        self._setup_widgets()
        self._setup_events()

        self.anim = None

    # ------------------------------------------------------------------ gui layout
    def _setup_plot_elements(self):
        extent = [0, self.cfg.L, 0, self.cfg.L]
        self.extent = extent

        self.img = self.ax.imshow(
            self.sim.dye.T, origin="lower", extent=extent, cmap="gray", alpha=0.95
        )

        self.vort_img = None
        if self.cfg.show_vorticity:
            self.vort_img = self.ax.imshow(
                np.zeros_like(self.sim.dye).T,
                origin="lower",
                extent=extent,
                cmap="coolwarm",
                alpha=0.25,
                vmin=-1.0,
                vmax=1.0,
            )

        self.glow_img = None
        if self.cfg.glow_effect:
            self.glow_img = self.ax.imshow(
                np.zeros_like(self.sim.dye).T,
                origin="lower",
                extent=extent,
                cmap="magma",
                alpha=0.22,
            )

        self.obstacle_img = None
        if self.sim.obstacle_mask is not None:
            self.obstacle_img = self._create_obstacle_artist()

        stride = max(1, self.cfg.N // 32)
        self.quiver_stride = stride
        Xc, Yc = self.sim.coords["center"]
        Xs = Xc[::stride, ::stride]
        Ys = Yc[::stride, ::stride]
        zeros = np.zeros_like(Xs)
        self.quiver = self.ax.quiver(
            Xs, Ys, zeros, zeros, color="white", scale=90, width=0.002, alpha=0.5
        )

        self.metrics_text = self.ax.text(
            0.02,
            0.97,
            "",
            transform=self.ax.transAxes,
            ha="left",
            va="top",
            fontsize=9,
        )

        self.instructions = self.ax.text(
            0.5,
            0.02,
            "drag to stir | shift+drag = force boost",
            transform=self.ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=8,
            alpha=0.75,
        )

    def _setup_widgets(self):
        self._ensure_panel_background()

        panel = self.panel_bounds
        top = panel["bottom"] + panel["height"]
        left = panel["left"] + 0.03
        width = panel["width"] - 0.07

        slider_height = 0.035
        slider_gap = 0.03
        cursor = top - 0.03

        slider_defs = [
            ("viscosity", 1e-5, 5e-3, self.cfg.nu, "%.1e"),
            ("dye amt", 0.1, 12.0, self.cfg.dye_amount, "%.2f"),
            ("force", 0.2, 4.0, 1.0, "%.2f"),
            ("buoyancy", 0.5, 5.0, self.cfg.buoyancy_beta, "%.2f"),
        ]

        sliders: dict[str, Slider] = {}
        for label, vmin, vmax, value, fmt in slider_defs:
            cursor -= slider_height
            sliders[label] = self._add_slider(
                left, cursor, width, slider_height, label, vmin, vmax, value, fmt
            )
            cursor -= slider_gap

        self.viscosity_slider = sliders["viscosity"]
        self.viscosity_slider.on_changed(self.sim.set_viscosity)
        self.dye_slider = sliders["dye amt"]
        self.force_slider = sliders["force"]
        self.force_gain = self.force_slider.val

        def _update_force(val):
            self.force_gain = val
            self.sim.set_injection_strength(self.cfg.injection_strength * val)

        self.force_slider.on_changed(_update_force)
        self.sim.set_injection_strength(self.cfg.injection_strength * self.force_gain)
        self.buoy_slider = sliders["buoyancy"]
        self.buoy_slider.on_changed(self.sim.set_buoyancy)

        button_bottom = panel["bottom"] + 0.08

        block_gap = 0.06
        color_height = 0.2
        cursor -= block_gap + color_height
        cursor = max(cursor, button_bottom + color_height + block_gap + 0.02)
        radio_ax = self.fig.add_axes([left, cursor, width, color_height])
        radio_ax.set_facecolor("#1a1a1a")
        radio_ax.set_zorder(2.0)
        radio_ax.set_title("colormap", color="#dadada", fontsize=9, pad=4)
        try:
            color_index = self.cfg.color_modes.index(self.color_mode)
        except ValueError:
            color_index = 0
        self.color_radio = RadioButtons(
            radio_ax, self.cfg.color_modes, active=color_index
        )
        self._style_radio_buttons(self.color_mode)
        self.color_radio.on_clicked(self._on_color_mode)

        self.obstacle_names = self.sim.available_obstacles()
        if self.obstacle_names:
            obs_height = 0.1
            cursor -= block_gap + obs_height
            obs_ax = self.fig.add_axes([left, cursor, width, obs_height])
            obs_ax.set_facecolor("#1a1a1a")
            obs_ax.set_zorder(2.0)
            obs_ax.set_title("obstacles", color="#dadada", fontsize=9, pad=4)
            states = [
                self.sim.obstacle_fields[name]["enabled"]
                for name in self.obstacle_names
            ]
            self.obs_checks = CheckButtons(obs_ax, self.obstacle_names, states)
            self._style_obstacle_choices()
            self.obs_checks.on_clicked(self._on_obstacle_toggle)
        else:
            self.obs_checks = None

        reset_ax = self.fig.add_axes([left, button_bottom, 0.12, 0.055])
        reset_ax.set_zorder(2.0)
        self.reset_button = Button(reset_ax, "clear dye")
        self._style_button(self.reset_button)
        self.reset_button.on_clicked(lambda *_: self.sim.clear_dye())

        snap_ax = self.fig.add_axes([left + 0.14, button_bottom, 0.12, 0.055])
        snap_ax.set_zorder(2.0)
        self.snapshot_button = Button(snap_ax, "save npz")
        self._style_button(self.snapshot_button)
        self.snapshot_button.on_clicked(lambda *_: self._save_snapshot())

    def _setup_events(self):
        self.fig.canvas.mpl_connect("button_press_event", self._on_mouse_press)
        self.fig.canvas.mpl_connect("button_release_event", self._on_mouse_release)
        self.fig.canvas.mpl_connect("motion_notify_event", self._on_mouse_drag)

    def _has_interactive_backend(self) -> bool:
        backend = mpl.get_backend().lower()
        return backend in {
            "gtk3agg",
            "gtk3cairo",
            "gtk4agg",
            "gtk4cairo",
            "macosx",
            "nbagg",
            "notebook",
            "qtagg",
            "qtcairo",
            "qt5agg",
            "qt5cairo",
            "tkagg",
            "tkcairo",
            "webagg",
            "wx",
            "wxagg",
            "wxcairo",
        }

    def _ensure_animation(self):
        if self.anim is None:
            self.anim = FuncAnimation(
                self.fig,
                self._update_frame,
                interval=max(1, int(1000 / self.cfg.fps)),
                blit=False,
                cache_frame_data=False,
            )
        return self.anim

    # ---------------------------------------------------------------- public api
    def show(self):
        if not self._has_interactive_backend():
            raise RuntimeError(
                "Matplotlib is using the non-interactive "
                f"'{mpl.get_backend()}' backend. Install a GUI backend such as "
                "'python3-tk' and rerun, or set save_movie=True to export an mp4."
            )
        self._ensure_animation()
        plt.show()

    def save_movie(self, filename: str | None = None, frames: int | None = None):
        filename = filename or self.cfg.movie_filename
        total_frames = frames or int(self.cfg.fps * 10)
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)

        if self.cfg.use_taichi and ti is not None:
            manager = ti.tools.VideoManager(
                output_dir=str(path.parent),
                framerate=self.cfg.fps,
                automatic_build=False,
                output_name=path.stem,
            )
            for frame in range(total_frames):
                self._update_frame(frame)
                frame_rgb = self._capture_frame()
                manager.write_frame(frame_rgb)
            manager.make_video(gif=False, mp4=True)
        else:
            writer = FFMpegWriter(fps=self.cfg.fps, metadata={"artist": "ashton"})
            with writer.saving(self.fig, str(path), dpi=100):
                for frame in range(total_frames):
                    self._update_frame(frame)
                    writer.grab_frame()
        print(f"saved movie to {path}")

    # --------------------------------------------------------------- handlers
    def _on_mouse_press(self, event):
        if event.inaxes != self.ax:
            return
        self.drag_active = True
        self.last_mouse_pos = (event.xdata, event.ydata)
        self._inject_from_event(event, boost=event.key == "shift")

    def _on_mouse_release(self, event):
        self.drag_active = False
        self.last_mouse_pos = None

    def _on_mouse_drag(self, event):
        if not self.drag_active or event.inaxes != self.ax:
            return
        self._inject_from_event(event, boost=event.key == "shift")
        self.last_mouse_pos = (event.xdata, event.ydata)

    def _on_color_mode(self, label: str):
        self.color_mode = label
        self._style_radio_buttons(label)

    def _on_obstacle_toggle(self, label: str):
        if self.obs_checks is None or label not in self.obstacle_names:
            return
        idx = self.obstacle_names.index(label)
        new_state = bool(self.obs_checks.get_status()[idx])
        self.sim.set_obstacle_enabled(label, new_state)
        self.sim.rebuild_obstacle_masks()
        self._style_obstacle_choices()
        self._refresh_obstacle_overlay()

    def _save_snapshot(self):
        frame_path = self.snapshot_dir / f"state_{self.sim.frame_id:05d}.npz"
        self.sim.save_state_npz(frame_path)
        print(f"saved snapshot to {frame_path}")

    # ------------------------------------------------------------- internals
    def _inject_from_event(self, event, boost: bool = False):
        x, y = event.xdata, event.ydata
        if x is None or y is None:
            return
        if self.last_mouse_pos is None:
            vx = vy = 0.0
        else:
            scale = self.force_gain * (2.5 if boost else 1.0)
            dt = max(self.cfg.dt, 1e-4)
            vx = (x - self.last_mouse_pos[0]) / dt * scale
            vy = (y - self.last_mouse_pos[1]) / dt * scale
        self.sim.inject_impulse(
            x,
            y,
            velocity=(vx, vy),
            dye_amount=self.dye_slider.val,
            temperature_amount=0.5 * self.dye_slider.val,
        )

    def _update_frame(self, frame_idx: int):
        self.sim.step()
        base_field = self._compose_base_field()
        self.img.set_cmap(self._colormap_for_mode())
        self.img.set_data(base_field.T)

        if self.cfg.show_vorticity and self.vort_img is not None:
            vort = self.sim.vorticity()
            vmax = np.max(np.abs(vort)) + 1e-6
            self.vort_img.set_data((vort / vmax).T)

        if self.cfg.glow_effect and self.glow_img is not None:
            glow = gaussian_filter(np.abs(self.sim.vorticity()), sigma=1.2)
            glow = glow / (np.max(glow) + 1e-6)
            self.glow_img.set_data(glow.T)

        uc, vc = self.sim.center_velocity()
        stride = self.quiver_stride
        sl = slice(0, self.cfg.N, stride)
        self.quiver.set_UVC(uc[sl, sl], vc[sl, sl])

        self._update_metrics(frame_idx)
        self._handle_exports(frame_idx)

        return self.img

    def _compose_base_field(self):
        dye = self.sim.dye
        temp = self.sim.temperature
        speed = self.sim.speed_field()

        if self.color_mode == "smoke":
            field = dye
        elif self.color_mode == "fire":
            field = 0.6 * dye + 0.4 * np.clip(
                temp - self.cfg.ambient_temperature, 0.0, None
            )
        elif self.color_mode == "velocity":
            field = speed
        elif self.color_mode == "temperature":
            field = temp
        else:
            field = speed

        field = field - np.min(field)
        maximum = np.max(field) + 1e-6
        return (field / maximum).astype(np.float32)

    def _colormap_for_mode(self) -> str:
        mapping = {
            "smoke": "gray",
            "fire": "inferno",
            "velocity": "turbo",
            "temperature": "magma",
            "rainbow": "Spectral",
        }
        return mapping.get(self.color_mode, "viridis")

    def _update_metrics(self, frame_idx: int):
        metrics = self.sim.metrics
        self.metrics_text.set_text(
            f"frame {frame_idx:05d}\n"
            f"CFL {metrics['cfl']:.2f}   max|div| {metrics['max_div']:.2e}\n"
            f"visc {self.cfg.nu:.2e}  buoy {self.cfg.buoyancy_beta:.2f}"
        )

    def _handle_exports(self, frame_idx: int):
        frame_rgb = None
        if self.cfg.export_png_frames:
            self.png_dir.mkdir(parents=True, exist_ok=True)
            frame_path = self.png_dir / f"frame_{frame_idx:05d}.png"
            frame_rgb = frame_rgb or self._capture_frame()
            plt.imsave(frame_path, frame_rgb)

        if self.cfg.export_npz and frame_idx % max(1, self.cfg.snapshot_interval) == 0:
            frame_path = self.snapshot_dir / f"state_{frame_idx:05d}.npz"
            self.sim.save_state_npz(frame_path)

    def _capture_frame(self) -> np.ndarray:
        self.fig.canvas.draw()
        w, h = self.fig.canvas.get_width_height()
        buf = np.frombuffer(self.fig.canvas.tostring_rgb(), dtype=np.uint8)
        return buf.reshape((h, w, 3))

    # ---------------------------------------------------------------- helpers
    def _create_obstacle_artist(self):
        data = np.where(self.sim.obstacle_mask, 1.0, np.nan)
        return self.ax.imshow(
            data.T,
            origin="lower",
            extent=self.extent,
            cmap="Greys",
            alpha=0.55,
            vmin=0.0,
            vmax=1.0,
        )

    def _refresh_obstacle_overlay(self):
        if self.sim.obstacle_mask is None:
            if self.obstacle_img is not None:
                self.obstacle_img.remove()
                self.obstacle_img = None
            return
        mask = np.where(self.sim.obstacle_mask, 1.0, np.nan)
        if self.obstacle_img is None:
            self.obstacle_img = self._create_obstacle_artist()
        else:
            self.obstacle_img.set_data(mask.T)

    def _add_slider(
        self, left, bottom, width, height, label, vmin, vmax, value, valfmt="%.2f"
    ):
        ax = self.fig.add_axes([left, bottom, width, height])
        ax.set_facecolor("#1f1f1f")
        ax.set_zorder(2.0)
        slider = Slider(
            ax,
            label,
            vmin,
            vmax,
            valinit=value,
            valfmt=valfmt,
            color="#3fa9f5",
        )
        slider.label.set_color("#e8e8e8")
        slider.label.set_fontsize(9)
        slider.label.set_horizontalalignment("left")
        slider.label.set_position((0.0, 1.35))
        slider.valtext.set_color("#f7f7f7")
        slider.valtext.set_fontsize(9)
        slider.valtext.set_horizontalalignment("right")
        slider.valtext.set_position((1.0, 1.35))
        for spine in ax.spines.values():
            spine.set_color("#5a5a5a")
        track = getattr(slider, "poly", None)
        if track is not None:
            track.set_facecolor("#3fa9f5")
        handle = getattr(slider, "handle", None)
        if handle is not None:
            try:
                handle.set_facecolor("#fdfdfd")
                handle.set_edgecolor("#2b2b2b")
            except AttributeError:
                handle.set_color("#fdfdfd")
        return slider

    def _style_radio_buttons(self, active_label: str):
        radio = getattr(self, "color_radio", None)
        if radio is None:
            return
        circles = getattr(radio, "circles", None)
        if circles is None:
            circles = list(getattr(radio, "buttons", []))
        for idx, label in enumerate(radio.labels):
            label.set_color("#bcbcbc")
            label.set_fontsize(9)
            circle = circles[idx] if idx < len(circles) else None
            if circle is not None:
                circle.set_edgecolor("#777777")
                circle.set_facecolor("none")
            if label.get_text() == active_label:
                if circle is not None:
                    circle.set_facecolor("#47c2bf")
                label.set_color("white")

    def _style_obstacle_choices(self):
        if not self.obs_checks:
            return
        states = self.obs_checks.get_status()
        rectangles = getattr(self.obs_checks, "rectangles", None)
        if rectangles is None:
            rectangles = list(getattr(self.obs_checks, "boxes", []))
        for idx, label in enumerate(self.obs_checks.labels):
            rect = rectangles[idx] if idx < len(rectangles) else None
            enabled = states[idx]
            if rect is not None:
                rect.set_edgecolor("#777777")
                rect.set_linewidth(1.0)
                rect.set_facecolor("#245361" if enabled else "#161616")
            label.set_color("#ffffff" if enabled else "#777777")
            label.set_fontsize(9)

    def _style_button(self, button: Button):
        button.ax.set_facecolor("#e6e6e6")
        for spine in button.ax.spines.values():
            spine.set_color("#6a6a6a")
        button.label.set_color("#000000")

    def _ensure_panel_background(self):
        panel = self.panel_bounds
        pad = 0.015
        if self._panel_patch is not None:
            self._panel_patch.remove()
        patch = patches.FancyBboxPatch(
            (panel["left"] - pad, panel["bottom"] - pad),
            panel["width"] + 2 * pad,
            panel["height"] + 2 * pad,
            boxstyle="round,pad=0.01",
            transform=self.fig.transFigure,
            fc="#121212",
            ec="#565656",
            lw=1.3,
            zorder=0.1,
        )
        self.fig.add_artist(patch)
        self._panel_patch = patch
