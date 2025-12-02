"""
centralized configuration for the upgraded fluid engine.

the dataclass intentionally exposes most of the gameplay / physics knobs so the
visual layer (and, optionally, the user) can tweak them at runtime.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass
class FluidConfig:
    # grid / physics ---------------------------------------------------------
    N: int = 128
    L: float = 1.0
    dt: float = 0.01
    nu: float = 4e-4  # dynamic viscosity on the MAC grid
    dye_diffusion: float = 1.5e-5
    temperature_diffusion: float = 2.0e-4
    ambient_temperature: float = 0.0
    cooling_rate: float = 0.15
    gravity: Tuple[float, float] = (0.0, -1.5)
    buoyancy_beta: float = 2.5
    boundary_type: str = "no-slip"  # "no-slip" or "free-slip"

    # injection / interaction ------------------------------------------------
    injection_strength: float = 420.0
    dye_amount: float = 3.0
    temperature_injection: float = 6.0
    injection_radius: float = 0.04  # physical radius

    # obstacles --------------------------------------------------------------
    use_obstacle: bool = True
    obstacle_specs: List[Dict] = field(
        default_factory=lambda: [
            {
                "name": "central_box",
                "type": "rect",
                "center": (0.5, 0.5),
                "size": (0.22, 0.22),
                "enabled": False,
            },
            {
                "name": "ring",
                "type": "ring",
                "center": (0.5, 0.5),
                "radius": 0.22,
                "thickness": 0.04,
                "enabled": False,
            },
        ]
    )
    obstacle_image: str | None = None  # optional PNG mask

    # visualization ----------------------------------------------------------
    figsize: Tuple[float, float] = (8.0, 8.0)
    fps: int = 60
    show_vorticity: bool = True
    glow_effect: bool = True
    color_modes: Tuple[str, ...] = (
        "smoke",
        "fire",
        "velocity",
        "temperature",
        "rainbow",
    )
    initial_color_mode: str = "smoke"

    # exports ----------------------------------------------------------------
    save_movie: bool = False
    movie_filename: str = "fluid_sim.mp4"
    export_png_frames: bool = False
    png_dir: Path = Path("plots/frames")
    export_npz: bool = False
    snapshot_dir: Path = Path("plots/snapshots")
    snapshot_interval: int = 30

    # ffmpeg path (set to None to let Matplotlib search PATH)
    ffmpeg_path: str | None = None

    # optional Taichi acceleration -------------------------------------------
    use_taichi: bool = False
    taichi_backend: str | None = None  # auto-detect if None
