"""
entry point for the fluid simulation project.

this file wires together configuration, the numerical solver, and the
visualization front-end. it is intentionally simple so a code model like
codex can focus on changing internals without worrying about setup.
"""

from config import FluidConfig
from visualization import FluidVisualizer


def main():
    cfg = FluidConfig(
        # toggle this to True if you want an mp4 instead of an interactive window
        save_movie=False,
        # set this if ffmpeg isn't on PATH:
        # ffmpeg_path=r"C:\ffmpeg\ffmpeg-2025-10-21-git-535d4047d3-essentials_build\bin\ffmpeg.exe",
    )

    viz = FluidVisualizer(cfg)

    if cfg.save_movie:
        viz.save_movie()
    else:
        viz.show()


if __name__ == "__main__":
    main()
