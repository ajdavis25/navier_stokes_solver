"""
upgraded 2d incompressible navier-stokes solver on a MAC grid.

highlights
----------
* staggered velocities (u on vertical faces, v on horizontal faces)
* mac-cormack (BFECC) advection with monotonic clamping for velocities,
  dye and temperature
* buoyant smoke using a second scalar temperature field
* arbitrary obstacle masks (analytic descriptions or PNG images)
* optional Taichi kernels accelerating the diffusion / projection passes
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter, zoom

try:  # PNG obstacle masks
    import matplotlib.image as mpimg
except Exception:  # pragma: no cover - matplotlib always available in this project
    mpimg = None

try:
    import taichi as ti
except Exception:  # pragma: no cover - taichi is optional
    ti = None

EPS = 1e-6


class FluidSimulation:
    """encapsulates the MAC grid state, numerics, and runtime controls"""

    def __init__(self, config):
        self.cfg = config
        self.N = config.N
        self.L = config.L
        self.dx = self.L / self.N
        self.dt = config.dt
        self.frame_id = 0

        self.coords = self._build_coordinate_grids()
        self.grid_bounds = self._build_grid_bounds()
        self._init_fields()

        self.obstacle_fields = self._load_obstacles()
        self.rebuild_obstacle_masks()

        self.pending_velocity_u = np.zeros_like(self.u)
        self.pending_velocity_v = np.zeros_like(self.v)
        self.pending_dye = np.zeros_like(self.dye)
        self.pending_temperature = np.zeros_like(self.temperature)

        self.metrics = {"cfl": 0.0, "max_div": 0.0, "frame": 0}

        self.use_taichi = bool(config.use_taichi and ti is not None)
        self.taichi = (
            TaichiKernels(self.N, self.dx, config.taichi_backend)
            if self.use_taichi
            else None
        )

    # ------------------------------------------------------------------ setup
    def _init_fields(self):
        shape_center = (self.N, self.N)
        self.u = np.zeros((self.N + 1, self.N), dtype=np.float32)
        self.v = np.zeros((self.N, self.N + 1), dtype=np.float32)
        self.pressure = np.zeros(shape_center, dtype=np.float32)
        self.dye = np.zeros(shape_center, dtype=np.float32)
        self.temperature = np.full(
            shape_center, self.cfg.ambient_temperature, dtype=np.float32
        )

        # gently spinning initial condition for nicer startup visuals
        Xc, Yc = self.coords["center"]
        cx = Xc - 0.5 * self.L
        cy = Yc - 0.5 * self.L
        r2 = cx**2 + cy**2
        swirl = np.exp(-32.0 * r2 / (self.L * self.L))
        u_center = -cy * swirl
        v_center = cx * swirl
        self._write_center_velocity_to_faces(u_center, v_center)
        self.dye = np.exp(-140.0 * r2 / (self.L * self.L)).astype(np.float32)

    def _build_coordinate_grids(self) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        coords: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        idx = (np.arange(self.N, dtype=np.float32) + 0.5) * self.dx
        Xc, Yc = np.meshgrid(idx, idx, indexing="ij")
        coords["center"] = (Xc, Yc)

        xu = np.arange(self.N + 1, dtype=np.float32) * self.dx
        Yu = idx
        Xu, Yu = np.meshgrid(xu, Yu, indexing="ij")
        coords["u"] = (Xu, Yu)

        Xv = idx
        yv = np.arange(self.N + 1, dtype=np.float32) * self.dx
        Xv, Yv = np.meshgrid(Xv, yv, indexing="ij")
        coords["v"] = (Xv, Yv)
        return coords

    def _build_grid_bounds(self) -> Dict[str, Tuple[float, float, float, float]]:
        bounds = {
            "center": (
                0.5 * self.dx,
                self.L - 0.5 * self.dx,
                0.5 * self.dx,
                self.L - 0.5 * self.dx,
            ),
            "u": (0.0, self.L, 0.5 * self.dx, self.L - 0.5 * self.dx),
            "v": (0.5 * self.dx, self.L - 0.5 * self.dx, 0.0, self.L),
        }
        return bounds

    def _write_center_velocity_to_faces(self, uc, vc):
        self.u[1:-1, :] = 0.5 * (uc[1:, :] + uc[:-1, :])
        self.v[:, 1:-1] = 0.5 * (vc[:, 1:] + vc[:, :-1])
        self.u[0, :] = 0.0
        self.u[-1, :] = 0.0
        self.v[:, 0] = 0.0
        self.v[:, -1] = 0.0

    # -------------------------------------------------------------- obstacles
    def _load_obstacles(self) -> Dict[str, Dict]:
        if not self.cfg.use_obstacle:
            return {}

        specs = getattr(self.cfg, "obstacle_specs", []) or []
        fields: Dict[str, Dict] = {}
        for spec in specs:
            mask = self._rasterize_obstacle(spec)
            if mask is None:
                continue
            fields[spec["name"]] = {
                "mask": mask,
                "enabled": bool(spec.get("enabled", True)),
            }

        if self.cfg.obstacle_image:
            image_mask = self._mask_from_image(Path(self.cfg.obstacle_image))
            fields["image_mask"] = {"mask": image_mask, "enabled": True}

        return fields

    def _mask_from_image(self, path: Path) -> np.ndarray:
        if mpimg is None:
            raise RuntimeError("matplotlib is required to load image masks")
        data = mpimg.imread(path)
        if data.ndim == 3:
            data = data[..., 0]
        data = np.array(data, dtype=np.float32)
        zoom_factors = (
            self.N / max(data.shape[0], 1),
            self.N / max(data.shape[1], 1),
        )
        resized = zoom(data, zoom_factors, order=0)
        return (resized > 0.5).astype(bool)

    def _rasterize_obstacle(self, spec: Dict) -> np.ndarray | None:
        kind = spec.get("type", "rect")
        enabled = bool(spec.get("enabled", True))
        if not enabled:
            return np.zeros((self.N, self.N), dtype=bool)

        Xc, Yc = self.coords["center"]
        mask = np.zeros((self.N, self.N), dtype=bool)
        center = np.array(spec.get("center", (0.5, 0.5)), dtype=np.float32) * self.L

        if kind == "rect":
            size = np.array(spec.get("size", (0.25, 0.25)), dtype=np.float32) * self.L
            half = 0.5 * size
            mask = (np.abs(Xc - center[0]) <= half[0]) & (
                np.abs(Yc - center[1]) <= half[1]
            )
        elif kind == "circle":
            radius = float(spec.get("radius", 0.15)) * self.L
            r = np.sqrt((Xc - center[0]) ** 2 + (Yc - center[1]) ** 2)
            if "thickness" in spec:
                thickness = float(spec["thickness"]) * self.L
                mask = np.abs(r - radius) <= 0.5 * thickness
            else:
                mask = r <= radius
        elif kind == "ring":
            radius = float(spec.get("radius", 0.05)) * self.L
            thickness = float(spec.get("thickness", 0.04)) * self.L
            r = np.sqrt((Xc - center[0]) ** 2 + (Yc - center[1]) ** 2)
            inner = np.maximum(radius - 0.5 * thickness, 0.0)
            outer = radius + 0.5 * thickness
            mask = (r >= inner) & (r <= outer)
        else:
            return None

        return mask

    def _update_face_masks(self):
        if self.obstacle_mask is None:
            self.u_solid = np.zeros_like(self.u, dtype=bool)
            self.v_solid = np.zeros_like(self.v, dtype=bool)
            return

        mask = self.obstacle_mask
        self.u_solid = np.zeros_like(self.u, dtype=bool)
        self.u_solid[1:-1, :] = mask[:-1, :] | mask[1:, :]
        self.u_solid[0, :] = True
        self.u_solid[-1, :] = True

        self.v_solid = np.zeros_like(self.v, dtype=bool)
        self.v_solid[:, 1:-1] = mask[:, :-1] | mask[:, 1:]
        self.v_solid[:, 0] = True
        self.v_solid[:, -1] = True

    # -------------------------------------------------------------- utilities
    def available_obstacles(self) -> List[str]:
        return list(self.obstacle_fields.keys())

    def set_obstacle_enabled(self, name: str, enabled: bool):
        desired = bool(enabled)
        specs = getattr(self.cfg, "obstacle_specs", []) or []
        for spec in specs:
            if spec.get("name") == name:
                spec["enabled"] = desired
                break
        if name in self.obstacle_fields:
            self.obstacle_fields[name]["enabled"] = desired

    def rebuild_obstacle_masks(self):
        if not self.cfg.use_obstacle:
            self.obstacle_fields = {}
            self.obstacle_mask = None
            self._update_face_masks()
            return

        specs = getattr(self.cfg, "obstacle_specs", []) or []
        spec_names = set()
        combined_masks: List[np.ndarray] = []

        for spec in specs:
            name = spec.get("name")
            if not name:
                continue
            spec_names.add(name)
            mask = self._rasterize_obstacle(spec)
            if mask is None:
                self.obstacle_fields.pop(name, None)
                continue
            entry = self.obstacle_fields.setdefault(
                name,
                {"mask": mask, "enabled": bool(spec.get("enabled", True))},
            )
            entry["mask"] = mask
            entry["enabled"] = bool(spec.get("enabled", True))
            if entry["enabled"]:
                combined_masks.append(mask)

        for name, data in list(self.obstacle_fields.items()):
            if name in spec_names:
                continue
            mask = data.get("mask")
            if mask is None:
                continue
            if data.get("enabled", True):
                combined_masks.append(mask)

        if combined_masks:
            self.obstacle_mask = np.logical_or.reduce(combined_masks)
        else:
            self.obstacle_mask = None

        self._update_face_masks()

    # --------------------------------------------------------------- pipeline
    def step(self):
        self._apply_pending_sources()
        self._apply_forces()
        self._apply_boundary_conditions()
        self._apply_obstacle_constraints()

        if self.cfg.nu > 0:
            self._diffuse_velocity(self.cfg.nu)
            self._apply_boundary_conditions()
            self._apply_obstacle_constraints()

        self._project_velocity()

        self.u = self._advect_field(self.u, grid="u")
        self.v = self._advect_field(self.v, grid="v")
        self._apply_boundary_conditions()
        self._apply_obstacle_constraints()
        self._project_velocity()

        self.dye = self._advect_field(self.dye, grid="center")
        self.temperature = self._advect_field(self.temperature, grid="center")

        if self.cfg.dye_diffusion > 0:
            self.dye = self._diffuse_scalar(self.dye, self.cfg.dye_diffusion)
        if self.cfg.temperature_diffusion > 0:
            self.temperature = self._diffuse_scalar(
                self.temperature, self.cfg.temperature_diffusion
            )

        self._cool_to_ambient()
        self._apply_obstacle_constraints()
        self._compute_metrics()
        self.frame_id += 1

    # ----------------------------------------------------------- public api
    def inject_impulse(
        self,
        x: float,
        y: float,
        velocity: Tuple[float, float] = (0.0, 0.0),
        dye_amount: float | None = None,
        temperature_amount: float | None = None,
        radius: float | None = None,
    ):
        if x is None or y is None:
            return
        if not (0.0 <= x <= self.L and 0.0 <= y <= self.L):
            return
        radius = radius if radius is not None else self.cfg.injection_radius
        dye_amount = dye_amount if dye_amount is not None else self.cfg.dye_amount
        temperature_amount = (
            temperature_amount
            if temperature_amount is not None
            else self.cfg.temperature_injection
        )

        def radial_weight(coord_pair):
            X, Y = coord_pair
            dist2 = (X - x) ** 2 + (Y - y) ** 2
            rad = max(radius * self.L, self.dx)
            return np.exp(-dist2 / (2.0 * rad * rad))

        w_center = radial_weight(self.coords["center"])
        if self.obstacle_mask is not None:
            w_center = np.where(self.obstacle_mask, 0.0, w_center)
        self.pending_dye += dye_amount * w_center
        self.pending_temperature += temperature_amount * w_center

        w_u = radial_weight(self.coords["u"])
        w_v = radial_weight(self.coords["v"])
        self.pending_velocity_u += velocity[0] * w_u
        self.pending_velocity_v += velocity[1] * w_v

    def set_viscosity(self, nu: float):
        self.cfg.nu = max(0.0, float(nu))

    def set_buoyancy(self, coeff: float):
        self.cfg.buoyancy_beta = float(coeff)

    def set_injection_strength(self, strength: float):
        self.cfg.injection_strength = float(strength)

    def clear_dye(self):
        self.dye.fill(0.0)

    def clear_temperature(self):
        self.temperature.fill(self.cfg.ambient_temperature)

    def save_state_npz(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            u=self.u,
            v=self.v,
            dye=self.dye,
            temperature=self.temperature,
            pressure=self.pressure,
            obstacle_mask=self.obstacle_mask,
            frame=self.frame_id,
        )

    def get_state(self) -> Dict[str, np.ndarray]:
        return {
            "u": self.u.copy(),
            "v": self.v.copy(),
            "dye": self.dye.copy(),
            "temperature": self.temperature.copy(),
            "pressure": self.pressure.copy(),
        }

    # --------------------------------------------------------- diagnostics
    def divergence(self) -> np.ndarray:
        div = (
            (self.u[1:, :] - self.u[:-1, :]) + (self.v[:, 1:] - self.v[:, :-1])
        ) / self.dx
        if self.obstacle_mask is not None:
            div = np.where(self.obstacle_mask, 0.0, div)
        return div

    def center_velocity(self) -> Tuple[np.ndarray, np.ndarray]:
        u_center = 0.5 * (self.u[:-1, :] + self.u[1:, :])
        v_center = 0.5 * (self.v[:, :-1] + self.v[:, 1:])
        return u_center, v_center

    def speed_field(self) -> np.ndarray:
        uc, vc = self.center_velocity()
        return np.sqrt(uc**2 + vc**2)

    def vorticity(self) -> np.ndarray:
        uc, vc = self.center_velocity()
        w = np.zeros_like(uc)
        w[1:-1, :] = (vc[2:, :] - vc[:-2, :]) / (2.0 * self.dx)
        w[:, 1:-1] -= (uc[:, 2:] - uc[:, :-2]) / (2.0 * self.dx)
        w[0, :] = w[1, :]
        w[-1, :] = w[-2, :]
        w[:, 0] = w[:, 1]
        w[:, -1] = w[:, -2]
        if self.obstacle_mask is not None:
            w = np.where(self.obstacle_mask, 0.0, w)
        return w

    # ------------------------------------------------------ internal steps
    def _apply_pending_sources(self):
        self.u += self.pending_velocity_u
        self.v += self.pending_velocity_v
        self.dye += self.pending_dye
        self.temperature += self.pending_temperature

        self.pending_velocity_u.fill(0.0)
        self.pending_velocity_v.fill(0.0)
        self.pending_dye.fill(0.0)
        self.pending_temperature.fill(0.0)

    def _apply_forces(self):
        gx, gy = self.cfg.gravity
        self.u += gx * self.dt
        self.v += gy * self.dt

        buoy = self.cfg.buoyancy_beta * (
            self.temperature - self.cfg.ambient_temperature
        )
        buoy_faces = np.zeros_like(self.v)
        buoy_faces[:, 1:-1] = 0.5 * (buoy[:, :-1] + buoy[:, 1:])
        buoy_faces[:, 0] = buoy[:, 0]
        buoy_faces[:, -1] = buoy[:, -1]
        self.v += self.dt * buoy_faces

    def _apply_boundary_conditions(self):
        # enforce solid walls
        self.u[0, :] = 0.0
        self.u[-1, :] = 0.0
        self.v[:, 0] = 0.0
        self.v[:, -1] = 0.0

        if self.cfg.boundary_type == "no-slip":
            self.u[:, 0] = 0.0
            self.u[:, -1] = 0.0
            self.v[0, :] = 0.0
            self.v[-1, :] = 0.0
        else:  # free-slip: mirror tangential component
            self.u[:, 0] = self.u[:, 1]
            self.u[:, -1] = self.u[:, -2]
            self.v[0, :] = self.v[1, :]
            self.v[-1, :] = self.v[-2, :]

    def _apply_obstacle_constraints(self):
        if self.obstacle_mask is None:
            return
        self.u[self.u_solid] = 0.0
        self.v[self.v_solid] = 0.0
        self.dye = np.where(self.obstacle_mask, 0.0, self.dye)
        self.temperature = np.where(
            self.obstacle_mask, self.cfg.ambient_temperature, self.temperature
        )

    def _cool_to_ambient(self):
        damp = self.cfg.cooling_rate * self.dt
        if damp > 0:
            self.temperature += -damp * (
                self.temperature - self.cfg.ambient_temperature
            )

    def _diffuse_velocity(self, coeff: float):
        self.u = self._diffuse_component(self.u, coeff, self.u_solid)
        self.v = self._diffuse_component(self.v, coeff, self.v_solid)

    def _diffuse_component(self, field, coeff, solid_mask):
        if coeff <= 0:
            return field
        a = coeff * self.dt / (self.dx * self.dx)
        if a < EPS:
            return field
        x = field.copy()
        for _ in range(40):
            x_old = x.copy()
            x[1:-1, 1:-1] = (
                x_old[2:, 1:-1]
                + x_old[:-2, 1:-1]
                + x_old[1:-1, 2:]
                + x_old[1:-1, :-2]
                + field[1:-1, 1:-1] * a
            ) / (4.0 + a)
            x[solid_mask] = 0.0
        return x

    def _diffuse_scalar(self, field, coeff):
        if coeff <= 0:
            return field
        a = coeff * self.dt / (self.dx * self.dx)
        x = field.copy()
        mask = self.obstacle_mask
        for _ in range(30):
            x_new = x.copy()
            x_new[1:-1, 1:-1] = (
                x[2:, 1:-1]
                + x[:-2, 1:-1]
                + x[1:-1, 2:]
                + x[1:-1, :-2]
                + field[1:-1, 1:-1] * a
            ) / (4.0 + a)
            x_new[0, :] = x_new[1, :]
            x_new[-1, :] = x_new[-2, :]
            x_new[:, 0] = x_new[:, 1]
            x_new[:, -1] = x_new[:, -2]
            if mask is not None:
                x_new = np.where(mask, 0.0, x_new)
            x = x_new
        return x

    def _advect_field(self, field, grid: str):
        forward = self._semi_lagrangian(field, self.dt, grid)
        backward = self._semi_lagrangian(forward, -self.dt, grid)
        corrected = forward + 0.5 * (field - backward)
        local_min = minimum_filter(field, size=3, mode="nearest")
        local_max = maximum_filter(field, size=3, mode="nearest")
        corrected = np.clip(corrected, local_min, local_max)
        return corrected.astype(np.float32)

    def _semi_lagrangian(self, field, dt, grid: str):
        X, Y = self.coords[grid]
        vel_x, vel_y = self._sample_velocity(X, Y)
        Xd = X - dt * vel_x
        Yd = Y - dt * vel_y
        xmin, xmax, ymin, ymax = self.grid_bounds[grid]
        Xd = np.clip(Xd, xmin + EPS, xmax - EPS)
        Yd = np.clip(Yd, ymin + EPS, ymax - EPS)
        return self._sample_field(field, Xd, Yd, grid)

    def _sample_velocity(self, X, Y):
        u_val = self._sample_field(self.u, X, Y, "u")
        v_val = self._sample_field(self.v, X, Y, "v")
        return u_val, v_val

    def _sample_field(self, field, X, Y, grid: str):
        inv_dx = 1.0 / self.dx
        if grid == "center":
            s = X * inv_dx - 0.5
            t = Y * inv_dx - 0.5
        elif grid == "u":
            s = X * inv_dx
            t = Y * inv_dx - 0.5
        else:  # "v"
            s = X * inv_dx - 0.5
            t = Y * inv_dx

        nx, ny = field.shape
        s = np.clip(s, 0.0, nx - 1 - EPS)
        t = np.clip(t, 0.0, ny - 1 - EPS)
        i0 = np.floor(s).astype(int)
        j0 = np.floor(t).astype(int)
        i1 = np.clip(i0 + 1, 0, nx - 1)
        j1 = np.clip(j0 + 1, 0, ny - 1)

        fx = s - i0
        fy = t - j0

        f00 = field[i0, j0]
        f10 = field[i1, j0]
        f01 = field[i0, j1]
        f11 = field[i1, j1]

        return (
            (1 - fx) * (1 - fy) * f00
            + fx * (1 - fy) * f10
            + (1 - fx) * fy * f01
            + fx * fy * f11
        ).astype(np.float32)

    def _project_velocity(self):
        div = self.divergence()
        if self.use_taichi and self.taichi is not None:
            self.pressure = self.taichi.solve_pressure(div, self.obstacle_mask)
        else:
            self.pressure = self._solve_pressure_cpu(div)
        grad_scale = self.dt / self.dx
        self.u[1:-1, :] -= grad_scale * (self.pressure[1:, :] - self.pressure[:-1, :])
        self.v[:, 1:-1] -= grad_scale * (self.pressure[:, 1:] - self.pressure[:, :-1])
        self._apply_obstacle_constraints()
        self.metrics["max_div"] = float(np.max(np.abs(div)))

    def _solve_pressure_cpu(self, div):
        p = np.zeros_like(div)
        mask = self.obstacle_mask
        for _ in range(60):
            p_new = p.copy()
            p_new[1:-1, 1:-1] = (
                p[2:, 1:-1]
                + p[:-2, 1:-1]
                + p[1:-1, 2:]
                + p[1:-1, :-2]
                - div[1:-1, 1:-1] * self.dx * self.dx
            ) * 0.25
            p_new[0, :] = p_new[1, :]
            p_new[-1, :] = p_new[-2, :]
            p_new[:, 0] = p_new[:, 1]
            p_new[:, -1] = p_new[:, -2]
            if mask is not None:
                p_new = np.where(mask, 0.0, p_new)
            p = p_new
        return p

    def _compute_metrics(self):
        speed = self.speed_field()
        umax = float(np.max(speed))
        self.metrics["cfl"] = umax * self.dt / self.dx if umax > 0 else 0.0
        self.metrics["frame"] = self.frame_id


if ti is not None:

    class TaichiKernels:
        """optional Taichi kernels for the heaviest linear solves."""

        def __init__(self, N: int, dx: float, backend: str | None):
            arch = self._choose_arch(backend)
            ti.init(arch=arch, default_fp=ti.f32, offline_cache=True)
            self.N = N
            self.dx = dx
            self.iters = 80
            self.p = ti.field(dtype=ti.f32, shape=(N, N))
            self.tmp = ti.field(dtype=ti.f32, shape=(N, N))
            self.div = ti.field(dtype=ti.f32, shape=(N, N))
            self.mask = ti.field(dtype=ti.i32, shape=(N, N))

        @staticmethod
        def _choose_arch(requested: str | None):
            if requested:
                requested = requested.lower()
                if requested == "vulkan" and ti.vulkan:
                    return ti.vulkan
                if requested == "cuda" and ti.cuda:
                    return ti.cuda
                if requested == "metal" and ti.metal:
                    return ti.metal
            for arch in (ti.vulkan, ti.cuda, ti.metal, ti.gpu, ti.cpu):
                if arch:
                    return arch
            return ti.cpu

        def solve_pressure(self, divergence: np.ndarray, obstacle: np.ndarray | None):
            self.p.fill(0.0)
            self.tmp.fill(0.0)
            self.div.from_numpy(divergence.astype(np.float32))
            if obstacle is not None:
                self.mask.from_numpy(obstacle.astype(np.int32))
            else:
                self.mask.fill(0)

            for _ in range(self.iters):
                self._jacobi_step()
                self.p, self.tmp = self.tmp, self.p

            return self.p.to_numpy()

        @ti.kernel
        def _jacobi_step(self):
            h2 = self.dx * self.dx
            for i, j in ti.ndrange(self.N, self.N):
                if self.mask[i, j] == 1:
                    self.tmp[i, j] = 0.0
                else:
                    left = 0.0
                    right = 0.0
                    down = 0.0
                    up = 0.0
                    if i > 0 and self.mask[i - 1, j] == 0:
                        left = self.p[i - 1, j]
                    if i < self.N - 1 and self.mask[i + 1, j] == 0:
                        right = self.p[i + 1, j]
                    if j > 0 and self.mask[i, j - 1] == 0:
                        down = self.p[i, j - 1]
                    if j < self.N - 1 and self.mask[i, j + 1] == 0:
                        up = self.p[i, j + 1]
                    self.tmp[i, j] = (
                        0.25 * (left + right + up + down - self.div[i, j] * h2)
                    )

else:

    class TaichiKernels:
        """placeholder used when Taichi is unavailable."""

        def __init__(self, *_args, **_kwargs):
            raise RuntimeError(
                "Taichi acceleration requested, but the 'taichi' package is not installed."
            )
