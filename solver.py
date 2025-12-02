import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.ndimage import gaussian_filter

# settings – enable / disable features
SHOW_VORTICITY = True
GLOW_EFFECT = True
SAVE_MOVIE = True  # requires ffmpeg installed
USE_OBSTACLE = True

import taichi as ti

ti.init(arch=ti.gpu)


#   fluid solver (navier–stokes, 2d incompressible)


def compute_vorticity(u, v, dx):
    """compute scalar vorticity ω = dv/dx − du/dy"""
    dvdx = (np.roll(v, -1, 0) - np.roll(v, 1, 0)) / (2 * dx)
    dudy = (np.roll(u, -1, 1) - np.roll(u, 1, 1)) / (2 * dx)
    return dvdx - dudy


def init_obstacles(N, L=1.0):
    """square block obstacle, centered"""
    mask = np.zeros((N, N), bool)
    s0, s1 = int(N * 0.32), int(N * 0.68)
    mask[s0:s1, s0:s1] = True
    return mask


def enforce_obstacles(u, v, dye, mask):
    """obstacle = solid: velocity=0, dye stays constant"""
    u = u.copy()
    v = v.copy()
    u[mask] = 0
    v[mask] = 0
    return u, v, dye


def init_velocity(N, L=1.0):
    x = np.linspace(0, L, N, endpoint=False)
    y = np.linspace(0, L, N, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing="ij")
    u = np.sin(2 * np.pi * Y)
    v = -np.sin(2 * np.pi * X)
    return u, v


def init_dye(N):
    x = np.linspace(0, 1, N, endpoint=False)
    y = np.linspace(0, 1, N, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing="ij")
    return np.exp(-80 * ((X - 0.5) ** 2 + (Y - 0.5) ** 2))


def divergence(u, v, dx):
    dudx = (np.roll(u, -1, 0) - np.roll(u, 1, 0)) / (2 * dx)
    dvdy = (np.roll(v, -1, 1) - np.roll(v, 1, 1)) / (2 * dx)
    return dudx + dvdy


def project_velocity(u, v, L=1.0):
    N = u.shape[0]
    k = 2 * np.pi * np.fft.fftfreq(N, d=L / N)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    k2 = kx**2 + ky**2
    k2[0, 0] = 1  # avoid division by zero

    u_hat = np.fft.fft2(u)
    v_hat = np.fft.fft2(v)
    k_dot_u = kx * u_hat + ky * v_hat

    u_hat -= kx * k_dot_u / k2
    v_hat -= ky * k_dot_u / k2

    return np.fft.ifft2(u_hat).real, np.fft.ifft2(v_hat).real


def diffuse_velocity(u, v, nu, dt, L=1.0):
    N = u.shape[0]
    k = 2 * np.pi * np.fft.fftfreq(N, d=L / N)
    kx, ky = np.meshgrid(k, k)
    k2 = kx**2 + ky**2
    factor = 1 / (1 + nu * dt * k2)
    u = np.fft.ifft2(np.fft.fft2(u) * factor).real
    v = np.fft.ifft2(np.fft.fft2(v) * factor).real
    return u, v


def semi_lagrangian(u, v, f, dt, dx):
    N = f.shape[0]
    out = np.zeros_like(f)
    x = np.linspace(0, 1, N, endpoint=False)

    for i in range(N):
        for j in range(N):
            xp = (x[i] - dt * u[i, j]) % 1
            yp = (x[j] - dt * v[i, j]) % 1

            i0 = int(xp / dx) % N
            j0 = int(yp / dx) % N
            i1 = (i0 + 1) % N
            j1 = (j0 + 1) % N

            tx = (xp - i0 * dx) / dx
            ty = (yp - j0 * dx) / dx

            f00, f10 = f[i0, j0], f[i1, j0]
            f01, f11 = f[i0, j1], f[i1, j1]

            out[i, j] = (
                (1 - tx) * (1 - ty) * f00
                + tx * (1 - ty) * f10
                + (1 - tx) * ty * f01
                + tx * ty * f11
            )

    return out


def step(u, v, dye, dt, dx, nu, mask=None):
    u2 = semi_lagrangian(u, v, u, dt, dx)
    v2 = semi_lagrangian(u, v, v, dt, dx)
    u2, v2 = diffuse_velocity(u2, v2, nu, dt)
    u2, v2 = project_velocity(u2, v2)

    dye2 = semi_lagrangian(u2, v2, dye, dt, dx)

    if mask is not None:
        u2, v2, dye2 = enforce_obstacles(u2, v2, dye2, mask)

    return u2, v2, dye2


# visualization + animation
def run_sim():
    N = 96
    dt = 0.012
    nu = 0.0006
    dx = 1 / N

    u, v = init_velocity(N)
    dye = init_dye(N)
    mask = init_obstacles(N) if USE_OBSTACLE else None

    # matplotlib setup
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(7, 7))

    # base image (dye field)
    img = ax.imshow(dye.T, cmap="gray", origin="lower", alpha=0.35, extent=[0, 1, 0, 1])

    # quiver grid
    X, Y = np.meshgrid(np.linspace(0, 1, N), np.linspace(0, 1, N))
    speed = np.sqrt(u * u + v * v)
    Q = ax.quiver(X, Y, u, v, speed, cmap="RdYlGn", scale=100, pivot="mid")

    # overlay vorticity field if enabled
    if SHOW_VORTICITY:
        vort = compute_vorticity(u, v, dx)
        vort_img = ax.imshow(
            vort.T, cmap="coolwarm", origin="lower", alpha=0.25, extent=[0, 1, 0, 1]
        )

    # obstacle outline
    if USE_OBSTACLE:
        obst = np.ma.masked_where(~mask, mask)
        ax.imshow(obst.T, cmap="gray", alpha=0.35, origin="lower", extent=[0, 1, 0, 1])

    ax.set_title("enhanced 2d fluid simulation")
    ax.set_xticks([])
    ax.set_yticks([])

    def update(frame):
        nonlocal u, v, dye

        u, v, dye = step(u, v, dye, dt, dx, nu, mask)
        speed = np.sqrt(u * u + v * v)

        # glow effect
        if GLOW_EFFECT:
            glow = gaussian_filter(speed, sigma=1.5)
            img.set_data(0.5 * dye.T + 0.5 * glow.T)
        else:
            img.set_data(dye.T)

        Q.set_UVC(u, v, speed)

        if SHOW_VORTICITY:
            vort = compute_vorticity(u, v, dx)
            vort_img.set_data(vort.T)

        return (img, Q)

    anim = FuncAnimation(fig, update, frames=600, interval=33, blit=False)

    if SAVE_MOVIE:
        anim.save("fluid_sim.mp4", fps=30, dpi=150)
        print("saved fluid_sim.mp4")

    plt.show()


if __name__ == "__main__":
    run_sim()
