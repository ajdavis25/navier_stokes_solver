import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

#  2d incompressible navier-stokes solver


def init_velocity(N, L=1.0):
    x = np.linspace(0, L, N, endpoint=False)
    y = np.linspace(0, L, N, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing="ij")
    u = np.sin(2 * np.pi * Y)  # initial swirl
    v = -np.sin(2 * np.pi * X)
    return u, v


def init_dye(N, L=1.0):
    x = np.linspace(0, L, N, endpoint=False)
    y = np.linspace(0, L, N, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing="ij")
    r2 = (X - 0.5) ** 2 + (Y - 0.5) ** 2
    return np.exp(-r2 * 80)


def divergence(u, v, dx):
    dudx = (np.roll(u, -1, 0) - np.roll(u, 1, 0)) / (2 * dx)
    dvdy = (np.roll(v, -1, 1) - np.roll(v, 1, 1)) / (2 * dx)
    return dudx + dvdy


def project_velocity(u, v, L=1.0):
    N = u.shape[0]
    k = 2 * np.pi * np.fft.fftfreq(N, d=L / N)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    k2 = kx**2 + ky**2
    k2[0, 0] = 1.0

    u_hat = np.fft.fft2(u)
    v_hat = np.fft.fft2(v)

    k_dot_u = kx * u_hat + ky * v_hat
    u_hat -= kx * k_dot_u / k2
    v_hat -= ky * k_dot_u / k2

    return np.fft.ifft2(u_hat).real, np.fft.ifft2(v_hat).real


def diffuse_velocity(u, v, nu, dt, L=1.0):
    if nu == 0:
        return u, v
    N = u.shape[0]
    k = 2 * np.pi * np.fft.fftfreq(N, d=L / N)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    k2 = kx**2 + ky**2
    factor = 1.0 / (1.0 + nu * dt * k2)

    u_hat = np.fft.fft2(u) * factor
    v_hat = np.fft.fft2(v) * factor

    return np.fft.ifft2(u_hat).real, np.fft.ifft2(v_hat).real


def semi_lagrangian_advect(u, v, f, dt, dx, L=1.0):
    N = f.shape[0]
    out = np.zeros_like(f)
    x = np.linspace(0, L, N, endpoint=False)

    for i in range(N):
        for j in range(N):
            xp = x[i] - dt * u[i, j]
            yp = x[j] - dt * v[i, j]
            xp %= L
            yp %= L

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


def step(u, v, dye, dt, dx, nu, L=1.0):
    u_adv = semi_lagrangian_advect(u, v, u, dt, dx, L)
    v_adv = semi_lagrangian_advect(u, v, v, dt, dx, L)
    u_diff, v_diff = diffuse_velocity(u_adv, v_adv, nu, dt, L)
    u_proj, v_proj = project_velocity(u_diff, v_diff, L)
    dye_new = semi_lagrangian_advect(u_proj, v_proj, dye, dt, dx, L)
    return u_proj, v_proj, dye_new


def run_sim():
    N = 64
    L = 1.0
    dx = L / N
    dt = 0.01
    nu = 0.0005

    u, v = init_velocity(N, L)
    dye = init_dye(N, L)

    fig, ax = plt.subplots(figsize=(6, 6))
    plt.style.use("dark_background")

    # dye background
    img = ax.imshow(dye.T, cmap="gray", origin="lower", extent=[0, 1, 0, 1], alpha=0.35)

    # quiver plot
    X, Y = np.meshgrid(np.linspace(0, 1, N), np.linspace(0, 1, N), indexing="ij")
    speed = np.sqrt(u**2 + v**2)
    Q = ax.quiver(X, Y, u, v, speed, cmap="RdYlGn", scale=80, pivot="mid", alpha=0.95)

    plt.title("2d incompressible navier-stokes simulation")
    plt.tight_layout()

    # animation update
    def update(frame):
        nonlocal u, v, dye
        u, v, dye = step(u, v, dye, dt, dx, nu, L)
        speed = np.sqrt(u**2 + v**2)

        img.set_data(dye.T)
        Q.set_UVC(u, v, speed)
        return img, Q

    anim = FuncAnimation(fig, update, frames=600, interval=40, blit=False)
    plt.show()


if __name__ == "__main__":
    run_sim()
