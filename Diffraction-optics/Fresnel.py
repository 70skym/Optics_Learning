import numpy as np
import matplotlib.pyplot as plt

# -----------------
# Aperture generators
# -----------------
def make_circ_aperture(N=512, radius=60, center=None, value=1.0, bg=0.0):
    if center is None:
        cy = cx = (N - 1) / 2
    else:
        cy, cx = center
    y = np.arange(N)[:, None]
    x = np.arange(N)[None, :]
    mask = ((x - cx)**2 + (y - cy)**2) <= radius**2
    out = np.full((N, N), bg, dtype=np.complex64)
    out[mask] = value
    return out

def make_rect_aperture(N=512, width=120, height=60, center=None, value=1.0, bg=0.0):
    if center is None:
        cy = cx = (N - 1) / 2
    else:
        cy, cx = center
    y = np.arange(N)[:, None]
    x = np.arange(N)[None, :]
    mask = ((np.abs(x - cx) <= (width - 1) / 2) &
            (np.abs(y - cy) <= (height - 1) / 2))
    out = np.full((N, N), bg, dtype=np.complex64)
    out[mask] = value
    return out

def make_occluding_disk(N=512, radius=60, center=None, value=1.0, bg=0.0):
    """
    Opaque disk (occluder): inside disk = bg, outside = value
    """
    if center is None:
        cy = cx = (N - 1) / 2
    else:
        cy, cx = center
    y = np.arange(N)[:, None]
    x = np.arange(N)[None, :]
    disk = ((x - cx)**2 + (y - cy)**2) <= radius**2
    out = np.full((N, N), value, dtype=np.complex64)
    out[disk] = bg
    return out

def make_grating(N=512, period_px=32, duty=0.5, axis="x", value=1.0, bg=0.0):
    """
    1D amplitude grating.
    axis="x": vertical stripes (vary in x)
    axis="y": horizontal stripes (vary in y)
    """
    out = np.full((N, N), bg, dtype=np.complex64)
    if axis == "x":
        x = np.arange(N)[None, :]
        stripe = (x % period_px) < (period_px * duty)
        out[np.tile(stripe, (N, 1))] = value
    elif axis == "y":
        y = np.arange(N)[:, None]
        stripe = (y % period_px) < (period_px * duty)
        out[np.tile(stripe, (1, N))] = value
    else:
        raise ValueError("axis must be 'x' or 'y'")
    return out

# -----------------
# Fresnel propagation (transfer function method)
# -----------------
def fresnel_propagate_tf(U0, dx, dy, wavelength, z, norm="ortho"):
    """
    Fresnel propagation using transfer function method (paraxial).
    U0: complex field at z=0 (N×M)
    dx, dy: sampling pitch [m]
    wavelength: [m]
    z: propagation distance [m]
    """
    Ny, Nx = U0.shape
    k = 2 * np.pi / wavelength

    fx = np.fft.fftfreq(Nx, d=dx)  # [1/m]
    fy = np.fft.fftfreq(Ny, d=dy)
    FX, FY = np.meshgrid(fx, fy)

    H = np.exp(1j * k * z) * np.exp(-1j * np.pi * wavelength * z * (FX**2 + FY**2))

    U0f = np.fft.fft2(U0, norm=norm)
    Uzf = U0f * H
    Uz = np.fft.ifft2(Uzf, norm=norm)
    return Uz

def normalize_intensity(U):
    I = np.abs(U)**2
    m = I.max()
    return I / m if m != 0 else I

# -----------------
# Main
# -----------------
if __name__ == "__main__":
    # Parameters
    N = 512
    wavelength = 532e-9  # 532 nm
    dx = dy = 5e-6       # 5 µm/pixel

    # Choose propagation distances
    z_fresnel = 0.1      # for rect/circ/disk

    # Talbot distance for the grating
    period_px = 32
    duty = 0.1
    p = period_px * dx
    z_talbot = 2 * p**2 / wavelength  # Talbot distance

    # Apertures
    U0_rect = make_rect_aperture(N=N, width=120, height=60)
    U0_circ = make_circ_aperture(N=N, radius=60)
    U0_disk = make_occluding_disk(N=N, radius=60)                 # Arago spot (Poisson spot)
    U0_grat = make_grating(N=N, period_px=period_px, duty=duty)   # Talbot effect

    # Propagate
    Uz_rect = fresnel_propagate_tf(U0_rect, dx, dy, wavelength, z_fresnel)
    Uz_circ = fresnel_propagate_tf(U0_circ, dx, dy, wavelength, z_fresnel)
    Uz_disk = fresnel_propagate_tf(U0_disk, dx, dy, wavelength, z_fresnel)
    Uz_grat = fresnel_propagate_tf(U0_grat, dx, dy, wavelength, z_talbot)

    # Intensities
    Iz_rect = normalize_intensity(Uz_rect)
    Iz_circ = normalize_intensity(Uz_circ)
    Iz_disk = normalize_intensity(Uz_disk)
    Iz_grat = normalize_intensity(Uz_grat)

    # Plot: 4 rows (aperture + diffraction)
    fig, axes = plt.subplots(4, 2, figsize=(10, 16))

    apertures = [
        (U0_rect, "Rectangular aperture"),
        (U0_circ, "Circular aperture"),
        (U0_disk, "Occluding disk (opaque)"),
        (U0_grat, f"Grating (period={period_px}px, duty={duty})"),
    ]

    diffs = [
        (Iz_rect, f"Fresnel z={z_fresnel} m (Rect)"),
        (Iz_circ, f"Fresnel z={z_fresnel} m (Circ)"),
        (Iz_disk, f"Arago/Poisson spot z={z_fresnel} m (Disk)"),
        (Iz_grat, f"Talbot effect z={z_talbot:.3f} m (Grating)"),
    ]

    vmin, vmax = -6, 0  # log intensity display range

    for i in range(4):
        axes[i, 0].imshow(np.abs(apertures[i][0]), cmap="gray", vmin=0, vmax=1)
        axes[i, 0].set_title(apertures[i][1])
        axes[i, 0].axis("off")

        axes[i, 1].imshow(np.log10(diffs[i][0] + 1e-12), cmap="gray", vmin=vmin, vmax=vmax)
        axes[i, 1].set_title(diffs[i][1] + "  log10(|U|^2)")
        axes[i, 1].axis("off")

    plt.tight_layout()
    plt.show()

    # Optional: print Talbot distance
    print(f"Talbot distance z_T = {z_talbot:.6f} m")
