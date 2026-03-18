import numpy as np
import matplotlib.pyplot as plt

# -----------------
# Apertures
# -----------------
def make_rect_aperture(N=128, width=64, height=64, center=None):
    if center is None:
        cy = cx = (N - 1) / 2
    else:
        cy, cx = center
    y = np.arange(N)[:, None]
    x = np.arange(N)[None, :]
    rect = ((np.abs(x - cx) <= (width - 1) / 2) &
            (np.abs(y - cy) <= (height - 1) / 2))
    return rect.astype(np.float32)

def make_circ_aperture(N=128, radius=32, center=None):
    if center is None:
        cy = cx = (N - 1) / 2
    else:
        cy, cx = center
    y = np.arange(N)[:, None]
    x = np.arange(N)[None, :]
    circ = ((x - cx)**2 + (y - cy)**2 <= radius**2)
    return circ.astype(np.float32)

def make_occluding_disk(N=128, radius=32, center=None):
    if center is None:
        cy = cx = (N - 1) / 2
    else:
        cy, cx = center
    y = np.arange(N)[:, None]
    x = np.arange(N)[None, :]
    disk = ((x - cx)**2 + (y - cy)**2 <= radius**2)
    return (~disk).astype(np.float32)

def make_grating(N=128, period_px=16, duty=0.5):
    x = np.arange(N)[None, :]
    stripe = (x % period_px) < (period_px * duty)
    return np.tile(stripe, (N,1)).astype(np.float32)

# -----------------
# FFT helpers
# -----------------
def pad_center(a, Npad):
    N = a.shape[0]
    out = np.zeros((Npad, Npad), dtype=a.dtype)
    s = (Npad - N)//2
    out[s:s+N, s:s+N] = a
    return out

def fraunhofer_intensity(aperture, pad=2048):
    a = pad_center(aperture, pad)
    U = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(a), norm="ortho"))
    I = np.abs(U)**2
    return I / I.max()

# -----------------
# Main
# -----------------
if __name__ == "__main__":
    N = 512

    rect = make_rect_aperture(N=N, width=50, height=100)
    circ = make_circ_aperture(N=N, radius=50)
    disk = make_occluding_disk(N=N, radius=50)
    grat = make_grating(N=N, period_px=32, duty=0.5)

    apertures = [
        (rect, "Rectangular aperture"),
        (circ, "Circular aperture"),
        (disk, "Occluding disk"),
        (grat, "Grating")
    ]

    # 開口表示
    fig, axes = plt.subplots(4, 2, figsize=(10, 16))

    vmin, vmax = -6, 0

    for i, (ap, title) in enumerate(apertures):

        # Aperture
        axes[i,0].imshow(ap, cmap="gray", vmin=0, vmax=1)
        axes[i,0].set_title(title)
        axes[i,0].axis("off")

        # Fraunhofer
        I = fraunhofer_intensity(ap, pad=2048)
        logI = np.log10(I + 1e-12)

        axes[i,1].imshow(logI, cmap="gray", vmin=vmin, vmax=vmax)
        axes[i,1].set_title("Fraunhofer  log10(|U|^2)")
        axes[i,1].axis("off")

    plt.tight_layout()
    plt.show()
