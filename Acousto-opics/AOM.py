import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# -----------------------------
# Parameters you can change
# -----------------------------
D = 1.0e-3          # beam width [m]
vs = 4000.0         # sound speed [m/s]
T = D / vs          # transit time [s]
f_mod = 0.1 / T     # modulation frequency [Hz]  <-- try 0.1/T, 0.5/T, 2/T, 5/T
A0 = 1.0            # envelope amplitude
use_square = False  # True: square-wave envelope, False: sinusoidal envelope

# Simulation grid
Nx = 400
x = np.linspace(0, D, Nx)

# Animation timing
fps = 30
seconds = 3.0
Nt = int(fps * seconds)
t = np.linspace(0, seconds, Nt)

# Envelope function at the transducer (upstream)
def envelope_time(tt):
    if use_square:
        # square wave in [-1, 1]
        return np.sign(np.sin(2*np.pi*f_mod*tt))
    else:
        # sine in [-1, 1]
        return np.sin(2*np.pi*f_mod*tt)

# Envelope field in the interaction region:
# A(x,t) = envelope(t - x/vs) (a traveling envelope)
def envelope_space_time(xx, tt):
    tau = tt - xx / vs
    return envelope_time(tau)

# Compute spatial average S(t) = (1/D)∫ A(x,t) dx
S = np.zeros_like(t)
for i, tt in enumerate(t):
    Axt = envelope_space_time(x, tt)
    S[i] = np.trapz(Axt, x) / D

# Reference (what you'd like to impose) at x=0
A_ref = envelope_time(t)

# -----------------------------
# Plot setup
# -----------------------------
fig = plt.figure()
gs = fig.add_gridspec(2, 1, height_ratios=[2, 1], hspace=0.35)

ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[1, 0])

# Top: envelope across beam region
(line_A,) = ax1.plot([], [], lw=2)
ax1.set_xlim(0, D*1e3)  # show x in mm
ax1.set_ylim(-1.2, 1.2)
ax1.set_xlabel("Position across beam x [mm]")
ax1.set_ylabel("Envelope A(x,t)")
title = ax1.set_title("")

# Bottom: time signals
(line_ref,) = ax2.plot([], [], lw=2, label="Envelope at x=0 (reference)")
(line_avg,) = ax2.plot([], [], lw=2, label="Spatial average over beam S(t)")
ax2.set_xlim(0, seconds)
ax2.set_ylim(-1.2, 1.2)
ax2.set_xlabel("Time t [s]")
ax2.set_ylabel("Signal")
ax2.legend(loc="upper right")

# Precompute time traces for speed
# (show up to current time)
def init():
    line_A.set_data([], [])
    line_ref.set_data([], [])
    line_avg.set_data([], [])
    return line_A, line_ref, line_avg, title

def update(frame):
    tt = t[frame]

    # Envelope profile across beam
    Axt = envelope_space_time(x, tt)
    line_A.set_data(x*1e3, Axt)

    # Time traces up to now
    line_ref.set_data(t[:frame+1], A_ref[:frame+1])
    line_avg.set_data(t[:frame+1], S[:frame+1])

    title.set_text(
        f"Travel time T = D/vs = {T*1e6:.2f} µs,  1/T = {1/T/1e6:.2f} MHz,  f_mod = {f_mod/1e6:.2f} MHz"
    )
    return line_A, line_ref, line_avg, title

ani = FuncAnimation(fig, update, frames=Nt, init_func=init, blit=True, interval=1000/fps)
plt.show()
