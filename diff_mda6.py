import MDAnalysis as mda
from MDAnalysis.analysis.msd import EinsteinMSD
import numpy as np
from scipy.stats import linregress

# ─── USER PARAMETERS ────────────────────────────────────────────────────────────

topology_file   = 'topology.data'
trajectory_file = 'trajectory.lammpsdump'

traj_format     = 'LAMMPSDUMP'

# time between frames, in ps:
dt = 0.25

selection      = 'type 26'

# how many blocks to split the trajectory into for block‐averaging:
n_blocks = 1

# fraction of frames to discard at start and end:
discard_frac = 0.25

# ─── LOAD UNIVERSE (with dt!) ───────────────────────────────────────────────────

u = mda.Universe(topology_file,
                 trajectory_file,
                 format=traj_format,
                 dt=dt)

# Print dt in ps to verify:
print(f"Using dt = {u.trajectory.dt} ps")

# Count how many molecules (com groups) are in the selection:
sel = u.select_atoms(selection)
n_mols = len({atom.residue.resid for atom in sel})
print(f"Number of molecules considered: {n_mols}")

# total number of frames in the trajectory
n_frames_total = len(u.trajectory)

# compute how many to discard
discard_start = int(discard_frac * n_frames_total)
discard_end   = int(discard_frac * n_frames_total)

# define the analysis window
first_frame = discard_start
last_frame  = n_frames_total - discard_end

print(f"Discarding frames 0–{first_frame-1} and {last_frame}–{n_frames_total-1}")

# ─── BLOCK‐AVERAGING WITH MULTI‐TIME‐ORIGIN MSD ─────────────────────────────────

# parameters for automatic linear‐regime detection
min_frac    = 0.0   # skip first 10% of each block
max_frac    = 1.0   # go up to 80% of each block
window_frac = 0.9   # fitting window = 50% of that scanned range

D_blocks = []
R2_blocks = []

for i in range(n_blocks):
    # slice each block within [first_frame, last_frame)
    block_len = last_frame - first_frame
    start_i = first_frame + int(i * block_len / n_blocks)
    stop_i  = first_frame + int((i+1) * block_len / n_blocks) if i < n_blocks - 1 else last_frame

    # compute MSD on this block (uses all time‐origins via fft=True)
    msd_block = EinsteinMSD(u, select=selection, msd_type='xyz', fft=True)
    msd_block.run(start=start_i, stop=stop_i)

    # extract timeseries for this block
    msd_vals_b = msd_block.results.timeseries
    n_frames_b = len(msd_vals_b)
    times_b    = np.arange(n_frames_b) * u.trajectory.dt

    # automatic linear‐regime detection within this block
    i_min_b = int(min_frac * n_frames_b)
    i_max_b = int(max_frac * n_frames_b)
    window_b = int(window_frac * (i_max_b - i_min_b))

    best_b = {'r2': -np.inf, 'slope': None}
    for start in range(i_min_b, i_max_b - window_b + 1):
        end = start + window_b
        x = times_b[start:end]
        y = msd_vals_b[start:end]
        slope_tmp, _, r_val_tmp, _, _ = linregress(x, y)
        if r_val_tmp**2 > best_b['r2']:
            best_b.update({'r2': r_val_tmp**2, 'slope': slope_tmp})

    # compute D for this block and record R²
    D_b = best_b['slope'] / 6.0  # Å²/ps
    D_blocks.append(D_b)
    R2_blocks.append(best_b['r2'])

    print(f"Block {i+1}: frames {start_i}-{stop_i-1}, D = {D_b:.4e} Å²/ps, R² = {best_b['r2']:.4f}")

# compute mean and standard deviation across blocks
D_mean = np.mean(D_blocks)
D_std  = np.std(D_blocks, ddof=1)
print(f"\nBlock-averaged D = {D_mean:.4e} ± {D_std:.4e} Å²/ps")

# ─── CONVERT & PRINT DIFFUSION COEFFICIENT ───────────────────────────────────────

# 1 ps = 1e3 fs ⇒ Å²/ps = 1e-3 Å²/fs
# 1 ns = 1e3 ps ⇒ Å²/ps = 1e3 Å²/ns
D_fs = D_mean * 1e-3   # Å²/fs
D_ns = D_mean * 1e3    # Å²/ns
D_SI = D_mean * 1e-8   # m²/s

print(f"D = {D_mean:.4e} Å²/ps")
print(f"    {D_fs:.4e} Å²/fs")
print(f"    {D_ns:.4e} Å²/ns")
print(f"D ≈ {D_SI:.4e} m²/s")

