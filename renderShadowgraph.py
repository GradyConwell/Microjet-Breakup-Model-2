# Grady Conwell, 2026
#
# Physics-based optical backlit shadowgraph renderer for microjet breakup simulations.
# Uses 3D Snell's-law ray tracing through axisymmetric water-in-air surfaces defined by
# a(z) = h(z)^2, objective/condenser numerical-aperture acceptance, Fresnel defocus edge
# ringing, optical PSF and strobe motion blur, microscope backlight gradient with subtle
# optics dust, and high-speed CMOS sensor noise.
#
# Usage:
#   .venv/bin/python renderShadowgraph.py results/water_120um_17.5kHz
#   .venv/bin/python renderShadowgraph.py results/water_120um_17.5kHz --time 912 --out docs/shadowgraph.png

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def read_run(run_dir: Path):
    """Load parameters.csv, jet.csv, drops.csv, and events.csv from a simulation folder."""
    params = {}
    with open(run_dir / "parameters.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["value"]:
                try:
                    params[row["quantity"]] = float(row["value"])
                except ValueError:
                    pass

    jet_data = np.loadtxt(run_dir / "jet.csv", delimiter=",", skiprows=1, ndmin=2)
    t_us = jet_data[:, 0]
    L_um = jet_data[:, 1]
    radii_um = jet_data[:, 2:]

    try:
        drops_data = np.loadtxt(run_dir / "drops.csv", delimiter=",", skiprows=1, ndmin=2).reshape(-1, 4)
    except ValueError:
        drops_data = np.zeros((0, 4), dtype=np.float64)

    events = []
    with open(run_dir / "events.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            events.append({
                "t_us": float(row["t_us"]),
                "type": row["type"],
                "z_um": float(row["z_um"]),
                "R_um": float(row["R_um"]),
                "v_ms": float(row["v_ms"]),
            })

    return params, t_us, L_um, radii_um, drops_data, events


def drops_at_frame(drops_data: np.ndarray, t_frame: float) -> np.ndarray:
    """Return (N, 3) array of (z_um, R_um, v_ms) for all drops in the nearest frame."""
    if len(drops_data) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    unique_t = np.unique(drops_data[:, 0])
    nearest_t = unique_t[int(np.argmin(np.abs(unique_t - t_frame)))]
    if abs(nearest_t - t_frame) > 1.5:
        return np.zeros((0, 3), dtype=np.float64)
    sel = drops_data[:, 0] == nearest_t
    return drops_data[sel, 1:4]


def measure_neck_radius(h_um: np.ndarray, L_um: float) -> float:
    """Estimate minimum neck radius (µm) upstream of the bulbous forming tip."""
    n = len(h_um)
    z_cells = (np.arange(n) + 0.5) * L_um / n
    mask = (z_cells > 0.45 * L_um) & (z_cells < 0.94 * L_um)
    sub = h_um[mask]
    if len(sub) < 5:
        return float(np.min(h_um[:-2]))
    # Look for a local neck minimum behind the terminal bulge
    local_mins = np.where((sub[1:-1] <= sub[:-2]) & (sub[1:-1] <= sub[2:]))[0] + 1
    if len(local_mins) > 0:
        return float(np.min(sub[local_mins]))
    return float(np.min(sub))


def select_frame(t_us, L_um, radii_um, drops_data, events, requested_time=None):
    """Select either the requested frame or a steady-state pre-pinch-off frame."""
    if requested_time is not None:
        idx = int(np.argmin(np.abs(t_us - requested_time)))
        t_frame = float(t_us[idx])
        pinches = [e for e in events if e["type"] == "pinch" and e["t_us"] >= t_frame]
        z_pinch = pinches[0]["z_um"] if pinches else float(L_um[idx])
        return idx, t_frame, z_pinch

    pinches = [e for e in events if e["type"] == "pinch"]
    if not pinches:
        idx = len(t_us) - 1
        return idx, float(t_us[idx]), float(L_um[idx])

    r_vals = [e["R_um"] for e in pinches]
    r_med = float(np.median(r_vals))
    steady_pinches = [
        e for e in pinches
        if e["R_um"] > 0.70 * r_med and e["t_us"] >= 0.45 * t_us[-1]
    ]
    if not steady_pinches:
        steady_pinches = pinches

    best_score = -1e9
    best_choice = (len(t_us) - 1, float(t_us[-1]), float(L_um[-1]))

    for ev in steady_pinches:
        t_p = ev["t_us"]
        candidates = np.where((t_us >= t_p - 5.0) & (t_us <= t_p - 0.4))[0]
        for idx in candidates:
            tf = float(t_us[idx])
            L_f = float(L_um[idx])
            h_min = measure_neck_radius(radii_um[idx], L_f)
            d_frame = drops_at_frame(drops_data, tf)
            n_primary_down = int(np.sum((d_frame[:, 0] > L_f) & (d_frame[:, 1] > 0.70 * r_med))) if len(d_frame) else 0
            if n_primary_down < 2:
                continue
            # Prefer a thin visible ligament (3-8 µm, centered around 4.5 µm) and >=3 downstream drops
            neck_score = -((h_min - 4.5) / 2.2) ** 2
            if not (2.2 <= h_min <= 10.5):
                neck_score -= 10.0
            drop_score = min(n_primary_down, 3) * 2.5
            time_bonus = 0.5 * (tf / t_us[-1])
            score = neck_score + drop_score + time_bonus
            if score > best_score:
                best_score = score
                best_choice = (int(idx), tf, ev["z_um"])

    return best_choice


def auto_frame_window(L_um: float, drops_frame: np.ndarray, params: dict):
    """Determine axial z-range and half-height y_half (µm) for a Nature-style strip."""
    v_jet = params.get("jet_velocity", 5.0)
    f_khz = params.get("forcing_frequency", 17.5)
    lam_um = v_jet / (f_khz * 1e-3)

    if len(drops_frame) > 0:
        r_med = float(np.median(drops_frame[:, 1]))
        primary_down = drops_frame[(drops_frame[:, 0] > L_um) & (drops_frame[:, 1] > 0.70 * r_med)]
        primary_down = primary_down[np.argsort(primary_down[:, 0])]
    else:
        r_med = 60.0
        primary_down = np.zeros((0, 3))

    if L_um >= 550.0:
        if len(primary_down) >= 2:
            z1 = float(primary_down[1, 0] + 1.75 * primary_down[1, 1])
            if len(primary_down) >= 3:
                z1 = min(z1, float(primary_down[2, 0] - 1.35 * primary_down[2, 1]))
            r_vis = float(np.min(primary_down[:2, 1]))
        elif len(primary_down) == 1:
            z1 = float(primary_down[0, 0] + 1.85 * primary_down[0, 1])
            r_vis = float(primary_down[0, 1])
        else:
            z1 = L_um + 2.4 * lam_um
            r_vis = r_med
        z0 = 0.0
    else:
        if len(primary_down) >= 3:
            z1 = float(primary_down[2, 0] + 2.0 * primary_down[2, 1])
            r_vis = float(np.median(primary_down[:3, 1]))
        elif len(primary_down) >= 1:
            z1 = float(primary_down[-1, 0] + 2.0 * primary_down[-1, 1])
            r_vis = float(np.median(primary_down[:, 1]))
        else:
            z1 = L_um + 2.8 * lam_um
            r_vis = r_med
        z0 = 0.0

    y_half = 2.25 * r_vis
    return (z0, z1), y_half


def gaussian_kernel_1d(sigma: float) -> np.ndarray:
    """Create a normalized 1D Gaussian kernel."""
    if sigma <= 0.05:
        return np.array([1.0], dtype=np.float64)
    radius = max(1, int(math.ceil(3.5 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / np.sum(k)


def convolve1d_axis(arr: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    """Vectorized 1D reflect-padded convolution along a single axis."""
    r = len(kernel) // 2
    if r == 0:
        return arr
    pad_width = [(0, 0)] * arr.ndim
    pad_width[axis] = (r, r)
    padded = np.pad(arr, pad_width, mode="reflect")
    out = np.zeros_like(arr, dtype=np.float64)
    n = arr.shape[axis]
    for k, w in enumerate(kernel):
        sl = [slice(None)] * arr.ndim
        sl[axis] = slice(k, k + n)
        out += w * padded[tuple(sl)]
    return out


def gaussian_blur_2d(arr: np.ndarray, sigma_y: float, sigma_z: float) -> np.ndarray:
    """Separable 2D Gaussian blur in float64."""
    out = arr.astype(np.float64, copy=False)
    if sigma_y > 0.05:
        out = convolve1d_axis(out, gaussian_kernel_1d(sigma_y), axis=0)
    if sigma_z > 0.05:
        out = convolve1d_axis(out, gaussian_kernel_1d(sigma_z), axis=1)
    return out


def jet_surface_on_grid(h_um: np.ndarray, L_um: float, z_grid: np.ndarray):
    """Interpolate a(z) = h(z)^2 smoothly onto z_grid and compute g(z) = 0.5 * a'(z)."""
    n = len(h_um)
    z_nodes = np.concatenate([[0.0], (np.arange(n) + 0.5) * L_um / n, [L_um]])
    a_nodes = np.concatenate([[h_um[0] ** 2], h_um ** 2, [0.0]])
    a_grid = np.interp(z_grid, z_nodes, a_nodes, left=h_um[0] ** 2, right=0.0)
    a_grid = np.where(z_grid <= L_um, np.maximum(a_grid, 0.0), 0.0)

    # Mildly smooth a_grid inside the jet so piecewise-linear derivative steps vanish without blunting necks
    dz = float(z_grid[1] - z_grid[0])
    a_smooth = convolve1d_axis(a_grid, gaussian_kernel_1d(0.65 / max(dz, 1e-6)), axis=0)
    a_grid = np.where((z_grid > 3.0 * dz) & (z_grid < L_um - 3.0 * dz), a_smooth, a_grid)
    a_grid = np.where(z_grid <= L_um, np.maximum(a_grid, 0.0), 0.0)

    g_grid = 0.5 * np.gradient(a_grid, z_grid)
    g_grid = np.where(a_grid > 0.0, g_grid, 0.0)
    return a_grid, g_grid


def drop_surface_on_grid(
    z_c: float,
    R_um: float,
    v_ms: float,
    z_pinch: float,
    z_grid: np.ndarray,
    params: dict,
    oscillate: bool = True,
):
    """Build volume-conserving a(z) = h(z)^2 and g(z) = 0.5 * a'(z) for one detached drop."""
    if not oscillate:
        dz = z_grid - z_c
        a_grid = np.maximum(R_um ** 2 - dz ** 2, 0.0)
        g_grid = np.where(a_grid > 0.0, -dz, 0.0)
        return a_grid, g_grid

    rho = params.get("liquid_density", 998.2)
    gamma = params.get("surface_tension", 0.0728)
    mu = params.get("viscosity", 1.002) * 1e-3
    R_m = R_um * 1e-6

    dt_s = max(0.0, (z_c - z_pinch) / max(v_ms, 0.1)) * 1e-6
    omega2 = math.sqrt(8.0 * gamma / (rho * R_m ** 3))
    beta2 = 5.0 * mu / (rho * R_m ** 2)
    a2 = -0.115 * math.exp(-beta2 * dt_s) * math.cos(omega2 * dt_s + 0.30)

    omega3 = math.sqrt(24.0 * gamma / (rho * R_m ** 3))
    beta3 = 10.0 * mu / (rho * R_m ** 2)
    a3 = 0.028 * math.exp(-beta3 * dt_s) * math.cos(omega3 * dt_s)

    u = np.linspace(-1.0, 1.0, 2001)
    p2 = 0.5 * (3.0 * u ** 2 - 1.0)
    p3 = 0.5 * (5.0 * u ** 3 - 3.0 * u)
    shape = 1.0 + a2 * p2 + a3 * p3
    vol_integral = float(np.trapezoid(shape ** 3, u))
    c_vol = (2.0 / vol_integral) ** (1.0 / 3.0)

    r_th = R_um * c_vol * shape
    z_th = z_c + r_th * u
    h_th = r_th * np.sqrt(np.maximum(1.0 - u ** 2, 0.0))
    a_th = h_th ** 2

    a_grid = np.interp(z_grid, z_th, a_th, left=0.0, right=0.0)
    a_grid = np.maximum(a_grid, 0.0)
    g_grid = 0.5 * np.gradient(a_grid, z_grid)
    g_grid = np.where(a_grid > 0.0, g_grid, 0.0)
    return a_grid, g_grid


def fresnel_unpolarized(n1: float, n2: float, cos_i: np.ndarray, cos_t: np.ndarray) -> np.ndarray:
    """Unpolarized Fresnel power transmittance T = 1 - R."""
    denom_s = np.maximum(n1 * cos_i + n2 * cos_t, 1e-12)
    denom_p = np.maximum(n2 * cos_i + n1 * cos_t, 1e-12)
    rs = (n1 * cos_i - n2 * cos_t) / denom_s
    rp = (n2 * cos_i - n1 * cos_t) / denom_p
    return np.clip(1.0 - 0.5 * (rs ** 2 + rp ** 2), 0.0, 1.0)


def trace_axisymmetric_body(
    y_1d: np.ndarray,
    z_1d: np.ndarray,
    a_1d: np.ndarray,
    g_1d: np.ndarray,
    n_water: float = 1.333,
    na: float = 0.30,
    condenser_na: float = 0.10,
    core_lensing: float = 0.90,
    stray_floor: float = 0.08,
):
    """
    3D Snell's-law ray trace through an axisymmetric water-in-air body on (y_1d, z_1d).
    Returns (transmittance_2d, silhouette_mask_2d).
    """
    H, W = len(y_1d), len(z_1d)
    trans = np.ones((H, W), dtype=np.float64)
    sil_mask = np.zeros((H, W), dtype=bool)

    active_z = np.where(a_1d > 1e-8)[0]
    if len(active_z) == 0:
        return trans, sil_mask

    z_i0 = max(0, int(active_z[0]) - 2)
    z_i1 = min(W, int(active_z[-1]) + 3)
    h_max = math.sqrt(float(np.max(a_1d[z_i0:z_i1])))
    active_y = np.where(np.abs(y_1d) <= h_max + 1e-6)[0]
    if len(active_y) == 0:
        return trans, sil_mask
    y_i0 = int(active_y[0])
    y_i1 = int(active_y[-1]) + 1

    z_sub = z_1d[z_i0:z_i1]
    a_sub = a_1d[z_i0:z_i1]
    g_sub = g_1d[z_i0:z_i1]
    y_sub = y_1d[y_i0:y_i1]

    yy, zz = np.meshgrid(y_sub, z_sub, indexing="ij")
    aa = np.broadcast_to(a_sub[None, :], yy.shape)
    gg = np.broadcast_to(g_sub[None, :], yy.shape)

    inside = (yy ** 2) < aa
    if not np.any(inside):
        return trans, sil_mask

    y_in = yy[inside]
    z_in = zz[inside]
    a_in = aa[inside]
    g_in = gg[inside]

    # Entry surface x1 < 0, outward normal n1 pointing into air
    x1 = -np.sqrt(a_in - y_in ** 2)
    n1_norm = np.sqrt(a_in + g_in ** 2 + 1e-18)
    n1x = x1 / n1_norm
    n1y = y_in / n1_norm
    n1z = -g_in / n1_norm

    # Backlight ray d0 = (1, 0, 0), refract air (1.0) -> water (n_water)
    eta1 = 1.0 / n_water
    cos_i1 = np.clip(-n1x, 0.0, 1.0)
    sin2_t1 = eta1 ** 2 * (1.0 - cos_i1 ** 2)
    cos_t1 = np.sqrt(np.maximum(1.0 - sin2_t1, 0.0))
    fac1 = eta1 * cos_i1 - cos_t1
    d1x = eta1 + fac1 * n1x
    d1y = fac1 * n1y
    d1z = fac1 * n1z
    d1_norm = np.sqrt(d1x ** 2 + d1y ** 2 + d1z ** 2 + 1e-18)
    d1x /= d1_norm
    d1y /= d1_norm
    d1z /= d1_norm
    T1 = fresnel_unpolarized(1.0, n_water, cos_i1, cos_t1)

    # Exit intersection: 5 Newton-Raphson iterations on F(s) = px^2 + py^2 - a(pz) = 0
    s = np.maximum(-2.0 * (x1 * d1x + y_in * d1y), 1e-4)
    z_lo, z_hi = float(z_1d[0]), float(z_1d[-1])
    for _ in range(5):
        px = x1 + s * d1x
        py = y_in + s * d1y
        pz = np.clip(z_in + s * d1z, z_lo, z_hi)
        a2_val = np.interp(pz, z_1d, a_1d, left=0.0, right=0.0)
        g2_val = np.interp(pz, z_1d, g_1d, left=0.0, right=0.0)
        F = px ** 2 + py ** 2 - a2_val
        dF = 2.0 * (px * d1x + py * d1y - g2_val * d1z)
        safe_dF = np.where(np.abs(dF) > 1e-6, dF, np.copysign(1e-6, dF))
        step = np.clip(F / safe_dF, -0.5 * np.maximum(s, 1.0), 0.5 * np.maximum(s, 1.0))
        s = np.maximum(s - step, 1e-5)

    px = x1 + s * d1x
    py = y_in + s * d1y
    pz = np.clip(z_in + s * d1z, z_lo, z_hi)
    g2_val = np.interp(pz, z_1d, g_1d, left=0.0, right=0.0)
    n2_norm = np.sqrt(np.maximum(px ** 2 + py ** 2, 1e-12) + g2_val ** 2)
    n2x = px / n2_norm
    n2y = py / n2_norm
    n2z = -g2_val / n2_norm

    # Refract water (n_water) -> air (1.0)
    eta2 = n_water
    cos_i2 = np.clip(d1x * n2x + d1y * n2y + d1z * n2z, 0.0, 1.0)
    sin2_t2 = eta2 ** 2 * (1.0 - cos_i2 ** 2)
    valid = sin2_t2 < 1.0
    cos_t2 = np.sqrt(np.maximum(1.0 - sin2_t2, 0.0))

    d2x = np.where(valid, eta2 * d1x + (cos_t2 - eta2 * cos_i2) * n2x, -1.0)
    T2 = np.where(valid, fresnel_unpolarized(n_water, 1.0, cos_i2, cos_t2), 0.0)

    theta_defl = np.arccos(np.clip(d2x, -1.0, 1.0))
    theta_na = math.asin(min(max(na, 0.01), 0.99))
    theta_cond = math.asin(min(max(condenser_na, 0.01), 0.99))
    acceptance = 0.5 * (1.0 - np.tanh(1.15 * (theta_defl - theta_na) / theta_cond))
    acceptance = np.where(valid, acceptance, 0.0)

    t_in = stray_floor + (1.0 - stray_floor) * (core_lensing * T1 * T2 * acceptance)

    trans_sub = trans[y_i0:y_i1, z_i0:z_i1]
    trans_sub[inside] = t_in
    sil_sub = sil_mask[y_i0:y_i1, z_i0:z_i1]
    sil_sub[inside] = True
    return trans, sil_mask


def synthesize_backlight(H: int, W: int, rng: np.random.Generator) -> np.ndarray:
    """Create uneven microscope illumination field with subtle dust specks."""
    yy = np.linspace(-1.0, 1.0, H)[:, None]
    zz = np.linspace(0.0, 1.0, W)[None, :]

    # Reference-style bright-left to softer-gray-right horizontal illumination
    bg = (0.855 - 0.195 * (zz ** 0.92)) + 0.024 * yy * (1.0 - 0.55 * zz) - 0.022 * (yy ** 2)
    # Very gentle radial vignetting + broad lamp non-uniformity
    r2 = (0.75 * (zz - 0.35)) ** 2 + (0.65 * yy) ** 2
    bg -= 0.032 * r2
    bg += 0.012 * np.sin(2.0 * math.pi * (0.8 * zz + 0.15)) * np.cos(1.6 * yy)

    # 4 subtle out-of-focus optics dust specks away from the jet centerline
    Y_px, X_px = np.mgrid[0:H, 0:W]
    n_specks = int(rng.integers(3, 6))
    for _ in range(n_specks):
        side = rng.choice([-1.0, 1.0])
        cy = H * (0.5 + side * rng.uniform(0.24, 0.44))
        cx = W * rng.uniform(0.10, 0.90)
        rad = rng.uniform(1.1, 2.1)
        depth = rng.uniform(0.08, 0.15)
        speck = depth * np.exp(-0.5 * (((Y_px - cy) ** 2 + (X_px - cx) ** 2) / (rad ** 2)))
        bg *= (1.0 - speck)

    return np.clip(bg, 0.05, 0.98)


def add_sensor_noise(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Add realistic high-speed CMOS shot + read noise + subtle column fixed-pattern noise."""
    H, W = img.shape
    raw_noise = rng.normal(0.0, 1.0, size=(H, W)) * np.sqrt(0.010 ** 2 + 0.011 ** 2 * np.clip(img, 0.0, 1.0))
    # Slight pixel-scale correlation (microscope camera MTF / demosaic-free sensor blur)
    corr_noise = gaussian_blur_2d(raw_noise, 0.45, 0.45)
    # Renormalize slightly after blur so RMS remains ~0.014
    scale = 0.014 / max(float(np.std(corr_noise)), 1e-6)
    corr_noise *= scale
    col_fpn = rng.normal(0.0, 0.0035, size=(1, W))
    return np.clip(img + corr_noise + col_fpn, 0.0, 1.0)


def draw_scalebar_and_frame(
    img_u8: np.ndarray,
    scalebar_um: float,
    pixel_size_um: float,
    panel_label: str | None = None,
) -> Image.Image:
    """Overlay a minimalist bottom-right black scale bar, optional panel tag, and 1-px gray border."""
    pil_img = Image.fromarray(img_u8, mode="L").convert("RGB")
    draw = ImageDraw.Draw(pil_img)
    W, H = pil_img.size

    if scalebar_um > 0:
        bar_len = max(12, int(round(scalebar_um / pixel_size_um)))
        bar_thick = max(3, int(round(H * 0.022)))
        margin_x = max(14, int(round(W * 0.024)))
        margin_y = max(10, int(round(H * 0.055)))
        x1 = W - margin_x
        x0 = max(margin_x, x1 - bar_len)
        y1 = H - margin_y
        y0 = max(4, y1 - bar_thick)
        # Render slightly soft-edged charcoal bar matching real optical overlays
        bar_layer = Image.new("L", (W, H), 255)
        bar_draw = ImageDraw.Draw(bar_layer)
        bar_draw.rectangle([x0, y0, x1, y1], fill=20)
        bar_arr = np.asarray(bar_layer, dtype=np.float64) / 255.0
        bar_arr = gaussian_blur_2d(bar_arr, 0.35, 0.35)
        comp = np.asarray(pil_img, dtype=np.float64)
        comp *= bar_arr[..., None]
        pil_img = Image.fromarray(np.clip(np.round(comp), 0, 255).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(pil_img)

    if panel_label:
        font = None
        font_size = max(14, int(round(H * 0.11)))
        for font_name in ["Times New Roman.ttf", "Times.ttc", "DejaVuSerif.ttf"]:
            try:
                font = ImageFont.truetype(font_name, font_size)
                break
            except OSError:
                continue
        if font is None:
            font = ImageFont.load_default()
        bbox = draw.textbbox((0, 0), panel_label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pad_x, pad_y = 6, 4
        draw.rectangle([2, 2, tw + 2 * pad_x + 2, th + 2 * pad_y + 4], fill=(246, 246, 246), outline=(170, 170, 170))
        draw.text((2 + pad_x - bbox[0], 2 + pad_y - bbox[1]), panel_label, fill=(25, 25, 25), font=font)

    # Subtle 1-px medium-gray frame like a cropped publication subfigure
    draw.rectangle([0, 0, W - 1, H - 1], outline=(144, 144, 144), width=1)
    return pil_img


def render_shadowgraph(args):
    run_dir = Path(args.run_dir)
    params, t_us, L_um, radii_um, drops_data, events = read_run(run_dir)

    idx, t_frame, z_pinch = select_frame(t_us, L_um, radii_um, drops_data, events, args.time)
    L_frame = float(L_um[idx])
    h_frame = radii_um[idx]
    d_frame = drops_at_frame(drops_data, t_frame)

    auto_z, auto_y = auto_frame_window(L_frame, d_frame, params)
    z0, z1 = tuple(args.z_range) if args.z_range is not None else auto_z
    y_half = args.y_half if args.y_half is not None else auto_y

    px_um = args.pixel_size
    W = max(160, int(round((z1 - z0) / px_um)))
    H = max(60, int(round((2.0 * y_half) / px_um)))
    # Enforce even supersampled grid dimensions
    ss = 2
    W_ss, H_ss = W * ss, H * ss
    px_ss = px_um / ss

    z_1d = np.linspace(z0 + 0.5 * px_ss, z1 - 0.5 * px_ss, W_ss)
    y_1d = np.linspace(-y_half + 0.5 * px_ss, y_half - 0.5 * px_ss, H_ss)

    # Trace jet
    a_jet, g_jet = jet_surface_on_grid(h_frame, L_frame, z_1d)
    trans_total, sil_total = trace_axisymmetric_body(
        y_1d, z_1d, a_jet, g_jet,
        na=args.na, condenser_na=args.condenser_na,
        core_lensing=0.96, stray_floor=0.095,
    )

    # Trace each drop inside (or adjacent to) the axial field of view
    for z_c, R_drop, v_drop in d_frame:
        if z_c + 1.5 * R_drop < z0 or z_c - 1.5 * R_drop > z1:
            continue
        a_drop, g_drop = drop_surface_on_grid(
            float(z_c), float(R_drop), float(v_drop), float(z_pinch), z_1d, params,
            oscillate=(not args.no_oscillate),
        )
        t_drop, s_drop = trace_axisymmetric_body(
            y_1d, z_1d, a_drop, g_drop,
            na=args.na, condenser_na=args.condenser_na,
            core_lensing=0.88, stray_floor=0.08,
        )
        trans_total *= t_drop
        sil_total |= s_drop

    # Restrained Fresnel defocus bright fringe just outside dark rims
    fringe_narrow = gaussian_blur_2d(trans_total, 1.3 / px_ss, 1.3 / px_ss)
    fringe_wide = gaussian_blur_2d(trans_total, 4.2 / px_ss, 4.2 / px_ss)
    fringe = np.where(~sil_total, np.maximum(fringe_narrow - fringe_wide, 0.0), 0.0)
    trans_optics = np.clip(trans_total + 0.055 * fringe, 0.0, 1.08)

    # Optical PSF + strobe motion blur along z
    sigma_psf_px = args.psf / px_ss
    sigma_motion_px = (args.motion_blur / 2.35) / px_ss
    sigma_y_tot = sigma_psf_px
    sigma_z_tot = math.hypot(sigma_psf_px, sigma_motion_px)
    trans_blurred = gaussian_blur_2d(trans_optics, sigma_y_tot, sigma_z_tot)

    # Area downsample 2x to physical sensor resolution
    trans_sensor = trans_blurred.reshape(H, ss, W, ss).mean(axis=(1, 3))

    rng = np.random.default_rng(args.seed)
    backlight = synthesize_backlight(H, W, rng)
    img = np.clip(backlight * trans_sensor, 0.0, 1.0)
    img = add_sensor_noise(img, rng)

    img_u8 = np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
    final_pil = draw_scalebar_and_frame(img_u8, args.scalebar, px_um, args.panel_label)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final_pil.save(out_path)

    h_min = measure_neck_radius(h_frame, L_frame)
    visible_drops = [d for d in d_frame if z0 <= d[0] <= z1]
    print(f"Rendered shadowgraph: {out_path}")
    print(f"  Frame t = {t_frame:.2f} us (jet L = {L_frame:.1f} um, min neck r = {h_min:.2f} um)")
    print(f"  View window: z = [{z0:.1f}, {z1:.1f}] um, y = [{-y_half:.1f}, +{y_half:.1f}] um ({W}x{H} px @ {px_um:.2f} um/px)")
    print(f"  Visible drops: {len(visible_drops)} (scalebar = {args.scalebar:g} um)")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run_dir", nargs="?", default="results/water_120um_17.5kHz", help="simulation result folder")
    cli.add_argument("--time", type=float, default=None, help="frame time in us (default: auto near steady pinch-off)")
    cli.add_argument("--z-range", nargs=2, type=float, default=None, metavar=("Z0", "Z1"), help="axial window in um")
    cli.add_argument("--y-half", type=float, default=None, help="vertical half-height in um")
    cli.add_argument("--pixel-size", type=float, default=1.25, help="sensor pixel pitch in um/px")
    cli.add_argument("--na", type=float, default=0.28, help="objective numerical aperture")
    cli.add_argument("--condenser-na", type=float, default=0.11, help="condenser numerical aperture")
    cli.add_argument("--psf", type=float, default=2.4, help="optical PSF Gaussian sigma in um")
    cli.add_argument("--motion-blur", type=float, default=1.2, help="axial strobe motion blur FWHM in um")
    cli.add_argument("--no-oscillate", action="store_true", help="render detached drops as exact spheres")
    cli.add_argument("--scalebar", type=float, default=100.0, help="scale bar length in um (0 to disable)")
    cli.add_argument("--panel-label", type=str, default=None, help="optional panel label, e.g. '(b)'")
    cli.add_argument("--seed", type=int, default=42, help="RNG seed for backlight dust and camera noise")
    cli.add_argument("--out", type=str, default="docs/shadowgraph_water_120um_17.5kHz.png", help="output PNG path")
    args = cli.parse_args()
    render_shadowgraph(args)


if __name__ == "__main__":
    main()
