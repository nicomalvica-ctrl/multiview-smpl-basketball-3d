import argparse
import dataclasses
import json
import os
from collections import defaultdict
from datetime import datetime
from typing import Literal, Optional

import cv2
import numpy as np
from scipy.optimize import least_squares

from camera_model import MultiViewGeometry
from data_loader import DataLoaderStaticImages

# ==============================================================================
# COSTANTI E STRUTTURE DATI BUNDLE ADJUSTMENT
# ==============================================================================

N_IN = 9    # fx, fy, cx, cy, k1, k2, p1, p2, k3
N_EX = 6    # rx, ry, rz, tx, ty, tz (tvec in metri durante l'ottimizzazione BA)
EPS  = 1e-4 # step per differenze finite

Mode   = Literal["2d", "3d_tri"]
Source = Literal["court", "mocap"]


@dataclasses.dataclass
class ObjectiveSpec:
    source: Source
    mode:   Mode
    weight: float = 1.0
    huber:  float = 5.0


@dataclasses.dataclass
class BASolverOptions:
    """Parametri effettivamente passati a scipy.optimize.least_squares (metodo TRF)."""
    max_nfev: int   = 150
    ftol:     float = 1e-5
    xtol:     float = 1e-5
    gtol:     float = 1e-5


# Configurazione ottima dalla Grid Search di mmlab-cv/bundle_adjustment:
# court/2d:5:10 + court/3d_tri:1:0.05 + mocap/2d:2:8 + mocap/3d_tri:1:0.05
DEFAULT_BA_OBJECTIVES = [
    ObjectiveSpec(source="court", mode="2d",     weight=5.0, huber=10.0),
    ObjectiveSpec(source="court", mode="3d_tri", weight=1.0, huber=0.05),
    ObjectiveSpec(source="mocap", mode="2d",     weight=2.0, huber=8.0),
    ObjectiveSpec(source="mocap", mode="3d_tri", weight=1.0, huber=0.05),
]

DEFAULT_SCENES = [
    "mocap_1.coco",
    "mocap_2.coco",
    "mocap_3.coco",
    "mocap_4.coco",
    "mocap_6.coco",
    "mocap_7.coco",
    "mocap_8.coco",
]
DEFAULT_CAMERAS = ["out2", "out5", "out8", "out13"]


# ==============================================================================
# FUNZIONI GEOMETRICHE E DI SUPPORTO PER IL BUNDLE ADJUSTMENT
# ==============================================================================

def unpack_intr(intr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estrae matrice K (3x3) e vettore distorsione D (5,) dal blocco intrinseco a 9 parametri."""
    mtx = np.array([
        [intr[0],     0.0, intr[2]],
        [    0.0, intr[1], intr[3]],
        [    0.0,     0.0,     1.0]
    ], dtype=np.float64)
    dist = intr[4:9].copy().astype(np.float64)
    return mtx, dist


def make_param_blocks(cam: dict) -> tuple[np.ndarray, np.ndarray]:
    """Restituisce (ex[6], intr[9]) come array float64 contigui."""
    ex = np.ascontiguousarray(
        np.concatenate([cam["rvec"].flatten()[:3], cam["tvec"].flatten()[:3]]),
        dtype=np.float64
    )
    m = cam["mtx"]
    d_raw = cam["dist"].flatten()
    d = np.zeros(5, dtype=np.float64)
    d[:min(5, len(d_raw))] = d_raw[:5]
    intr = np.ascontiguousarray(
        [m[0, 0], m[1, 1], m[0, 2], m[1, 2], d[0], d[1], d[2], d[3], d[4]],
        dtype=np.float64
    )
    return ex, intr


def apply_param_blocks(cam: dict, ex: np.ndarray, intr: np.ndarray) -> dict:
    """Aggiorna il dizionario camera con i blocchi ottimizzati dal solver SciPy TRF."""
    cam_out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in cam.items()}
    cam_out["rvec"] = ex[0:3].copy()
    cam_out["tvec"] = ex[3:6].copy()
    cam_out["mtx"], cam_out["dist"] = unpack_intr(intr)
    return cam_out


def triangulate_rays(obs_dict: dict[int, np.ndarray], cams: list[dict]) -> Optional[np.ndarray]:
    """Triangola un punto 3D da due o più viste rettificando i raggi ottici."""
    A = []
    for cidx, pt2d in obs_dict.items():
        cam = cams[cidx]
        undist = cv2.undistortPoints(
            np.array(pt2d, dtype=np.float64).reshape(1, 1, 2),
            cam["mtx"], cam["dist"]
        ).reshape(2)
        R, _ = cv2.Rodrigues(cam["rvec"].reshape(3, 1))
        t = cam["tvec"].reshape(3, 1)
        P_norm = np.hstack([R, t])
        A.append(undist[0] * P_norm[2, :] - P_norm[0, :])
        A.append(undist[1] * P_norm[2, :] - P_norm[1, :])
    if len(A) < 4:
        return None
    A = np.asarray(A, dtype=np.float64)
    _, _, Vh = np.linalg.svd(A)
    X_h = Vh[-1, :]
    if abs(X_h[3]) < 1e-8:
        return None
    return X_h[:3] / X_h[3]


def build_cross_view_observations(cameras: list[dict]) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, int, int]]:
    """Costruisce tutte le coppie inter-camera che osservano lo stesso punto 3D del campo."""
    pt_map = defaultdict(dict)
    pt_coords = {}
    for cidx, cam in enumerate(cameras):
        for pt3d, pt2d in zip(cam["pts3d"], cam["pts2d"]):
            key = tuple(np.round(pt3d, 4))
            pt_map[key][cidx] = pt2d
            pt_coords[key] = pt3d

    triplets = []
    for key, views in pt_map.items():
        cidxs = sorted(views.keys())
        for a in range(len(cidxs)):
            for b in range(a + 1, len(cidxs)):
                j, l = cidxs[a], cidxs[b]
                triplets.append((pt_coords[key], views[j], views[l], j, l))
    return triplets


# ==============================================================================
# SOLVER BUNDLE ADJUSTMENT (SciPy Trust-Region Reflective vettorizzato)
# ==============================================================================

def _huber_scale_batch(R: np.ndarray, delta: float) -> np.ndarray:
    """Applica il peso equivalente di Huber in modo vettorizzato su un array (N, D)."""
    if R.size == 0:
        return np.empty(0, dtype=np.float64)
    norms = np.linalg.norm(R, axis=1, keepdims=True)
    scale = np.ones_like(norms)
    mask = norms > delta
    if np.any(mask):
        n_m = norms[mask]
        scale[mask] = np.sqrt(2.0 * delta * n_m - delta ** 2) / n_m
    return (R * scale).ravel()


def run_ba_solver(
    cameras: list[dict],
    optimize: str,
    lam_intr_reg: float,
    label: str,
    objectives: list[ObjectiveSpec],
    mocap_obs: Optional[list[tuple[np.ndarray, np.ndarray, int]]] = None,
    solver_opts: Optional[BASolverOptions] = None,
) -> list[dict]:
    """Solver BA vettorizzato basato su SciPy Trust-Region Reflective (TRF)."""
    opts = solver_opts or BASolverOptions()
    param_blocks = [make_param_blocks(c) for c in cameras]
    priors_intr = [intr.copy() for _, intr in param_blocks]
    n_cams = len(cameras)

    mocap_by_cam = [[] for _ in range(n_cams)]
    if mocap_obs:
        for pt3d_w, pt2d, cidx in mocap_obs:
            mocap_by_cam[cidx].append((pt3d_w, pt2d))
    mocap_3d_by_cam = [
        np.array([p[0] for p in lst], dtype=np.float64) if lst else np.empty((0, 3), dtype=np.float64)
        for lst in mocap_by_cam
    ]
    mocap_2d_by_cam = [
        np.array([p[1] for p in lst], dtype=np.float64) if lst else np.empty((0, 2), dtype=np.float64)
        for lst in mocap_by_cam
    ]

    def _pack_tri_pairs(pairs):
        if not pairs:
            return None
        M = len(pairs)
        gt_3d = np.array([p[0] for p in pairs], dtype=np.float64)
        obs_j = np.array([p[1] for p in pairs], dtype=np.float64)
        obs_l = np.array([p[2] for p in pairs], dtype=np.float64)
        cam_j = np.array([p[3] for p in pairs], dtype=np.int32)
        cam_l = np.array([p[4] for p in pairs], dtype=np.int32)
        idx_j_by_cam = [np.where(cam_j == c)[0] for c in range(n_cams)]
        idx_l_by_cam = [np.where(cam_l == c)[0] for c in range(n_cams)]
        return (M, gt_3d, obs_j, obs_l, cam_j, cam_l, idx_j_by_cam, idx_l_by_cam)

    cross_court_packed = _pack_tri_pairs(build_cross_view_observations(cameras))

    mocap_tri_pairs = []
    if mocap_obs:
        pt_views = defaultdict(dict)
        pt_anchor = {}
        for pt3d_w, pt2d, cidx in mocap_obs:
            k_pt = tuple(np.round(pt3d_w, 6))
            pt_views[k_pt][cidx] = pt2d
            pt_anchor[k_pt] = pt3d_w
        for k_pt, views in pt_views.items():
            cidxs = sorted(views.keys())
            for a in range(len(cidxs)):
                for b in range(a + 1, len(cidxs)):
                    mocap_tri_pairs.append(
                        (pt_anchor[k_pt], views[cidxs[a]], views[cidxs[b]], cidxs[a], cidxs[b])
                    )
    mocap_tri_packed = _pack_tri_pairs(mocap_tri_pairs)

    def _eval_tri_pairs(packed, cam_P, cam_mtx, cam_dist):
        M, gt_3d, obs_j, obs_l, cam_j, cam_l, idx_j_by_cam, idx_l_by_cam = packed
        u_j = np.empty((M, 2), dtype=np.float64)
        u_l = np.empty((M, 2), dtype=np.float64)
        for c in range(n_cams):
            ij = idx_j_by_cam[c]
            if len(ij) > 0:
                u_j[ij] = cv2.undistortPoints(
                    obs_j[ij].reshape(-1, 1, 2), cam_mtx[c], cam_dist[c]
                ).reshape(-1, 2)
            il = idx_l_by_cam[c]
            if len(il) > 0:
                u_l[il] = cv2.undistortPoints(
                    obs_l[il].reshape(-1, 1, 2), cam_mtx[c], cam_dist[c]
                ).reshape(-1, 2)

        Pj = cam_P[cam_j]
        Pl = cam_P[cam_l]
        A = np.empty((M, 4, 4), dtype=np.float64)
        A[:, 0, :] = u_j[:, 0:1] * Pj[:, 2, :] - Pj[:, 0, :]
        A[:, 1, :] = u_j[:, 1:2] * Pj[:, 2, :] - Pj[:, 1, :]
        A[:, 2, :] = u_l[:, 0:1] * Pl[:, 2, :] - Pl[:, 0, :]
        A[:, 3, :] = u_l[:, 1:2] * Pl[:, 2, :] - Pl[:, 1, :]

        _, _, Vh = np.linalg.svd(A)
        X_h = Vh[:, -1, :]
        denom = X_h[:, 3:4]
        valid = np.abs(denom[:, 0]) >= 1e-8
        diffs = np.zeros((M, 3), dtype=np.float64)
        if np.any(valid):
            diffs[valid] = (X_h[valid, :3] / denom[valid]) - gt_3d[valid]
        return diffs

    def pack_x(blocks):
        parts = []
        for ex, intr in blocks:
            if optimize in ("ex", "both"):
                parts.append(ex)
            if optimize in ("in", "both"):
                parts.append(intr)
        return np.concatenate(parts)

    def unpack_x(x):
        blocks = []
        idx = 0
        for i in range(n_cams):
            ex_i = param_blocks[i][0].copy()
            in_i = param_blocks[i][1].copy()
            if optimize in ("ex", "both"):
                ex_i = x[idx:idx + N_EX]; idx += N_EX
            if optimize in ("in", "both"):
                in_i = x[idx:idx + N_IN]; idx += N_IN
            blocks.append((ex_i, in_i))
        return blocks

    def residual_fn(x):
        blocks = unpack_x(x)
        cam_mtx, cam_dist = [], []
        cam_P = np.empty((n_cams, 3, 4), dtype=np.float64)
        for i in range(n_cams):
            ex, intr = blocks[i]
            mtx, dist = unpack_intr(intr)
            cam_mtx.append(mtx)
            cam_dist.append(dist)
            R, _ = cv2.Rodrigues(ex[0:3].reshape(3, 1))
            cam_P[i] = np.hstack([R, ex[3:6].reshape(3, 1)])

        res_list = []
        for spec in objectives:
            w, h = spec.weight, spec.huber
            if spec.source == "court":
                if spec.mode == "2d":
                    for i, cam in enumerate(cameras):
                        if len(cam["pts3d"]) > 0:
                            ex = blocks[i][0]
                            proj, _ = cv2.projectPoints(
                                cam["pts3d"].reshape(-1, 1, 3),
                                ex[0:3].reshape(3, 1), ex[3:6].reshape(3, 1),
                                cam_mtx[i], cam_dist[i]
                            )
                            diffs = proj.reshape(-1, 2) - cam["pts2d"]
                            res_list.append(_huber_scale_batch(w * diffs, w * h))
                elif spec.mode == "3d_tri" and cross_court_packed is not None:
                    diffs = _eval_tri_pairs(cross_court_packed, cam_P, cam_mtx, cam_dist)
                    res_list.append(_huber_scale_batch(w * diffs, w * h))

            elif spec.source == "mocap" and mocap_obs:
                if spec.mode == "2d":
                    for i in range(n_cams):
                        if len(mocap_3d_by_cam[i]) > 0:
                            ex = blocks[i][0]
                            proj, _ = cv2.projectPoints(
                                mocap_3d_by_cam[i].reshape(-1, 1, 3),
                                ex[0:3].reshape(3, 1), ex[3:6].reshape(3, 1),
                                cam_mtx[i], cam_dist[i]
                            )
                            diffs = proj.reshape(-1, 2) - mocap_2d_by_cam[i]
                            res_list.append(_huber_scale_batch(w * diffs, w * h))
                elif spec.mode == "3d_tri" and mocap_tri_packed is not None:
                    diffs = _eval_tri_pairs(mocap_tri_packed, cam_P, cam_mtx, cam_dist)
                    res_list.append(_huber_scale_batch(w * diffs, w * h))

        if optimize == "both" and lam_intr_reg > 0.0:
            for i in range(n_cams):
                intr = blocks[i][1]
                prior = priors_intr[i]
                scale = np.where(np.abs(prior) > 1e-9, np.abs(prior), 1.0)
                res_list.append(lam_intr_reg * (intr - prior) / scale)

        return np.concatenate(res_list) if res_list else np.zeros(1, dtype=np.float64)

    print(f"\n[BA Solver - SciPy TRF] Avvio {label} (optimize='{optimize}')...")
    x0 = pack_x(param_blocks)
    # x_scale='jac' bilancia focali (~1000), traslazioni (~10) e distorsioni (~0.01);
    # diff_step=EPS evita il rumore numerico del solver iterativo di cv2.undistortPoints.
    sol = least_squares(
        residual_fn, x0, method='trf',
        x_scale='jac',
        diff_step=EPS,
        ftol=opts.ftol,
        xtol=opts.xtol,
        gtol=opts.gtol,
        max_nfev=opts.max_nfev,
        verbose=2
    )
    opt_blocks = unpack_x(sol.x)
    print(f"  Completato: cost {sol.cost:.4f} (status: {sol.message})")
    return [apply_param_blocks(cam, ex, intr) for cam, (ex, intr) in zip(cameras, opt_blocks)]


# ==============================================================================
# REPORT COMPARATIVO BUNDLE ADJUSTMENT (ba_report.txt)
# ==============================================================================

def _fmt_val(val: float, width: int = 7) -> str:
    if val is None or np.isnan(val):
        return f"{'N/A':>{width}}"
    return f"{val:{width}.2f}"


def _fmt_delta(before: float, after: float, width: int = 8) -> str:
    if np.isnan(before) or np.isnan(after):
        return f"{'N/A':>{width}}"
    return f"{(after - before):+{width}.2f}"


def _fmt_gain_pct(before: float, after: float, width: int = 8) -> str:
    if np.isnan(before) or np.isnan(after) or abs(before) < 1e-9:
        return f"{'N/A':>{width}}"
    pct = ((before - after) / before) * 100.0
    return f"{pct:+{width - 1}.1f}%"


def _aggregate_reproj_stats(stats_dict: dict, obs_mean_key: str, obs_rmse_key: str) -> dict:
    """Calcola media e RMSE globali esatti aggregando tutte le osservazioni di tutte le camere."""
    n_c = sum(st.get("n_court", 0) for st in stats_dict.values())
    s_c = sum(st.get("court_err_sum", 0.0) for st in stats_dict.values())
    sq_c = sum(st.get("court_err_sq_sum", 0.0) for st in stats_dict.values())

    n_o = sum(st.get("n_obs", 0) for st in stats_dict.values())
    s_o = sum(st.get("obs_err_sum", 0.0) for st in stats_dict.values())
    sq_o = sum(st.get("obs_err_sq_sum", 0.0) for st in stats_dict.values())

    return {
        "n_court": n_c,
        "court_mean_px": (s_c / n_c) if n_c > 0 else float("nan"),
        "court_rmse_px": float(np.sqrt(sq_c / n_c)) if n_c > 0 else float("nan"),
        "n_obs": n_o,
        obs_mean_key: (s_o / n_o) if n_o > 0 else float("nan"),
        obs_rmse_key: float(np.sqrt(sq_o / n_o)) if n_o > 0 else float("nan"),
    }


def format_ba_report(
    phase_label: str,
    obs_label: str,
    obs_mean_key: str,
    obs_rmse_key: str,
    before_stats: dict,
    after_stats: dict,
    scenes: list[str],
    cameras: list[str],
    optimize: str,
    two_pass: bool,
    lam_intr_reg: float,
    solver_name: str,
    objectives: Optional[list[ObjectiveSpec]] = None,
    mode_note: str = "Ottimizzazione BA completa",
) -> str:
    """Costruisce la tabella comparativa prima/dopo BA pronta per terminale e ba_report.txt."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    pass_str = "Two-Pass (1: ex -> 2: both)" if (two_pass and optimize == "both") else f"Single-Pass ({optimize})"
    obj_str = (
        " | ".join(f"{o.source}/{o.mode}(w={o.weight:g},h={o.huber:g})" for o in objectives)
        if objectives else "N/A (confronto da calibrazioni salvate)"
    )

    g_b = _aggregate_reproj_stats(before_stats, obs_mean_key, obs_rmse_key)
    g_a = _aggregate_reproj_stats(after_stats, obs_mean_key, obs_rmse_key)

    sep = "=" * 98
    sub_sep = "-" * 98

    lines = [
        sep,
        f" REPORT BUNDLE ADJUSTMENT MULTICAMERA - {phase_label} ({len(cameras)} TELECAMERE)",
        sep,
        f" Data generazione  : {ts}",
        f" Modalita          : {mode_note}",
        f" Scene utilizzate  : {', '.join(scenes)}",
        f" Telecamere ({len(cameras):2d})   : {', '.join(cameras)}",
        f" Solver / Strategia: {solver_name} | {pass_str} | lambda_intr_reg={lam_intr_reg:g}",
        f" Obiettivi BA      : {obj_str}",
        "",
        " 1. ERRORE DI RIPROIEZIONE 2D SUL CAMPO (Court Corners - pixel):",
        sub_sep,
        f" {'Camera':<8} | {'N_Pts':>5} | {'Prima Mean':>10} | {'Dopo Mean':>9} | {'Delta':>8} | {'Guadagno':>8} | {'Prima RMSE':>10} | {'Dopo RMSE':>9}",
        sub_sep,
    ]

    for cid in before_stats:
        b = before_stats[cid]
        a = after_stats[cid]
        lines.append(
            f" {cid:<8} | {a.get('n_court', 0):5d} | "
            f"{_fmt_val(b['court_mean_px'], 10)} | {_fmt_val(a['court_mean_px'], 9)} | "
            f"{_fmt_delta(b['court_mean_px'], a['court_mean_px'], 8)} | "
            f"{_fmt_gain_pct(b['court_mean_px'], a['court_mean_px'], 8)} | "
            f"{_fmt_val(b.get('court_rmse_px', float('nan')), 10)} | {_fmt_val(a.get('court_rmse_px', float('nan')), 9)}"
        )

    lines.extend([
        sub_sep,
        f" {'GLOBALE':<8} | {g_a['n_court']:5d} | "
        f"{_fmt_val(g_b['court_mean_px'], 10)} | {_fmt_val(g_a['court_mean_px'], 9)} | "
        f"{_fmt_delta(g_b['court_mean_px'], g_a['court_mean_px'], 8)} | "
        f"{_fmt_gain_pct(g_b['court_mean_px'], g_a['court_mean_px'], 8)} | "
        f"{_fmt_val(g_b['court_rmse_px'], 10)} | {_fmt_val(g_a['court_rmse_px'], 9)}",
        sub_sep,
        "",
        f" 2. ERRORE DI RIPROIEZIONE 2D SUI GIUNTI ({obs_label} - pixel):",
        sub_sep,
        f" {'Camera':<8} | {'N_Obs':>5} | {'Prima Mean':>10} | {'Dopo Mean':>9} | {'Delta':>8} | {'Guadagno':>8} | {'Prima RMSE':>10} | {'Dopo RMSE':>9}",
        sub_sep,
    ])

    for cid in before_stats:
        b = before_stats[cid]
        a = after_stats[cid]
        bm, am = b[obs_mean_key], a[obs_mean_key]
        br, ar = b[obs_rmse_key], a[obs_rmse_key]
        lines.append(
            f" {cid:<8} | {a.get('n_obs', 0):5d} | "
            f"{_fmt_val(bm, 10)} | {_fmt_val(am, 9)} | "
            f"{_fmt_delta(bm, am, 8)} | {_fmt_gain_pct(bm, am, 8)} | "
            f"{_fmt_val(br, 10)} | {_fmt_val(ar, 9)}"
        )

    lines.extend([
        sub_sep,
        f" {'GLOBALE':<8} | {g_a['n_obs']:5d} | "
        f"{_fmt_val(g_b[obs_mean_key], 10)} | {_fmt_val(g_a[obs_mean_key], 9)} | "
        f"{_fmt_delta(g_b[obs_mean_key], g_a[obs_mean_key], 8)} | "
        f"{_fmt_gain_pct(g_b[obs_mean_key], g_a[obs_mean_key], 8)} | "
        f"{_fmt_val(g_b[obs_rmse_key], 10)} | {_fmt_val(g_a[obs_rmse_key], 9)}",
        sub_sep,
        "",
        " 3. SINTESI GUADAGNO COMPLESSIVO:",
        f"    - Court 2D Mean      : {_fmt_val(g_b['court_mean_px'], 6)} -> {_fmt_val(g_a['court_mean_px'], 6)} px "
        f"(Delta: {_fmt_delta(g_b['court_mean_px'], g_a['court_mean_px'], 6)} px | Guadagno: {_fmt_gain_pct(g_b['court_mean_px'], g_a['court_mean_px'], 6)})",
        f"    - {obs_label + ' Mean':<18} : {_fmt_val(g_b[obs_mean_key], 6)} -> {_fmt_val(g_a[obs_mean_key], 6)} px "
        f"(Delta: {_fmt_delta(g_b[obs_mean_key], g_a[obs_mean_key], 6)} px | Guadagno: {_fmt_gain_pct(g_b[obs_mean_key], g_a[obs_mean_key], 6)})",
        f"    - {obs_label + ' RMSE':<18} : {_fmt_val(g_b[obs_rmse_key], 6)} -> {_fmt_val(g_a[obs_rmse_key], 6)} px "
        f"(Delta: {_fmt_delta(g_b[obs_rmse_key], g_a[obs_rmse_key], 6)} px | Guadagno: {_fmt_gain_pct(g_b[obs_rmse_key], g_a[obs_rmse_key], 6)})",
        "    Nota: Delta = Dopo - Prima (valori negativi indicano riduzione errore);",
        "          Guadagno (%) = (Prima - Dopo) / Prima * 100 (valori positivi indicano miglioramento).",
        sep,
    ])
    return "\n".join(lines)


def save_ba_report(report_text: str, report_path: Optional[str]) -> None:
    """Salva il report comparativo del Bundle Adjustment su disco se report_path e specificato."""
    if not report_path:
        return
    parent = os.path.dirname(report_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text + "\n")
    print(f"  [SALVATO] Report comparativo BA esportato in: {report_path}")


# ==============================================================================
# ESTRAZIONE VINCOLI (COURT + MOCAP) E PIPELINE BA FASE 1
# ==============================================================================

def load_court_cameras_for_ba(mv_system: MultiViewGeometry, outlier_thresh_px: float = 250.0) -> list[dict]:
    """
    Carica camera_calib.json (o static_calib.json) + img_points.json (o court_points.json)
    per ciascuna telecamera, rimuovendo i corner con errore grossolano (> outlier_thresh_px).
    """
    ba_cams = []
    for idx, folder_name in enumerate(mv_system.camera_folders):
        calib_file = mv_system.find_calib_file(folder_name, allow_ba=False)
        if calib_file is None:
            raise FileNotFoundError(f"File di calibrazione base non trovato per '{folder_name}'.")
        pts_file = mv_system.find_court_points_file(folder_name)

        with open(calib_file, 'r') as f:
            c_data = json.load(f)

        mtx = np.array(c_data['mtx'], dtype=np.float64)
        dist = np.array(c_data['dist'], dtype=np.float64).flatten()
        rvec = np.array(c_data['rvecs'], dtype=np.float64).flatten()[:3]
        tvec_raw = np.array(c_data['tvecs'], dtype=np.float64).flatten()[:3]
        tvec = tvec_raw / 1000.0 if np.linalg.norm(tvec_raw) > 100.0 else tvec_raw

        pts3d, pts2d = np.empty((0, 3)), np.empty((0, 2))
        if pts_file is not None and os.path.exists(pts_file):
            with open(pts_file, 'r') as f:
                p_data = json.load(f)
            raw_3d = np.array(p_data.get('real_corners', []), dtype=np.float64)
            raw_2d = np.array(p_data.get('img_corners', []), dtype=np.float64)

            if len(raw_3d) > 0 and len(raw_3d) == len(raw_2d):
                proj, _ = cv2.projectPoints(raw_3d.reshape(-1, 1, 3), rvec, tvec, mtx, dist)
                errs = np.linalg.norm(proj.reshape(-1, 2) - raw_2d, axis=1)
                inliers = errs < outlier_thresh_px
                n_out = int((~inliers).sum())
                if n_out > 0:
                    print(f"  [BA Filter] {folder_name}: rimossi {n_out}/{len(raw_3d)} corner outlier "
                          f"in {os.path.basename(pts_file)} (errore > {outlier_thresh_px:.0f} px).")
                pts3d = raw_3d[inliers]
                pts2d = raw_2d[inliers]

        ba_cams.append({
            "id": folder_name,
            "cidx": idx,
            "mtx": mtx,
            "dist": dist,
            "rvec": rvec,
            "tvec": tvec,
            "pts3d": pts3d,
            "pts2d": pts2d,
        })
    return ba_cams


def build_mocap_observations(
    ba_cams: list[dict],
    visual_dir: str,
    scenes: list[str],
    top_k_per_scene: int = 15,
) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """
    Estrae le osservazioni 2D/3D dell'atleta dalle scene COCO tramite consenso LOO
    per costruire i vincoli mocap/2d e mocap/3d_tri, campionando in modo bilanciato
    i migliori `top_k_per_scene` frame per ciascuna scena.
    """
    cam_ids = [cam["id"] for cam in ba_cams]
    cam_to_cidx = {cam["id"]: cidx for cidx, cam in enumerate(ba_cams)}

    mocap_obs: list[tuple[np.ndarray, np.ndarray, int]] = []
    total_selected = 0
    per_scene_counts = []

    for scene_name in scenes:
        try:
            loader = DataLoaderStaticImages(scene_name=scene_name, visual_dir=visual_dir)
        except Exception:
            continue

        scene_frames = loader.load_multiview_frames(cam_ids, include_occluded=True, dtype=np.float64)
        if not scene_frames:
            continue

        scene_candidates = []
        for f_key in sorted(scene_frames.keys()):
            f_dict = {cam_to_cidx[cid]: kpts for cid, kpts in scene_frames[f_key].items()}
            pts_frame = []
            reproj_errs = []
            for j_idx in range(18):
                obs_2d = {}
                for cidx, kpts in f_dict.items():
                    if j_idx < len(kpts) and kpts[j_idx, 2] == 2 and not np.isnan(kpts[j_idx, 0]):
                        obs_2d[cidx] = kpts[j_idx, :2].copy()
                if len(obs_2d) >= 3:
                    best_pt3d = None
                    best_med_err = float('inf')
                    c_list = list(obs_2d.keys())
                    subsets = (
                        [c_list] + [[c for c in c_list if c != drop_c] for drop_c in c_list]
                        if len(c_list) == 4 else [c_list]
                    )
                    for sub in subsets:
                        sub_obs = {c: obs_2d[c] for c in sub}
                        pt3d_cand = triangulate_rays(sub_obs, ba_cams)
                        if pt3d_cand is not None:
                            errs_sub = []
                            for c in sub:
                                cam = ba_cams[c]
                                pr, _ = cv2.projectPoints(
                                    pt3d_cand.reshape(1, 1, 3), cam["rvec"], cam["tvec"], cam["mtx"], cam["dist"]
                                )
                                errs_sub.append(np.linalg.norm(pr.reshape(2) - obs_2d[c]))
                            med_e = float(np.median(errs_sub))
                            if med_e < best_med_err:
                                best_med_err = med_e
                                best_pt3d = pt3d_cand

                    if best_pt3d is not None and best_med_err < 25.0:
                        pts_frame.append((j_idx, best_pt3d, obs_2d))
                        reproj_errs.append(best_med_err)

            if len(pts_frame) >= 8:
                scene_candidates.append((float(np.mean(reproj_errs)), pts_frame))

        scene_candidates.sort(key=lambda x: x[0])
        selected_scene = scene_candidates[:top_k_per_scene]
        total_selected += len(selected_scene)
        per_scene_counts.append(f"{scene_name}={len(selected_scene)}")

        for _, pts_frame in selected_scene:
            for _, pt3d_world, obs_2d in pts_frame:
                for cidx, pt2d in obs_2d.items():
                    mocap_obs.append((pt3d_world, pt2d, cidx))

    breakdown = ", ".join(per_scene_counts) if per_scene_counts else "nessuna scena"
    print(f"  [BA MoCap] Caricate {len(mocap_obs)} osservazioni multi-vista da {total_selected} frame "
          f"(max {top_k_per_scene}/scena | {breakdown}).")
    return mocap_obs


def compute_reproj_summary(ba_cams: list[dict], mocap_obs: list[tuple[np.ndarray, np.ndarray, int]]) -> dict:
    stats = {}
    for cidx, cam in enumerate(ba_cams):
        c_errs = []
        if len(cam["pts3d"]) > 0:
            proj, _ = cv2.projectPoints(
                cam["pts3d"].reshape(-1, 1, 3), cam["rvec"], cam["tvec"], cam["mtx"], cam["dist"]
            )
            c_errs = np.linalg.norm(proj.reshape(-1, 2) - cam["pts2d"], axis=1).tolist()

        m_errs = []
        for pt3d_w, pt2d, obs_cidx in mocap_obs:
            if obs_cidx == cidx:
                proj, _ = cv2.projectPoints(
                    pt3d_w.reshape(1, 1, 3), cam["rvec"], cam["tvec"], cam["mtx"], cam["dist"]
                )
                m_errs.append(float(np.linalg.norm(proj.reshape(2) - pt2d)))

        stats[cam["id"]] = {
            "n_court": len(c_errs),
            "court_err_sum": float(np.sum(c_errs)) if c_errs else 0.0,
            "court_err_sq_sum": float(np.sum(np.square(c_errs))) if c_errs else 0.0,
            "court_mean_px": float(np.mean(c_errs)) if c_errs else float("nan"),
            "court_rmse_px": float(np.sqrt(np.mean(np.square(c_errs)))) if c_errs else float("nan"),
            "n_obs": len(m_errs),
            "obs_err_sum": float(np.sum(m_errs)) if m_errs else 0.0,
            "obs_err_sq_sum": float(np.sum(np.square(m_errs))) if m_errs else 0.0,
            "mocap_mean_px": float(np.mean(m_errs)) if m_errs else float("nan"),
            "mocap_rmse_px": float(np.sqrt(np.mean(np.square(m_errs)))) if m_errs else float("nan"),
        }
    return stats


def export_ba_report_from_saved(
    mv_system: MultiViewGeometry,
    visual_dir: str = "../data/visual",
    scenes: Optional[list[str]] = None,
    top_k_per_scene: int = 15,
    report_path: str = "../output/ba_report.txt",
) -> str:
    """
    Genera ba_report.txt confrontando le calibrazioni base (camera_calib.json)
    con le calibrazioni BA gia salvate (ba_calib.json) senza rieseguire il solver.
    """
    if scenes is None:
        scenes = list(DEFAULT_SCENES)

    ba_cams_before = load_court_cameras_for_ba(mv_system, outlier_thresh_px=250.0)
    ba_cams_after = []
    for cam in ba_cams_before:
        ba_candidates = [
            os.path.join(mv_system.base_path, cam["id"], "calib", "ba_calib.json"),
            os.path.join(mv_system.base_path, cam["id"], "calibration", "ba_calib.json"),
        ]
        ba_file = next((p for p in ba_candidates if os.path.exists(p)), None)
        if ba_file is None:
            raise FileNotFoundError(
                f"File ba_calib.json non trovato per '{cam['id']}'. "
                "Esegui prima bundle_adjustment.py senza --report-only."
            )
        with open(ba_file, "r") as f:
            c_data = json.load(f)
        tvec_raw = np.array(c_data["tvecs"], dtype=np.float64).flatten()[:3]
        tvec = tvec_raw / 1000.0 if np.linalg.norm(tvec_raw) > 100.0 else tvec_raw
        cam_after = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in cam.items()}
        cam_after["mtx"] = np.array(c_data["mtx"], dtype=np.float64)
        cam_after["dist"] = np.array(c_data["dist"], dtype=np.float64).flatten()
        cam_after["rvec"] = np.array(c_data["rvecs"], dtype=np.float64).flatten()[:3]
        cam_after["tvec"] = tvec
        ba_cams_after.append(cam_after)

    obs_before = build_mocap_observations(ba_cams_before, visual_dir=visual_dir, scenes=scenes, top_k_per_scene=top_k_per_scene)
    obs_after = build_mocap_observations(ba_cams_after, visual_dir=visual_dir, scenes=scenes, top_k_per_scene=top_k_per_scene)
    before_stats = compute_reproj_summary(ba_cams_before, obs_before)
    after_stats = compute_reproj_summary(ba_cams_after, obs_after)

    report_text = format_ba_report(
        phase_label="FASE 1 (SINGLE-PLAYER)",
        obs_label="MoCap 2D",
        obs_mean_key="mocap_mean_px",
        obs_rmse_key="mocap_rmse_px",
        before_stats=before_stats,
        after_stats=after_stats,
        scenes=scenes,
        cameras=mv_system.camera_folders,
        optimize="saved",
        two_pass=False,
        lam_intr_reg=0.0,
        solver_name="N/A (da ba_calib.json salvati)",
        objectives=None,
        mode_note="Confronto da file ba_calib.json esistenti (--report-only)",
    )
    print("\n" + report_text)
    save_ba_report(report_text, report_path)
    return report_text


def run_bundle_adjustment(
    mv_system: MultiViewGeometry,
    visual_dir: str = "../data/visual",
    scenes: Optional[list[str]] = None,
    optimize: str = "both",
    two_pass: bool = True,
    lam_intr_reg: float = 10.0,
    top_k_per_scene: int = 15,
    save_ba_json: bool = True,
    report_path: Optional[str] = "../output/ba_report.txt",
) -> list[dict]:
    """
    Esegue il Bundle Adjustment completo (Court 2D + Court 3D_tri + MoCap 2D + MoCap 3D_tri),
    salva le calibrazioni ottimizzate in data/calibration/<cam>/calib/ba_calib.json,
    esporta ba_report.txt e ricarica le camere aggiornate in mv_system.
    """
    if scenes is None:
        scenes = list(DEFAULT_SCENES)

    print("================================================================================")
    print(f" AVVIO BUNDLE ADJUSTMENT GLOBALE A {len(mv_system.camera_folders)} TELECAMERE (Court + MoCap)")
    print("================================================================================")

    ba_cams = load_court_cameras_for_ba(mv_system, outlier_thresh_px=250.0)
    mocap_obs = build_mocap_observations(ba_cams, visual_dir=visual_dir, scenes=scenes, top_k_per_scene=top_k_per_scene)

    before_stats = compute_reproj_summary(ba_cams, mocap_obs)
    print("\n--- ERRORE PRIMA DEL BUNDLE ADJUSTMENT ---")
    for cid, st in before_stats.items():
        print(f"  {cid:<6} | Court 2D: {st['court_mean_px']:6.2f} px | "
              f"MoCap 2D Mean: {st['mocap_mean_px']:6.2f} px (RMSE: {st['mocap_rmse_px']:6.2f} px)")

    objectives = list(DEFAULT_BA_OBJECTIVES)
    solver_opts = BASolverOptions()

    if two_pass and optimize == "both":
        ba_cams = run_ba_solver(
            ba_cams, "ex", lam_intr_reg,
            "Pass 1/2 — Extrinsics Only",
            objectives=objectives, mocap_obs=mocap_obs, solver_opts=solver_opts
        )
        mocap_obs = build_mocap_observations(ba_cams, visual_dir=visual_dir, scenes=scenes, top_k_per_scene=top_k_per_scene)
        ba_cams_opt = run_ba_solver(
            ba_cams, "both", lam_intr_reg,
            "Pass 2/2 — Extrinsics + Intrinsics (λ=" + str(lam_intr_reg) + ")",
            objectives=objectives, mocap_obs=mocap_obs, solver_opts=solver_opts
        )
    else:
        ba_cams_opt = run_ba_solver(
            ba_cams, optimize, lam_intr_reg,
            "Single Pass",
            objectives=objectives, mocap_obs=mocap_obs, solver_opts=solver_opts
        )

    after_stats = compute_reproj_summary(ba_cams_opt, mocap_obs)
    report_text = format_ba_report(
        phase_label="FASE 1 (SINGLE-PLAYER)",
        obs_label="MoCap 2D",
        obs_mean_key="mocap_mean_px",
        obs_rmse_key="mocap_rmse_px",
        before_stats=before_stats,
        after_stats=after_stats,
        scenes=scenes,
        cameras=mv_system.camera_folders,
        optimize=optimize,
        two_pass=two_pass,
        lam_intr_reg=lam_intr_reg,
        solver_name="SciPy TRF",
        objectives=objectives,
    )
    print("\n" + report_text)
    save_ba_report(report_text, report_path)

    if save_ba_json:
        for cam_opt in ba_cams_opt:
            cid = cam_opt["id"]
            out_dir = os.path.join(mv_system.base_path, cid, "calib")
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, "ba_calib.json")
            payload = {
                "mtx": cam_opt["mtx"].tolist(),
                "dist": [cam_opt["dist"].flatten().tolist()],
                "tvecs": (cam_opt["tvec"].reshape(3, 1) * 1000.0).tolist(),  # salvato in mm come camera_calib.json
                "rvecs": cam_opt["rvec"].reshape(3, 1).tolist(),
            }
            with open(out_path, "w") as f:
                json.dump(payload, f, indent=4)
            print(f"  [SALVATO] Calibrazione BA esportata in: {out_path}")

        mv_system.reload(prefer_ba=True)

    return ba_cams_opt


# ==============================================================================
# ENTRY POINT CLI PER ESEGUIRE IL BUNDLE ADJUSTMENT DA TERMINALE
# ==============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Esegue il Bundle Adjustment multicamera (Fase 1).")
    parser.add_argument("--calib-dir", default="../data/calibration", help="Percorso cartella calibration.")
    parser.add_argument("--visual-dir", default="../data/visual", help="Percorso cartella visual.")
    parser.add_argument("--scenes", nargs="+", default=list(DEFAULT_SCENES), help="Scene da usare per i vincoli MoCap.")
    parser.add_argument("--cameras", nargs="+", default=list(DEFAULT_CAMERAS), help="Lista telecamere.")
    parser.add_argument("--optimize", choices=("ex", "in", "both"), default="both", help="Parametri da ottimizzare.")
    parser.add_argument("--lambda-intr-reg", type=float, default=10.0, help="Peso regolarizzazione intrinseci.")
    parser.add_argument("--top-k-per-scene", type=int, default=15, help="Numero massimo di frame selezionati per ciascuna scena (default: 15).")
    parser.add_argument("--output-npz", default="../output/multiview_geometry.npz", help="File .npz di output.")
    parser.add_argument("--report-path", default=None, help="Percorso file ba_report.txt (default: <dir output-npz>/ba_report.txt).")
    parser.add_argument("--report-only", action="store_true", help="Genera solo ba_report.txt confrontando calibrazioni base e ba_calib.json salvati.")
    args = parser.parse_args()

    report_path = args.report_path or os.path.join(os.path.dirname(args.output_npz) or ".", "ba_report.txt")
    mv_system = MultiViewGeometry(base_path=args.calib_dir, camera_folders=args.cameras, prefer_ba=False)
    if args.report_only:
        export_ba_report_from_saved(
            mv_system,
            visual_dir=args.visual_dir,
            scenes=args.scenes,
            top_k_per_scene=args.top_k_per_scene,
            report_path=report_path,
        )
    else:
        run_bundle_adjustment(
            mv_system,
            visual_dir=args.visual_dir,
            scenes=args.scenes,
            optimize=args.optimize,
            two_pass=True,
            lam_intr_reg=args.lambda_intr_reg,
            top_k_per_scene=args.top_k_per_scene,
            save_ba_json=True,
            report_path=report_path,
        )
        mv_system.export_geometry(args.output_npz)
