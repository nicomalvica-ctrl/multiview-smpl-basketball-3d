import argparse
import os
import pickle
import sys
import numpy as np
import torch

try:
    import matplotlib
    matplotlib.use("Agg")  # Modalita headless (nessuna finestra grafica richiesta su server SSH)
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
except ImportError as exc:
    raise ImportError(
        "La libreria 'matplotlib' non e installata in questo ambiente Python.\n"
        "Installala prima con: pip install matplotlib"
    ) from exc

# Assicura che gli import locali funzionino sia da src/ sia dalla root del progetto
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from smpl_setup import SMPLWrapper
from optimizer import SMPLOptimizer
from data_loader import CANONICAL_18_JOINTS


# ==============================================================================
# DEFINIZIONE TOPOLOGIE (NOMI, CONNESSIONI OSSEE E CATEGORIE DI CONFRONTO)
# ==============================================================================

SMPL_24_NAMES = [
    "Pelvis", "L_Hip", "R_Hip", "Spine1", "L_Knee", "R_Knee",
    "Spine2", "L_Ankle", "R_Ankle", "Spine3", "L_Foot", "R_Foot",
    "Neck", "L_Collar", "R_Collar", "Head", "L_Shoulder", "R_Shoulder",
    "L_Elbow", "R_Elbow", "L_Wrist", "R_Wrist", "L_Hand", "R_Hand"
]

SMPL_24_BONES = [
    (0, 1), (1, 4), (4, 7), (7, 10),
    (0, 2), (2, 5), (5, 8), (8, 11),
    (0, 3), (3, 6), (6, 9), (9, 12), (12, 15),
    (9, 13), (13, 16), (16, 18), (18, 20), (20, 22),
    (9, 14), (14, 17), (17, 19), (19, 21), (21, 23),
]

COCO_17_NAMES = [
    "Nose", "L_Eye", "R_Eye", "L_Ear", "R_Ear",
    "L_Shoulder", "R_Shoulder", "L_Elbow", "R_Elbow",
    "L_Wrist", "R_Wrist", "L_Hip", "R_Hip",
    "L_Knee", "R_Knee", "L_Ankle", "R_Ankle"
]

COCO_17_BONES = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 11), (6, 12), (11, 12),
    (5, 7), (7, 9),
    (6, 8), (8, 10),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
]

SANBAPOLIS_18_NAMES = list(CANONICAL_18_JOINTS)

SANBAPOLIS_18_BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11),
    (10, 12), (12, 13), (13, 14),
    (10, 15), (15, 16), (16, 17),
]

# Palette semantica unificata per evidenziare corrispondenze e differenze
CAT_COLORS = {
    "fused":      "#0D9488",  # Teal: giunti comuni fusi (SMPL + COCO)
    "smpl_only":  "#EA580C",  # Arancione: solo da SMPL (assenti in COCO-17)
    "torso_geom": "#2563EB",  # Blu: bacino 3D e curvatura vertebrale (Hips, Spine, Pelvis/Spine1-2)
    "coco_face":  "#7C3AED",  # Viola: 4 punti facciali COCO (occhi/orecchie -> 40% Head)
    "unused":     "#94A3B8",  # Grigio: giunti extra non usati direttamente nel mapping
}

# Pelvis (0), Spine1 (3) e Spine2 (6) partecipano alla curvatura vertebrale di 09:Spine;
# restano solo 3 giunti SMPL extra non mappati: Spine3 (9), L_Collar (13), R_Collar (14).
SMPL_24_CATS = {
    0: "torso_geom", 1: "fused", 2: "fused", 3: "torso_geom", 4: "fused", 5: "fused",
    6: "torso_geom", 7: "fused", 8: "fused", 9: "unused", 10: "smpl_only", 11: "smpl_only",
    12: "smpl_only", 13: "unused", 14: "unused", 15: "fused", 16: "fused", 17: "fused",
    18: "fused", 19: "fused", 20: "smpl_only", 21: "smpl_only", 22: "smpl_only", 23: "smpl_only",
}

COCO_17_CATS = {
    0: "unused", 1: "coco_face", 2: "coco_face", 3: "coco_face", 4: "coco_face",
    5: "fused", 6: "fused", 7: "fused", 8: "fused",
    9: "unused", 10: "unused", 11: "fused", 12: "fused",
    13: "fused", 14: "fused", 15: "fused", 16: "fused",
}

SANBAPOLIS_18_CATS = {
    0: "torso_geom",  # Hips (bacino 3D: hip_base + hip_axial_offset + hips_sagittal_offset)
    1: "fused",       # RHip (60% COCO + 40% SMPL + hip_base + hip_width_scale)
    2: "fused",       # RKnee (55% COCO + 45% SMPL)
    3: "fused",       # RAnkle (55% COCO + 45% SMPL)
    4: "smpl_only",   # RFoot (100% SMPL)
    5: "fused",       # LHip (60% COCO + 40% SMPL + hip_base + hip_width_scale)
    6: "fused",       # LKnee (55% COCO + 45% SMPL)
    7: "fused",       # LAnkle (55% COCO + 45% SMPL)
    8: "smpl_only",   # LFoot (100% SMPL)
    9: "torso_geom",  # Spine (quota spine_alpha + curvatura vertebrale ortogonale SMPL)
    10: "smpl_only",  # Neck (55% SMPL + 45% punto medio spalle)
    11: "fused",      # Head (60% SMPL + 40% media occhi/orecchie COCO)
    12: "fused",      # RShoulder (78% COCO + 22% SMPL + shoulder_width_scale)
    13: "fused",      # RElbow (70% COCO + 30% SMPL)
    14: "smpl_only",  # RHand (45% Polso + 55% Mano SMPL)
    15: "fused",      # LShoulder (78% COCO + 22% SMPL + shoulder_width_scale)
    16: "fused",      # LElbow (70% COCO + 30% SMPL)
    17: "smpl_only",  # LHand (45% Polso + 55% Mano SMPL)
}

# Stili distintivi per la sovrapposizione di tutti e 4 gli scheletri
OVERLAY_STYLES = {
    "smpl24": {
        "label": "SMPL_MALE Nativo (24 giunti)",
        "color": "#EA580C",
        "marker": "o",
        "size": 42,
        "lw": 1.3,
        "ls": "-",
        "alpha": 0.72,
        "zorder": 4,
    },
    "coco17": {
        "label": "COCO-17 (17 giunti)",
        "color": "#0D9488",
        "marker": "^",
        "size": 52,
        "lw": 1.3,
        "ls": "--",
        "alpha": 0.78,
        "zorder": 5,
    },
    "virtual18": {
        "label": "18 Giunti Virtuali (estratti da SMPL_MALE)",
        "color": "#2563EB",
        "marker": "D",
        "size": 52,
        "lw": 1.9,
        "ls": "-",
        "alpha": 0.92,
        "zorder": 6,
    },
    "real18": {
        "label": "18 Giunti Reali Triangolati (Sanbapolis)",
        "color": "#111827",
        "marker": "X",
        "size": 68,
        "lw": 1.7,
        "ls": ":",
        "alpha": 0.95,
        "zorder": 7,
    },
}


# ==============================================================================
# PARSING CLI E RISOLUZIONE PERCORSI (COMPATIBILE SIA DA ROOT SIA DA src/)
# ==============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Genera le visualizzazioni PNG (singole, 4 pannelli affiancati e sovrapposizione) "
            "delle topologie di scheletro su un frame reale della Fase 1."
        )
    )
    parser.add_argument("--scene", default="mocap_1.coco", help="Nome della scena Fase 1 (default: mocap_1.coco).")
    parser.add_argument("--frame", default="0001", help="Chiave del frame da visualizzare (default: 0001).")
    parser.add_argument("--output-dir", default=None, help="Cartella output del progetto (auto: ./output o ../output).")
    parser.add_argument("--save-dir", default=None, help="Cartella destinazione PNG (default: <output-dir>/<scene>/skeleton_plots).")
    parser.add_argument("--model-folder", default=None, help="Cartella modelli SMPL (auto: ./models o ../models).")
    parser.add_argument("--world-axes", action="store_true", help="Usa assi World X-Z / Y-Z invece della vista allineata all'atleta.")
    parser.add_argument("--dpi", type=int, default=300, help="Risoluzione PNG in DPI (default: 300).")
    return parser.parse_args()


def resolve_project_paths(args):
    """Individua automaticamente se lo script viene lanciato dalla root (.) o da src/ (..)."""
    candidates = [".", "..", os.path.dirname(SCRIPT_DIR)]
    detected_root = None
    for root in candidates:
        pkl_cand = os.path.join(root, "output", args.scene, "smpl_params.pkl")
        if os.path.exists(pkl_cand):
            detected_root = root
            break

    if detected_root is None:
        detected_root = "." if os.path.exists("./output") else ".."

    output_dir = args.output_dir or os.path.join(detected_root, "output")
    model_folder = args.model_folder or os.path.join(detected_root, "models")
    save_dir = args.save_dir or os.path.join(output_dir, args.scene, "skeleton_plots")

    return {
        "output_dir": output_dir,
        "model_folder": model_folder,
        "save_dir": save_dir,
    }


# ==============================================================================
# CARICAMENTO DATI REALI FASE 1 (smpl_params.pkl + TRIANGOLATO 3D)
# ==============================================================================

def _resolve_frame_key(available_keys, requested_frame):
    if requested_frame in available_keys:
        return requested_frame
    try:
        padded = f"{int(requested_frame):04d}"
        if padded in available_keys:
            return padded
    except ValueError:
        pass
    preview = ", ".join(sorted(available_keys)[:10])
    raise KeyError(
        f"Frame '{requested_frame}' non trovato in smpl_params.pkl. "
        f"Esempi disponibili: {preview} (totale: {len(available_keys)})."
    )


def load_phase1_frame_data(scene_name, frame_req, paths):
    scene_out_dir = os.path.join(paths["output_dir"], scene_name)
    pkl_path = os.path.join(scene_out_dir, "smpl_params.pkl")
    if not os.path.exists(pkl_path):
        raise FileNotFoundError(
            f"File '{pkl_path}' non trovato. Esegui prima run_pipeline.py oppure verifica --output-dir."
        )

    with open(pkl_path, "rb") as f:
        pkl_data = pickle.load(f)

    scene_params = pkl_data["scene_parameters"]
    topology_state = pkl_data["topology_state"]
    saved_filtered_3d = pkl_data["filtered_skeletons_3d"]
    gender = pkl_data["gender"]

    frame_key = _resolve_frame_key(list(scene_params.keys()), frame_req)
    real_18 = np.array(saved_filtered_3d[frame_key], dtype=np.float64)

    smpl_wrapper = SMPLWrapper(model_folder=paths["model_folder"], model_type="smpl", gender=gender)
    optimizer = SMPLOptimizer(smpl_wrapper)
    optimizer.set_topology_state(topology_state)

    p = scene_params[frame_key]
    with torch.no_grad():
        out = smpl_wrapper.forward(
            shape_beta=torch.tensor(p["betas"], dtype=torch.float32, device=smpl_wrapper.device),
            pose_theta=torch.tensor(p["body_pose"], dtype=torch.float32, device=smpl_wrapper.device),
            global_orient=torch.tensor(p["global_orient"], dtype=torch.float32, device=smpl_wrapper.device),
            transl=torch.tensor(p["transl"], dtype=torch.float32, device=smpl_wrapper.device),
        )
        verts = out["vertices"][0].cpu().numpy().astype(np.float64)
        smpl_24 = out["native_joints"][0, :24, :].cpu().numpy().astype(np.float64)
        coco_17 = out["coco_joints"][0, :17, :].cpu().numpy().astype(np.float64)
        virtual_18 = optimizer.extract_smpl_18_joints(out)[0].cpu().numpy().astype(np.float64)

    return {
        "frame_key": frame_key,
        "gender": gender,
        "topology_state": topology_state,
        "verts": verts,
        "smpl_24": smpl_24,
        "coco_17": coco_17,
        "virtual_18": virtual_18,
        "real_18": real_18,
    }


# ==============================================================================
# PROIEZIONE ORTOGRAFICA ALLINEATA ALL'ATLETA (FRONTE + PROFILO SAGITTALE)
# ==============================================================================

def compute_athlete_basis(virtual_18, smpl_24, coco_17, use_world_axes=False):
    origin_xy = np.array([virtual_18[0, 0], virtual_18[0, 1], 0.0], dtype=np.float64)
    u_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    if use_world_axes:
        u_lr = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        u_fwd = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        return origin_xy, u_lr, u_fwd, u_up

    lr_sh = virtual_18[15] - virtual_18[12]  # LShoulder - RShoulder
    lr_hip = virtual_18[5] - virtual_18[1]   # LHip - RHip
    lr_raw = 0.65 * lr_sh + 0.35 * lr_hip
    lr_horiz = np.array([lr_raw[0], lr_raw[1], 0.0], dtype=np.float64)
    norm_lr = np.linalg.norm(lr_horiz)
    u_lr = lr_horiz / norm_lr if norm_lr >= 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)

    u_fwd = np.cross(u_lr, u_up)
    u_fwd = u_fwd / (np.linalg.norm(u_fwd) + 1e-8)

    foot_fwd = 0.5 * ((smpl_24[10] - smpl_24[7]) + (smpl_24[11] - smpl_24[8]))
    nose_fwd = coco_17[0] - smpl_24[15]
    fwd_hint = np.array([foot_fwd[0] + nose_fwd[0], foot_fwd[1] + nose_fwd[1], 0.0], dtype=np.float64)
    if np.dot(fwd_hint, u_fwd) < 0:
        u_fwd = -u_fwd

    return origin_xy, u_lr, u_fwd, u_up


def project_view(pts_3d, origin_xy, u_horiz, u_vert):
    rel = pts_3d - origin_xy[None, :]
    x = rel @ u_horiz
    y = rel @ u_vert
    return np.column_stack([x, y])


def compute_view_limits(verts_2d, extra_pts_list, pad=0.14):
    all_pts = [verts_2d] + [p[~np.isnan(p).any(axis=-1)] for p in extra_pts_list if len(p) > 0]
    stacked = np.vstack([p for p in all_pts if len(p) > 0])
    xmin, ymin = stacked.min(axis=0)
    xmax, ymax = stacked.max(axis=0)
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    span_x = (xmax - xmin) + 2 * pad
    span_y = (ymax - ymin) + 2 * pad
    return (cx - span_x / 2, cx + span_x / 2), (cy - span_y / 2, cy + span_y / 2)


# ==============================================================================
# UTILITY GRAFICHE (SILHOUETTE MESH, SCHELETRO, ANTI-SOVRAPPOSIZIONE ETICHETTE)
# ==============================================================================

def draw_mesh_silhouette(ax, verts_2d, color="#CBD5E1", alpha=0.28, s=1.6):
    pts = verts_2d[::2]
    ax.scatter(pts[:, 0], pts[:, 1], s=s, c=color, alpha=alpha, edgecolors="none", zorder=1, rasterized=True)


def draw_bones(ax, pts_2d, bones, color="#475569", lw=1.8, ls="-", alpha=0.85, zorder=3):
    for i, j in bones:
        if i >= len(pts_2d) or j >= len(pts_2d):
            continue
        p1, p2 = pts_2d[i], pts_2d[j]
        if np.isnan(p1).any() or np.isnan(p2).any():
            continue
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, linewidth=lw, linestyle=ls, alpha=alpha, zorder=zorder)


def _deoverlap_y(items, min_gap, ylim):
    if not items:
        return {}
    sorted_items = sorted(items, key=lambda d: d["y"])
    ys = [d["y"] for d in sorted_items]
    for k in range(1, len(ys)):
        if ys[k] - ys[k - 1] < min_gap:
            ys[k] = ys[k - 1] + min_gap
    shift = np.mean([d["y"] for d in sorted_items]) - np.mean(ys)
    ys = [y + shift for y in ys]

    y_lo = ylim[0] + 0.03 * (ylim[1] - ylim[0])
    y_hi = ylim[1] - 0.03 * (ylim[1] - ylim[0])
    if ys[0] < y_lo:
        ys = [y + (y_lo - ys[0]) for y in ys]
    if ys[-1] > y_hi:
        ys = [y - (ys[-1] - y_hi) for y in ys]
    for k in range(1, len(ys)):
        if ys[k] - ys[k - 1] < min_gap:
            ys[k] = ys[k - 1] + min_gap
    return {d["idx"]: y for d, y in zip(sorted_items, ys)}


def annotate_joints_clean(ax, pts_2d, names, cats, xlim, ylim, compact=False):
    x_span = xlim[1] - xlim[0]
    y_span = ylim[1] - ylim[0]

    left_items = []
    right_items = []
    midline_items = []

    for idx, (x, y) in enumerate(pts_2d):
        if np.isnan(x) or np.isnan(y):
            continue
        name = names[idx]
        low = name.lower()
        entry = {"idx": idx, "x": float(x), "y": float(y), "name": name}
        if low.startswith("r_") or (low.startswith("r") and len(low) > 1 and name[1].isupper()):
            left_items.append(entry)
        elif low.startswith("l_") or (low.startswith("l") and len(low) > 1 and name[1].isupper()):
            right_items.append(entry)
        else:
            midline_items.append(entry)

    for entry in sorted(midline_items, key=lambda d: d["y"]):
        if len(left_items) <= len(right_items):
            left_items.append(entry)
        else:
            right_items.append(entry)

    min_gap = y_span * (0.044 if compact else 0.050)
    left_y_map = _deoverlap_y(left_items, min_gap, ylim)
    right_y_map = _deoverlap_y(right_items, min_gap, ylim)

    x_left_col = xlim[0] + 0.03 * x_span
    x_right_col = xlim[1] - 0.03 * x_span
    fontsize = 7.3 if compact else 8.8

    for side, items, y_map in [("left", left_items, left_y_map), ("right", right_items, right_y_map)]:
        for d in items:
            idx = d["idx"]
            col = CAT_COLORS[cats[idx]]
            lbl = f"{idx:02d}" if compact else f"{idx:02d}:{d['name']}"
            tx = x_left_col if side == "left" else x_right_col
            ty = y_map[idx]
            ha = "left" if side == "left" else "right"

            ax.annotate(
                lbl,
                xy=(d["x"], d["y"]),
                xytext=(tx, ty),
                ha=ha,
                va="center",
                fontsize=fontsize,
                fontweight="bold" if cats[idx] != "unused" else "normal",
                color="#0F172A" if cats[idx] != "unused" else "#475569",
                bbox=dict(
                    boxstyle="round,pad=0.18",
                    facecolor="white",
                    edgecolor=col,
                    linewidth=0.9,
                    alpha=0.93,
                ),
                arrowprops=dict(
                    arrowstyle="-",
                    color=col,
                    linewidth=0.75,
                    alpha=0.65,
                    shrinkA=2,
                    shrinkB=3,
                ),
                zorder=10,
            )


def build_category_legend_handles():
    return [
        Line2D([0], [0], marker="o", color="w", label="Comuni fusi (SMPL + COCO)",
               markerfacecolor=CAT_COLORS["fused"], markeredgecolor="#0F172A", markersize=8.5),
        Line2D([0], [0], marker="o", color="w", label="Solo SMPL (assenti in COCO-17: piedi, mani, collo)",
               markerfacecolor=CAT_COLORS["smpl_only"], markeredgecolor="#0F172A", markersize=8.5),
        Line2D([0], [0], marker="o", color="w", label="Bacino 3D & Curvatura Vertebrale (Hips, Spine, Pelvis/Spine1-2)",
               markerfacecolor=CAT_COLORS["torso_geom"], markeredgecolor="#0F172A", markersize=8.5),
        Line2D([0], [0], marker="D", color="w", label="4 punti faccia COCO (occhi/orecchie -> 40% Head)",
               markerfacecolor=CAT_COLORS["coco_face"], markeredgecolor="#0F172A", markersize=7.8),
        Line2D([0], [0], marker="o", color="w", label="Giunti extra non usati nel mapping",
               markerfacecolor=CAT_COLORS["unused"], markeredgecolor="#475569", markersize=7.5),
    ]


def draw_single_topology_on_ax(ax, verts_2d, pts_2d, bones, names, cats, title, subtitle, xlim, ylim, compact=False):
    ax.set_facecolor("#FFFFFF")
    draw_mesh_silhouette(ax, verts_2d)
    draw_bones(ax, pts_2d, bones, color="#64748B", lw=1.7 if not compact else 1.4, alpha=0.85, zorder=3)

    for idx, (x, y) in enumerate(pts_2d):
        if np.isnan(x) or np.isnan(y):
            continue
        cat = cats[idx]
        col = CAT_COLORS[cat]
        marker = "D" if cat == "coco_face" else "o"
        size = (56 if not compact else 40) if cat != "unused" else (38 if not compact else 28)
        edge = "#0F172A" if cat != "unused" else "#475569"
        ax.scatter(x, y, s=size, c=col, marker=marker, edgecolors=edge, linewidths=0.85, zorder=6)

    annotate_joints_clean(ax, pts_2d, names, cats, xlim, ylim, compact=compact)

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", linewidth=0.5, color="#E2E8F0", alpha=0.8)
    ax.tick_params(labelsize=8, colors="#475569")
    ax.set_xlabel("Asse Destra -> Sinistra atleta (m)", fontsize=8.5, color="#334155")
    ax.set_ylabel("Quota Z World (m)", fontsize=8.5, color="#334155")
    ax.set_title(f"{title}\n{subtitle}", fontsize=10.4 if not compact else 9.1, fontweight="bold", color="#0F172A", pad=9)
    for spine in ax.spines.values():
        spine.set_edgecolor("#CBD5E1")
        spine.set_linewidth(1.0)


# ==============================================================================
# GENERAZIONE DEI 6 FILE PNG (4 SINGOLI + CONFRONTO 4 PANNELLI + SOVRAPPOSIZIONE)
# ==============================================================================

def generate_all_plots(data, scene_name, save_dir, use_world_axes=False, dpi=300):
    os.makedirs(save_dir, exist_ok=True)

    frame_key = data["frame_key"]
    gender_tag = str(data.get("gender", "male")).upper()
    verts = data["verts"]
    smpl_24 = data["smpl_24"]
    coco_17 = data["coco_17"]
    virtual_18 = data["virtual_18"]
    real_18 = data["real_18"]
    topo = data["topology_state"] or {}

    origin_xy, u_lr, u_fwd, u_up = compute_athlete_basis(
        virtual_18, smpl_24, coco_17, use_world_axes=use_world_axes
    )

    # Proiezioni Frontali (Destra->Sinistra vs Quota Z reale)
    verts_front = project_view(verts, origin_xy, u_lr, u_up)
    smpl24_front = project_view(smpl_24, origin_xy, u_lr, u_up)
    coco17_front = project_view(coco_17, origin_xy, u_lr, u_up)
    virt18_front = project_view(virtual_18, origin_xy, u_lr, u_up)
    real18_front = project_view(real_18, origin_xy, u_lr, u_up)

    # Proiezioni Laterali / Sagittali (Posteriore->Anteriore vs Quota Z reale)
    verts_side = project_view(verts, origin_xy, u_fwd, u_up)
    smpl24_side = project_view(smpl_24, origin_xy, u_fwd, u_up)
    coco17_side = project_view(coco_17, origin_xy, u_fwd, u_up)
    virt18_side = project_view(virtual_18, origin_xy, u_fwd, u_up)
    real18_side = project_view(real_18, origin_xy, u_fwd, u_up)

    xlim_f_raw, ylim_f = compute_view_limits(
        verts_front, [smpl24_front, coco17_front, virt18_front, real18_front], pad=0.14
    )
    span_x = xlim_f_raw[1] - xlim_f_raw[0]
    xlim_single = (xlim_f_raw[0] - 0.54 * span_x, xlim_f_raw[1] + 0.54 * span_x)
    xlim_comp = (xlim_f_raw[0] - 0.28 * span_x, xlim_f_raw[1] + 0.28 * span_x)

    valid_real = ~np.isnan(real_18).any(axis=-1)
    n_valid_real = int(valid_real.sum())
    frame_mpjpe_mm = (
        float(np.mean(np.linalg.norm(virtual_18[valid_real] - real_18[valid_real], axis=-1)) * 1000.0)
        if n_valid_real > 0 else float("nan")
    )

    specs = [
        (
            "01_topology_smpl_native_24.png",
            smpl24_front, SMPL_24_BONES, SMPL_24_NAMES, SMPL_24_CATS,
            f"1. SMPL_{gender_tag} Nativo (24 giunti)",
            "Perni interni (3 extra non mappati; Pelvis/Spine1-2 -> curvatura)"
        ),
        (
            "02_topology_coco_17.png",
            coco17_front, COCO_17_BONES, COCO_17_NAMES, COCO_17_CATS,
            "2. COCO-17 (17 giunti)",
            "Regrediti dai vertici (assenti piedi/mani/tronco)"
        ),
        (
            "03_topology_smpl_virtual_18.png",
            virt18_front, SANBAPOLIS_18_BONES, SANBAPOLIS_18_NAMES, SANBAPOLIS_18_CATS,
            f"3. 18 Giunti Virtuali estratti da SMPL_{gender_tag}",
            "Fusione SMPL + COCO con 6 parametri calibrati e curvatura"
        ),
        (
            "04_topology_sanbapolis_real_18.png",
            real18_front, SANBAPOLIS_18_BONES, SANBAPOLIS_18_NAMES, SANBAPOLIS_18_CATS,
            "4. 18 Giunti Reali Triangolati (Sanbapolis)",
            f"Target 3D reale ({n_valid_real}/18 validi | W-MPJPE: {frame_mpjpe_mm:.1f} mm)"
        ),
    ]

    saved_files = []

    # ------------------------------------------------------------------
    # A) 4 PNG SINGOLE
    # ------------------------------------------------------------------
    for filename, pts_2d, bones, names, cats, title, subtitle in specs:
        fig, ax = plt.subplots(figsize=(8.8, 10.2), facecolor="#FFFFFF")
        draw_single_topology_on_ax(
            ax, verts_front, pts_2d, bones, names, cats,
            title=title, subtitle=subtitle, xlim=xlim_single, ylim=ylim_f, compact=False
        )
        fig.suptitle(
            f"Topologia Scheletro — Scena {scene_name} (Frame {frame_key}, Fase 1)",
            fontsize=12.5, fontweight="bold", color="#0F172A", y=0.985
        )
        fig.legend(
            handles=build_category_legend_handles(),
            loc="lower center", ncol=2, frameon=True,
            facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.0,
            bbox_to_anchor=(0.5, 0.01)
        )
        fig.tight_layout(rect=[0.01, 0.088, 0.99, 0.955])
        out_path = os.path.join(save_dir, filename)
        fig.savefig(out_path, dpi=dpi, facecolor="#FFFFFF")
        plt.close(fig)
        saved_files.append(out_path)

    # ------------------------------------------------------------------
    # B) PNG COMPOSITA: 4 PANNELLI AFFIANCATI
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 4, figsize=(22.0, 8.9), facecolor="#FFFFFF")
    for ax, (_, pts_2d, bones, names, cats, title, subtitle) in zip(axes, specs):
        draw_single_topology_on_ax(
            ax, verts_front, pts_2d, bones, names, cats,
            title=title, subtitle=subtitle, xlim=xlim_comp, ylim=ylim_f, compact=True
        )
        if ax is not axes[0]:
            ax.set_ylabel("")

    fig.suptitle(
        f"Confronto delle 4 Topologie di Scheletro — Scena {scene_name} (Frame {frame_key}) | Corrispondenze e Differenze",
        fontsize=14.5, fontweight="bold", color="#0F172A", y=0.975
    )
    fig.legend(
        handles=build_category_legend_handles(),
        loc="lower center", ncol=3, frameon=True,
        facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.9,
        bbox_to_anchor=(0.5, 0.024)
    )
    fig.text(
        0.5, 0.004,
        "Nota: lo scheletro Qualisys MoCap non e incluso per mantenere il confronto coerente con la Fase 2 (Multi-Giocatore), priva di MoCap.",
        ha="center", va="bottom", fontsize=8.6, style="italic", color="#475569"
    )
    fig.tight_layout(rect=[0.01, 0.105, 0.99, 0.935])
    comp_path = os.path.join(save_dir, "05_comparison_4_topologies.png")
    fig.savefig(comp_path, dpi=dpi, facecolor="#FFFFFF")
    plt.close(fig)
    saved_files.append(comp_path)

    # ------------------------------------------------------------------
    # C) PNG SOVRAPPOSIZIONE COMPLETA (Fronte + Laterale + Zoom Busto)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(19.8, 8.9), facecolor="#FFFFFF")

    xlim_ov_f, ylim_ov_f = compute_view_limits(
        verts_front, [smpl24_front, coco17_front, virt18_front, real18_front], pad=0.14
    )
    xlim_ov_s, ylim_ov_s = compute_view_limits(
        verts_side, [smpl24_side, coco17_side, virt18_side, real18_side], pad=0.14
    )

    torso_pts_f = np.vstack([
        virt18_front[[0, 1, 5, 9, 10, 11, 12, 15]],
        real18_front[[0, 1, 5, 9, 10, 11, 12, 15]],
        smpl24_front[[0, 1, 2, 3, 6, 9, 12, 13, 14, 15, 16, 17]],
        coco17_front[[0, 1, 2, 3, 4, 5, 6, 11, 12]],
    ])
    torso_valid = torso_pts_f[~np.isnan(torso_pts_f).any(axis=-1)]
    tx_min, ty_min = torso_valid.min(axis=0)
    tx_max, ty_max = torso_valid.max(axis=0)
    zoom_xlim = (tx_min - 0.16, tx_max + 0.16)
    zoom_ylim = (ty_min - 0.13, ty_max + 0.13)

    def _draw_overlay_panel(ax, v_2d, s24_2d, c17_2d, v18_2d, r18_2d, xlim, ylim, title, xlabel, show_zoom_labels=False):
        ax.set_facecolor("#FFFFFF")
        draw_mesh_silhouette(ax, v_2d, color="#CBD5E1", alpha=0.30, s=2.2 if show_zoom_labels else 1.6)

        datasets = [
            ("smpl24", s24_2d, SMPL_24_BONES),
            ("coco17", c17_2d, COCO_17_BONES),
            ("virtual18", v18_2d, SANBAPOLIS_18_BONES),
            ("real18", r18_2d, SANBAPOLIS_18_BONES),
        ]
        for key, pts, bones in datasets:
            st = OVERLAY_STYLES[key]
            draw_bones(ax, pts, bones, color=st["color"], lw=st["lw"], ls=st["ls"], alpha=st["alpha"] * 0.78, zorder=st["zorder"])
            valid = ~np.isnan(pts).any(axis=-1)
            ax.scatter(
                pts[valid, 0], pts[valid, 1],
                s=st["size"] * (1.25 if show_zoom_labels else 1.0),
                c=st["color"], marker=st["marker"],
                edgecolors="#FFFFFF", linewidths=0.65,
                alpha=st["alpha"], zorder=st["zorder"] + 2
            )

        if show_zoom_labels:
            focus_joints = [0, 1, 5, 9, 10, 11, 12, 15]
            for j in focus_joints:
                p_v, p_r = v18_2d[j], r18_2d[j]
                if not np.isnan(p_v).any() and not np.isnan(p_r).any():
                    ax.plot([p_v[0], p_r[0]], [p_v[1], p_r[1]], color="#DC2626", lw=1.25, ls="-", alpha=0.88, zorder=11)

            key_annots = [
                (11, "Head",      ( 0.05,  0.03)),
                (10, "Neck",      ( 0.06,  0.02)),
                (12, "RShoulder", (-0.12,  0.04)),
                (15, "LShoulder", ( 0.05,  0.04)),
                (9,  "Spine",     ( 0.06,  0.00)),
                (0,  "Hips",      ( 0.06,  0.02)),
                (1,  "RHip",      (-0.11, -0.05)),
                (5,  "LHip",      ( 0.05, -0.05)),
            ]
            for j, lbl, (dx, dy) in key_annots:
                pv = v18_2d[j]
                if np.isnan(pv).any():
                    continue
                ax.annotate(
                    lbl,
                    xy=(pv[0], pv[1]),
                    xytext=(pv[0] + dx, pv[1] + dy),
                    fontsize=8.3, fontweight="bold", color="#0F172A",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#94A3B8", alpha=0.92),
                    arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.75),
                    zorder=12,
                )

        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle="--", linewidth=0.5, color="#E2E8F0", alpha=0.8)
        ax.tick_params(labelsize=8, colors="#475569")
        ax.set_xlabel(xlabel, fontsize=8.8, color="#334155")
        ax.set_ylabel("Quota Z World (m)", fontsize=8.8, color="#334155")
        ax.set_title(title, fontsize=10.6, fontweight="bold", color="#0F172A", pad=10)
        for spine in ax.spines.values():
            spine.set_edgecolor("#CBD5E1")

    _draw_overlay_panel(
        axes[0], verts_front, smpl24_front, coco17_front, virt18_front, real18_front,
        xlim_ov_f, ylim_ov_f,
        title="Vista Frontale (Tutti e 4 Sovrapposti)",
        xlabel="Asse Destra -> Sinistra atleta (m)",
        show_zoom_labels=False,
    )
    rect_x = [zoom_xlim[0], zoom_xlim[1], zoom_xlim[1], zoom_xlim[0], zoom_xlim[0]]
    rect_y = [zoom_ylim[0], zoom_ylim[0], zoom_ylim[1], zoom_ylim[1], zoom_ylim[0]]
    axes[0].plot(rect_x, rect_y, color="#2563EB", lw=1.1, ls="--", alpha=0.75, zorder=10)

    _draw_overlay_panel(
        axes[1], verts_side, smpl24_side, coco17_side, virt18_side, real18_side,
        xlim_ov_s, ylim_ov_s,
        title="Vista Laterale / Sagittale (Tutti e 4 Sovrapposti)",
        xlabel="Asse Posteriore -> Anteriore atleta (m)",
        show_zoom_labels=False,
    )
    axes[1].set_ylabel("")

    _draw_overlay_panel(
        axes[2], verts_front, smpl24_front, coco17_front, virt18_front, real18_front,
        zoom_xlim, zoom_ylim,
        title="Zoom su Tronco, Spalle e Bacino (Vista Frontale)",
        xlabel="Asse Destra -> Sinistra atleta (m)",
        show_zoom_labels=True,
    )
    axes[2].set_ylabel("")

    overlay_handles = [
        Line2D([0], [0], color=st["color"], lw=st["lw"], ls=st["ls"], marker=st["marker"],
               markersize=8, markerfacecolor=st["color"], markeredgecolor="#FFFFFF", label=st["label"])
        for st in OVERLAY_STYLES.values()
    ] + [
        Line2D([0], [0], color="#DC2626", lw=1.4, label="Residuo Virtuali 18 vs Reali 18 (Zoom)"),
        Patch(facecolor="#CBD5E1", alpha=0.5, label=f"Silhouette Mesh SMPL_{gender_tag} (6890 vertici)"),
    ]

    topo_banner = (
        f"6 parametri calibrati:  spine_alpha={topo.get('spine_alpha', float('nan')):.2f}  |  "
        f"hip_base={topo.get('pelvis_base_axial_offset', 0.0):+.3f}m  |  "
        f"hip_offset={topo.get('hip_axial_offset', float('nan')):+.3f}m  |  "
        f"hip_sag={topo.get('hips_sagittal_offset', 0.0):+.3f}m  |  "
        f"hip_scale={topo.get('hip_width_scale', float('nan')):.2f}  |  "
        f"sh_scale={topo.get('shoulder_width_scale', float('nan')):.2f}  |  "
        f"W-MPJPE (Frame {frame_key}) = {frame_mpjpe_mm:.1f} mm"
    )

    fig.suptitle(
        f"Sovrapposizione Spaziale dei 4 Scheletri sulla Mesh SMPL_{gender_tag} — Scena {scene_name} (Frame {frame_key})",
        fontsize=14.0, fontweight="bold", color="#0F172A", y=0.98
    )
    fig.text(
        0.5, 0.935, topo_banner,
        ha="center", va="top", fontsize=8.4, family="monospace", color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8FAFC", edgecolor="#CBD5E1")
    )
    fig.legend(
        handles=overlay_handles,
        loc="lower center", ncol=3, frameon=True,
        facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9.1,
        bbox_to_anchor=(0.5, 0.012)
    )
    fig.tight_layout(rect=[0.01, 0.09, 0.99, 0.90])
    overlay_path = os.path.join(save_dir, "06_overlay_all_4_front_side_zoom.png")
    fig.savefig(overlay_path, dpi=dpi, facecolor="#FFFFFF")
    plt.close(fig)
    saved_files.append(overlay_path)

    return saved_files


def main():
    args = parse_args()
    paths = resolve_project_paths(args)

    print("================================================================================")
    print(" GENERAZIONE VISUALIZZAZIONI TOPOLOGIE SCHELETRO (FASE 1)")
    print(f" Scena: {args.scene} | Frame: {args.frame}")
    print("================================================================================")

    data = load_phase1_frame_data(
        scene_name=args.scene,
        frame_req=args.frame,
        paths=paths,
    )

    saved_files = generate_all_plots(
        data=data,
        scene_name=args.scene,
        save_dir=paths["save_dir"],
        use_world_axes=args.world_axes,
        dpi=args.dpi,
    )

    print(f"\n[OK] Generate {len(saved_files)} immagini PNG in: {os.path.abspath(paths['save_dir'])}")
    for fp in saved_files:
        print(f"  - {os.path.basename(fp)}")


if __name__ == "__main__":
    main()