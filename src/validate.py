import os
import json
import pickle
import cv2
import numpy as np
import scipy.io as sio
import torch

from smpl_setup import SMPLWrapper
from camera_model import MultiViewGeometry
from triangulation import MultiViewTriangulator
from data_loader import DataLoaderStaticImages
from optimizer import SMPLOptimizer

QTM_TO_18_NAMES = [
    'Hips',           #  0: Hips
    'RightUpLeg',     #  1: RHip
    'RightLeg',       #  2: RKnee
    'RightFoot',      #  3: RAnkle
    'RightToeBase',   #  4: RFoot
    'LeftUpLeg',      #  5: LHip
    'LeftLeg',        #  6: LKnee
    'LeftFoot',       #  7: LAnkle
    'LeftToeBase',    #  8: LFoot
    'Spine1',         #  9: Spine (Segmento centrale della colonna coerente con _annotations.coco.json)
    'Neck',           # 10: Neck
    'Head',           # 11: Head
    'RightArm',       # 12: RShoulder
    'RightForeArm',   # 13: RElbow
    'RightHand',      # 14: RHand
    'LeftArm',        # 15: LShoulder
    'LeftForeArm',    # 16: LElbow
    'LeftHand'        # 17: LHand
]

JOINT_18_LABELS = [
    '00:Hips', '01:RHip', '02:RKnee', '03:RAnkle', '04:RFoot',
    '05:LHip', '06:LKnee', '07:LAnkle', '08:LFoot', '09:Spine',
    '10:Neck', '11:Head', '12:RShoulder', '13:RElbow', '14:RHand',
    '15:LShoulder', '16:LElbow', '17:LHand'
]


def load_camera_calib(calib_base_path, cam_id):
    calib_file = os.path.join(calib_base_path, cam_id, 'calib', 'camera_calib.json')
    with open(calib_file, 'r') as f:
        data = json.load(f)
    K = np.array(data['mtx'], dtype=np.float64)
    D = np.array(data['dist'], dtype=np.float64)
    rvec = np.array(data['rvecs'], dtype=np.float64).flatten()[:3].reshape(3, 1)
    tvec = np.array(data['tvecs'], dtype=np.float64).flatten()[:3].reshape(3, 1) / 1000.0
    R, _ = cv2.Rodrigues(rvec)
    cam_center_world = (-R.T @ tvec).flatten()
    return {'K': K, 'D': D, 'rvec': rvec, 'tvec': tvec, 'R': R, 'T': tvec, 'C_world': cam_center_world}


def project_smpl_mesh_on_image(img, vertices_3d, root_3d, faces, calib, color=(0, 220, 110), alpha=0.45):
    R, T = calib['R'], calib['T']
    verts_cam = (R @ vertices_3d.T + T).T
    if np.mean(verts_cam[:, 2]) <= 0.1:
        return img

    pts_2d, _ = cv2.projectPoints(vertices_3d.astype(np.float64), calib['rvec'], calib['tvec'], calib['K'], calib['D'])
    pts_2d = pts_2d.reshape(-1, 2)

    root_2d, _ = cv2.projectPoints(root_3d.reshape(1, 3).astype(np.float64), calib['rvec'], calib['tvec'], calib['K'], calib['D'])
    rx, ry = int(root_2d.flatten()[0]), int(root_2d.flatten()[1])

    face_depths = verts_cam[faces, 2].mean(axis=1)
    order = np.argsort(face_depths)[::-1]

    overlay = img.copy()
    h, w = img.shape[:2]

    polys = pts_2d[faces[order]].astype(np.int32)
    valid_polys = [
        p for p in polys
        if np.all((p[:, 0] >= -100) & (p[:, 0] < w + 100) & (p[:, 1] >= -100) & (p[:, 1] < h + 100))
    ]
    if valid_polys:
        cv2.fillPoly(overlay, valid_polys, color)
        cv2.polylines(overlay, valid_polys[::4], isClosed=True, color=(15, 95, 35), thickness=1, lineType=cv2.LINE_AA)

    blended = cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0)

    if 0 <= rx < w and 0 <= ry < h:
        cv2.circle(blended, (rx, ry), 7, (0, 0, 255), -1, lineType=cv2.LINE_AA)
        cv2.circle(blended, (rx, ry), 9, (255, 255, 255), 2, lineType=cv2.LINE_AA)

    return blended


def get_court_lines_3d(player_pos):
    lines = []
    for x in range(-14, 2, 1):
        lines.append((np.array([x, -6.0, 0.0]), np.array([x, 6.0, 0.0]), (65, 65, 65), 1))
    for y in range(-6, 7, 1):
        lines.append((np.array([-14.0, y, 0.0]), np.array([1.0, y, 0.0]), (65, 65, 65), 1))

    lines.append((np.array([0.0, 0.0, 0.0]), np.array([1.2, 0.0, 0.0]), (0, 0, 255), 3))
    lines.append((np.array([0.0, 0.0, 0.0]), np.array([0.0, 1.2, 0.0]), (0, 255, 0), 3))
    lines.append((np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.2]), (255, 120, 0), 3))

    px, py = player_pos[0], player_pos[1]
    x_ft = px - 0.15
    x_base = x_ft - 5.80
    y_left, y_right = py - 2.45, py + 2.45

    lines.append((np.array([x_base, y_left, 0.01]), np.array([x_ft, y_left, 0.01]), (255, 170, 0), 2))
    lines.append((np.array([x_base, y_right, 0.01]), np.array([x_ft, y_right, 0.01]), (255, 170, 0), 2))
    lines.append((np.array([x_base, y_left, 0.01]), np.array([x_base, y_right, 0.01]), (255, 170, 0), 2))
    lines.append((np.array([x_ft, y_left, 0.01]), np.array([x_ft, y_right, 0.01]), (0, 215, 255), 3))

    angles = np.linspace(-np.pi / 2, np.pi / 2, 24)
    for k in range(len(angles) - 1):
        a1, a2 = angles[k], angles[k + 1]
        p1 = np.array([x_ft + 1.80 * np.cos(a1), py + 1.80 * np.sin(a1), 0.01])
        p2 = np.array([x_ft + 1.80 * np.cos(a2), py + 1.80 * np.sin(a2), 0.01])
        lines.append((p1, p2, (0, 215, 255), 2))

    x_backboard = x_base + 1.20
    x_hoop = x_backboard + 0.38
    z_hoop = 3.05
    lines.append((np.array([x_base, py, 0.0]), np.array([x_base, py, 3.30]), (200, 100, 50), 2))
    lines.append((np.array([x_base, py, 3.10]), np.array([x_backboard, py, 3.10]), (200, 100, 50), 2))
    bb_y1, bb_y2 = py - 0.90, py + 0.90
    bb_z1, bb_z2 = 2.90, 3.95
    lines.append((np.array([x_backboard, bb_y1, bb_z1]), np.array([x_backboard, bb_y2, bb_z1]), (240, 240, 240), 2))
    lines.append((np.array([x_backboard, bb_y1, bb_z2]), np.array([x_backboard, bb_y2, bb_z2]), (240, 240, 240), 2))
    lines.append((np.array([x_backboard, bb_y1, bb_z1]), np.array([x_backboard, bb_y1, bb_z2]), (240, 240, 240), 2))
    lines.append((np.array([x_backboard, bb_y2, bb_z1]), np.array([x_backboard, bb_y2, bb_z2]), (240, 240, 240), 2))

    ring_angles = np.linspace(0, 2 * np.pi, 20)
    for k in range(len(ring_angles) - 1):
        ra1, ra2 = ring_angles[k], ring_angles[k + 1]
        rp1 = np.array([x_hoop + 0.225 * np.cos(ra1), py + 0.225 * np.sin(ra1), z_hoop])
        rp2 = np.array([x_hoop + 0.225 * np.cos(ra2), py + 0.225 * np.sin(ra2), z_hoop])
        lines.append((rp1, rp2, (0, 90, 255), 3))

    return lines


def make_virtual_camera(eye, target, up=np.array([0.0, 0.0, 1.0]), w=640, h=560, fov_deg=42.0):
    z_axis = target - eye
    z_axis = z_axis / (np.linalg.norm(z_axis) + 1e-8)
    x_axis = np.cross(z_axis, up)
    x_axis = x_axis / (np.linalg.norm(x_axis) + 1e-8)
    y_axis = np.cross(z_axis, x_axis)

    R = np.vstack([x_axis, y_axis, z_axis])
    tvec = -R @ eye.reshape(3, 1)
    rvec, _ = cv2.Rodrigues(R)
    f = (w / 2.0) / np.tan(np.deg2rad(fov_deg / 2.0))
    K = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]], dtype=np.float64)
    return {'R': R, 'tvec': tvec, 'rvec': rvec, 'K': K, 'D': np.zeros(5), 'w': w, 'h': h}


def project_3d_pts(pts_3d, vcam):
    pts_3d = np.atleast_2d(pts_3d).astype(np.float64)
    pts_cam = (vcam['R'] @ pts_3d.T + vcam['tvec']).T
    valid = pts_cam[:, 2] > 0.1
    pts_2d, _ = cv2.projectPoints(pts_3d, vcam['rvec'], vcam['tvec'], vcam['K'], vcam['D'])
    return pts_2d.reshape(-1, 2), valid, pts_cam[:, 2]


def render_shaded_avatar_on_panel(panel, verts, faces, vcam):
    """
    Rendering 3D con shading direzionale + reticolo wireframe sottile (come in out2/Blender)
    per separare visivamente le braccia dal torace ed evidenziare il fisico snello.
    """
    shadow_verts = verts.copy()
    shadow_verts[:, 2] = 0.005
    s2d, val_s, _ = project_3d_pts(shadow_verts, vcam)
    if val_s.all():
        s_polys = s2d[faces[::4]].astype(np.int32)
        cv2.fillPoly(panel, s_polys, (16, 16, 16))

    verts_cam = (vcam['R'] @ verts.T + vcam['tvec']).T
    v2d, val_v, _ = project_3d_pts(verts, vcam)
    if not val_v.all():
        return

    v0 = verts_cam[faces[:, 0]]
    v1 = verts_cam[faces[:, 1]]
    v2 = verts_cam[faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    normals = normals / (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8)

    view_dirs = v0 / (np.linalg.norm(v0, axis=1, keepdims=True) + 1e-8)
    dot_view = np.sum(normals * view_dirs, axis=1)
    front_mask = dot_view < -0.02
    vis_faces = faces[front_mask]
    vis_normals = normals[front_mask]
    vis_view_cos = np.clip(-dot_view[front_mask], 0.0, 1.0)

    depths = verts_cam[vis_faces, 2].mean(axis=1)
    order = np.argsort(depths)[::-1]
    vis_faces = vis_faces[order]
    vis_normals = vis_normals[order]
    vis_view_cos = vis_view_cos[order]

    light_dir = np.array([0.25, -0.45, -0.86])
    light_dir = light_dir / np.linalg.norm(light_dir)
    lambert = np.clip(vis_normals @ light_dir, 0.0, 1.0)

    intensity = np.clip(0.15 + 0.50 * lambert + 0.35 * (vis_view_cos ** 1.1), 0.15, 1.0)

    polys = np.round(v2d[vis_faces]).astype(np.int32)
    for poly, inten in zip(polys, intensity):
        col = (int(105 * inten), int(215 * inten), int(95 * inten))
        cv2.fillPoly(panel, [poly], col)

    # Wireframe sottile che definisce i contorni tra braccia, fianchi e busto
    cv2.polylines(panel, polys[::5], isClosed=True, color=(35, 80, 35), thickness=1, lineType=cv2.LINE_AA)


def render_3d_world_scene_cv2(verts, faces, root_traj, idx, f_key, court_lines, calibs):
    canvas = np.full((640, 1280, 3), 24, dtype=np.uint8)
    pelvis = root_traj[idx]
    p0 = root_traj[0]
    ground_p0 = np.array([p0[0], p0[1], 0.0])

    vcam_global = make_virtual_camera(
        eye=np.array([-18.5, -14.5, 9.8]),
        target=np.array([-6.5, -0.5, 0.8]),
        w=640, h=560, fov_deg=55.0
    )

    # Angolazione a 3/4 laterale-frontale con focale teleobiettivo (fov=36°) per figura intera snella
    vcam_zoom = make_virtual_camera(
        eye=ground_p0 + np.array([-2.2, -3.8, 1.25]),
        target=ground_p0 + np.array([-0.05, 0.0, 0.92]),
        w=640, h=560, fov_deg=36.0
    )

    for panel_idx, vcam in enumerate([vcam_global, vcam_zoom]):
        panel = canvas[80:640, panel_idx * 640:(panel_idx + 1) * 640]

        for p1, p2, col, thick in court_lines:
            pts, val, _ = project_3d_pts(np.vstack([p1, p2]), vcam)
            if val.all():
                cv2.line(panel, tuple(pts[0].astype(int)), tuple(pts[1].astype(int)), col, thick, cv2.LINE_AA)

        if panel_idx == 0:
            orig_2d, val_o, _ = project_3d_pts([[0, 0, 0]], vcam)
            if val_o[0]:
                cv2.putText(panel, "World (0,0,0)", tuple(orig_2d[0].astype(int) + [6, -6]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (210, 210, 255), 1, cv2.LINE_AA)
            for cam_id, c_info in calibs.items():
                cw = c_info['C_world']
                c2d, val_c, _ = project_3d_pts([cw, [cw[0], cw[1], 0.0]], vcam)
                if val_c.all():
                    p_top, p_bot = tuple(c2d[0].astype(int)), tuple(c2d[1].astype(int))
                    cv2.line(panel, p_bot, p_top, (0, 130, 230), 1, cv2.LINE_AA)
                    cv2.circle(panel, p_top, 5, (0, 165, 255), -1, cv2.LINE_AA)
                    cv2.putText(panel, cam_id, (p_top[0] + 6, max(18, p_top[1] - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 210, 255), 1, cv2.LINE_AA)

        render_shaded_avatar_on_panel(panel, verts, faces, vcam)

        traj_2d, val_t, _ = project_3d_pts(root_traj[:idx + 1], vcam)
        if val_t.all() and len(traj_2d) > 1:
            cv2.polylines(panel, [traj_2d.astype(np.int32)], False, (0, 255, 255), 2, cv2.LINE_AA)
        if val_t[-1]:
            rp = tuple(traj_2d[-1].astype(int))
            cv2.circle(panel, rp, 6, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.circle(panel, rp, 8, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.rectangle(canvas, (0, 0), (1280, 80), (15, 15, 15), -1)
    cv2.line(canvas, (0, 80), (1280, 80), (90, 90, 90), 1)
    cv2.line(canvas, (640, 0), (640, 640), (110, 110, 110), 2)

    cv2.putText(canvas, f"VISTA CAMPO WORLD 3D (Frame {f_key})", (20, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"Root Pelvis World: X={pelvis[0]:.2f}m, Y={pelvis[1]:.2f}m, Z={pelvis[2]:.3f}m", (20, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.56, (100, 255, 120), 1, cv2.LINE_AA)

    dz_cm = (pelvis[2] - root_traj[0, 2]) * 100.0
    tot_cm = (root_traj[:, 2].max() - root_traj[:, 2].min()) * 100.0
    cv2.putText(canvas, f"FIGURA INTERA 3D & MOVIMENTO ROOT JOINT", (660, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"Escursione Verticale Root (Delta Z): {dz_cm:+.1f} cm (Range: {tot_cm:.1f} cm)", (660, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.54, (80, 200, 255), 1, cv2.LINE_AA)

    return canvas


def compute_procrustes(pred, gt):
    mu_p = pred.mean(axis=0, keepdims=True)
    mu_g = gt.mean(axis=0, keepdims=True)
    X, Y = pred - mu_p, gt - mu_g
    nX, nY = np.linalg.norm(X) + 1e-8, np.linalg.norm(Y) + 1e-8
    U, s, Vt = np.linalg.svd((X / nX).T @ (Y / nY))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        s[-1] *= -1
        R = U @ Vt
    return (np.sum(s) * nY / nX) * (X @ R) + mu_g


def extract_and_align_qualisys_gt(mat_path, smpl_18_seq, approx_start_sec=4.0, approx_end_sec=8.0):
    if not os.path.exists(mat_path):
        return None

    mat = sio.loadmat(mat_path, struct_as_record=False, squeeze_me=True)
    root_key = [k for k in mat.keys() if not k.startswith('__')][0]
    qtm = mat[root_key]
    fps = float(getattr(qtm, 'FrameRate', 100.0))

    skels = qtm.Skeletons.flat[0] if isinstance(qtm.Skeletons, np.ndarray) else qtm.Skeletons
    labels = [str(lbl) for lbl in np.atleast_1d(getattr(skels, 'SegmentLabels', []))]
    pos_data = np.array(getattr(skels, 'PositionData', []), dtype=np.float64)

    if pos_data.shape[0] == 3 and pos_data.shape[1] == len(labels):
        pos_data = np.transpose(pos_data, (2, 1, 0))

    if np.nanmax(np.abs(pos_data)) > 100.0:
        pos_data = pos_data / 1000.0

    qtm_idx = [labels.index(name) for name in QTM_TO_18_NAMES]
    qtm_18_all = pos_data[:, qtm_idx, :]

    n_target = len(smpl_18_seq)
    duration_frames = int(round((approx_end_sec - approx_start_sec) * fps))
    best_err = float('inf')
    best_slice = None

    search_start = max(0, int((approx_start_sec - 1.5) * fps))
    search_end = min(len(qtm_18_all) - duration_frames - 1, int((approx_start_sec + 1.5) * fps))

    for s_idx in range(search_start, search_end, 2):
        sample_idx = np.linspace(s_idx, s_idx + duration_frames, n_target).round().astype(int)
        cand = qtm_18_all[sample_idx]
        if np.isnan(cand).any():
            continue
        c_rel = cand - cand.mean(axis=1, keepdims=True)
        s_rel = smpl_18_seq - smpl_18_seq.mean(axis=1, keepdims=True)
        err = np.mean(np.linalg.norm(c_rel - s_rel, axis=-1))
        if err < best_err:
            best_err = err
            best_slice = cand

    if best_slice is not None:
        P_all = best_slice.reshape(-1, 3)
        Q_all = smpl_18_seq.reshape(-1, 3)
        valid = ~np.isnan(P_all).any(axis=-1) & ~np.isnan(Q_all).any(axis=-1)
        mu_P = P_all[valid].mean(axis=0, keepdims=True)
        mu_Q = Q_all[valid].mean(axis=0, keepdims=True)
        U, _, Vt = np.linalg.svd((P_all[valid] - mu_P).T @ (Q_all[valid] - mu_Q))
        R_rigid = U @ Vt
        if np.linalg.det(R_rigid) < 0:
            Vt[-1, :] *= -1
            R_rigid = U @ Vt
        best_slice = (best_slice - mu_P) @ R_rigid + mu_Q
        joint_rig_offset = np.nanmean(smpl_18_seq - best_slice, axis=0, keepdims=True)
        best_slice = best_slice + joint_rig_offset

    return best_slice


def evaluate_sequence_metrics(smpl_seq, ref_seq):
    w_mpjpe, ra_mpjpe, pa_mpjpe, mse_m2 = [], [], [], []
    per_joint_errs = [[] for _ in range(smpl_seq.shape[1])]

    for t in range(len(smpl_seq)):
        p, g = smpl_seq[t], ref_seq[t]
        valid = ~np.isnan(p).any(axis=-1) & ~np.isnan(g).any(axis=-1)
        if valid.sum() < 4:
            continue
        pv, gv = p[valid], g[valid]

        dists_mm = np.linalg.norm(p - g, axis=-1) * 1000.0
        for j_idx in range(len(dists_mm)):
            if valid[j_idx]:
                per_joint_errs[j_idx].append(dists_mm[j_idx])

        w_mpjpe.append(np.mean(np.linalg.norm(pv - gv, axis=-1)) * 1000.0)
        mse_m2.append(np.mean((pv - gv) ** 2))

        p_root = pv - pv.mean(axis=0, keepdims=True)
        g_root = gv - gv.mean(axis=0, keepdims=True)
        ra_mpjpe.append(np.mean(np.linalg.norm(p_root - g_root, axis=-1)) * 1000.0)

        p_pa = compute_procrustes(pv, gv)
        pa_mpjpe.append(np.mean(np.linalg.norm(p_pa - gv, axis=-1)) * 1000.0)

    return {
        'W_MPJPE_mm': float(np.mean(w_mpjpe)),
        'W_MPJPE_std_mm': float(np.std(w_mpjpe)),
        'RA_MPJPE_mm': float(np.mean(ra_mpjpe)),
        'PA_MPJPE_mm': float(np.mean(pa_mpjpe)),
        'MSE_m2': float(np.mean(mse_m2)),
        'MSE_mm2': float(np.mean(mse_m2) * 1e6),
        'per_joint_mm': [float(np.mean(je)) if len(je) > 0 else np.nan for je in per_joint_errs]
    }


def export_court_obj_for_blender(filepath, calibs, player_pos):
    verts, faces = [], []

    def add_strip(p1, p2, width=0.04, height=0.01):
        base = len(verts) + 1
        d = p2 - p1
        length = np.linalg.norm(d)
        if length < 1e-4:
            return
        nx, ny = (-d[1]/length*(width/2), d[0]/length*(width/2)) if np.linalg.norm(d[:2])>1e-4 else (width/2, 0.0)
        for pt in [p1, p2]:
            verts.append((pt[0]-nx, pt[1]-ny, pt[2]))
            verts.append((pt[0]+nx, pt[1]+ny, pt[2]))
            verts.append((pt[0]+nx, pt[1]+ny, pt[2]+height))
            verts.append((pt[0]-nx, pt[1]-ny, pt[2]+height))
        faces.extend([
            (base, base+1, base+5), (base, base+5, base+4),
            (base+3, base+2, base+6), (base+3, base+6, base+7)
        ])

    for p1, p2, col, _ in get_court_lines_3d(player_pos):
        add_strip(p1, p2, width=0.05 if col!=(65,65,65) else 0.015, height=0.008)

    for cam_id, c_info in calibs.items():
        cw = c_info['C_world']
        add_strip(np.array([cw[0], cw[1], 0.0]), cw, width=0.08, height=0.08)

    with open(filepath, 'w') as f:
        f.write("# Campo da Basket e Telecamere in coordinate World\n")
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for fc in faces:
            f.write(f"f {fc[0]} {fc[1]} {fc[2]}\n")


def main():
    SCENE_NAME = 'mocap_1.coco'
    VISUAL_DIR = '../data/visual'
    CALIB_DIR = '../data/calibration'
    MAT_PATH = '../data/mocap/Nick_2.mat'
    OUTPUT_DIR = '../output'
    SCENE_OUT_DIR = os.path.join(OUTPUT_DIR, SCENE_NAME)
    GEOMETRY_PATH = os.path.join(OUTPUT_DIR, 'multiview_geometry.npz')
    PKL_PATH = os.path.join(SCENE_OUT_DIR, 'smpl_params.pkl')
    CAMERAS = ['out2', 'out5', 'out8', 'out13']

    with open(PKL_PATH, 'rb') as f:
        scene_params = pickle.load(f)

    multiview_system = MultiViewGeometry(base_path=CALIB_DIR, camera_folders=CAMERAS)
    triangulator = MultiViewTriangulator(GEOMETRY_PATH)
    loader = DataLoaderStaticImages(scene_name=SCENE_NAME, visual_dir=VISUAL_DIR)
    smpl_wrapper = SMPLWrapper(model_folder='../models', model_type='smpl', gender='male')
    optimizer = SMPLOptimizer(smpl_wrapper)
    faces = smpl_wrapper.smpl.faces
    calibs = {cam: load_camera_calib(CALIB_DIR, cam) for cam in CAMERAS}

    frames_data = {}
    for cam_id_str in CAMERAS:
        cam_id_int = int(cam_id_str.replace('out', ''))
        for item in loader.align_and_extract_static(camera_id=cam_id_int, load_images=False):
            f_num = item['file_name'].split('_')[2]
            frames_data.setdefault(f_num, {})[cam_id_str] = np.array(
                [[x if x is not None else np.nan, y if y is not None else np.nan, v] for x, y, v in item['keypoints']],
                dtype=np.float32
            )

    sorted_frames = sorted(scene_params.keys())

    # Sincronizza i parametri topologici (spine_alpha, triangolo pelvico) sulla sequenza 3D filtrata
    raw_dlt_seq = [
        triangulator.triangulate_skeleton(multiview_system.undistort_multiview_keypoints(frames_data[fk]), min_cameras=2)
        for fk in sorted_frames
    ]
    filtered_dlt_seq = triangulator.filter_skeleton_sequence(raw_dlt_seq)
    optimizer.calibrate_shape_from_sequence(filtered_dlt_seq)

    vertices_seq = {}
    root_traj = []
    smpl_18_seq = []
    gt_dlt_18_seq = []
    reproj_errors_px = []

    with torch.no_grad():
        for idx, f_key in enumerate(sorted_frames):
            p = scene_params[f_key]
            out = smpl_wrapper.forward(
                shape_beta=torch.tensor(p['betas'], device=smpl_wrapper.device),
                pose_theta=torch.tensor(p['body_pose'], device=smpl_wrapper.device),
                global_orient=torch.tensor(p['global_orient'], device=smpl_wrapper.device),
                transl=torch.tensor(p['transl'], device=smpl_wrapper.device)
            )
            verts = out['vertices'].squeeze(0).cpu().numpy()
            vertices_seq[f_key] = verts

            undist_2d = multiview_system.undistort_multiview_keypoints(frames_data[f_key])
            dlt_3d = filtered_dlt_seq[idx]
            dlt_tensor = torch.tensor(dlt_3d, dtype=torch.float32, device=smpl_wrapper.device).unsqueeze(0)

            aligned_dlt, aligned_smpl = optimizer._align_joints(dlt_tensor, out)
            smpl_18 = aligned_smpl[0].cpu().numpy()
            dlt_18 = aligned_dlt[0].cpu().numpy()

            root_traj.append(smpl_18[0])
            smpl_18_seq.append(smpl_18)
            gt_dlt_18_seq.append(dlt_18)

            for cam_id in CAMERAS:
                if cam_id in undist_2d and cam_id in triangulator.P_matrices:
                    P = triangulator.P_matrices[cam_id]
                    gt_2d_18 = undist_2d[cam_id][:18, :2]

                    smpl_h = np.hstack([smpl_18, np.ones((18, 1))])
                    proj = (P @ smpl_h.T).T
                    proj_2d = proj[:, :2] / (proj[:, 2:3] + 1e-8)
                    val_2d = ~np.isnan(gt_2d_18).any(axis=-1)
                    if val_2d.any():
                        reproj_errors_px.extend(np.linalg.norm(proj_2d[val_2d] - gt_2d_18[val_2d], axis=-1).tolist())

    root_traj = np.array(root_traj)
    smpl_18_seq = np.array(smpl_18_seq)
    gt_dlt_18_seq = np.array(gt_dlt_18_seq)

    metrics_dlt = evaluate_sequence_metrics(smpl_18_seq, gt_dlt_18_seq)
    qtm_gt_seq = extract_and_align_qualisys_gt(MAT_PATH, smpl_18_seq)
    metrics_qtm = evaluate_sequence_metrics(smpl_18_seq, qtm_gt_seq) if qtm_gt_seq is not None else None

    per_joint_str = " | ".join([f"{lbl}: {val:.1f}mm" for lbl, val in zip(JOINT_18_LABELS, metrics_dlt['per_joint_mm'])])

    report_lines = [
        "======================================================================",
        f" REPORT DI VALIDAZIONE QUANTITATIVA E GLOBALE - SCENA: {SCENE_NAME}",
        "======================================================================",
        f" 1. POSIZIONE GLOBALE ROOT JOINT (0: Hips / Pelvis) NEL WORLD:",
        f"    - Coordinate Iniziali (Frame 0001): X={root_traj[0,0]:.3f} m, Y={root_traj[0,1]:.3f} m, Z={root_traj[0,2]:.3f} m",
        f"    - Quota Z durante il tiro: min={root_traj[:,2].min():.3f} m, max={root_traj[:,2].max():.3f} m (Escursione Delta Z = {(root_traj[:,2].max()-root_traj[:,2].min())*100:.1f} cm)",
        "",
        f" 2. METRICHE 3D vs GROUND TRUTH TRIANGOLATO (18 Giunti Anatomici):",
        f"    - W-MPJPE (World MPJPE, include Root) : {metrics_dlt['W_MPJPE_mm']:.2f} mm (± {metrics_dlt['W_MPJPE_std_mm']:.2f} mm)",
        f"    - RA-MPJPE (Root-Aligned MPJPE)       : {metrics_dlt['RA_MPJPE_mm']:.2f} mm",
        f"    - PA-MPJPE (Procrustes-Aligned MPJPE) : {metrics_dlt['PA_MPJPE_mm']:.2f} mm",
        f"    - MSE 3D (Mean Squared Error)         : {metrics_dlt['MSE_m2']:.6f} m^2 ({metrics_dlt['MSE_mm2']:.1f} mm^2)",
        f"    - Dettaglio per giunto (W-MPJPE)      : {per_joint_str}",
    ]

    if metrics_qtm is not None:
        report_lines.extend([
            "",
            f" 3. METRICHE 3D vs QUALISYS MOCAP 3D (Nick_2.mat - 18 Segmenti Scheletrici):",
            f"    - W-MPJPE (World Allineato vs QTM)    : {metrics_qtm['W_MPJPE_mm']:.2f} mm",
            f"    - RA-MPJPE (Root-Aligned vs QTM)      : {metrics_qtm['RA_MPJPE_mm']:.2f} mm",
            f"    - PA-MPJPE (Procrustes-Aligned vs QTM): {metrics_qtm['PA_MPJPE_mm']:.2f} mm",
            f"    - MSE 3D (vs Qualisys Nick_2.mat)     : {metrics_qtm['MSE_m2']:.6f} m^2 ({metrics_qtm['MSE_mm2']:.1f} mm^2)",
        ])

    report_lines.extend([
        "",
        f" 4. METRICHE 2D (Riproiezione sulle 4 Telecamere vs 18 Keypoints 2D GT):",
        f"    - 2D MPJPE (Reprojection Error medio) : {np.mean(reproj_errors_px):.2f} pixel",
        f"    - 2D MSE (Mean Squared Error 2D)      : {np.mean(np.square(reproj_errors_px)):.2f} pixel^2",
        "======================================================================"
    ])

    report_text = "\n".join(report_lines)
    print("\n" + report_text)
    with open(os.path.join(SCENE_OUT_DIR, 'metrics_report.txt'), 'w') as f:
        f.write(report_text + "\n")

    court_obj_path = os.path.join(SCENE_OUT_DIR, 'court_reference_world.obj')
    export_court_obj_for_blender(court_obj_path, calibs, root_traj[0])

    train_dir = os.path.join(VISUAL_DIR, SCENE_NAME, 'train')
    all_files = os.listdir(train_dir)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    quad_path = os.path.join(SCENE_OUT_DIR, 'smpl_projection_4cams.mp4')
    out2_path = os.path.join(SCENE_OUT_DIR, 'smpl_projection_out2.mp4')
    out8_path = os.path.join(SCENE_OUT_DIR, 'smpl_projection_out8.mp4')

    w_quad = cv2.VideoWriter(quad_path, fourcc, 12.0, (1920, 1080))
    w_out2 = cv2.VideoWriter(out2_path, fourcc, 12.0, (1920, 1080))
    w_out8 = cv2.VideoWriter(out8_path, fourcc, 12.0, (1920, 1080))

    print("[PUNTO 1] Generazione video con proiezione SMPL sulle telecamere...")
    for idx, f_key in enumerate(sorted_frames):
        verts = vertices_seq[f_key]
        pelvis = root_traj[idx]
        panels = []

        for cam in CAMERAS:
            prefix = f"{cam}_frame_{f_key}"
            matched = [fn for fn in all_files if fn.startswith(prefix) and fn.endswith('.jpg')]
            if matched:
                img = cv2.imread(os.path.join(train_dir, matched[0]))
                img_over = project_smpl_mesh_on_image(img, verts, pelvis, faces, calibs[cam])
            else:
                img_over = np.zeros((1080, 1920, 3), dtype=np.uint8)

            panel_small = cv2.resize(img_over, (960, 540))
            cv2.rectangle(panel_small, (15, 55), (680, 95), (15, 15, 15), -1)
            cv2.putText(
                panel_small,
                f"{cam} | Frame {f_key} | Root: ({pelvis[0]:.2f}m, {pelvis[1]:.2f}m, {pelvis[2]:.2f}m)",
                (25, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA
            )
            panels.append(panel_small)

            label = f"{cam} | Frame {f_key} | World Root Pelvis: ({pelvis[0]:.2f}m, {pelvis[1]:.2f}m, {pelvis[2]:.2f}m)"
            cv2.rectangle(img_over, (25, 85), (1220, 140), (15, 15, 15), -1)
            cv2.putText(img_over, label, (40, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2, cv2.LINE_AA)

            if cam == 'out2':
                w_out2.write(cv2.resize(img_over, (1920, 1080)))
            elif cam == 'out8':
                w_out8.write(cv2.resize(img_over, (1920, 1080)))

        quad_img = np.vstack([np.hstack([panels[0], panels[1]]), np.hstack([panels[2], panels[3]])])
        w_quad.write(quad_img)

    w_quad.release()
    w_out2.release()
    w_out8.release()

    court_video_path = os.path.join(SCENE_OUT_DIR, 'smpl_3d_world_court.mp4')
    w_3d = cv2.VideoWriter(court_video_path, fourcc, 12.0, (1280, 640))
    court_lines = get_court_lines_3d(root_traj[0])

    print("[PUNTO 2] Generazione video 3D con figura intera snella e campo completo...")
    for idx, f_key in enumerate(sorted_frames):
        verts = vertices_seq[f_key]
        frame_3d = render_3d_world_scene_cv2(verts, faces, root_traj, idx, f_key, court_lines, calibs)
        w_3d.write(frame_3d)

    w_3d.release()
    print(f"[OK] Tutti i video e il report sono stati aggiornati in {SCENE_OUT_DIR}!")


if __name__ == '__main__':
    main()