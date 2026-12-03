import argparse
import os
import pickle

import numpy as np
import scipy.io as sio
import torch

from camera_model import MultiViewGeometry
from data_loader import CANONICAL_18_JOINTS, DataLoaderStaticImages
from optimizer import SMPLOptimizer
from smpl_setup import SMPLWrapper
from visualization import generate_validation_videos

# ==============================================================================
# CONFIGURAZIONE INTERNA (FASE 1 - SINGLE-PLAYER)
# ==============================================================================
DEFAULT_SCENES = [
    'mocap_1.coco',
    'mocap_2.coco',
    'mocap_3.coco',
    'mocap_4.coco',
    'mocap_6.coco',
    'mocap_7.coco',
    'mocap_8.coco',
]
DEFAULT_CAMERAS = ['out2', 'out5', 'out8', 'out13']
DEFAULT_MAT_PATH = '../data/mocap/Nick_2.mat'
QUALISYS_SCENE = 'mocap_1.coco'
SINGLE_VIEW_EXPORTS = ('out2', 'out8')
VIDEO_FPS = 12.0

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

JOINT_18_LABELS = [f"{i:02d}:{name}" for i, name in enumerate(CANONICAL_18_JOINTS)]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Validazione quantitativa e generazione video Fase 1 (Single-Player)."
    )
    parser.add_argument("--scenes", nargs="+", default=DEFAULT_SCENES, help="Lista delle scene da validare.")
    parser.add_argument("--visual-dir", default="../data/visual", help="Percorso cartella visual.")
    parser.add_argument("--calib-dir", default="../data/calibration", help="Percorso cartella calibration.")
    parser.add_argument("--output-dir", default="../output", help="Percorso cartella di output.")
    parser.add_argument("--model-folder", default="../models", help="Percorso cartella modelli SMPL.")
    parser.add_argument("--cameras", nargs="+", default=DEFAULT_CAMERAS, help="Lista telecamere da utilizzare.")
    parser.add_argument("--mat-path", default=DEFAULT_MAT_PATH, help="Percorso file Qualisys MoCap (.mat) opzionale.")
    return parser.parse_args()


def compute_procrustes(pred, gt):
    """Allineamento di similarità (traslazione, rotazione ortogonale e scala) di `pred` su `gt`."""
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


def evaluate_sequence_metrics(smpl_seq, ref_seq):
    """
    Calcola le metriche 3D frame-per-frame tra `smpl_seq` e `ref_seq` (N_frames, 18, 3):
    - W-MPJPE : errore medio euclideo in coordinate World (include posizione globale);
    - RA-MPJPE: errore medio dopo centratura sul baricentro dei giunti validi del frame;
    - PA-MPJPE: errore medio dopo allineamento Procrustes (rotazione, traslazione e scala);
    - MSE 3D  : errore quadratico medio per coordinata (m^2 e mm^2).
    """
    num_joints = smpl_seq.shape[1] if len(smpl_seq) > 0 else 18
    w_mpjpe, ra_mpjpe, pa_mpjpe, mse_m2 = [], [], [], []
    per_joint_errs = [[] for _ in range(num_joints)]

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
        'n_valid_frames': len(w_mpjpe),
        'W_MPJPE_mm': float(np.mean(w_mpjpe)) if w_mpjpe else float('nan'),
        'W_MPJPE_std_mm': float(np.std(w_mpjpe)) if w_mpjpe else float('nan'),
        'RA_MPJPE_mm': float(np.mean(ra_mpjpe)) if ra_mpjpe else float('nan'),
        'PA_MPJPE_mm': float(np.mean(pa_mpjpe)) if pa_mpjpe else float('nan'),
        'MSE_m2': float(np.mean(mse_m2)) if mse_m2 else float('nan'),
        'MSE_mm2': float(np.mean(mse_m2) * 1e6) if mse_m2 else float('nan'),
        'per_joint_mm': [float(np.mean(je)) if len(je) > 0 else np.nan for je in per_joint_errs]
    }


def extract_and_align_qualisys_gt(mat_path, smpl_18_seq, approx_start_sec=4.0, approx_end_sec=8.0):
    """
    Estrae e allinea i 18 segmenti Qualisys QTM (.mat) alla sequenza SMPL in 3 fasi:
    1. Sincronizzazione temporale tramite finestra scorrevole attorno a [approx_start_sec, approx_end_sec].
    2. Rototraslazione rigida globale (Kabsch SVD) tra sistema Qualisys e sistema World SMPL.
    3. Compensazione dell'offset costante medio per giunto (debiasing statico delle diverse
       definizioni anatomiche di rig tra Qualisys e i 18 giunti virtuali SMPL, isolando l'errore dinamico).
    """
    if not mat_path or not os.path.exists(mat_path):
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


def build_validation_report(
    scene_name,
    cameras,
    sorted_frames,
    root_traj,
    metrics_dlt,
    metrics_qtm,
    reproj_errors_px,
    cam_2d_errors,
    cam_source_files,
    mat_path=None,
):
    first_fk = sorted_frames[0] if sorted_frames else "N/A"
    z_min = float(root_traj[:, 2].min()) if len(root_traj) > 0 else float('nan')
    z_max = float(root_traj[:, 2].max()) if len(root_traj) > 0 else float('nan')
    dz_cm = (z_max - z_min) * 100.0 if len(root_traj) > 0 else float('nan')

    per_joint_str = " | ".join([
        f"{lbl}: {val:.1f}mm" if not np.isnan(val) else f"{lbl}: N/A"
        for lbl, val in zip(JOINT_18_LABELS, metrics_dlt['per_joint_mm'])
    ])
    per_cam_2d_str = " | ".join([
        f"{cam}: {np.mean(cam_2d_errors[cam]):.2f}px "
        f"(RMSE: {np.sqrt(np.mean(np.square(cam_2d_errors[cam]))):.2f}px, src: {cam_source_files.get(cam, 'N/A')})"
        for cam in cameras if len(cam_2d_errors.get(cam, [])) > 0
    ])

    mpjpe_2d = float(np.mean(reproj_errors_px)) if reproj_errors_px else float('nan')
    rmse_2d = float(np.sqrt(np.mean(np.square(reproj_errors_px)))) if reproj_errors_px else float('nan')
    mse_2d = float(np.mean(np.square(reproj_errors_px))) if reproj_errors_px else float('nan')

    report_lines = [
        "======================================================================",
        f" REPORT DI VALIDAZIONE QUANTITATIVA E GLOBALE - SCENA: {scene_name}",
        "======================================================================",
        f" 1. POSIZIONE GLOBALE ROOT JOINT (0: Hips / Pelvis) NEL WORLD:",
        f"    - Copertura Scena: 1 giocatore | {len(cameras)} telecamere ({', '.join(cameras)}) | {len(sorted_frames)} frame",
        f"    - Coordinate Iniziali (Frame {first_fk}): X={root_traj[0,0]:.3f} m, Y={root_traj[0,1]:.3f} m, Z={root_traj[0,2]:.3f} m",
        f"    - Quota Z nella sequenza: min={z_min:.3f} m, max={z_max:.3f} m (Escursione Delta Z = {dz_cm:.1f} cm)",
        "",
        f" 2. METRICHE 3D vs GROUND TRUTH TRIANGOLATO (18 Giunti Anatomici):",
        f"    - W-MPJPE (World MPJPE, include Root) : {metrics_dlt['W_MPJPE_mm']:.2f} mm (± {metrics_dlt['W_MPJPE_std_mm']:.2f} mm)",
        f"    - RA-MPJPE (Root-Aligned MPJPE)       : {metrics_dlt['RA_MPJPE_mm']:.2f} mm",
        f"    - PA-MPJPE (Procrustes-Aligned MPJPE) : {metrics_dlt['PA_MPJPE_mm']:.2f} mm",
        f"    - MSE 3D (Mean Squared Error)         : {metrics_dlt['MSE_m2']:.6f} m^2 ({metrics_dlt['MSE_mm2']:.1f} mm^2)",
        f"    - Dettaglio per giunto (W-MPJPE)      : {per_joint_str}",
    ]

    if metrics_qtm is not None:
        mat_name = os.path.basename(mat_path) if mat_path else "Qualisys"
        report_lines.extend([
            "",
            f" 3. METRICHE 3D vs QUALISYS MOCAP 3D ({mat_name} - 18 Segmenti Scheletrici):",
            f"    - W-MPJPE (World Allineato vs QTM)    : {metrics_qtm['W_MPJPE_mm']:.2f} mm",
            f"    - RA-MPJPE (Root-Aligned vs QTM)      : {metrics_qtm['RA_MPJPE_mm']:.2f} mm",
            f"    - PA-MPJPE (Procrustes-Aligned vs QTM): {metrics_qtm['PA_MPJPE_mm']:.2f} mm",
            f"    - MSE 3D (vs Qualisys {mat_name})     : {metrics_qtm['MSE_m2']:.6f} m^2 ({metrics_qtm['MSE_mm2']:.1f} mm^2)",
        ])

    sec_2d = 4 if metrics_qtm is not None else 3
    report_lines.extend([
        "",
        f" {sec_2d}. METRICHE 2D (Riproiezione sulle {len(cameras)} Telecamere vs 18 Keypoints 2D GT Visibili):",
        f"    - 2D MPJPE (Reprojection Error medio) : {mpjpe_2d:.2f} pixel",
        f"    - 2D RMSE (Root Mean Squared Error)   : {rmse_2d:.2f} pixel",
        f"    - 2D MSE (Mean Squared Error 2D)      : {mse_2d:.2f} pixel^2",
        f"    - Dettaglio per camera (2D MPJPE)     : {per_cam_2d_str}",
        "======================================================================"
    ])
    return "\n".join(report_lines)


def validate_scene(scene_name, visual_dir, calib_dir, output_dir, model_folder, cameras, mat_path):
    scene_out_dir = os.path.join(output_dir, scene_name)
    pkl_path = os.path.join(scene_out_dir, 'smpl_params.pkl')

    if not os.path.exists(pkl_path):
        print(f"[ATTENZIONE] File '{pkl_path}' non trovato: salto la scena '{scene_name}'.")
        return

    print(f"\n================================================================================")
    print(f" VALIDAZIONE SCENA SINGLE-PLAYER: {scene_name}")
    print(f"================================================================================\n")

    with open(pkl_path, 'rb') as f:
        pkl_data = pickle.load(f)

    scene_params = pkl_data['scene_parameters']
    topology_state = pkl_data['topology_state']
    saved_filtered_3d = pkl_data['filtered_skeletons_3d']
    sorted_frames = pkl_data['sorted_frames']
    gender = pkl_data['gender']

    multiview_system = MultiViewGeometry(base_path=calib_dir, camera_folders=cameras, prefer_ba=True)
    loader = DataLoaderStaticImages(scene_name=scene_name, visual_dir=visual_dir)
    smpl_wrapper = SMPLWrapper(model_folder=model_folder, model_type='smpl', gender=gender)
    optimizer = SMPLOptimizer(smpl_wrapper)
    optimizer.set_topology_state(topology_state)
    faces = smpl_wrapper.smpl.faces

    cam_source_files = {}
    for cam_id in cameras:
        cam_node = multiview_system.get_camera(cam_id)
        cam_source_files[cam_id] = os.path.basename(cam_node.calib_path) if (cam_node and cam_node.calib_path) else 'N/A'

    frames_data = loader.load_multiview_frames(cameras, include_occluded=True)
    filtered_dlt_seq = [saved_filtered_3d[fk] for fk in sorted_frames]

    vertices_seq = {}
    root_traj = []
    smpl_18_seq = []
    gt_dlt_18_seq = []
    reproj_errors_px = []
    cam_2d_errors = {cam_id: [] for cam_id in cameras}

    with torch.no_grad():
        for idx, f_key in enumerate(sorted_frames):
            p = scene_params[f_key]
            out = smpl_wrapper.forward(
                shape_beta=torch.tensor(p['betas'], device=smpl_wrapper.device),
                pose_theta=torch.tensor(p['body_pose'], device=smpl_wrapper.device),
                global_orient=torch.tensor(p['global_orient'], device=smpl_wrapper.device),
                transl=torch.tensor(p['transl'], device=smpl_wrapper.device)
            )
            vertices_seq[f_key] = out['vertices'].squeeze(0).cpu().numpy()

            smpl_18 = optimizer.extract_smpl_18_joints(out)[0].cpu().numpy()
            dlt_18 = np.asarray(filtered_dlt_seq[idx], dtype=np.float32)[:18]

            root_traj.append(smpl_18[0])
            smpl_18_seq.append(smpl_18)
            gt_dlt_18_seq.append(dlt_18)

            undist_2d = multiview_system.undistort_multiview_keypoints(frames_data[f_key])
            smpl_h = np.hstack([smpl_18, np.ones((18, 1))])
            for cam_id in cameras:
                cam_node = multiview_system.get_camera(cam_id)
                if cam_id in undist_2d and cam_node is not None:
                    gt_2d_18 = undist_2d[cam_id][:18, :]
                    proj = (cam_node.P @ smpl_h.T).T
                    proj_2d = proj[:, :2] / (proj[:, 2:3] + 1e-8)
                    val_2d = (~np.isnan(gt_2d_18[:, 0])) & (~np.isnan(gt_2d_18[:, 1])) & (gt_2d_18[:, 2] == 2)
                    if val_2d.any():
                        errs = np.linalg.norm(proj_2d[val_2d] - gt_2d_18[val_2d, :2], axis=-1).tolist()
                        reproj_errors_px.extend(errs)
                        cam_2d_errors[cam_id].extend(errs)

    root_traj = np.array(root_traj)
    smpl_18_seq = np.array(smpl_18_seq)
    gt_dlt_18_seq = np.array(gt_dlt_18_seq)

    metrics_dlt = evaluate_sequence_metrics(smpl_18_seq, gt_dlt_18_seq)
    use_qtm = (os.path.normpath(scene_name) == QUALISYS_SCENE)
    active_mat_path = mat_path if use_qtm else None
    qtm_gt_seq = extract_and_align_qualisys_gt(active_mat_path, smpl_18_seq) if use_qtm else None
    metrics_qtm = evaluate_sequence_metrics(smpl_18_seq, qtm_gt_seq) if qtm_gt_seq is not None else None

    report_text = build_validation_report(
        scene_name=scene_name,
        cameras=cameras,
        sorted_frames=sorted_frames,
        root_traj=root_traj,
        metrics_dlt=metrics_dlt,
        metrics_qtm=metrics_qtm,
        reproj_errors_px=reproj_errors_px,
        cam_2d_errors=cam_2d_errors,
        cam_source_files=cam_source_files,
        mat_path=active_mat_path,
    )
    print("\n" + report_text)
    with open(os.path.join(scene_out_dir, 'metrics_report.txt'), 'w') as f:
        f.write(report_text + "\n")

    generate_validation_videos(
        scene_name=scene_name,
        visual_dir=visual_dir,
        scene_out_dir=scene_out_dir,
        cameras=cameras,
        sorted_frames=sorted_frames,
        vertices_seq=vertices_seq,
        root_traj=root_traj,
        faces=faces,
        multiview_system=multiview_system,
        single_view_exports=SINGLE_VIEW_EXPORTS,
        video_fps=VIDEO_FPS,
    )
    print(f"[OK] Video e report salvati in: {scene_out_dir}")


def main():
    args = parse_args()
    for scene_name in args.scenes:
        validate_scene(
            scene_name=scene_name,
            visual_dir=args.visual_dir,
            calib_dir=args.calib_dir,
            output_dir=args.output_dir,
            model_folder=args.model_folder,
            cameras=args.cameras,
            mat_path=args.mat_path,
        )


if __name__ == '__main__':
    main()
