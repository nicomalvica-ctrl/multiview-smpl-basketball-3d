import argparse
import os
import pickle

import numpy as np
import torch

from camera_model import MultiViewGeometry
from data_loader import CANONICAL_18_JOINTS, DataLoaderMultiPlayer
from optimizer import SMPLOptimizer
from smpl_setup import SMPLWrapper
from visualization import generate_validation_videos

# ==============================================================================
# CONFIGURAZIONE INTERNA (FASE 2 - MULTI-PLAYER)
# ==============================================================================
DEFAULT_SCENES = ['hpe_01.coco', 'hpe_02.coco', 'hpe_07.coco', 'hpe_09.coco']
DEFAULT_CAMERAS = ['out1', 'out2', 'out3', 'out4', 'out7']
SINGLE_VIEW_EXPORTS = ('out1',)
VIDEO_FPS = 5.0

JOINT_18_LABELS = [f"{i:02d}:{name}" for i, name in enumerate(CANONICAL_18_JOINTS)]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Validazione quantitativa e generazione video Fase 2 (Multi-Player)."
    )
    parser.add_argument("--scenes", nargs="+", default=DEFAULT_SCENES, help="Lista delle scene da validare.")
    parser.add_argument("--visual-dir", default="../data/visual", help="Percorso cartella visual.")
    parser.add_argument("--calib-dir", default="../data/calibration", help="Percorso cartella calibration.")
    parser.add_argument("--output-dir", default="../output", help="Percorso cartella di output.")
    parser.add_argument("--model-folder", default="../models", help="Percorso cartella modelli SMPL.")
    parser.add_argument("--cameras", nargs="+", default=DEFAULT_CAMERAS, help="Lista telecamere da utilizzare.")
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
    Calcola le metriche 3D per campione tra `smpl_seq` e `ref_seq` (N_samples, 18, 3):
    - W-MPJPE : errore medio euclideo in coordinate World (include posizione globale);
      nel report globale di scena la deviazione standard aggrega tutti i campioni (giocatore x frame);
    - RA-MPJPE: errore medio dopo centratura sul baricentro dei giunti validi del campione;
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


def build_validation_report(
    scene_name,
    cameras,
    sorted_frames,
    sorted_players,
    player_root_traj,
    player_metrics_3d,
    global_metrics_3d,
    reproj_errors_px,
    cam_2d_errors,
    player_2d_errors,
    cam_source_files,
):
    reconstructed_players = [p for p in sorted_players if len(player_root_traj.get(p, [])) > 0]

    per_joint_str = " | ".join([
        f"{lbl}: {val:.1f}mm" if not np.isnan(val) else f"{lbl}: N/A"
        for lbl, val in zip(JOINT_18_LABELS, global_metrics_3d['per_joint_mm'])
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
        f"    - Copertura Scena: {len(reconstructed_players)}/{len(sorted_players)} giocatori | "
        f"{len(cameras)} telecamere ({', '.join(cameras)}) | {len(sorted_frames)} frame",
    ]

    for p_name in reconstructed_players:
        traj_entries = player_root_traj[p_name]
        first_fk, r0 = traj_entries[0]
        coords = np.array([pt for _, pt in traj_entries], dtype=np.float64)
        z_min, z_max = float(coords[:, 2].min()), float(coords[:, 2].max())
        dz_cm = (z_max - z_min) * 100.0
        report_lines.extend([
            f"    [{p_name}]",
            f"      - Coordinate Iniziali (Frame {first_fk}): X={r0[0]:.3f} m, Y={r0[1]:.3f} m, Z={r0[2]:.3f} m",
            f"      - Quota Z nella sequenza: min={z_min:.3f} m, max={z_max:.3f} m (Escursione Delta Z = {dz_cm:.1f} cm)",
        ])

    report_lines.extend([
        "",
        f" 2. METRICHE 3D vs GROUND TRUTH TRIANGOLATO (18 Giunti Anatomici - Globale Scena):",
        f"    - W-MPJPE (World MPJPE, include Root) : {global_metrics_3d['W_MPJPE_mm']:.2f} mm (± {global_metrics_3d['W_MPJPE_std_mm']:.2f} mm)",
        f"    - RA-MPJPE (Root-Aligned MPJPE)       : {global_metrics_3d['RA_MPJPE_mm']:.2f} mm",
        f"    - PA-MPJPE (Procrustes-Aligned MPJPE) : {global_metrics_3d['PA_MPJPE_mm']:.2f} mm",
        f"    - MSE 3D (Mean Squared Error)         : {global_metrics_3d['MSE_m2']:.6f} m^2 ({global_metrics_3d['MSE_mm2']:.1f} mm^2)",
        f"    - Dettaglio per giunto (W-MPJPE)      : {per_joint_str}",
        "",
        f" 3. METRICHE 2D (Riproiezione sulle {len(cameras)} Telecamere vs 18 Keypoints 2D GT Visibili):",
        f"    - 2D MPJPE (Reprojection Error medio) : {mpjpe_2d:.2f} pixel",
        f"    - 2D RMSE (Root Mean Squared Error)   : {rmse_2d:.2f} pixel",
        f"    - 2D MSE (Mean Squared Error 2D)      : {mse_2d:.2f} pixel^2",
        f"    - Dettaglio per camera (2D MPJPE)     : {per_cam_2d_str}",
        "",
        f" 4. DETTAGLIO METRICHE PER SINGOLO GIOCATORE (3D vs GT Triangolato e 2D):",
    ])

    for p_name in reconstructed_players:
        m3d = player_metrics_3d[p_name]
        errs_2d_p = player_2d_errors.get(p_name, [])
        p_mpjpe_2d = float(np.mean(errs_2d_p)) if errs_2d_p else float('nan')
        p_rmse_2d = float(np.sqrt(np.mean(np.square(errs_2d_p)))) if errs_2d_p else float('nan')
        p_mse_2d = float(np.mean(np.square(errs_2d_p))) if errs_2d_p else float('nan')

        report_lines.extend([
            f"    [{p_name}] (Frame 3D validi: {m3d['n_valid_frames']}/{len(player_root_traj[p_name])})",
            f"      - 3D: W-MPJPE={m3d['W_MPJPE_mm']:.2f} mm (± {m3d['W_MPJPE_std_mm']:.2f} mm) | "
            f"RA-MPJPE={m3d['RA_MPJPE_mm']:.2f} mm | PA-MPJPE={m3d['PA_MPJPE_mm']:.2f} mm | "
            f"MSE={m3d['MSE_m2']:.6f} m^2 ({m3d['MSE_mm2']:.1f} mm^2)",
            f"      - 2D: MPJPE={p_mpjpe_2d:.2f} px | RMSE={p_rmse_2d:.2f} px | MSE={p_mse_2d:.2f} px^2",
        ])

    report_lines.append("======================================================================")
    return "\n".join(report_lines)


def validate_scene(scene_name, visual_dir, calib_dir, output_dir, model_folder, cameras):
    scene_out_dir = os.path.join(output_dir, scene_name)
    pkl_path = os.path.join(scene_out_dir, 'smpl_params.pkl')

    if not os.path.exists(pkl_path):
        print(f"[ATTENZIONE] File '{pkl_path}' non trovato: salto la scena '{scene_name}'.")
        return

    print(f"\n================================================================================")
    print(f" VALIDAZIONE SCENA MULTI-PLAYER: {scene_name}")
    print(f"================================================================================\n")

    with open(pkl_path, 'rb') as f:
        pkl_data = pickle.load(f)

    scene_parameters = pkl_data['scene_parameters']
    topology_per_player = pkl_data['topology_per_player']
    filtered_3d_per_player = pkl_data['filtered_3d_per_player']
    sorted_frames = pkl_data['sorted_frames']
    sorted_players = pkl_data['sorted_players']
    gender = pkl_data['gender']

    multiview_system = MultiViewGeometry(base_path=calib_dir, camera_folders=cameras, prefer_ba=True)
    loader = DataLoaderMultiPlayer(scene_name=scene_name, visual_dir=visual_dir)
    scene_data = loader.extract_multiplayer_scene_data(camera_folders=cameras, include_occluded=True)
    frames_data = scene_data['frames_data']
    image_files = scene_data['image_files']

    smpl_wrapper = SMPLWrapper(model_folder=model_folder, model_type='smpl', gender=gender)
    optimizer = SMPLOptimizer(smpl_wrapper)
    faces = smpl_wrapper.smpl.faces

    cam_source_files = {}
    for cam_id in cameras:
        cam_node = multiview_system.get_camera(cam_id)
        cam_source_files[cam_id] = os.path.basename(cam_node.calib_path) if (cam_node and cam_node.calib_path) else 'N/A'

    player_root_traj = {p: [] for p in sorted_players}
    player_smpl_18 = {p: [] for p in sorted_players}
    player_dlt_18 = {p: [] for p in sorted_players}
    player_2d_errors = {p: [] for p in sorted_players}

    all_smpl_18_seq = []
    all_dlt_18_seq = []
    reproj_errors_px = []
    cam_2d_errors = {c: [] for c in cameras}

    vertices_by_frame = {f_key: {} for f_key in sorted_frames}

    for p_name in sorted_players:
        p_frames = scene_parameters.get(p_name, {})
        if not p_frames:
            continue

        optimizer.set_topology_state(topology_per_player[p_name])

        ordered_p_frames = [fk for fk in sorted_frames if fk in p_frames]
        with torch.no_grad():
            for f_key in ordered_p_frames:
                p_params = p_frames[f_key]
                out = smpl_wrapper.forward(
                    shape_beta=torch.tensor(p_params['betas'], device=smpl_wrapper.device),
                    pose_theta=torch.tensor(p_params['body_pose'], device=smpl_wrapper.device),
                    global_orient=torch.tensor(p_params['global_orient'], device=smpl_wrapper.device),
                    transl=torch.tensor(p_params['transl'], device=smpl_wrapper.device)
                )
                vertices_by_frame[f_key][p_name] = out['vertices'].squeeze(0).cpu().numpy()

                smpl_18 = optimizer.extract_smpl_18_joints(out)[0].cpu().numpy()
                dlt_18 = np.asarray(filtered_3d_per_player[p_name][f_key], dtype=np.float32)[:18]

                player_root_traj[p_name].append((f_key, smpl_18[0]))
                player_smpl_18[p_name].append(smpl_18)
                player_dlt_18[p_name].append(dlt_18)
                all_smpl_18_seq.append(smpl_18)
                all_dlt_18_seq.append(dlt_18)

                p_views = frames_data.get(f_key, {}).get(p_name, {})
                undist_views = multiview_system.undistort_multiview_keypoints(p_views)
                smpl_h = np.hstack([smpl_18, np.ones((18, 1))])
                for cam_id, kpts_2d in undist_views.items():
                    cam_node = multiview_system.get_camera(cam_id)
                    if cam_node is not None:
                        gt_2d_18 = kpts_2d[:18, :]
                        proj = (cam_node.P @ smpl_h.T).T
                        proj_2d = proj[:, :2] / (proj[:, 2:3] + 1e-8)
                        val_2d = (~np.isnan(gt_2d_18[:, 0])) & (~np.isnan(gt_2d_18[:, 1])) & (gt_2d_18[:, 2] == 2)
                        if val_2d.any():
                            errs_px = np.linalg.norm(proj_2d[val_2d] - gt_2d_18[val_2d, :2], axis=-1).tolist()
                            reproj_errors_px.extend(errs_px)
                            cam_2d_errors[cam_id].extend(errs_px)
                            player_2d_errors[p_name].extend(errs_px)

    global_metrics_3d = evaluate_sequence_metrics(
        np.array(all_smpl_18_seq, dtype=np.float64),
        np.array(all_dlt_18_seq, dtype=np.float64)
    )
    player_metrics_3d = {
        p_name: evaluate_sequence_metrics(
            np.array(player_smpl_18[p_name], dtype=np.float64),
            np.array(player_dlt_18[p_name], dtype=np.float64)
        )
        for p_name in sorted_players if len(player_smpl_18[p_name]) > 0
    }

    report_text = build_validation_report(
        scene_name=scene_name,
        cameras=cameras,
        sorted_frames=sorted_frames,
        sorted_players=sorted_players,
        player_root_traj=player_root_traj,
        player_metrics_3d=player_metrics_3d,
        global_metrics_3d=global_metrics_3d,
        reproj_errors_px=reproj_errors_px,
        cam_2d_errors=cam_2d_errors,
        player_2d_errors=player_2d_errors,
        cam_source_files=cam_source_files,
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
        sorted_players=sorted_players,
        image_files=image_files,
        vertices_by_frame=vertices_by_frame,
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
        )


if __name__ == '__main__':
    main()
