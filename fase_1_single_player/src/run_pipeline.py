import argparse
import os
import pickle
import numpy as np
import torch

from bundle_adjustment import run_bundle_adjustment
from camera_model import MultiViewGeometry
from data_loader import DataLoaderStaticImages
from optimizer import SMPLOptimizer, smooth_smpl_sequence
from smpl_setup import SMPLWrapper
from triangulation import MultiViewTriangulator
from visualization import export_court_reference_obj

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

GENDER = 'male'
NUM_ITERATIONS = 180
LEARNING_RATE = 0.018
MIN_FRAMES_FOR_SO3_SMOOTH = 5  # Attivo sulle clip lunghe (48 frame @ 12 FPS)

# Configurazione esplicita SMPLOptimizer per Fase 1 (coincide con i default di optimizer.py)
OPTIMIZER_PHASE1_CONFIG = {
    'temporal_loss_mode': 'huber',
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Pipeline SMPL Fase 1 (Single-Player) con triangolazione multivista e Bundle Adjustment."
    )
    parser.add_argument("--scenes", nargs="+", default=DEFAULT_SCENES, help="Lista delle scene da elaborare.")
    parser.add_argument("--visual-dir", default="../data/visual", help="Percorso cartella visual.")
    parser.add_argument("--calib-dir", default="../data/calibration", help="Percorso cartella calibration.")
    parser.add_argument("--output-dir", default="../output", help="Percorso cartella di output.")
    parser.add_argument("--model-folder", default="../models", help="Percorso cartella modelli SMPL.")
    parser.add_argument("--cameras", nargs="+", default=DEFAULT_CAMERAS, help="Lista telecamere da utilizzare.")
    return parser.parse_args()


def preformat_faces_obj(faces):
    """Pre-formatta le facce della mesh una sola volta in RAM (velocizza l'export .obj di 10x)."""
    lines = [f"f {f[0]+1} {f[1]+1} {f[2]+1}\n" for f in faces]
    return "".join(lines)


def save_obj_fast(vertices, faces_str, filepath):
    """Salvataggio rapido .obj vettorizzato."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    v_lines = [f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n" for v in vertices]
    with open(filepath, 'w') as f:
        f.writelines(v_lines)
        f.write(faces_str)


def main():
    args = parse_args()

    VISUAL_DIR = args.visual_dir
    CALIB_DIR = args.calib_dir
    OUTPUT_DIR = args.output_dir
    MODEL_FOLDER = args.model_folder
    SCENES = args.scenes
    CAMERAS = args.cameras
    GEOMETRY_PATH = os.path.join(OUTPUT_DIR, 'multiview_geometry.npz')

    print("================================================================================")
    print(f" AVVIO PIPELINE SMPL FASE 1 (SINGLE-PLAYER) - {len(CAMERAS)} TELECAMERE | {len(SCENES)} SCENE")
    print("================================================================================")

    multiview_system = MultiViewGeometry(base_path=CALIB_DIR, camera_folders=CAMERAS, prefer_ba=True)
    # Se non esiste ancora ba_calib.json per le camere configurate, esegue automaticamente il Bundle Adjustment
    if not multiview_system.has_ba_calibration():
        run_bundle_adjustment(
            multiview_system,
            visual_dir=VISUAL_DIR,
            scenes=SCENES,
            save_ba_json=True,
            report_path=os.path.join(OUTPUT_DIR, 'ba_report.txt'),
        )

    multiview_system.export_geometry(GEOMETRY_PATH)
    triangulator = MultiViewTriangulator(GEOMETRY_PATH, enable_anti_outlier=False)

    smpl_wrapper = SMPLWrapper(model_folder=MODEL_FOLDER, model_type='smpl', gender=GENDER)
    optimizer = SMPLOptimizer(smpl_wrapper, **OPTIMIZER_PHASE1_CONFIG)
    faces_str = preformat_faces_obj(smpl_wrapper.smpl.faces)

    # Mantiene allineati gli indici tra matrici P e osservazioni 2D anche se una camera mancasse
    P_matrices_numpy = triangulator.P_matrices
    active_cameras = [cam_id for cam_id in CAMERAS if cam_id in P_matrices_numpy]
    camera_matrices = [
        torch.tensor(P_matrices_numpy[cam_id], dtype=torch.float32, device=smpl_wrapper.device)
        for cam_id in active_cameras
    ]

    for TARGET_SCENE in SCENES:
        print(f"\n================================================================================")
        print(f" ELABORAZIONE SCENA SINGLE-PLAYER: {TARGET_SCENE}")
        print(f"================================================================================\n")

        optimizer.reset_temporal_state()

        scene_output_dir = os.path.join(OUTPUT_DIR, TARGET_SCENE)
        world_obj_dir = os.path.join(scene_output_dir, 'world_scene_obj')
        os.makedirs(world_obj_dir, exist_ok=True)

        try:
            loader = DataLoaderStaticImages(scene_name=TARGET_SCENE, visual_dir=VISUAL_DIR)
        except Exception as e:
            print(f"[ATTENZIONE] Salto la scena {TARGET_SCENE}: {e}")
            continue

        frames_data = loader.load_multiview_frames(active_cameras, include_occluded=True)
        sorted_frame_keys = sorted(frames_data.keys())
        print(f"[OK] Sincronizzazione completata: {len(sorted_frame_keys)} frame temporali.")

        if len(sorted_frame_keys) == 0:
            continue

        # Step 1: Pre-triangolazione LOO+IRLS e filtraggio temporale Zero-Phase (12 FPS)
        all_undistorted_2d = []
        raw_skeletons_3d = []
        for frame_num in sorted_frame_keys:
            undist_kpts = multiview_system.undistort_multiview_keypoints(frames_data[frame_num])
            all_undistorted_2d.append(undist_kpts)
            raw_skeletons_3d.append(triangulator.triangulate_skeleton(undist_kpts, min_cameras=2))

        filtered_skeletons_3d = triangulator.filter_skeleton_sequence(
            raw_skeletons_3d, max_interp_gap=4, apply_lowpass=True
        )

        # Step 2: Calibrazione globale di forma (betas) e 6 parametri topologici
        optimizer.calibrate_shape_from_sequence(filtered_skeletons_3d)
        topology_state = optimizer.get_topology_state()

        # Step 3: Fitting SMPL sequenziale 3D+2D con warm-start predittivo
        scene_parameters = {}
        for idx, frame_num in enumerate(sorted_frame_keys):
            undistorted_kpts = all_undistorted_2d[idx]
            skeleton_3d_np = filtered_skeletons_3d[idx]
            target_3d_joints = torch.tensor(skeleton_3d_np, dtype=torch.float32, device=smpl_wrapper.device).unsqueeze(0)

            target_2d_keypoints_list = []
            for cam_id in active_cameras:
                if cam_id in undistorted_kpts:
                    kpts_2d_v = undistorted_kpts[cam_id][:, :3]
                    target_2d_keypoints_list.append(
                        torch.tensor(kpts_2d_v, dtype=torch.float32, device=smpl_wrapper.device).unsqueeze(0)
                    )
                else:
                    target_2d_keypoints_list.append(None)

            _, optimized_params = optimizer.fit(
                target_3d_joints=target_3d_joints,
                target_2d_keypoints_list=target_2d_keypoints_list,
                camera_matrices=camera_matrices,
                num_iters=NUM_ITERATIONS,
                lr=LEARNING_RATE
            )

            scene_parameters[frame_num] = {
                'betas': optimized_params['betas'].cpu().numpy(),
                'body_pose': optimized_params['body_pose'].cpu().numpy(),
                'global_orient': optimized_params['global_orient'].cpu().numpy(),
                'transl': optimized_params['transl'].cpu().numpy()
            }
            print(f"  -> Frame {frame_num} ({idx+1}/{len(sorted_frame_keys)}): "
                  f"Fitting completato ({len(undistorted_kpts)} camere attive).")

        # Step 4: Post-processing adattivo Zero-Phase su SO(3) (elimina tremolio statico, preserva scatti/salti)
        scene_parameters = smooth_smpl_sequence(
            scene_parameters, sorted_frame_keys, min_frames=MIN_FRAMES_FOR_SO3_SMOOTH
        )

        # Step 5: Export mesh 3D (.OBJ), campo di riferimento, garanzia pavimento Z >= 0 e salvataggio .pkl
        print("\n================================================================================")
        print(" ESPORTAZIONE MESH 3D SCENA SINGLE-PLAYER (.OBJ)")
        print("================================================================================")

        ground_z = optimizer.ground_plane_z
        clamped_frames = 0
        first_root_pos = None
        with torch.no_grad():
            for frame_num in sorted_frame_keys:
                p = scene_parameters[frame_num]
                out = smpl_wrapper.forward(
                    shape_beta=torch.tensor(p['betas'], device=smpl_wrapper.device),
                    pose_theta=torch.tensor(p['body_pose'], device=smpl_wrapper.device),
                    global_orient=torch.tensor(p['global_orient'], device=smpl_wrapper.device),
                    transl=torch.tensor(p['transl'], device=smpl_wrapper.device)
                )
                vertices_np = out['vertices'].squeeze(0).cpu().numpy()
                dz = 0.0
                if ground_z is not None:
                    min_v_z = float(vertices_np[:, 2].min())
                    if min_v_z < ground_z:
                        dz = ground_z - min_v_z
                        p['transl'] = p['transl'].copy()
                        p['transl'][:, 2] = p['transl'][:, 2] + dz
                        vertices_np[:, 2] = vertices_np[:, 2] + dz
                        clamped_frames += 1

                if first_root_pos is None:
                    smpl_18_0 = optimizer.extract_smpl_18_joints(out)[0].cpu().numpy()
                    first_root_pos = smpl_18_0[0].copy()
                    first_root_pos[2] += dz

                world_frame_path = os.path.join(world_obj_dir, f'world_frame_{frame_num}.obj')
                save_obj_fast(vertices_np, faces_str, world_frame_path)

            if first_root_pos is not None:
                court_obj_path = os.path.join(world_obj_dir, 'court_and_cameras_world.obj')
                export_court_reference_obj(court_obj_path, multiview_system, first_root_pos)
            if ground_z is not None and clamped_frames > 0:
                print(f"  [FLOOR] Ripristinato Z >= {ground_z:.3f}m post-smoothing su {clamped_frames}/{len(sorted_frame_keys)} frame.")
            print(f"  [OBJ WORLD] Esportati {len(sorted_frame_keys)} frame in: {world_obj_dir}")

        pkl_payload = {
            'scene_parameters': scene_parameters,
            'topology_state': topology_state,
            'filtered_skeletons_3d': {
                f_key: filtered_skeletons_3d[i] for i, f_key in enumerate(sorted_frame_keys)
            },
            'sorted_frames': sorted_frame_keys,
            'gender': GENDER
        }
        pkl_path = os.path.join(scene_output_dir, 'smpl_params.pkl')
        with open(pkl_path, 'wb') as f:
            pickle.dump(pkl_payload, f)
        print(f"\n[COMPLETATO] Scena {TARGET_SCENE} esportata in: {scene_output_dir}")

    print("\n================================================================================")
    print(" PIPELINE COMPLETATA!")
    print("================================================================================")


if __name__ == "__main__":
    main()
