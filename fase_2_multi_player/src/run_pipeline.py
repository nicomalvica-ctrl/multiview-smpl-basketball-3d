import argparse
import os
import pickle
import numpy as np
import torch

from bundle_adjustment import run_bundle_adjustment
from camera_model import MultiViewGeometry
from data_loader import DataLoaderMultiPlayer
from optimizer import SMPLOptimizer, smooth_smpl_sequence
from smpl_setup import SMPLWrapper
from triangulation import MultiViewTriangulator
from visualization import export_full_court_and_cameras_obj, write_mtl_file

# ==============================================================================
# CONFIGURAZIONE INTERNA (FASE 2 - MULTI-PLAYER)
# ==============================================================================
DEFAULT_SCENES = ['hpe_01.coco', 'hpe_02.coco', 'hpe_07.coco', 'hpe_09.coco']
# Strategia asimmetrica: 6 camere nel BA (ancoraggio campo), 5 sincronizzate sui giocatori (esclusa out5)
BA_CAMERAS = ['out1', 'out2', 'out3', 'out4', 'out5', 'out7']
DEFAULT_CAMERAS = ['out1', 'out2', 'out3', 'out4', 'out7']

GENDER = 'male'
NUM_ITERATIONS = 180
LEARNING_RATE = 0.018
MIN_FRAMES_FOR_SO3_SMOOTH = 8  # Evita smearing su clip brevi ad alto spostamento (es. 5 frame a 5 FPS)

# Override parametri SMPLOptimizer tarati sulle 5-6 camere 4K multi-player
OPTIMIZER_PHASE2_CONFIG = {
    'loss_weights': {
        'reproj_2d': 0.012,
        'reproj_2d_gm_sigma': 18.0,
    },
    'hip_width_max': 2.85,
    'beta0_min': -3.0,
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Pipeline SMPL Fase 2 (Multi-Player) con triangolazione multivista e Bundle Adjustment."
    )
    parser.add_argument("--scenes", nargs="+", default=DEFAULT_SCENES, help="Lista delle scene da elaborare.")
    parser.add_argument("--visual-dir", default="../data/visual", help="Percorso cartella visual.")
    parser.add_argument("--calib-dir", default="../data/calibration", help="Percorso cartella calibration.")
    parser.add_argument("--output-dir", default="../output", help="Percorso cartella di output.")
    parser.add_argument("--model-folder", default="../models", help="Percorso cartella modelli SMPL.")
    parser.add_argument("--cameras", nargs="+", default=DEFAULT_CAMERAS, help="Lista telecamere da utilizzare.")
    return parser.parse_args()


def preformat_faces_obj(faces):
    """Pre-formatta le facce della mesh una sola volta in RAM (velocizza l'export .obj)."""
    lines = [f"f {f[0]+1} {f[1]+1} {f[2]+1}\n" for f in faces]
    return "".join(lines)


def save_single_obj_fast(vertices, faces_str, filepath):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    v_lines = [f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n" for v in vertices]
    with open(filepath, 'w') as f:
        f.writelines(v_lines)
        f.write(faces_str)


def save_multiplayer_world_frame_obj(frame_players_verts, faces, filepath, mtl_filename="world_materials.mtl"):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    num_verts_per_mesh = len(next(iter(frame_players_verts.values()))) if frame_players_verts else 6890

    with open(filepath, 'w') as f:
        f.write("# Scena Multi-Giocatore Sanbapolis World 3D\n")
        f.write(f"mtllib {mtl_filename}\n\n")

        v_offset = 0
        for player_name in sorted(frame_players_verts.keys()):
            verts = frame_players_verts[player_name]
            mat_name = "Team_Red" if player_name.startswith("Red") else "Team_White"
            f.write(f"o {player_name}\n")
            f.write(f"g {player_name}\n")
            f.write(f"usemtl {mat_name}\n")

            v_lines = [f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n" for v in verts]
            f.writelines(v_lines)

            f_lines = [
                f"f {fc[0] + 1 + v_offset} {fc[1] + 1 + v_offset} {fc[2] + 1 + v_offset}\n"
                for fc in faces
            ]
            f.writelines(f_lines)
            f.write("\n")
            v_offset += num_verts_per_mesh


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
    print(f" AVVIO PIPELINE SMPL FASE 2 (MULTI-PLAYER) - {len(CAMERAS)} TELECAMERE | {len(SCENES)} SCENE")
    print("================================================================================")

    multiview_system = MultiViewGeometry(base_path=CALIB_DIR, camera_folders=CAMERAS, prefer_ba=True)
    # Se non esiste ancora ba_calib.json, esegue il BA sulle 6 camere (inclusa out5 per ancorare il campo)
    if not multiview_system.has_ba_calibration():
        ba_cam_list = sorted(set(BA_CAMERAS) | set(CAMERAS))
        mv_ba = MultiViewGeometry(base_path=CALIB_DIR, camera_folders=ba_cam_list, prefer_ba=False)
        run_bundle_adjustment(
            mv_ba,
            visual_dir=VISUAL_DIR,
            scenes=SCENES,
            save_ba_json=True,
            report_path=os.path.join(OUTPUT_DIR, 'ba_report.txt'),
        )
        multiview_system.reload(prefer_ba=True)

    multiview_system.export_geometry(GEOMETRY_PATH)
    triangulator = MultiViewTriangulator(GEOMETRY_PATH, enable_anti_outlier=True)

    smpl_wrapper = SMPLWrapper(model_folder=MODEL_FOLDER, model_type='smpl', gender=GENDER)
    optimizer = SMPLOptimizer(smpl_wrapper, **OPTIMIZER_PHASE2_CONFIG)
    faces = smpl_wrapper.smpl.faces
    faces_str = preformat_faces_obj(faces)

    P_matrices_numpy = triangulator.P_matrices
    camera_matrices = [
        torch.tensor(P_matrices_numpy[cam_id], dtype=torch.float32, device=smpl_wrapper.device)
        for cam_id in CAMERAS if cam_id in P_matrices_numpy
    ]

    for TARGET_SCENE in SCENES:
        print(f"\n================================================================================")
        print(f" ELABORAZIONE SCENA MULTI-PLAYER: {TARGET_SCENE}")
        print(f"================================================================================\n")

        scene_output_dir = os.path.join(OUTPUT_DIR, TARGET_SCENE)
        world_obj_dir = os.path.join(scene_output_dir, 'world_scene_obj')
        players_obj_dir = os.path.join(scene_output_dir, 'players_obj')
        os.makedirs(world_obj_dir, exist_ok=True)
        os.makedirs(players_obj_dir, exist_ok=True)

        try:
            loader = DataLoaderMultiPlayer(scene_name=TARGET_SCENE, visual_dir=VISUAL_DIR)
        except Exception as e:
            print(f"[ATTENZIONE] Salto la scena {TARGET_SCENE}: {e}")
            continue

        scene_data = loader.extract_multiplayer_scene_data(camera_folders=CAMERAS, include_occluded=True)

        frames_data = scene_data['frames_data']
        sorted_frames = scene_data['sorted_frames']
        sorted_players = scene_data['sorted_players']

        if not sorted_frames or not sorted_players:
            continue

        scene_parameters = {p_name: {} for p_name in sorted_players}
        topology_per_player = {}
        filtered_3d_per_player = {}
        undistorted_2d_per_player = {p_name: {} for p_name in sorted_players}

        for p_idx, player_name in enumerate(sorted_players):
            print(f"\n--------------------------------------------------------------------------------")
            print(f" [{p_idx+1}/{len(sorted_players)}] ELABORAZIONE ATLETA: {player_name}")
            print(f"--------------------------------------------------------------------------------")

            optimizer.reset_temporal_state()

            raw_seq_3d = []
            for f_key in sorted_frames:
                player_views = frames_data.get(f_key, {}).get(player_name, {})
                if player_views:
                    undist_views = multiview_system.undistort_multiview_keypoints(player_views)
                    undistorted_2d_per_player[player_name][f_key] = undist_views
                    skel_3d = triangulator.triangulate_skeleton(undist_views, min_cameras=2)
                else:
                    undistorted_2d_per_player[player_name][f_key] = {}
                    skel_3d = np.full((18, 3), np.nan, dtype=np.float32)
                raw_seq_3d.append(skel_3d)

            filtered_seq_3d = triangulator.filter_skeleton_sequence(
                raw_seq_3d, max_interp_gap=2, apply_lowpass=False
            )
            filtered_3d_per_player[player_name] = {f_key: filtered_seq_3d[i] for i, f_key in enumerate(sorted_frames)}

            valid_3d_frames = [s for s in filtered_seq_3d if (~np.isnan(s[:, 0])).sum() >= 4]
            if not valid_3d_frames:
                continue

            optimizer.calibrate_shape_from_sequence(valid_3d_frames, player_name=player_name)
            topology_per_player[player_name] = optimizer.get_topology_state()

            for i, f_key in enumerate(sorted_frames):
                skel_3d_np = filtered_seq_3d[i]
                undist_views = undistorted_2d_per_player[player_name][f_key]

                if (~np.isnan(skel_3d_np[:, 0])).sum() < 4 and len(undist_views) < 2:
                    continue

                target_3d_joints = torch.tensor(skel_3d_np, dtype=torch.float32, device=smpl_wrapper.device).unsqueeze(0)
                target_2d_list = []
                for cam_id in CAMERAS:
                    if cam_id in undist_views:
                        kpts_2d_v = undist_views[cam_id][:, :3]
                        target_2d_list.append(
                            torch.tensor(kpts_2d_v, dtype=torch.float32, device=smpl_wrapper.device).unsqueeze(0)
                        )
                    else:
                        target_2d_list.append(None)

                _, opt_params = optimizer.fit(
                    target_3d_joints=target_3d_joints,
                    target_2d_keypoints_list=target_2d_list,
                    camera_matrices=camera_matrices,
                    num_iters=NUM_ITERATIONS,
                    lr=LEARNING_RATE
                )

                scene_parameters[player_name][f_key] = {
                    'betas': opt_params['betas'].cpu().numpy(),
                    'body_pose': opt_params['body_pose'].cpu().numpy(),
                    'global_orient': opt_params['global_orient'].cpu().numpy(),
                    'transl': opt_params['transl'].cpu().numpy()
                }
                print(f"  -> {player_name} | Frame {f_key}: Fitting completato ({len(undist_views)} camere attive).")

            # Post-processing Zero-Phase su SO(3) (attivo automaticamente per sequenze >= 8 frame)
            scene_parameters[player_name] = smooth_smpl_sequence(
                scene_parameters[player_name], sorted_frames, min_frames=MIN_FRAMES_FOR_SO3_SMOOTH
            )

        print("\n================================================================================")
        print(" ESPORTAZIONE MESH 3D SCENA MULTI-GIOCATORE (.OBJ + .MTL)")
        print("================================================================================")

        mtl_path = os.path.join(world_obj_dir, 'world_materials.mtl')
        write_mtl_file(mtl_path)

        court_obj_path = os.path.join(world_obj_dir, 'court_and_cameras_world.obj')
        export_full_court_and_cameras_obj(court_obj_path, multiview_system, mtl_filename='world_materials.mtl')

        with torch.no_grad():
            for f_key in sorted_frames:
                frame_players_verts = {}
                for player_name in sorted_players:
                    if f_key not in scene_parameters[player_name]:
                        continue
                    p = scene_parameters[player_name][f_key]
                    out = smpl_wrapper.forward(
                        shape_beta=torch.tensor(p['betas'], device=smpl_wrapper.device),
                        pose_theta=torch.tensor(p['body_pose'], device=smpl_wrapper.device),
                        global_orient=torch.tensor(p['global_orient'], device=smpl_wrapper.device),
                        transl=torch.tensor(p['transl'], device=smpl_wrapper.device)
                    )
                    verts_np = out['vertices'].squeeze(0).cpu().numpy()
                    frame_players_verts[player_name] = verts_np

                    single_obj_path = os.path.join(players_obj_dir, player_name, f"{player_name}_frame_{f_key}.obj")
                    save_single_obj_fast(verts_np, faces_str, single_obj_path)

                world_frame_path = os.path.join(world_obj_dir, f"world_frame_{f_key}.obj")
                save_multiplayer_world_frame_obj(frame_players_verts, faces, world_frame_path, mtl_filename='world_materials.mtl')
                print(f"  [OBJ WORLD] Frame {f_key}: esportati {len(frame_players_verts)} giocatori in {world_frame_path}")

        pkl_payload = {
            'scene_parameters': scene_parameters,
            'topology_per_player': topology_per_player,
            'filtered_3d_per_player': filtered_3d_per_player,
            'sorted_frames': sorted_frames,
            'sorted_players': sorted_players,
            'gender': smpl_wrapper.gender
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
