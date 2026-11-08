import os
import torch
import numpy as np
import pickle

from camera_model import MultiViewGeometry
from triangulation import MultiViewTriangulator
from data_loader import DataLoaderStaticImages
from smpl_setup import SMPLWrapper
from optimizer import SMPLOptimizer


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


def smooth_smpl_sequence(scene_params, sorted_keys):
    """
    Post-processing bidirezionale zero-phase sui parametri SMPL dell'intera scena:
    rimuove il micro-jitter residuo preservando l'ampiezza dei movimenti rapidi.
    """
    n_frames = len(sorted_keys)
    if n_frames < 5:
        return scene_params

    poses = np.stack([scene_params[k]['body_pose'] for k in sorted_keys], axis=0)      # [T, 1, 23, 3]
    orients = np.stack([scene_params[k]['global_orient'] for k in sorted_keys], axis=0) # [T, 1, 1, 3]
    transls = np.stack([scene_params[k]['transl'] for k in sorted_keys], axis=0)        # [T, 1, 3]

    # Dentro smooth_smpl_sequence in run_pipeline.py:
    kernel = np.array([0.12, 0.76, 0.12], dtype=np.float32)

    pad = len(kernel) // 2

    def smooth_array(arr):
        padded = np.pad(arr, ((pad, pad),) + ((0, 0),) * (arr.ndim - 1), mode='edge')
        out = np.zeros_like(arr)
        for i in range(len(kernel)):
            out += kernel[i] * padded[i:i + n_frames]
        return out

    poses_s = smooth_array(poses)
    orients_s = smooth_array(orients)
    transls_s = smooth_array(transls)

    for idx, k in enumerate(sorted_keys):
        scene_params[k]['body_pose'] = poses_s[idx]
        scene_params[k]['global_orient'] = orients_s[idx]
        scene_params[k]['transl'] = transls_s[idx]

    return scene_params


def main():
    VISUAL_DIR = '../data/visual'
    CALIB_BASE_PATH = '../data/calibration'
    OUTPUT_DIR = '../output'
    GEOMETRY_PATH = os.path.join(OUTPUT_DIR, 'multiview_geometry.npz')
    
    SCENES = ['mocap_1.coco']  # Espandibile a [f'mocap_{i}.coco' for i in range(1, 10)]
    CAMERA_FOLDERS = ['out2', 'out5', 'out8', 'out13']
    
    NUM_ITERATIONS = 150
    LEARNING_RATE = 0.012

    print("================================================================================")
    print(f" AVVIO PIPELINE SMPL GENERAL-PURPOSE - ELABORAZIONE DI {len(SCENES)} SCENE")
    print("================================================================================")

    multiview_system = MultiViewGeometry(base_path=CALIB_BASE_PATH, camera_folders=CAMERA_FOLDERS)
    multiview_system.export_geometry(GEOMETRY_PATH)
    triangulator = MultiViewTriangulator(GEOMETRY_PATH)
    
    smpl_wrapper = SMPLWrapper(model_folder='../models', model_type='smpl', gender='male')
    optimizer = SMPLOptimizer(smpl_wrapper)
    faces_str = preformat_faces_obj(smpl_wrapper.smpl.faces)
    
    P_matrices_numpy = triangulator.P_matrices
    camera_matrices = [
        torch.tensor(P_matrices_numpy[cam_id], dtype=torch.float32, device=smpl_wrapper.device)
        for cam_id in CAMERA_FOLDERS if cam_id in P_matrices_numpy
    ]

    for TARGET_SCENE in SCENES:
        print(f"\n================================================================================")
        print(f" ELABORAZIONE SCENA: {TARGET_SCENE}")
        print(f"================================================================================\n")
        
        # FIX CRITICO: Reset dello stato temporale dell'ottimizzatore a inizio scena
        optimizer.reset_temporal_state()

        scene_output_dir = os.path.join(OUTPUT_DIR, TARGET_SCENE)
        os.makedirs(scene_output_dir, exist_ok=True)
        
        try:
            loader = DataLoaderStaticImages(scene_name=TARGET_SCENE, visual_dir=VISUAL_DIR)
        except Exception as e:
            print(f"[ATTENZIONE] Salto la scena {TARGET_SCENE}: {e}")
            continue
            
        frames_data = {}
        for cam_id_str in CAMERA_FOLDERS:
            cam_id_int = int(cam_id_str.replace('out', ''))
            # load_images=False evita il caricamento inutile dei .jpg da disco
            data_cam = loader.align_and_extract_static(camera_id=cam_id_int, load_images=False)
            
            for item in data_cam:
                file_name = item['file_name']
                try:
                    frame_num = file_name.split('_')[2] 
                except IndexError:
                    continue
                    
                if frame_num not in frames_data:
                    frames_data[frame_num] = {}
                    
                cleaned_kpts = [
                    [x if x is not None else np.nan, y if y is not None else np.nan, v]
                    for x, y, v in item['keypoints']
                ]
                frames_data[frame_num][cam_id_str] = np.array(cleaned_kpts, dtype=np.float32)

        sorted_frame_keys = sorted(frames_data.keys())
        print(f"[INFO] Sincronizzazione scena completata: {len(sorted_frame_keys)} frame univoci.")

        if len(sorted_frame_keys) == 0:
            continue

        # 1. Pre-triangolazione Robusta IRLS e Filtraggio Zero-Phase dell'intera sequenza
        all_undistorted_2d = []
        raw_skeletons_3d = []
        for frame_num in sorted_frame_keys:
            undist_kpts = multiview_system.undistort_multiview_keypoints(frames_data[frame_num])
            all_undistorted_2d.append(undist_kpts)
            raw_skeletons_3d.append(triangulator.triangulate_skeleton(undist_kpts, min_cameras=2))

        filtered_skeletons_3d = triangulator.filter_skeleton_sequence(raw_skeletons_3d)

        # 2. Calibrazione Globale della Corporatura (betas) sulla mediana dell'intera sequenza
        optimizer.calibrate_shape_from_sequence(filtered_skeletons_3d)

        # 3. Fitting sequenziale con Warm-Start predittivo
        scene_parameters = {}
        for idx, frame_num in enumerate(sorted_frame_keys):
            print(f"  -> Frame {frame_num} ({idx+1}/{len(sorted_frame_keys)}) - Fitting...")
            
            undistorted_kpts = all_undistorted_2d[idx]
            skeleton_3d_np = filtered_skeletons_3d[idx]
            target_3d_joints = torch.tensor(skeleton_3d_np, dtype=torch.float32, device=smpl_wrapper.device).unsqueeze(0)
            
            target_2d_keypoints_list = []
            for cam_id in CAMERA_FOLDERS:
                if cam_id in undistorted_kpts:
                    kpts_2d = undistorted_kpts[cam_id][:, :2]
                    target_2d_keypoints_list.append(
                        torch.tensor(kpts_2d, dtype=torch.float32, device=smpl_wrapper.device).unsqueeze(0)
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

        # 4. Post-processing Zero-Phase e generazione finale delle mesh .obj
        scene_parameters = smooth_smpl_sequence(scene_parameters, sorted_frame_keys)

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
                obj_filename = os.path.join(scene_output_dir, f'avatar_frame_{frame_num}.obj')
                save_obj_fast(vertices_np, faces_str, obj_filename)

        pkl_path = os.path.join(scene_output_dir, 'smpl_params.pkl')
        with open(pkl_path, 'wb') as f:
            pickle.dump(scene_parameters, f)
        print(f"[COMPLETATO] Scena {TARGET_SCENE} esportata con successo in {scene_output_dir}\n")

    print("================================================================================")
    print(" PIPELINE GLOBALE COMPLETATA!")
    print("================================================================================")

if __name__ == "__main__":
    main()