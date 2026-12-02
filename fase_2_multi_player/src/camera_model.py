import json
import os

import cv2
import numpy as np


class CameraNode:
    """Rappresenta una singola telecamera con i suoi parametri e matrici di calibrazione."""

    def __init__(self, camera_id):
        self.camera_id = camera_id
        self.K = None       # Matrice intrinseca 3x3
        self.D = None       # Coefficienti di distorsione radiale/tangenziale
        self.R = None       # Matrice di rotazione 3x3
        self.T = None       # Vettore di traslazione 3x1 (in metri)
        self.rvec = None    # Vettore di Rodrigues 3x1
        self.P = None       # Matrice di proiezione lineare P = K[R|T] (3x4) per DLT e SMPL
        self.C_world = None # Posizione camera nel sistema World (in metri)
        self.calib_path = None

    def load_calibration(self, calib_file_path):
        """Importa K, D, R e T dal file JSON di calibrazione in modo indipendente dalla risoluzione."""
        with open(calib_file_path, 'r') as f:
            calib_data = json.load(f)

        self.calib_path = calib_file_path
        self.K = np.array(calib_data['mtx'], dtype=np.float64)
        self.D = np.array(calib_data['dist'], dtype=np.float64)

        tvec_flat = np.array(calib_data['tvecs'], dtype=np.float64).flatten()
        if len(tvec_flat) >= 3:
            t_raw = tvec_flat[:3].reshape(3, 1)
            # Converte da millimetri a metri se necessario
            self.T = t_raw / 1000.0 if np.linalg.norm(t_raw) > 100.0 else t_raw
        else:
            raise ValueError(f"Il vettore 'tvecs' in {calib_file_path} non è valido.")

        rvec_flat = np.array(calib_data['rvecs'], dtype=np.float64).flatten()
        if len(rvec_flat) >= 3:
            self.rvec = rvec_flat[:3].reshape(3, 1)
        else:
            raise ValueError(f"Il vettore 'rvecs' in {calib_file_path} non è valido.")

        self.R, _ = cv2.Rodrigues(self.rvec)
        self.C_world = (-self.R.T @ self.T).flatten()
        self._compute_projection_matrix()

    def _compute_projection_matrix(self):
        RT = np.hstack((self.R, self.T))
        self.P = np.dot(self.K, RT)

    def undistort_points(self, keypoints_2d):
        """
        Rettifica le coordinate 2D rimuovendo la distorsione D e riproiettando
        nello spazio pinhole lineare definito da K, gestendo in modo sicuro i NaN.
        """
        pts = np.array(keypoints_2d, dtype=np.float32)
        if pts.size == 0:
            return pts

        coords_2d = pts[:, :2].copy()
        extra_cols = pts[:, 2:] if pts.shape[1] > 2 else None

        valid_mask = ~np.isnan(coords_2d).any(axis=1)
        undistorted_coords = np.full_like(coords_2d, np.nan, dtype=np.float32)

        if valid_mask.any():
            valid_pts = coords_2d[valid_mask].reshape(-1, 1, 2)
            undist_valid = cv2.undistortPoints(valid_pts, self.K, self.D, None, self.K)
            undistorted_coords[valid_mask] = undist_valid.reshape(-1, 2)

        if extra_cols is not None:
            return np.hstack((undistorted_coords, extra_cols))
        return undistorted_coords


class MultiViewGeometry:
    """
    Gestore centralizzato per il sistema di telecamere multivista (caricamento,
    rettifica ed export). Supporta automaticamente sia la struttura di cartelle
    della Fase 1 (calib/) sia quella della Fase 2 (calibration/ e annotations/).
    """

    def __init__(self, base_path, camera_folders, prefer_ba=True):
        self.base_path = base_path
        self.camera_folders = camera_folders
        self.prefer_ba = prefer_ba
        self.cameras = {}
        self._initialize_cameras()

    def find_calib_file(self, folder_name, allow_ba=True):
        candidates = []
        if allow_ba and self.prefer_ba:
            candidates.extend([
                os.path.join(self.base_path, folder_name, 'calibration', 'ba_calib.json'),
                os.path.join(self.base_path, folder_name, 'calib', 'ba_calib.json'),
            ])
        candidates.extend([
            os.path.join(self.base_path, folder_name, 'calibration', 'static_calib.json'),
            os.path.join(self.base_path, folder_name, 'calib', 'camera_calib.json'),
        ])
        for path in candidates:
            if os.path.exists(path):
                return path
        return None

    def find_court_points_file(self, folder_name):
        candidates = [
            os.path.join(self.base_path, folder_name, 'annotations', 'court_points.json'),
            os.path.join(self.base_path, folder_name, 'calib', 'img_points.json'),
        ]
        for path in candidates:
            if os.path.exists(path):
                return path
        return None

    def has_ba_calibration(self):
        return all(
            os.path.exists(os.path.join(self.base_path, c, 'calibration', 'ba_calib.json'))
            or os.path.exists(os.path.join(self.base_path, c, 'calib', 'ba_calib.json'))
            for c in self.camera_folders
        )

    def reload(self, prefer_ba=True):
        """Ricarica le calibrazioni su disco aggiornando le camere attive in memoria."""
        self.prefer_ba = prefer_ba
        self.cameras = {}
        self._initialize_cameras()

    def _initialize_cameras(self):
        print("--- Inizializzazione Geometria Multivista ---")
        for folder_name in self.camera_folders:
            calib_path = self.find_calib_file(folder_name, allow_ba=True)
            if calib_path is not None:
                try:
                    cam = CameraNode(camera_id=folder_name)
                    cam.load_calibration(calib_path)
                    self.cameras[folder_name] = cam
                    c_w = cam.C_world
                    tag = "BA" if "ba_calib" in os.path.basename(calib_path) else "STATIC"
                    print(f"  [OK] Camera '{folder_name}' caricata da '{os.path.basename(calib_path)}' [{tag}] "
                          f"| Pos World: ({c_w[0]:.2f}m, {c_w[1]:.2f}m, {c_w[2]:.2f}m)")
                except Exception as e:
                    print(f"  [ERRORE] Impossibile caricare '{folder_name}': {e}")
            else:
                print(f"  [ATTENZIONE] Nessun file di calibrazione trovato per '{folder_name}'")
        print(f"Totale telecamere attive: {len(self.cameras)}/{len(self.camera_folders)}\n")

    def get_camera(self, camera_id):
        return self.cameras.get(camera_id)

    def undistort_multiview_keypoints(self, multiview_keypoints_dict):
        undistorted_dict = {}
        for cam_id, kpts in multiview_keypoints_dict.items():
            if cam_id in self.cameras:
                undistorted_dict[cam_id] = self.cameras[cam_id].undistort_points(kpts)
        return undistorted_dict

    def export_geometry(self, output_filepath):
        os.makedirs(os.path.dirname(output_filepath) or ".", exist_ok=True)
        export_dict = {}
        for cam_id, cam in self.cameras.items():
            export_dict[f"{cam_id}_P"] = cam.P
            export_dict[f"{cam_id}_K"] = cam.K
            export_dict[f"{cam_id}_D"] = cam.D
            export_dict[f"{cam_id}_R"] = cam.R
            export_dict[f"{cam_id}_T"] = cam.T
            export_dict[f"{cam_id}_C"] = cam.C_world

        np.savez(output_filepath, **export_dict)
        print(f"Geometria multivista esportata con successo in: {output_filepath}")
