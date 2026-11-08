import cv2
import numpy as np
import json
import os

class CameraNode:
    """Rappresenta una singola telecamera con i suoi parametri e matrici di calibrazione."""
    def __init__(self, camera_id):
        self.camera_id = camera_id
        self.K = None      # Matrice intrinseca 3x3
        self.D = None      # Coefficienti di distorsione radiale/tangenziale
        self.R = None      # Matrice di rotazione 3x3
        self.T = None      # Vettore di traslazione 3x1 (in metri)
        self.P = None      # Matrice di proiezione lineare P = K[R|T] (3x4)
        self.K_new = None  # Mantenuto per retrocompatibilità
        self.P_new = None  # Matrice di proiezione lineare per DLT e SMPL

    def load_calibration(self, calib_file_path):
        """Importa K, D, R e T dal file JSON di calibrazione in modo indipendente dalla risoluzione."""
        with open(calib_file_path, 'r') as f:
            calib_data = json.load(f)

        self.K = np.array(calib_data['mtx'], dtype=np.float64)
        self.D = np.array(calib_data['dist'], dtype=np.float64)

        tvec_flat = np.array(calib_data['tvecs'], dtype=np.float64).flatten()
        if len(tvec_flat) >= 3:
            self.T = tvec_flat[:3].reshape(3, 1) / 1000.0  # mm -> m
        else:
            raise ValueError(f"Il vettore 'tvecs' in {calib_file_path} non è valido.")

        rvec_flat = np.array(calib_data['rvecs'], dtype=np.float64).flatten()
        if len(rvec_flat) >= 3:
            rvec = rvec_flat[:3].reshape(3, 1)
        else:
            raise ValueError(f"Il vettore 'rvecs' in {calib_file_path} non è valido.")

        self.R, _ = cv2.Rodrigues(rvec)

        # Per punti 2D sparsi, la matrice pinhole ideale coincide con K originale
        # (evita deformazioni di focale/centro ottico dovute a image_shape hardcoded)
        self.K_new = self.K.copy()
        self._compute_projection_matrix()

    def _compute_projection_matrix(self):
        RT = np.hstack((self.R, self.T))
        self.P = np.dot(self.K, RT)
        self.P_new = np.dot(self.K_new, RT)

    def undistort_points(self, keypoints_2d):
        """
        Rettifica le coordinate 2D rimuovendo la distorsione D e riproiettando
        nello spazio pinhole lineare definito da K_new, gestendo in modo sicuro i NaN.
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
            undist_valid = cv2.undistortPoints(valid_pts, self.K, self.D, None, self.K_new)
            undistorted_coords[valid_mask] = undist_valid.reshape(-1, 2)

        if extra_cols is not None:
            return np.hstack((undistorted_coords, extra_cols))
        return undistorted_coords


class MultiViewGeometry:
    """Gestore centralizzato per il sistema di telecamere multivista."""
    def __init__(self, base_path, camera_folders):
        self.base_path = base_path
        self.camera_folders = camera_folders
        self.cameras = {}
        self._initialize_cameras()

    def _initialize_cameras(self):
        print("--- Inizializzazione Geometria Multivista ---")
        for folder_name in self.camera_folders:
            calib_path = os.path.join(self.base_path, folder_name, 'calib', 'camera_calib.json')
            if os.path.exists(calib_path):
                try:
                    cam = CameraNode(camera_id=folder_name)
                    cam.load_calibration(calib_path)
                    self.cameras[folder_name] = cam
                    print(f"  [OK] Telecamera '{folder_name}' caricata con successo.")
                except Exception as e:
                    print(f"  [ERRORE] Impossibile caricare '{folder_name}': {e}")
            else:
                print(f"  [ATTENZIONE] Calibrazione non trovata in {calib_path}")
        print(f"Totale telecamere attive: {len(self.cameras)}/{len(self.camera_folders)}\n")

    def get_camera(self, camera_id):
        return self.cameras.get(camera_id)

    def get_projection_matrices(self):
        return {cam_id: cam.P_new for cam_id, cam in self.cameras.items()}

    def undistort_multiview_keypoints(self, multiview_keypoints_dict):
        undistorted_dict = {}
        for cam_id, kpts in multiview_keypoints_dict.items():
            if cam_id in self.cameras:
                undistorted_dict[cam_id] = self.cameras[cam_id].undistort_points(kpts)
        return undistorted_dict

    def export_geometry(self, output_filepath):
        os.makedirs(os.path.dirname(output_filepath), exist_ok=True)
        export_dict = {}
        for cam_id, cam in self.cameras.items():
            export_dict[f"{cam_id}_P"] = cam.P_new
            export_dict[f"{cam_id}_K"] = cam.K_new
            export_dict[f"{cam_id}_D"] = cam.D
            export_dict[f"{cam_id}_R"] = cam.R
            export_dict[f"{cam_id}_T"] = cam.T

        np.savez(output_filepath, **export_dict)
        print(f"Geometria multivista esportata con successo in: {output_filepath}")