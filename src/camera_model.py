import cv2
import numpy as np
import json
import os

class CameraNode:
    """Rappresenta una singola telecamera con i suoi parametri e matrici."""
    def __init__(self, camera_id):
        self.camera_id = camera_id
        self.K = None  # Matrice intrinseca
        self.D = None  # Coefficienti di distorsione
        self.R = None  # Matrice di rotazione 3x3
        self.T = None  # Vettore di traslazione 3x1
        self.P = None  # Matrice di proiezione 3x4

    def load_calibration(self, calib_file_path):
        """Importa K, D, R e T dal file JSON di calibrazione gestendo formati flessibili."""
        with open(calib_file_path, 'r') as f:
            calib_data = json.load(f)

        # 1. Lettura Parametri Intrinseci e di Distorsione
        self.K = np.array(calib_data['mtx'], dtype=np.float64)
        self.D = np.array(calib_data['dist'], dtype=np.float64)

        # 2. Lettura e normalizzazione flessibile di T (vettore di traslazione)
        tvec_raw = calib_data['tvecs']
        tvec_flat = np.array(tvec_raw, dtype=np.float64).flatten()
        
        if len(tvec_flat) >= 3:
            self.T = tvec_flat[:3].reshape(3, 1)
        else:
            raise ValueError(f"Il vettore 'tvecs' in {calib_file_path} non contiene abbastanza elementi (trovati {len(tvec_flat)}, attesi 3).")

        # 3. Lettura e normalizzazione flessibile di R (vettore di rotazione)
        rvec_raw = calib_data['rvecs']
        rvec_flat = np.array(rvec_raw, dtype=np.float64).flatten()
        
        if len(rvec_flat) >= 3:
            rvec = rvec_flat[:3].reshape(3, 1)
        else:
            raise ValueError(f"Il vettore 'rvecs' in {calib_file_path} non contiene abbastanza elementi.")

        # Convertire il vettore di rotazione di Rodrigues nella matrice di rotazione 3x3 (R)
        self.R, _ = cv2.Rodrigues(rvec)

        # 4. Calcolo Matrice di Proiezione
        self._compute_projection_matrix()

    def _compute_projection_matrix(self):
        """Calcolo algebrico della matrice P = K[R|T]"""
        RT = np.hstack((self.R, self.T))
        self.P = np.dot(self.K, RT)

    def undistort_points(self, keypoints_2d):
        """
        Correzione della curvatura delle lenti sui keypoints 2D.
        Ritorna le coordinate corrette nello spazio pixel.
        """
        pts = np.array(keypoints_2d, dtype=np.float32)
        if pts.ndim == 2:
            pts = pts.reshape(-1, 1, 2)

        undistorted_pts = cv2.undistortPoints(pts, self.K, self.D, None, self.K)
        return undistorted_pts.reshape(-1, 2)


class MultiViewGeometry:
    """Gestore centralizzato per le telecamere."""
    def __init__(self, base_path, camera_folders):
        self.cameras = {}
        self._initialize_cameras(base_path, camera_folders)

    def _initialize_cameras(self, base_path, camera_folders):
        """Inizializza iterativamente le telecamere leggendo le cartelle."""
        for folder_name in camera_folders:
            calib_path = os.path.join(base_path, folder_name, 'calibration', 'static_calib.json')
            
            if os.path.exists(calib_path):
                try:
                    cam = CameraNode(camera_id=folder_name)
                    cam.load_calibration(calib_path)
                    self.cameras[folder_name] = cam
                except Exception as e:
                    print(f"Errore nel caricamento della calibrazione per {folder_name}: {e}")
            else:
                print(f"Attenzione: Calibrazione non trovata in {calib_path}")

    def get_camera(self, camera_id):
        return self.cameras.get(camera_id)

# ==========================================
# Esempio di utilizzo (opzionale/test)
# ==========================================
if __name__ == "__main__":
    folders = ['out1', 'out2', 'out3', 'out4', 'out5', 'out7'] 
    multiview_system = MultiViewGeometry(base_path='../data/calibration', camera_folders=folders)
    
    cam1 = multiview_system.get_camera('out1')
    if cam1:
        print(f"Matrice di Proiezione P calcolata con successo per out1:\n{cam1.P}")