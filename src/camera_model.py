import cv2
import numpy as np
import json
import os

class CameraNode:
    """Rappresenta una singola telecamera con i suoi parametri e matrici di calibrazione."""
    def __init__(self, camera_id):
        self.camera_id = camera_id
        self.K = None  # Matrice intrinseca 3x3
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

        # 4. Calcolo Matrice di Proiezione P = K[R|T]
        self._compute_projection_matrix()

    def _compute_projection_matrix(self):
        """Calcolo algebrico della matrice di proiezione P = K[R|T] (3x4)."""
        RT = np.hstack((self.R, self.T))
        self.P = np.dot(self.K, RT)

    def undistort_points(self, keypoints_2d):
        """
        Correzione della curvatura delle lenti sui keypoints 2D.
        Supporta sia formati (N, 2) [x, y] sia (N, 3) [x, y, visibilita/confidenza].
        Restituisce i punti nello stesso formato con coordinate pixel corrette.
        """
        pts = np.array(keypoints_2d, dtype=np.float32)
        if pts.size == 0:
            return pts

        # Separazione delle coordinate (x, y) da eventuali flag di visibilità
        coords_2d = pts[:, :2]
        extra_cols = pts[:, 2:] if pts.shape[1] > 2 else None

        # Formattazione per OpenCV: (N, 1, 2)
        pts_reshaped = coords_2d.reshape(-1, 1, 2)

        # Mappatura in coordinate pixel corrette mantenendo K come matrice di proiezione
        undistorted_reshaped = cv2.undistortPoints(pts_reshaped, self.K, self.D, None, self.K)
        undistorted_coords = undistorted_reshaped.reshape(-1, 2)

        # Ricomposizione con eventuali colonne extra (es. visibilità v=2)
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
        """Inizializza iterativamente tutte le telecamere leggendo le relative calibrazioni."""
        print("--- Inizializzazione Geometria Multivista ---")
        for folder_name in self.camera_folders:
            calib_path = os.path.join(self.base_path, folder_name, 'calibration', 'static_calib.json')
            
            if os.path.exists(calib_path):
                try:
                    cam = CameraNode(camera_id=folder_name)
                    cam.load_calibration(calib_path)
                    self.cameras[folder_name] = cam
                    print(f"  [OK] Telecamera '{folder_name}' caricata con successo.")
                except Exception as e:
                    print(f"  [ERRORE] Impossibile caricare la calibrazione per '{folder_name}': {e}")
            else:
                print(f"  [ATTENZIONE] Calibrazione non trovata in {calib_path}")
        print(f"Totale telecamere attive: {len(self.cameras)}/{len(self.camera_folders)}\n")

    def get_camera(self, camera_id):
        """Restituisce il nodo CameraNode per una specifica telecamera."""
        return self.cameras.get(camera_id)

    def get_projection_matrices(self):
        """Restituisce un dizionario {camera_id: P} contenente le matrici di proiezione 3x4."""
        return {cam_id: cam.P for cam_id, cam in self.cameras.items()}

    def undistort_multiview_keypoints(self, multiview_keypoints_dict):
        """
        Applica l'undistort sui keypoints 2D di ciascuna telecamera attiva.
        Parametro: {cam_id: np.ndarray (N, 2) o (N, 3)}
        Ritorna: {cam_id: np.ndarray con coordinate corrette}
        """
        undistorted_dict = {}
        for cam_id, kpts in multiview_keypoints_dict.items():
            if cam_id in self.cameras:
                undistorted_dict[cam_id] = self.cameras[cam_id].undistort_points(kpts)
            else:
                print(f"  [ATTENZIONE] Telecamera {cam_id} non presente nel sistema multivista.")
        return undistorted_dict

    def export_geometry(self, output_filepath):
        """Esporta tutte le matrici P, K, D, R, T in un singolo file compresso .npz per lo Step 3."""
        os.makedirs(os.path.dirname(output_filepath), exist_ok=True)
        export_dict = {}
        for cam_id, cam in self.cameras.items():
            export_dict[f"{cam_id}_P"] = cam.P
            export_dict[f"{cam_id}_K"] = cam.K
            export_dict[f"{cam_id}_D"] = cam.D
            export_dict[f"{cam_id}_R"] = cam.R
            export_dict[f"{cam_id}_T"] = cam.T

        np.savez(output_filepath, **export_dict)
        print(f"Geometria multivista esportata con successo in: {output_filepath}")


# ==========================================
# ESECUZIONE COMPLETA E VALIDAZIONE PIPELINE
# ==========================================
if __name__ == "__main__":
    # 1. Definizione delle telecamere operative e dei percorsi
    CAMERA_FOLDERS = ['out1', 'out2', 'out3', 'out4', 'out5', 'out7']
    CALIB_BASE_PATH = '../data/calibration'
    OUTPUT_GEOM_PATH = '../output/multiview_geometry.npz'

    # 2. Inizializzazione del sistema Geometria Multivista
    multiview_system = MultiViewGeometry(base_path=CALIB_BASE_PATH, camera_folders=CAMERA_FOLDERS)

    # 3. Report completo su tutte le telecamere
    print("================================================================================")
    print("REPORT PARAMETRI E MATRICI P DI TUTTE LE TELECAMERE")
    print("================================================================================")
    
    for cam_id, cam in multiview_system.cameras.items():
        print(f"\n--- TELECAMERA: {cam_id} ---")
        print(f"Focale fx, fy: ({cam.K[0,0]:.2f}, {cam.K[1,1]:.2f}) | Centro Ottico cx, cy: ({cam.K[0,2]:.2f}, {cam.K[1,2]:.2f})")
        print(f"Matrice di Proiezione P (3x4):\n{cam.P}")

    # 4. Prova di correzione distorsione (Undistort) su dati simulati
    print("\n================================================================================")
    print("TEST CORREZIONE DISTORSIONE (UNDISTORT) SU KEYPOINTS 2D")
    print("================================================================================")
    sample_keypoints = {
        'out1': np.array([[960.0, 540.0, 2.0], [100.0, 200.0, 2.0]]),
        'out2': np.array([[800.0, 600.0, 2.0], [300.0, 400.0, 2.0]])
    }
    
    undistorted_sample = multiview_system.undistort_multiview_keypoints(sample_keypoints)
    for cam_id, original_kpts in sample_keypoints.items():
        print(f"\nTelecamera {cam_id}:")
        print(" Keypoints Originali (x, y, v):\n", original_kpts)
        print(" Keypoints Corretti (Undistorted):\n", undistorted_sample[cam_id])

    # 5. Esportazione file .npz per lo Step 3
    print("\n================================================================================")
    multiview_system.export_geometry(OUTPUT_GEOM_PATH)
    print("================================================================================")
    print("STEP 2 COMPLETATO CON SUCCESSO! Il file della geometria è pronto per lo Step 3.")