import numpy as np
import os

class MultiViewTriangulator:
    """Implementa la triangolazione 3D multivista basata su Direct Linear Transform (DLT)."""
    
    def __init__(self, geometry_filepath):
        """Carica la geometria multivista esportata dallo Step 2."""
        if not os.path.exists(geometry_filepath):
            raise FileNotFoundError(f"File geometria non trovato: {geometry_filepath}. Esegui prima lo Step 2.")
            
        data = np.load(geometry_filepath)
        self.P_matrices = {}
        
        # Estrazione dinamica delle sole matrici di proiezione P (3x4)
        for key in data.files:
            if key.endswith('_P'):
                cam_id = key.replace('_P', '')
                self.P_matrices[cam_id] = data[key]
                
        print(f"--- Modulo DLT ---")
        print(f"[OK] Matrici di proiezione caricate per {len(self.P_matrices)} telecamere.")

    def triangulate_point_dlt(self, points_2d_dict):
        """
        Algebra DLT e Risoluzione N-Viste tramite SVD per un singolo giunto.
        points_2d_dict: dict {cam_id: (x, y)} contenente i keypoints 2D (undistorted).
        """
        A = []
        for cam_id, pt in points_2d_dict.items():
            if cam_id not in self.P_matrices:
                continue
                
            P = self.P_matrices[cam_id]
            u, v = pt[0], pt[1]
            
            # Costruzione delle 2 equazioni lineari per la telecamera corrente
            A.append(u * P[2, :] - P[0, :])
            A.append(v * P[2, :] - P[1, :])
            
        A = np.array(A)
        
        # Risoluzione del sistema sovradeterminato AX = 0 tramite SVD
        U, S, Vh = np.linalg.svd(A)
        X_homog = Vh[-1, :]  # L'autovettore associato al valore singolare minore
        
        # Divisione prospettica per passare da coordinate omogenee a cartesiane 3D
        X_3d = X_homog[:3] / X_homog[3]
        return X_3d

    def triangulate_skeleton(self, multiview_keypoints, min_cameras=2):
        """
        Elabora tutti i 17 giunti per ottenere lo scheletro 3D completo.
        multiview_keypoints: dict {cam_id: np.array (17, 3)} con flag di visibilità.
        """
        num_joints = 17
        skeleton_3d = np.zeros((num_joints, 3))
        
        for joint_idx in range(num_joints):
            joint_observations = {}
            
            # Filtro visibilità: raccoglie le viste in cui il giunto è visibile
            for cam_id, kpts in multiview_keypoints.items():
                if cam_id in self.P_matrices:
                    # Assumiamo il formato (x, y, v). Consideriamo valido se v > 0.
                    if kpts[joint_idx, 2] > 0.0:
                        joint_observations[cam_id] = kpts[joint_idx, :2]
            
            # Triangolazione eseguita solo se il giunto è visto da almeno 'min_cameras'
            if len(joint_observations) >= min_cameras:
                skeleton_3d[joint_idx] = self.triangulate_point_dlt(joint_observations)
            else:
                # Coordinate NaN se il giunto è eccessivamente occluso
                skeleton_3d[joint_idx] = np.nan
                
        return skeleton_3d


# ==========================================
# ESECUZIONE STEP 3 E VALIDAZIONE
# ==========================================
if __name__ == "__main__":
    GEOMETRY_PATH = '../output/multiview_geometry.npz'
    
    try:
        # 1. Inizializzazione del triangolatore
        triangulator = MultiViewTriangulator(GEOMETRY_PATH)
        
        # 2. Simulazione dei dati estratti dallo Step 1 (corretti nello Step 2)
        # Formato COCO (17, 3): x, y, v (visibilità). v=2 indica punto chiaramente visibile.
        # Simuliamo un giunto (es. testa, indice 0) rilevato da 4 telecamere
        print("\nTest triangolazione per un singolo giunto visto da 4 telecamere:")
        mock_joint_2d = {
            'out1': (918.14, 523.66),
            'out2': (769.27, 586.02),
            'out3': (850.11, 490.33),
            'out4': (905.55, 510.45)
        }
        
        joint_3d = triangulator.triangulate_point_dlt(mock_joint_2d)
        print(f"Coordinata 3D risultante (X, Y, Z): {joint_3d}")
        
        # 3. Simulazione struttura scheletro completo per test integrità
        mock_multiview_skeleton = {cam_id: np.zeros((17, 3)) for cam_id in triangulator.P_matrices.keys()}
        
        # Inseriamo il punto fittizio al giunto 0 e impostiamo la visibilità a 2.0
        for cam_id in mock_joint_2d.keys():
            mock_multiview_skeleton[cam_id][0, :2] = mock_joint_2d[cam_id]
            mock_multiview_skeleton[cam_id][0, 2] = 2.0
            
        print("\nTest costruzione Scheletro 3D Base (17 giunti):")
        skeleton = triangulator.triangulate_skeleton(mock_multiview_skeleton)
        
        print(f"Coordinate Giunto 0 (Testa): {skeleton[0]}")
        print(f"Coordinate Giunto 1 (Occluso, < 2 viste): {skeleton[1]}")
        print("\n[SUCCESSO] Lo scheletro 3D statico è pronto per l'algoritmo SMPL.")
        
    except Exception as e:
        print(f"Errore durante l'esecuzione: {e}")