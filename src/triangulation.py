import numpy as np
import os

class MultiViewTriangulator:
    """
    Triangolazione 3D multivista basata su Direct Linear Transform (DLT)
    con raffinamento robusto IRLS (Iteratively Reweighted Least Squares)
    e filtraggio temporale zero-phase delle traiettorie 3D.
    """
    def __init__(self, geometry_filepath):
        if not os.path.exists(geometry_filepath):
            raise FileNotFoundError(f"File geometria non trovato: {geometry_filepath}.")
            
        data = np.load(geometry_filepath)
        self.P_matrices = {}
        for key in data.files:
            if key.endswith('_P'):
                cam_id = key.replace('_P', '')
                self.P_matrices[cam_id] = data[key]
                
        print(f"--- Modulo DLT Robusto (IRLS) ---")
        print(f"[OK] Matrici di proiezione caricate per {len(self.P_matrices)} telecamere ({', '.join(self.P_matrices.keys())}).")

    def _solve_weighted_dlt(self, valid_obs, weights):
        A = []
        for idx, (cam_id, (u, v)) in enumerate(valid_obs):
            P = self.P_matrices[cam_id]
            w = weights[idx]
            norm_p3 = np.linalg.norm(P[2, :3]) + 1e-12
            A.append(w * (u * P[2, :] - P[0, :]) / norm_p3)
            A.append(w * (v * P[2, :] - P[1, :]) / norm_p3)

        A = np.asarray(A, dtype=np.float64)
        _, _, Vh = np.linalg.svd(A)
        X_homog = Vh[-1, :]
        if abs(X_homog[3]) < 1e-8:
            return np.array([np.nan, np.nan, np.nan])
        return X_homog[:3] / X_homog[3]

    def triangulate_point_dlt(self, points_2d_dict, sigma_px=20.0, num_irls_iters=3):
        """
        Risolve la triangolazione N-Viste usando IRLS con pesi di Cauchy:
        se almeno 3 telecamere vedono il giunto, le viste con alto errore di
        riproiezione vengono automaticamente depotenziate.
        """
        valid_obs = [(cam_id, pt) for cam_id, pt in points_2d_dict.items() if cam_id in self.P_matrices]
        num_cams = len(valid_obs)
        if num_cams < 2:
            return np.array([np.nan, np.nan, np.nan])

        weights = np.ones(num_cams, dtype=np.float64)
        X_3d = self._solve_weighted_dlt(valid_obs, weights)

        if num_cams >= 3 and not np.isnan(X_3d).any():
            for _ in range(num_irls_iters):
                X_homog = np.append(X_3d, 1.0)
                errors = np.zeros(num_cams, dtype=np.float64)
                for idx, (cam_id, (u, v)) in enumerate(valid_obs):
                    P = self.P_matrices[cam_id]
                    proj = P @ X_homog
                    if abs(proj[2]) > 1e-8:
                        u_hat, v_hat = proj[0] / proj[2], proj[1] / proj[2]
                        errors[idx] = np.hypot(u_hat - u, v_hat - v)
                    else:
                        errors[idx] = 1e4
                weights = 1.0 / (1.0 + (errors / sigma_px) ** 2)
                X_3d = self._solve_weighted_dlt(valid_obs, weights)

        return X_3d

    def triangulate_skeleton(self, multiview_keypoints, min_cameras=2):
        if not multiview_keypoints:
            return np.array([])

        first_cam_data = next(iter(multiview_keypoints.values()))
        num_joints = len(first_cam_data) if hasattr(first_cam_data, '__len__') else 18
        skeleton_3d = np.full((num_joints, 3), np.nan, dtype=np.float32)
        
        for joint_idx in range(num_joints):
            joint_observations = {}
            for cam_id, kpts in multiview_keypoints.items():
                if cam_id in self.P_matrices and joint_idx < len(kpts):
                    pt = kpts[joint_idx]
                    if len(pt) >= 3 and pt[2] == 2:
                        if pt[0] is not None and pt[1] is not None and not np.isnan(pt[0]) and not np.isnan(pt[1]):
                            joint_observations[cam_id] = (float(pt[0]), float(pt[1]))
            
            if len(joint_observations) >= min_cameras:
                skeleton_3d[joint_idx] = self.triangulate_point_dlt(joint_observations)
                
        return skeleton_3d

    @staticmethod
    def filter_skeleton_sequence(skeletons_3d, max_interp_gap=4):
        """
        Pre-processing dell'intera sequenza 3D (N_frames, N_joints, 3):
        1. Interpola linearmente brevi gap di occlusione (fino a max_interp_gap frame).
        2. Applica un filtro passabasso simmetrico a 3 punti (zero-phase)
           per eliminare gli spike di triangolazione prima del fitting SMPL.
        """
        seq = np.array(skeletons_3d, dtype=np.float32, copy=True)
        num_frames, num_joints, _ = seq.shape
        if num_frames < 3:
            return seq

        t_idx = np.arange(num_frames)
        for j in range(num_joints):
            for c in range(3):
                series = seq[:, j, c]
                valid = ~np.isnan(series)
                if valid.sum() >= 2 and not valid.all():
                    interp_vals = np.interp(t_idx, t_idx[valid], series[valid])
                    isnan = np.isnan(series)
                    gap_id = 0
                    for t in range(num_frames):
                        if isnan[t]:
                            gap_id += 1
                        else:
                            if 0 < gap_id <= max_interp_gap:
                                series[t - gap_id:t] = interp_vals[t - gap_id:t]
                            gap_id = 0
                    seq[:, j, c] = series

        smoothed = seq.copy()
        for t in range(1, num_frames - 1):
            prev_f, curr_f, next_f = seq[t - 1], seq[t], seq[t + 1]
            valid_window = ~np.isnan(prev_f) & ~np.isnan(curr_f) & ~np.isnan(next_f)
            smoothed[t][valid_window] = (
                0.22 * prev_f[valid_window] +
                0.56 * curr_f[valid_window] +
                0.22 * next_f[valid_window]
            )
        return smoothed