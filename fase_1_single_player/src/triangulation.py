import os
import numpy as np


class MultiViewTriangulator:
    """
    Modulo unificato di triangolazione 3D multivista (Fase 1 e Fase 2) basato su
    Consenso LOO + Weighted IRLS di Cauchy (sigma_px = 16.0), con priorità ai
    keypoint pienamente visibili (v=2) e fallback sui parzialmente occlusi (v=1).

    Configurazione tramite flag:
    - enable_anti_outlier=False (Fase 1): LOO + Cauchy IRLS standard.
    - enable_anti_outlier=True  (Fase 2): attiva cheiralità, volume campo,
      pair-fallback su >=4 viste, filtro radiale 1.35m e pruning osseo anatomico.
    - filter_skeleton_sequence(..., apply_lowpass=True/False): abilita il filtro
      passabasso simmetrico a 3 punti solo sulle sequenze lunghe della Fase 1.
    """

    # Vincoli anatomici del tronco (idx_a, idx_b, max_len_m)
    TRUNK_MAX_LENGTHS = [
        (0, 9, 0.48),    # Hips -> Spine
        (9, 10, 0.48),   # Spine -> Neck
        (0, 10, 0.78),   # Hips -> Neck
        (0, 1, 0.32),    # Hips -> RHip
        (0, 5, 0.32),    # Hips -> LHip
        (1, 5, 0.48),    # RHip <-> LHip
        (10, 12, 0.38),  # Neck -> RShoulder
        (10, 15, 0.38),  # Neck -> LShoulder
        (12, 15, 0.62),  # RShoulder <-> LShoulder
    ]

    # Catene cinematiche degli arti (proximal_idx, distal_idx, max_len_m)
    LIMB_MAX_LENGTHS = [
        (10, 11, 0.40),  # Neck -> Head
        (1, 2, 0.65),    # RHip -> RKnee
        (2, 3, 0.62),    # RKnee -> RAnkle
        (3, 4, 0.35),    # RAnkle -> RFoot
        (5, 6, 0.65),    # LHip -> LKnee
        (6, 7, 0.62),    # LKnee -> LAnkle
        (7, 8, 0.35),    # LAnkle -> LFoot
        (12, 13, 0.50),  # RShoulder -> RElbow
        (13, 14, 0.48),  # RElbow -> RHand
        (15, 16, 0.50),  # LShoulder -> LElbow
        (16, 17, 0.48),  # LElbow -> LHand
    ]

    # Vincoli di raggiungibilità quando un giunto intermedio viene potato
    SKIP_MAX_LENGTHS = [
        (0, 2, 0.82),    # Hips -> RKnee (se RHip mancante)
        (0, 6, 0.82),    # Hips -> LKnee (se LHip mancante)
        (1, 3, 1.22),    # RHip -> RAnkle (se RKnee mancante)
        (2, 4, 0.92),    # RKnee -> RFoot (se RAnkle mancante)
        (5, 7, 1.22),    # LHip -> LAnkle (se LKnee mancante)
        (6, 8, 0.92),    # LKnee -> LFoot (se LAnkle mancante)
        (12, 14, 0.95),  # RShoulder -> RHand (se RElbow mancante)
        (15, 17, 0.95),  # LShoulder -> LHand (se LElbow mancante)
    ]

    def __init__(
        self,
        geometry_filepath,
        enable_anti_outlier=False,
        court_x_bounds=(-17.5, 17.5),
        court_y_bounds=(-11.5, 11.5),
        court_z_bounds=(-0.35, 2.85),
        max_body_radius_m=1.35,
    ):
        if not os.path.exists(geometry_filepath):
            raise FileNotFoundError(f"File geometria non trovato: {geometry_filepath}.")

        data = np.load(geometry_filepath)
        self.P_matrices = {}
        for key in data.files:
            if key.endswith('_P'):
                cam_id = key.replace('_P', '')
                self.P_matrices[cam_id] = data[key]

        self.enable_anti_outlier = bool(enable_anti_outlier)
        self.court_x_bounds = court_x_bounds
        self.court_y_bounds = court_y_bounds
        self.court_z_bounds = court_z_bounds
        self.max_body_radius_m = float(max_body_radius_m)

        mode_tag = "LOO + IRLS + Anti-Outlier" if self.enable_anti_outlier else "LOO + IRLS"
        print(f"--- Modulo DLT Robusto ({mode_tag} a {len(self.P_matrices)} Viste) ---")
        print(f"[OK] Matrici di proiezione caricate per: {', '.join(sorted(self.P_matrices.keys()))}.")

    def _solve_weighted_dlt(self, valid_obs, weights):
        A = []
        for idx, (cam_id, pt) in enumerate(valid_obs):
            u, v = pt[0], pt[1]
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

    def _is_in_court_volume(self, X_3d):
        if X_3d is None or np.isnan(X_3d).any() or np.isinf(X_3d).any():
            return False
        x, y, z = float(X_3d[0]), float(X_3d[1]), float(X_3d[2])
        return (
            self.court_x_bounds[0] <= x <= self.court_x_bounds[1]
            and self.court_y_bounds[0] <= y <= self.court_y_bounds[1]
            and self.court_z_bounds[0] <= z <= self.court_z_bounds[1]
        )

    def _reproj_errors_and_depths(self, X_3d, valid_obs, check_cheirality=True):
        X_homog = np.append(X_3d, 1.0)
        n = len(valid_obs)
        errors = np.full(n, 1e4, dtype=np.float64)
        depths = np.full(n, -1.0, dtype=np.float64)
        for idx, (cam_id, pt) in enumerate(valid_obs):
            u, v = pt[0], pt[1]
            P = self.P_matrices[cam_id]
            proj = P @ X_homog
            depths[idx] = proj[2]
            depth_ok = (proj[2] > 0.1) if check_cheirality else (abs(proj[2]) > 1e-8)
            if depth_ok:
                u_hat, v_hat = proj[0] / proj[2], proj[1] / proj[2]
                errors[idx] = np.hypot(u_hat - u, v_hat - v)
        return errors, depths

    def _reproj_errors(self, X_3d, valid_obs):
        errors, _ = self._reproj_errors_and_depths(
            X_3d, valid_obs, check_cheirality=self.enable_anti_outlier
        )
        return errors

    def _is_physically_valid(self, X_3d, valid_obs, max_reproj_2cam_px=65.0, max_reproj_inlier_px=65.0):
        if not self._is_in_court_volume(X_3d):
            return False
        errors, depths = self._reproj_errors_and_depths(X_3d, valid_obs, check_cheirality=True)
        in_front = depths > 0.1
        if len(valid_obs) == 2:
            return bool(np.all(in_front) and np.max(errors) <= max_reproj_2cam_px)
        inliers = in_front & (errors <= max_reproj_inlier_px)
        return int(np.sum(inliers)) >= 2

    def triangulate_point_dlt(
        self,
        points_2d_dict,
        sigma_px=16.0,
        num_irls_iters=5,
        max_reproj_2cam_px=65.0,
        max_reproj_inlier_px=65.0,
    ):
        valid_obs = [(cam_id, pt) for cam_id, pt in points_2d_dict.items() if cam_id in self.P_matrices]
        num_cams = len(valid_obs)
        if num_cams < 2:
            return np.array([np.nan, np.nan, np.nan])

        base_weights = np.array(
            [1.0 if (len(pt) < 3 or int(pt[2]) == 2) else 0.35 for _, pt in valid_obs],
            dtype=np.float64
        )

        X_3d = self._solve_weighted_dlt(valid_obs, base_weights)

        if not self.enable_anti_outlier:
            if num_cams >= 3:
                best_X = X_3d
                best_med = (
                    float(np.median(self._reproj_errors(X_3d, valid_obs)))
                    if not np.isnan(X_3d).any() else float('inf')
                )
                for drop_idx in range(num_cams):
                    sub_obs = [o for i, o in enumerate(valid_obs) if i != drop_idx]
                    sub_w = np.array([w for i, w in enumerate(base_weights) if i != drop_idx])
                    X_cand = self._solve_weighted_dlt(sub_obs, sub_w)
                    if not np.isnan(X_cand).any():
                        med_e = float(np.median(self._reproj_errors(X_cand, valid_obs)))
                        if med_e < best_med:
                            best_med = med_e
                            best_X = X_cand
                X_3d = best_X

            if num_cams >= 3 and not np.isnan(X_3d).any():
                for _ in range(num_irls_iters):
                    errors = self._reproj_errors(X_3d, valid_obs)
                    cauchy_w = 1.0 / (1.0 + (errors / sigma_px) ** 2)
                    weights = base_weights * cauchy_w
                    X_3d = self._solve_weighted_dlt(valid_obs, weights)

            return X_3d

        # Modalità Anti-Outlier (Fase 2)
        if num_cams >= 3:
            best_X = X_3d if self._is_in_court_volume(X_3d) else np.array([np.nan, np.nan, np.nan])
            best_med = (
                float(np.median(self._reproj_errors(best_X, valid_obs)))
                if not np.isnan(best_X).any() else float('inf')
            )

            for drop_idx in range(num_cams):
                sub_obs = [o for i, o in enumerate(valid_obs) if i != drop_idx]
                sub_w = np.array([w for i, w in enumerate(base_weights) if i != drop_idx])
                X_cand = self._solve_weighted_dlt(sub_obs, sub_w)
                if self._is_in_court_volume(X_cand):
                    med_e = float(np.median(self._reproj_errors(X_cand, valid_obs)))
                    if med_e < best_med:
                        best_med = med_e
                        best_X = X_cand

            if num_cams >= 4 and best_med > 25.0:
                for i in range(num_cams):
                    for j in range(i + 1, num_cams):
                        pair_obs = [valid_obs[i], valid_obs[j]]
                        pair_w = np.array([base_weights[i], base_weights[j]])
                        X_cand = self._solve_weighted_dlt(pair_obs, pair_w)
                        if self._is_in_court_volume(X_cand):
                            med_e = float(np.median(self._reproj_errors(X_cand, valid_obs)))
                            if med_e < best_med:
                                best_med = med_e
                                best_X = X_cand

            X_3d = best_X

        if num_cams >= 3 and not np.isnan(X_3d).any():
            for _ in range(num_irls_iters):
                errors, depths = self._reproj_errors_and_depths(X_3d, valid_obs, check_cheirality=True)
                cauchy_w = np.where(depths > 0.1, 1.0 / (1.0 + (errors / sigma_px) ** 2), 1e-4)
                weights = base_weights * cauchy_w
                if np.sum(weights > 1e-3) < 2:
                    break
                X_next = self._solve_weighted_dlt(valid_obs, weights)
                if self._is_in_court_volume(X_next):
                    X_3d = X_next
                else:
                    break

        if not self._is_physically_valid(
            X_3d,
            valid_obs,
            max_reproj_2cam_px=max_reproj_2cam_px,
            max_reproj_inlier_px=max_reproj_inlier_px,
        ):
            return np.array([np.nan, np.nan, np.nan])

        return X_3d

    def _prune_anatomical_outliers(self, skeleton_3d):
        """
        Rimuove (impostando a NaN) i singoli giunti triangolati in posizioni
        anatomicamente impossibili propagando il controllo dal tronco alle estremità.
        """
        skel = skeleton_3d.copy()

        # 1. Verifica coerenza interna del blocco tronco [0, 1, 5, 9, 10, 12, 15]
        core_indices = [0, 1, 5, 9, 10, 12, 15]
        for _ in range(3):
            violations = {idx: 0 for idx in core_indices}
            violated_edges = []
            for a, b, max_len in self.TRUNK_MAX_LENGTHS:
                if not np.isnan(skel[a]).any() and not np.isnan(skel[b]).any():
                    if np.linalg.norm(skel[a] - skel[b]) > max_len:
                        violations[a] += 1
                        violations[b] += 1
                        violated_edges.append((a, b))
            if not violated_edges:
                break

            valid_core = [idx for idx in core_indices if not np.isnan(skel[idx]).any()]
            core_center = np.median(skel[valid_core], axis=0) if valid_core else np.zeros(3)
            worst_joint = max(
                violations.keys(),
                key=lambda k: (violations[k], float(np.linalg.norm(skel[k] - core_center)) if not np.isnan(skel[k]).any() else -1.0)
            )
            if violations[worst_joint] > 0:
                skel[worst_joint] = np.nan
            else:
                break

        # 2. Verifica sequenziale degli arti dal giunto prossimale al distale
        for prox, dist, max_len in self.LIMB_MAX_LENGTHS:
            if not np.isnan(skel[prox]).any() and not np.isnan(skel[dist]).any():
                if np.linalg.norm(skel[prox] - skel[dist]) > max_len:
                    skel[dist] = np.nan

        # 3. Controllo di raggiungibilità quando un giunto intermedio è stato potato
        for prox, dist, max_len in self.SKIP_MAX_LENGTHS:
            if not np.isnan(skel[prox]).any() and not np.isnan(skel[dist]).any():
                if np.linalg.norm(skel[prox] - skel[dist]) > max_len:
                    skel[dist] = np.nan

        return skel

    def triangulate_skeleton(self, multiview_keypoints, min_cameras=2):
        if not multiview_keypoints:
            return np.full((18, 3), np.nan, dtype=np.float32)

        num_joints = 18
        skeleton_3d = np.full((num_joints, 3), np.nan, dtype=np.float32)

        for joint_idx in range(num_joints):
            obs_v2 = {}
            obs_all = {}
            for cam_id, kpts in multiview_keypoints.items():
                if cam_id in self.P_matrices and joint_idx < len(kpts):
                    pt = kpts[joint_idx]
                    if len(pt) >= 3 and pt[2] >= 1:
                        if pt[0] is not None and pt[1] is not None and not np.isnan(pt[0]) and not np.isnan(pt[1]):
                            obs_tuple = (float(pt[0]), float(pt[1]), float(pt[2]))
                            obs_all[cam_id] = obs_tuple
                            if int(pt[2]) == 2:
                                obs_v2[cam_id] = obs_tuple

            if not self.enable_anti_outlier:
                chosen_obs = obs_v2 if len(obs_v2) >= min_cameras else obs_all
                if len(chosen_obs) >= min_cameras:
                    skeleton_3d[joint_idx] = self.triangulate_point_dlt(chosen_obs)
            else:
                pt_3d = np.array([np.nan, np.nan, np.nan], dtype=np.float64)
                if len(obs_v2) >= min_cameras:
                    pt_3d = self.triangulate_point_dlt(obs_v2)
                if np.isnan(pt_3d).any() and len(obs_all) >= min_cameras and len(obs_all) > len(obs_v2):
                    pt_3d = self.triangulate_point_dlt(obs_all)
                skeleton_3d[joint_idx] = pt_3d

        if self.enable_anti_outlier:
            valid_mask = ~np.isnan(skeleton_3d).any(axis=-1)
            if valid_mask.sum() >= 4:
                med_center = np.nanmedian(skeleton_3d[valid_mask], axis=0)
                dists = np.linalg.norm(skeleton_3d - med_center[None, :], axis=-1)
                far_mask = valid_mask & (dists > self.max_body_radius_m)
                if far_mask.any():
                    skeleton_3d[far_mask] = np.nan

            skeleton_3d = self._prune_anatomical_outliers(skeleton_3d)

        return skeleton_3d

    @staticmethod
    def filter_skeleton_sequence(skeletons_3d, max_interp_gap=4, apply_lowpass=True):
        """
        Pre-processing temporale della sequenza 3D (N_frames, N_joints, 3):
        1. Interpola linearmente brevi gap di occlusione (fino a max_interp_gap frame).
        2. Se apply_lowpass=True (Fase 1), applica un filtro passabasso simmetrico
           a 3 punti (0.22 / 0.56 / 0.22) per rimuovere spike di triangolazione.
        """
        seq = np.array(skeletons_3d, dtype=np.float32, copy=True)
        num_frames, num_joints, _ = seq.shape
        if num_frames < 2:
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

        if not apply_lowpass or num_frames < 3:
            return seq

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
