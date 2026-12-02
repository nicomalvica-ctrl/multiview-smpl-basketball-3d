import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

LIMB_DIR_PAIRS = [
    (0, 9), (9, 10), (10, 11),
    (12, 13), (15, 16), (13, 14), (16, 17),
    (1, 2), (5, 6), (2, 3), (6, 7), (3, 4), (7, 8)
]

RIGID_SUB_IDX = [0, 1, 2, 5, 6, 9, 10, 12, 15]

# Tabella centralizzata di tutti i pesi e parametri della funzione di costo.
# Default tarati sulla Fase 1 (4 camere Full HD); la Fase 2 (5-6 camere 4K)
# sovrascrive solo reproj_2d e reproj_2d_gm_sigma passando loss_weights in __init__.
LOSS_WEIGHTS = {
    'rigid_3d':            80.0,   # Allineamento rigido per-frame (transl + global_orient)
    'joint_3d_gm':         60.0,   # Termine 3D robusto (Geman-McClure)
    'joint_3d_gm_sigma':    0.16,  # Scala robusto 3D (metri)
    'joint_3d_mse':        85.0,   # Termine 3D quadratico (fine-tuning)
    'limb_dir':             4.5,   # Coerenza direzionale dei segmenti ossei
    'limb_dir_foot_scale':  0.7,   # Peso ridotto sui segmenti caviglia->piede
    'ground_pen':          10.0,   # Penalizzazione penetrazione piedi sotto il parquet (Z=0)
    'ground_margin_m':      0.04,  # Tolleranza verticale sul piano Z=0 (metri)
    'reproj_2d':            0.025, # Riproiezione 2D multi-vista (Fase 2 usa 0.012)
    'reproj_2d_gm_sigma':  20.0,   # Scala robusto 2D in pixel (Fase 2 usa 18.0)
    'reproj_2d_occluded_w': 0.25,  # Peso ridotto sui keypoint parzialmente occlusi (v=1)
    'orient_anchor_rigid':  1.2,   # Ancoraggio orientamento globale su SO(3) (fase rigida)
    'orient_anchor_full':   0.06,  # Ancoraggio orientamento globale su SO(3) (fase completa)
    'pose_prior':           0.012, # Regolarizzazione L2 pesata di body_pose
    'ankle_prior':          2.0,   # Penalizzazione torsioni innaturali delle caviglie
    'anatomical_limits':    4.0,   # Limiti articolari (iperestensione ginocchia/gomiti, lordosi)
    'temp_vel_pose':        0.06,  # Continuità temporale leggera su body_pose
    'temp_vel_transl':      0.01,  # Continuità temporale minima su transl (non frena gli scatti)
}


def geman_mcclure_loss(residual, sigma):
    sq_res = residual ** 2
    sq_sigma = sigma ** 2
    return torch.mean(sq_res / (sq_res + sq_sigma)) * sq_sigma


def rodrigues_to_rotmat(rvec):
    """
    Formula di Rodrigues differenziabile (..., 3) -> (..., 3, 3), numericamente
    stabile sia a theta = 0 sia a theta = pi: consente di misurare distanze
    rotazionali su SO(3) immuni ai salti di segno +/- pi.
    """
    orig_shape = rvec.shape[:-1]
    rv = rvec.reshape(-1, 3)
    sq_norm = torch.sum(rv * rv, dim=-1, keepdim=True)
    theta = torch.sqrt(sq_norm + 1e-12)
    k = rv / theta
    kx, ky, kz = k[:, 0], k[:, 1], k[:, 2]
    zeros = torch.zeros_like(kx)
    K = torch.stack([
        zeros, -kz, ky,
        kz, zeros, -kx,
        -ky, kx, zeros
    ], dim=-1).view(-1, 3, 3)
    eye = torch.eye(3, device=rvec.device, dtype=rvec.dtype).unsqueeze(0).expand(rv.shape[0], -1, -1)
    sin_t = torch.sin(theta).unsqueeze(-1)
    cos_t = torch.cos(theta).unsqueeze(-1)
    R = eye + sin_t * K + (1.0 - cos_t) * torch.bmm(K, K)
    return R.view(*orig_shape, 3, 3)


def _axis_angle_to_rotmat_np(aa):
    """Converte vettori di Rodrigues (..., 3) in matrici di rotazione SO(3) (..., 3, 3)."""
    orig_shape = aa.shape[:-1]
    aa_flat = aa.reshape(-1, 3).astype(np.float64)
    theta = np.linalg.norm(aa_flat, axis=-1, keepdims=True)
    small = theta[:, 0] < 1e-8
    k = np.zeros_like(aa_flat)
    k[~small] = aa_flat[~small] / theta[~small]
    kx, ky, kz = k[:, 0], k[:, 1], k[:, 2]
    zeros = np.zeros_like(kx)
    K = np.stack([zeros, -kz, ky, kz, zeros, -kx, -ky, kx, zeros], axis=-1).reshape(-1, 3, 3)
    eye = np.broadcast_to(np.eye(3, dtype=np.float64), (len(aa_flat), 3, 3)).copy()
    sin_t = np.sin(theta)[:, :, None]
    cos_t = np.cos(theta)[:, :, None]
    R = eye + sin_t * K + (1.0 - cos_t) * (K @ K)
    return R.reshape(*orig_shape, 3, 3)


def _rotmat_to_axis_angle_np(R):
    """Converte matrici SO(3) (..., 3, 3) in vettori di Rodrigues (..., 3) via cv2.Rodrigues."""
    orig_shape = R.shape[:-2]
    R_flat = R.reshape(-1, 3, 3)
    out = np.empty((len(R_flat), 3), dtype=np.float32)
    for i in range(len(R_flat)):
        rv, _ = cv2.Rodrigues(R_flat[i].astype(np.float64))
        out[i] = rv.reshape(3)
    return out.reshape(*orig_shape, 3)


def _smooth_rotations_so3(aa_seq, kernel):
    """
    Smoothing temporale zero-phase nello spazio SO(3) (media pesata di matrici
    di rotazione + proiezione SVD su SO(3)): elimina completamente gli artefatti
    di discontinuità dei vettori di Rodrigues attorno a +/- pi (180 gradi).
    """
    n_frames = aa_seq.shape[0]
    pad = len(kernel) // 2
    R = _axis_angle_to_rotmat_np(aa_seq)
    padded = np.pad(R, ((pad, pad),) + ((0, 0),) * (R.ndim - 1), mode='edge')
    R_avg = np.zeros_like(R)
    for i, w in enumerate(kernel):
        R_avg += w * padded[i:i + n_frames]

    U, _, Vt = np.linalg.svd(R_avg)
    R_proj = U @ Vt
    neg_det = np.linalg.det(R_proj) < 0.0
    if np.any(neg_det):
        U[neg_det, :, -1] *= -1.0
        R_proj[neg_det] = U[neg_det] @ Vt[neg_det]
    return _rotmat_to_axis_angle_np(R_proj)


def smooth_smpl_sequence(seq_params, sorted_keys, min_frames=5):
    """
    Post-processing bidirezionale zero-phase sui parametri SMPL di una sequenza:
    usa smoothing geodetico su SO(3) per global_orient e body_pose (immune ai
    salti di segno a 180 gradi) e filtro lineare per la traslazione.
    Si attiva solo se la sequenza ha almeno `min_frames` frame validi.
    """
    valid_keys = [k for k in sorted_keys if k in seq_params]
    n_frames = len(valid_keys)
    if n_frames < min_frames:
        return seq_params

    poses = np.stack([seq_params[k]['body_pose'] for k in valid_keys], axis=0)      # [T, 1, 23, 3]
    orients = np.stack([seq_params[k]['global_orient'] for k in valid_keys], axis=0) # [T, 1, 1, 3]
    transls = np.stack([seq_params[k]['transl'] for k in valid_keys], axis=0)        # [T, 1, 3]

    kernel = np.array([0.12, 0.76, 0.12], dtype=np.float64)
    pad = len(kernel) // 2

    def smooth_linear(arr):
        padded = np.pad(arr, ((pad, pad),) + ((0, 0),) * (arr.ndim - 1), mode='edge')
        out = np.zeros_like(arr, dtype=np.float64)
        for i, w in enumerate(kernel):
            out += w * padded[i:i + n_frames]
        return out.astype(arr.dtype)

    poses_s = _smooth_rotations_so3(poses, kernel)
    orients_s = _smooth_rotations_so3(orients, kernel)
    transls_s = smooth_linear(transls)

    for idx, k in enumerate(valid_keys):
        seq_params[k]['body_pose'] = poses_s[idx]
        seq_params[k]['global_orient'] = orients_s[idx]
        seq_params[k]['transl'] = transls_s[idx]

    return seq_params


class SMPLOptimizer:
    """
    Ottimizzatore SMPL unificato per Fase 1 (Single-Player) e Fase 2 (Multi-Player):
    matching dei 18 giunti virtuali con curvatura vertebrale SMPL, calibrazione
    topologica a 6 parametri, calibrazione betas[0:4] in 3 passaggi su catene ossee
    invarianti alla quota delle anche, ancoraggio rotazionale su SO(3) e selezione
    automatica dell'inizializzazione rigida frame-per-frame.
    """

    def __init__(
        self,
        smpl_wrapper,
        loss_weights=None,
        hip_width_max=2.50,
        beta0_min=-2.5,
    ):
        self.device = smpl_wrapper.device
        self.smpl_wrapper = smpl_wrapper

        self.loss_weights = dict(LOSS_WEIGHTS)
        if loss_weights:
            self.loss_weights.update(loss_weights)
        self.hip_width_max = float(hip_width_max)
        self.beta0_min = float(beta0_min)

        self.prev_params = None
        self.calibrated_betas = None

        self.spine_alpha = 0.55
        self.hip_width_scale = 1.15
        self.pelvis_base_axial_offset = 0.0
        self.hip_axial_offset = 0.0
        self.hips_sagittal_offset = 0.0
        self.shoulder_width_scale = 1.05

        # Pesi prior biomeccanico sui 23 giunti di body_pose:
        weights = torch.ones(23, device=self.device)
        weights[[0, 1, 3, 4, 15, 16, 17, 18]] = 0.008  # Arti liberi molto reattivi
        weights[[12, 13]] = 0.04                       # Clavicole mobili
        weights[[2, 5, 8]] = 1.8                       # Colonna lombare/toracica
        weights[[11, 14]] = 1.0                        # Collo e testa
        weights[[6, 7]] = 1.2                          # Caviglie
        weights[[19, 20]] = 2.0                        # Polsi
        weights[[9, 10, 21, 22]] = 5.0                 # Estremità
        self.pose_prior_weights = weights.view(1, 23, 1)

        # Pesi sui 18 giunti nella Loss 3D/2D:
        j_weights = torch.ones(18, device=self.device)
        j_weights[[0, 1, 5]] = 1.8    # Bacino e Anche
        j_weights[[2, 3, 6, 7]] = 1.6 # Ginocchia e Caviglie
        j_weights[[4, 8]] = 1.3       # Piedi
        j_weights[9] = 1.3            # Spine
        j_weights[10] = 1.4           # Neck
        j_weights[11] = 1.4           # Head (allineata a Neck)
        j_weights[[12, 15]] = 1.6     # Spalle
        j_weights[[13, 16]] = 1.5     # Gomiti
        j_weights[[14, 17]] = 1.6     # Mani
        self.joint_loss_weights = j_weights.view(1, 18, 1)

    def reset_temporal_state(self):
        self.prev_params = None
        self.calibrated_betas = None
        self.spine_alpha = 0.55
        self.hip_width_scale = 1.15
        self.pelvis_base_axial_offset = 0.0
        self.hip_axial_offset = 0.0
        self.hips_sagittal_offset = 0.0
        self.shoulder_width_scale = 1.05

    def get_topology_state(self):
        return {
            'spine_alpha': self.spine_alpha,
            'hip_width_scale': self.hip_width_scale,
            'pelvis_base_axial_offset': self.pelvis_base_axial_offset,
            'hip_axial_offset': self.hip_axial_offset,
            'hips_sagittal_offset': self.hips_sagittal_offset,
            'shoulder_width_scale': self.shoulder_width_scale,
        }

    def set_topology_state(self, state_dict):
        if not state_dict:
            return
        self.spine_alpha = float(state_dict.get('spine_alpha', 0.55))
        self.hip_width_scale = float(state_dict.get('hip_width_scale', 1.15))
        self.pelvis_base_axial_offset = float(state_dict.get('pelvis_base_axial_offset', 0.0))
        self.hip_axial_offset = float(state_dict.get('hip_axial_offset', 0.0))
        self.hips_sagittal_offset = float(state_dict.get('hips_sagittal_offset', 0.0))
        self.shoulder_width_scale = float(state_dict.get('shoulder_width_scale', 1.05))

    def project_joints_to_2d(self, joints_3d, camera_matrix):
        ones = torch.ones((joints_3d.shape[0], joints_3d.shape[1], 1), device=self.device)
        homog = torch.cat([joints_3d, ones], dim=-1)
        if camera_matrix.ndim == 2:
            camera_matrix = camera_matrix.unsqueeze(0)
        proj = torch.matmul(camera_matrix, homog.transpose(1, 2))
        return (proj[:, :2, :] / (proj[:, 2:3, :] + 1e-8)).transpose(1, 2)

    def extract_smpl_18_joints(self, smpl_output):
        """Estrae i 18 giunti virtuali Sanbapolis fondendo SMPL Nativo (24) e COCO-17."""
        cj = smpl_output['coco_joints']
        nj = smpl_output['native_joints']

        r_hip_b = 0.60 * cj[:, 12, :] + 0.40 * nj[:, 2, :]
        l_hip_b = 0.60 * cj[:, 11, :] + 0.40 * nj[:, 1, :]
        hip_mid_b = 0.50 * (r_hip_b + l_hip_b)

        r_sh_b = 0.78 * cj[:, 6, :] + 0.22 * nj[:, 17, :]
        l_sh_b = 0.78 * cj[:, 5, :] + 0.22 * nj[:, 16, :]
        sh_mid = 0.50 * (r_sh_b + l_sh_b)
        half_sh_vec = 0.50 * (r_sh_b - l_sh_b) * self.shoulder_width_scale
        r_sh = sh_mid + half_sh_vec
        l_sh = sh_mid - half_sh_vec

        neck = 0.55 * nj[:, 12, :] + 0.45 * sh_mid
        torso_dir = F.normalize(neck - hip_mid_b, dim=-1, eps=1e-6)

        # Versore sagittale (antero-posteriore) ortogonale a torso_dir e alla linea delle anche:
        # (LHip - RHip) x torso_dir punta in avanti rispetto al corpo dell'atleta
        left_hip_dir = F.normalize(l_hip_b - r_hip_b, dim=-1, eps=1e-6)
        fwd_dir = F.normalize(torch.linalg.cross(left_hip_dir, torso_dir, dim=-1), dim=-1, eps=1e-6)

        # Shift verticale calibrato della linea delle anche (compensa annotazioni alte sui pantaloncini)
        # e posizionamento relativo di Hips (00) lungo torso_dir e fwd_dir
        hip_line_center = hip_mid_b + self.pelvis_base_axial_offset * torso_dir
        hips_center = (
            hip_line_center
            - self.hip_axial_offset * torso_dir
            + self.hips_sagittal_offset * fwd_dir
        )
        half_hip_vec = 0.50 * (r_hip_b - l_hip_b) * self.hip_width_scale
        r_hip = hip_line_center + half_hip_vec
        l_hip = hip_line_center - half_hip_vec

        # Spine (09) segue la curvatura trasversale/sagittale reale della colonna SMPL
        # preservando esattamente la quota assiale calibrata da spine_alpha
        spine_chord_dir = F.normalize(nj[:, 12, :] - nj[:, 0, :], dim=-1, eps=1e-6)
        spine_offset_raw = 0.50 * (nj[:, 3, :] + nj[:, 6, :]) - 0.50 * (nj[:, 0, :] + nj[:, 12, :])
        spine_curve = (
            spine_offset_raw
            - torch.sum(spine_offset_raw * spine_chord_dir, dim=-1, keepdim=True) * spine_chord_dir
        )
        curve_weight = 4.0 * self.spine_alpha * (1.0 - self.spine_alpha)
        spine_joint = (1.0 - self.spine_alpha) * hips_center + self.spine_alpha * neck + curve_weight * spine_curve

        return torch.stack([
            hips_center,                                  #  0: Hips
            r_hip,                                        #  1: RHip
            0.55 * cj[:, 14, :] + 0.45 * nj[:, 5, :],     #  2: RKnee
            0.55 * cj[:, 16, :] + 0.45 * nj[:, 8, :],     #  3: RAnkle
            nj[:, 11, :],                                 #  4: RFoot
            l_hip,                                        #  5: LHip
            0.55 * cj[:, 13, :] + 0.45 * nj[:, 4, :],     #  6: LKnee
            0.55 * cj[:, 15, :] + 0.45 * nj[:, 7, :],     #  7: LAnkle
            nj[:, 10, :],                                 #  8: LFoot
            spine_joint,                                  #  9: Spine
            neck,                                         # 10: Neck
            0.60 * nj[:, 15, :] + 0.40 * cj[:, 1:5, :].mean(dim=1),  # 11: Head
            r_sh,                                         # 12: RShoulder
            0.70 * cj[:, 8, :] + 0.30 * nj[:, 19, :],     # 13: RElbow
            0.45 * nj[:, 21, :] + 0.55 * nj[:, 23, :],    # 14: RHand
            l_sh,                                         # 15: LShoulder
            0.70 * cj[:, 7, :] + 0.30 * nj[:, 18, :],     # 16: LElbow
            0.45 * nj[:, 20, :] + 0.55 * nj[:, 22, :]     # 17: LHand
        ], dim=1)

    def calibrate_shape_from_sequence(self, all_skeletons_3d_np, player_name=""):
        """
        Calibra:
        1. Parametri geometrici puri del tronco/bacino (spine_alpha, hip_axial_offset, hips_sagittal_offset).
        2. Statura e proporzioni (betas[0:4]) su segmenti e catene ossee invarianti alla quota delle anche.
        3. Larghezza bacino/spalle e shift verticale base del blocco bacino (pelvis_base_axial_offset).
        """
        seq_np = np.array(all_skeletons_3d_np, dtype=np.float32)
        self.pelvis_base_axial_offset = 0.0

        valid_torso = ~np.isnan(seq_np[:, [0, 9, 10], :]).any(axis=(1, 2))
        if valid_torso.sum() >= 1:
            v_hn = seq_np[valid_torso, 10, :] - seq_np[valid_torso, 0, :]
            v_hs = seq_np[valid_torso, 9, :] - seq_np[valid_torso, 0, :]
            self.spine_alpha = float(np.clip(
                np.median(np.sum(v_hs * v_hn, axis=-1) / (np.sum(v_hn ** 2, axis=-1) + 1e-8)),
                0.25, 0.80
            ))

        # Calibrazione offset assiale e sagittale di Hips (00) rispetto a lr_mid = mid(RHip, LHip)
        valid_pelvis = ~np.isnan(seq_np[:, [0, 1, 5, 10], :]).any(axis=(1, 2))
        if valid_pelvis.sum() >= 1:
            lr_mid = 0.5 * (seq_np[valid_pelvis, 1, :] + seq_np[valid_pelvis, 5, :])
            t_dir = seq_np[valid_pelvis, 10, :] - lr_mid
            t_dir = t_dir / (np.linalg.norm(t_dir, axis=-1, keepdims=True) + 1e-8)

            axial_proj = np.sum((lr_mid - seq_np[valid_pelvis, 0, :]) * t_dir, axis=-1)
            self.hip_axial_offset = float(np.clip(np.median(axial_proj), -0.12, 0.12))

            v_left = seq_np[valid_pelvis, 5, :] - seq_np[valid_pelvis, 1, :]
            fwd_dir = np.cross(v_left, t_dir)
            fwd_norm = np.linalg.norm(fwd_dir, axis=-1, keepdims=True)
            valid_fwd = (fwd_norm[:, 0] > 1e-4)
            if valid_fwd.sum() >= 1:
                fwd_u = fwd_dir[valid_fwd] / (fwd_norm[valid_fwd] + 1e-8)
                sagittal_proj = np.sum(
                    (seq_np[valid_pelvis][valid_fwd, 0, :] - lr_mid[valid_fwd]) * fwd_u,
                    axis=-1
                )
                self.hips_sagittal_offset = float(np.clip(np.median(sagittal_proj), -0.08, 0.08))

        def _update_width_scales(betas_tensor):
            with torch.no_grad():
                out = self.smpl_wrapper.forward(shape_beta=betas_tensor)

                valid_hips = ~np.isnan(seq_np[:, [1, 5], :]).any(axis=(1, 2))
                if valid_hips.sum() >= 1:
                    target_hip_w = float(np.median(
                        np.linalg.norm(seq_np[valid_hips, 1, :] - seq_np[valid_hips, 5, :], axis=-1)
                    ))
                    r_hb = 0.60 * out['coco_joints'][0, 12] + 0.40 * out['native_joints'][0, 2]
                    l_hb = 0.60 * out['coco_joints'][0, 11] + 0.40 * out['native_joints'][0, 1]
                    self.hip_width_scale = float(np.clip(
                        target_hip_w / (torch.norm(r_hb - l_hb).item() + 1e-8), 0.75, self.hip_width_max
                    ))

                valid_sh = ~np.isnan(seq_np[:, [12, 15], :]).any(axis=(1, 2))
                if valid_sh.sum() >= 1:
                    target_sh_w = float(np.median(
                        np.linalg.norm(seq_np[valid_sh, 12, :] - seq_np[valid_sh, 15, :], axis=-1)
                    ))
                    r_sb = 0.78 * out['coco_joints'][0, 6] + 0.22 * out['native_joints'][0, 17]
                    l_sb = 0.78 * out['coco_joints'][0, 5] + 0.22 * out['native_joints'][0, 16]
                    self.shoulder_width_scale = float(np.clip(
                        target_sh_w / (torch.norm(r_sb - l_sb).item() + 1e-8), 0.80, 1.50
                    ))

        seq_tensor = torch.tensor(seq_np, dtype=torch.float32, device=self.device)

        # Segmenti ossei indipendenti dalla quota verticale delle anche (braccia, tibie, testa)
        hip_free_pairs = [
            (12, 13), (13, 14),  # Braccio destro
            (15, 16), (16, 17),  # Braccio sinistro
            (2, 3), (6, 7),      # Tibie destra e sinistra
            (10, 11),            # Collo -> Testa
        ]
        median_bones = {}
        for i, j in hip_free_pairs:
            vecs = seq_tensor[:, i, :] - seq_tensor[:, j, :]
            valid = ~torch.isnan(vecs).any(dim=-1)
            if valid.sum() >= 1:
                median_bones[(i, j)] = torch.median(torch.norm(vecs[valid], dim=-1)).detach()

        # Catene composte (ginocchio->anca + anca->spalla/collo): invarianti sia alla flessione
        # dell'anca sia a uno shift verticale dell'annotazione su RHip/LHip
        def _median_pair_len(idx_a, idx_b):
            vecs = seq_tensor[:, idx_a, :] - seq_tensor[:, idx_b, :]
            valid = ~torch.isnan(vecs).any(dim=-1)
            if valid.sum() >= 1:
                return torch.median(torch.norm(vecs[valid], dim=-1)).detach()
            return None

        obs_rfemur = _median_pair_len(1, 2)
        obs_lfemur = _median_pair_len(5, 6)
        obs_r_sh_hip = _median_pair_len(12, 1)
        obs_l_sh_hip = _median_pair_len(15, 5)

        lr_mid_t = 0.5 * (seq_tensor[:, 1, :] + seq_tensor[:, 5, :])
        torso_vecs = seq_tensor[:, 10, :] - lr_mid_t
        valid_torso_len = ~torch.isnan(torso_vecs).any(dim=-1)
        obs_torso_len = (
            torch.median(torch.norm(torso_vecs[valid_torso_len], dim=-1)).detach()
            if valid_torso_len.sum() >= 1 else None
        )

        target_r_chain = (obs_rfemur + obs_r_sh_hip) if (obs_rfemur is not None and obs_r_sh_hip is not None) else None
        target_l_chain = (obs_lfemur + obs_l_sh_hip) if (obs_lfemur is not None and obs_l_sh_hip is not None) else None
        target_mid_chain = None
        if obs_torso_len is not None and (obs_rfemur is not None or obs_lfemur is not None):
            fem_vals = [v for v in (obs_rfemur, obs_lfemur) if v is not None]
            target_mid_chain = obs_torso_len + (sum(fem_vals) / len(fem_vals))

        betas = torch.zeros(1, 10, device=self.device)
        # Pass 1: stima preliminare di hip/shoulder width prima di ottimizzare betas
        _update_width_scales(betas)

        has_shape_targets = bool(median_bones) or (
            target_r_chain is not None or target_l_chain is not None or target_mid_chain is not None
        )
        if has_shape_targets:
            reg_weights = torch.tensor([4e-4, 2.5e-3, 8e-3, 8e-3], device=self.device)
            with torch.enable_grad():
                beta_04 = torch.zeros(1, 4, device=self.device, requires_grad=True)
                opt_b = optim.Adam([beta_04], lr=0.06)
                for _ in range(80):
                    opt_b.zero_grad()
                    curr_b = betas.clone()
                    curr_b[:, 0:4] = beta_04
                    smpl_j = self.extract_smpl_18_joints(self.smpl_wrapper.forward(shape_beta=curr_b))

                    loss_b = sum(
                        (torch.norm(smpl_j[0, i] - smpl_j[0, j]) - t_len) ** 2
                        for (i, j), t_len in median_bones.items()
                    )
                    smpl_rf = torch.norm(smpl_j[0, 1] - smpl_j[0, 2])
                    smpl_lf = torch.norm(smpl_j[0, 5] - smpl_j[0, 6])
                    if target_r_chain is not None:
                        smpl_r_chain = smpl_rf + torch.norm(smpl_j[0, 12] - smpl_j[0, 1])
                        loss_b = loss_b + (smpl_r_chain - target_r_chain) ** 2
                    if target_l_chain is not None:
                        smpl_l_chain = smpl_lf + torch.norm(smpl_j[0, 15] - smpl_j[0, 5])
                        loss_b = loss_b + (smpl_l_chain - target_l_chain) ** 2
                    if target_mid_chain is not None:
                        smpl_lr_mid = 0.5 * (smpl_j[0, 1] + smpl_j[0, 5])
                        smpl_mid_chain = 0.5 * (smpl_rf + smpl_lf) + torch.norm(smpl_j[0, 10] - smpl_lr_mid)
                        loss_b = loss_b + (smpl_mid_chain - target_mid_chain) ** 2

                    reg_b = torch.sum(reg_weights * (beta_04[0] ** 2))
                    (loss_b + reg_b).backward()
                    opt_b.step()
                betas[:, 0] = beta_04[:, 0].detach().clamp(self.beta0_min, 2.5)
                betas[:, 1:4] = beta_04[:, 1:4].detach().clamp(-1.8, 1.8)

        # Pass 2: ricalibrazione finale di hip/shoulder width coerente con i betas stimati
        _update_width_scales(betas)

        # Pass 3: calibrazione dello shift verticale base del blocco bacino (pelvis_base_axial_offset)
        with torch.no_grad():
            self.pelvis_base_axial_offset = 0.0
            smpl_j0 = self.extract_smpl_18_joints(self.smpl_wrapper.forward(shape_beta=betas))
            d_femurs = []
            if obs_rfemur is not None:
                d_femurs.append(float((obs_rfemur - torch.norm(smpl_j0[0, 1] - smpl_j0[0, 2])).item()))
            if obs_lfemur is not None:
                d_femurs.append(float((obs_lfemur - torch.norm(smpl_j0[0, 5] - smpl_j0[0, 6])).item()))
            d_femur = float(np.mean(d_femurs)) if d_femurs else None

            d_torso = None
            if obs_torso_len is not None:
                smpl_lr_mid0 = 0.5 * (smpl_j0[0, 1] + smpl_j0[0, 5])
                d_torso = float((obs_torso_len - torch.norm(smpl_j0[0, 10] - smpl_lr_mid0)).item())

            if d_femur is not None and d_torso is not None:
                raw_pelvis_shift = 0.5 * (d_femur - d_torso)
            elif d_femur is not None:
                raw_pelvis_shift = d_femur
            elif d_torso is not None:
                raw_pelvis_shift = -d_torso
            else:
                raw_pelvis_shift = 0.0

            self.pelvis_base_axial_offset = float(np.clip(raw_pelvis_shift, -0.08, 0.13))

        self.calibrated_betas = betas.detach().clone()
        tag = f"[{player_name}] " if player_name else ""
        print(f"  [OK] {tag}Calibrazione completata: betas={np.round(betas[0, :5].cpu().numpy(), 2)}, "
              f"spine_alpha={self.spine_alpha:.2f}, hip_scale={self.hip_width_scale:.2f}, "
              f"sh_scale={self.shoulder_width_scale:.2f}, hip_base={self.pelvis_base_axial_offset:+.3f}m, "
              f"hip_offset={self.hip_axial_offset:+.3f}m, hip_sag={self.hips_sagittal_offset:+.3f}m")

    def _init_anatomical_frame(self, target_3d_joints):
        with torch.no_grad():
            betas = self.calibrated_betas if self.calibrated_betas is not None else torch.zeros(1, 10, device=self.device)
            base_out = self.smpl_wrapper.forward(shape_beta=betas)

            q = target_3d_joints[0, :18, :].cpu().numpy()
            p = self.extract_smpl_18_joints(base_out)[0].cpu().numpy()
            pelvis_0 = base_out['native_joints'][0, 0].cpu().numpy()

            if not np.isnan(q[[15, 12, 5, 1]]).any():
                v_torso = q[[15, 12]].mean(axis=0) - q[[5, 1]].mean(axis=0)
                v_up = 0.35 * np.array([0.0, 0.0, 1.0]) + 0.65 * (v_torso / (np.linalg.norm(v_torso) + 1e-8))
                v_up /= np.linalg.norm(v_up)
            else:
                v_up = np.array([0.0, 0.0, 1.0])

            lr_vecs = [q[l] - q[r] for l, r in [(15, 12), (5, 1)] if not np.isnan(q[[l, r]]).any()]
            d_lr = np.mean([v / (np.linalg.norm(v) + 1e-8) for v in lr_vecs], axis=0) if lr_vecs else np.array([0.0, -1.0, 0.0])
            v_left = d_lr - np.dot(d_lr, v_up) * v_up
            v_left = v_left / (np.linalg.norm(v_left) + 1e-8)
            v_fwd = np.cross(v_left, v_up)

            R = np.column_stack([v_left, v_up, v_fwd / (np.linalg.norm(v_fwd) + 1e-8)])
            mu_Q = q[0] if not np.isnan(q[0]).any() else np.nanmean(q, axis=0)
            mu_P_rel = (p[0] if not np.isnan(q[0]).any() else np.nanmean(p, axis=0)) - pelvis_0

            rvec, _ = cv2.Rodrigues(R)
            tvec = mu_Q - (R @ mu_P_rel) - pelvis_0
            return (torch.tensor(rvec.reshape(1, 1, 3), dtype=torch.float32, device=self.device),
                    torch.tensor(tvec.reshape(1, 3), dtype=torch.float32, device=self.device))

    def _select_best_rigid_init(self, target_3d_joints, betas, body_pose, go_curr, tr_curr):
        """
        Confronta in forma chiusa l'inizializzazione dal frame corrente (go_curr) con
        la continuità dal frame precedente (prev_params['global_orient']), evitando sia
        ribaltamenti su frame rumorosi sia salti di segno attorno a +/- pi.
        """
        if self.prev_params is None:
            return go_curr, tr_curr

        t_rigid = target_3d_joints[:, RIGID_SUB_IDX, :]
        valid_j = ~torch.isnan(t_rigid).any(dim=-1)
        if valid_j.sum() < 3:
            return go_curr, tr_curr

        def _eval_candidate(go_cand):
            with torch.no_grad():
                out0 = self.smpl_wrapper.forward(
                    shape_beta=betas, pose_theta=body_pose,
                    global_orient=go_cand, transl=torch.zeros(1, 3, device=self.device)
                )
                s_rigid = self.extract_smpl_18_joints(out0)[:, RIGID_SUB_IDX, :]
                diff = t_rigid[valid_j] - s_rigid[valid_j]
                opt_tr = diff.mean(dim=0, keepdim=True)
                err = torch.mean((diff - opt_tr) ** 2).item()
                return err, opt_tr

        err_curr, tr_opt_curr = _eval_candidate(go_curr)
        go_prev = self.prev_params['global_orient'].clone().detach()
        err_prev, tr_opt_prev = _eval_candidate(go_prev)

        if err_prev <= err_curr * 1.15:
            return go_prev, tr_opt_prev
        return go_curr, tr_opt_curr

    def compute_loss(self, params, target_3d_joints=None, target_2d_keypoints_list=None,
                     camera_matrices=None, global_orient_init_R=None, stage='full'):
        w = self.loss_weights
        output = self.smpl_wrapper.forward(
            shape_beta=params['betas'], pose_theta=params['body_pose'],
            global_orient=params['global_orient'], transl=params['transl']
        )
        s_3d = self.extract_smpl_18_joints(output)
        loss_total = torch.tensor(0.0, device=self.device)

        if target_3d_joints is not None:
            t_3d = target_3d_joints[:, :18, :]
            if stage == 'rigid':
                rt, rs = t_3d[:, RIGID_SUB_IDX], s_3d[:, RIGID_SUB_IDX]
                val = ~torch.isnan(rt)
                if val.any():
                    loss_total = loss_total + w['rigid_3d'] * torch.mean((rs[val] - rt[val]) ** 2)
            else:
                w_diff = (s_3d - t_3d) * self.joint_loss_weights
                val = ~torch.isnan(t_3d)
                if val.any():
                    diff = w_diff[val]
                    loss_total = (
                        loss_total
                        + w['joint_3d_gm'] * geman_mcclure_loss(diff, w['joint_3d_gm_sigma'])
                        + w['joint_3d_mse'] * torch.mean(diff ** 2)
                    )

                dir_losses = []
                for idx, (i, j) in enumerate(LIMB_DIR_PAIRS):
                    vt = t_3d[:, j] - t_3d[:, i]
                    if not torch.isnan(vt).any():
                        ut = F.normalize(vt, dim=-1, eps=1e-6)
                        us = F.normalize(s_3d[:, j] - s_3d[:, i], dim=-1, eps=1e-6)
                        seg_w = w['limb_dir_foot_scale'] if idx >= 11 else 1.0
                        dir_losses.append(seg_w * torch.mean(torch.sum((us - ut) ** 2, dim=-1)))
                if dir_losses:
                    loss_total = loss_total + w['limb_dir'] * (sum(dir_losses) / len(dir_losses))

                feet_z = s_3d[:, [3, 4, 7, 8], 2]
                ground_pen = F.relu(-feet_z - w['ground_margin_m']) ** 2
                loss_total = loss_total + w['ground_pen'] * torch.mean(ground_pen)

        if stage == 'full' and target_2d_keypoints_list and camera_matrices:
            cam_losses = []
            for cam_idx, P_mat in enumerate(camera_matrices):
                if cam_idx < len(target_2d_keypoints_list) and target_2d_keypoints_list[cam_idx] is not None:
                    t_2d_full = target_2d_keypoints_list[cam_idx][:, :18, :]
                    t_2d = t_2d_full[:, :, :2]
                    if t_2d_full.shape[-1] >= 3:
                        v_flag = t_2d_full[:, :, 2:3]
                        vis_w = torch.where(v_flag >= 1.9, 1.0, w['reproj_2d_occluded_w'])
                    else:
                        vis_w = 1.0

                    w_diff_2d = (self.project_joints_to_2d(s_3d, P_mat) - t_2d) * self.joint_loss_weights * vis_w
                    val_2d = ~torch.isnan(t_2d)
                    if val_2d.any():
                        cam_losses.append(geman_mcclure_loss(w_diff_2d[val_2d], sigma=w['reproj_2d_gm_sigma']))
            if cam_losses:
                loss_total = loss_total + w['reproj_2d'] * (sum(cam_losses) / len(cam_losses))

        # Ancoraggio rotazionale su SO(3) immune ai salti di segno +/- pi di Rodrigues
        if global_orient_init_R is not None:
            anchor_w = w['orient_anchor_rigid'] if stage == 'rigid' else w['orient_anchor_full']
            R_curr = rodrigues_to_rotmat(params['global_orient'])
            loss_total = loss_total + anchor_w * 0.5 * torch.sum((R_curr - global_orient_init_R) ** 2)

        if stage == 'full':
            bp = params['body_pose']
            knee_pen = F.relu(-bp[:, [3, 4], 0] - 0.05) ** 2 + 0.4 * (bp[:, [3, 4], 1:3] ** 2).sum(dim=-1)
            elbow_pen = F.relu(bp[:, 17, 1] - 0.08) ** 2 + F.relu(-bp[:, 18, 1] - 0.08) ** 2
            lordosis_pen = (bp[:, 2, 0] ** 2) * 2.5
            limits_loss = (torch.mean(knee_pen) + torch.mean(elbow_pen) + torch.mean(lordosis_pen)) * w['anatomical_limits']
            ankle_pen = torch.sum(bp[:, [6, 7], 1:3] ** 2) * w['ankle_prior']
            loss_total = loss_total + torch.sum((bp ** 2) * self.pose_prior_weights) * w['pose_prior'] + ankle_pen + limits_loss

            # Regolarizzazione temporale leggera (evita di frenare scatti e cambi di direzione)
            if self.prev_params is not None:
                loss_total = loss_total + (
                    w['temp_vel_pose'] * torch.mean((bp - self.prev_params['body_pose']) ** 2) +
                    w['temp_vel_transl'] * torch.mean((params['transl'] - self.prev_params['transl']) ** 2)
                )

        return loss_total

    def fit(self, target_3d_joints=None, target_2d_keypoints_list=None, camera_matrices=None, num_iters=180, lr=0.018):
        is_first_frame = (self.prev_params is None)
        has_valid_3d = target_3d_joints is not None and (~torch.isnan(target_3d_joints)).sum() >= 12
        global_orient_init, transl_init = (
            self._init_anatomical_frame(target_3d_joints) if has_valid_3d
            else (None, torch.zeros(1, 3, device=self.device))
        )
        betas = (
            self.calibrated_betas.clone().detach()
            if self.calibrated_betas is not None
            else torch.zeros(1, 10, device=self.device)
        ).requires_grad_(False)

        if not is_first_frame:
            body_pose_init = self.prev_params['body_pose'].clone().detach()
            if has_valid_3d and global_orient_init is not None:
                go_start, tr_start = self._select_best_rigid_init(
                    target_3d_joints, betas, body_pose_init, global_orient_init, transl_init
                )
            else:
                go_start = self.prev_params['global_orient'].clone().detach()
                tr_start = self.prev_params['transl'].clone().detach()
            body_pose = body_pose_init.requires_grad_(True)
            global_orient = go_start.clone().detach().requires_grad_(True)
            transl = tr_start.clone().detach().requires_grad_(True)
        else:
            body_pose = torch.zeros(1, 23, 3, device=self.device, requires_grad=True)
            go_start = (
                global_orient_init.clone().detach() if global_orient_init is not None
                else torch.zeros(1, 1, 3, device=self.device)
            )
            global_orient = go_start.clone().detach().requires_grad_(True)
            transl = transl_init.clone().detach().requires_grad_(True)

        global_orient_init_R = (
            rodrigues_to_rotmat(go_start).detach() if (has_valid_3d and go_start is not None) else None
        )

        # Stadio 1: Allineamento rigido veloce su ogni frame con 3D valido
        rigid_iters = 45 if is_first_frame else 30
        if has_valid_3d:
            opt_rigid = optim.Adam([{'params': [transl], 'lr': 0.03}, {'params': [global_orient], 'lr': 0.015}])
            for _ in range(rigid_iters):
                opt_rigid.zero_grad()
                self.compute_loss(
                    {'betas': betas, 'body_pose': body_pose, 'global_orient': global_orient, 'transl': transl},
                    target_3d_joints=target_3d_joints, global_orient_init_R=global_orient_init_R, stage='rigid'
                ).backward()
                opt_rigid.step()

        # Stadio 2: Ottimizzazione articolare completa con decadimento coseno del learning rate
        eff_iters = max(num_iters, 240) if is_first_frame else num_iters
        opt_full = optim.Adam([
            {'params': [body_pose], 'lr': lr},
            {'params': [transl], 'lr': lr * 0.9},
            {'params': [global_orient], 'lr': lr * 0.7}
        ])
        scheduler = optim.lr_scheduler.CosineAnnealingLR(opt_full, T_max=eff_iters, eta_min=lr * 0.15)

        prev_loss, stable_steps = float('inf'), 0
        for it in range(eff_iters):
            opt_full.zero_grad()
            loss = self.compute_loss(
                {'betas': betas, 'body_pose': body_pose, 'global_orient': global_orient, 'transl': transl},
                target_3d_joints=target_3d_joints, target_2d_keypoints_list=target_2d_keypoints_list,
                camera_matrices=camera_matrices, global_orient_init_R=global_orient_init_R, stage='full'
            )
            loss.backward()
            opt_full.step()
            scheduler.step()

            if abs(prev_loss - loss.item()) < 1e-5:
                stable_steps += 1
                if stable_steps >= 10 and it > 85:
                    break
            else:
                stable_steps = 0
            prev_loss = loss.item()

        with torch.no_grad():
            final_output = self.smpl_wrapper.forward(
                shape_beta=betas, pose_theta=body_pose, global_orient=global_orient, transl=transl
            )

        self.prev_params = {
            'betas': betas.detach().clone(),
            'body_pose': body_pose.detach().clone(),
            'global_orient': global_orient.detach().clone(),
            'transl': transl.detach().clone()
        }
        return final_output, self.prev_params
